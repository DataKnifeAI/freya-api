//! Multi-user auth when Studio auth is enabled.
//!
//! Users + session tokens live under `FREYA_USERS_DIR` (default: alongside secrets).
//! Workspace prefs (sessions, favorites, studio UI) are per-username JSON files.
//! Shared API keys stay in `FREYA_SECRETS_FILE` (admin-managed).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};
use tokio::sync::RwLock;

/// Identity of a `sessions.json` generation after atomic replace.
/// mtime alone is not enough: sequential replacements can share a timestamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SessionsFileId {
    mtime: SystemTime,
    len: u64,
    dev: u64,
    ino: u64,
}

pub const ROLE_ADMIN: &str = "admin";
pub const ROLE_USER: &str = "user";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct UserRecord {
    pub username: String,
    pub role: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub created_at: String,
}

impl UserRecord {
    pub fn is_admin(&self) -> bool {
        self.role.eq_ignore_ascii_case(ROLE_ADMIN)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct UsersFile {
    #[serde(default)]
    users: Vec<UserRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SessionRecord {
    username: String,
    role: String,
    #[serde(default)]
    display_name: String,
    created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct SessionsFile {
    #[serde(default)]
    sessions: HashMap<String, SessionRecord>,
}

/// Browser workspace blob — sessions, favorites, studio prefs (no API keys).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct UserWorkspace {
    #[serde(default)]
    pub active_session_id: String,
    #[serde(default)]
    pub sessions: serde_json::Value,
    #[serde(default)]
    pub favorites: Vec<serde_json::Value>,
    #[serde(default)]
    pub image_favorites: Vec<serde_json::Value>,
    #[serde(default)]
    pub studio: Option<crate::studio::StudioPrefs>,
    #[serde(default)]
    pub guidelines_ack: bool,
    #[serde(default)]
    pub automation_mode: String,
    #[serde(default)]
    pub generate_backend: String,
    /// Opaque per-user UI prefs (gallery/agent). Clients own the shape; API stores as-is.
    /// Defaults to null so older stored workspaces without `ui` still deserialize.
    /// Do not skip-serialize: PUT/GET must round-trip whatever the client sent.
    #[serde(default)]
    pub ui: serde_json::Value,
    /// Server-owned optimistic concurrency token. Clients echo via `If-Match` / ETag.
    #[serde(default)]
    pub revision: u64,
}

/// Result of a conditional workspace save.
#[derive(Debug)]
pub enum WorkspaceSaveError {
    /// `If-Match` did not match the persisted revision.
    Conflict {
        current_revision: u64,
    },
    Other(anyhow::Error),
}

impl std::fmt::Display for WorkspaceSaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conflict { current_revision } => {
                write!(
                    f,
                    "workspace revision conflict (current {current_revision})"
                )
            }
            Self::Other(e) => write!(f, "{e:#}"),
        }
    }
}

#[derive(Debug)]
enum LoadWorkspaceError {
    Decode {
        err: serde_json::Error,
        raw: Vec<u8>,
    },
    Io(std::io::Error),
}

/// Best-effort `"revision": N` scrape from a corrupt workspace blob.
fn scrape_revision_hint(raw: &[u8]) -> Option<u64> {
    let text = std::str::from_utf8(raw).ok()?;
    let key = "\"revision\"";
    let idx = text.find(key)?;
    let after = text[idx + key.len()..].trim_start();
    let after = after.strip_prefix(':')?.trim_start();
    let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse().ok()
    }
}

/// Base revision for a heal overwrite so previously issued tokens are not reused.
fn heal_revision_base(raw: &[u8]) -> u64 {
    scrape_revision_hint(raw).unwrap_or_else(|| chrono::Utc::now().timestamp().max(1) as u64)
}

/// Format a strong ETag for a workspace revision (`"12"`).
pub fn workspace_etag(revision: u64) -> String {
    format!("\"{revision}\"")
}

/// Parse `If-Match` / ETag values like `"12"`, `W/"12"`, or bare `12`.
/// `Ok(None)` means `*` (any current revision). `Err(())` means the token is invalid.
pub fn parse_workspace_if_match(raw: &str) -> Result<Option<u64>, ()> {
    let token = raw.split(',').next().unwrap_or(raw).trim();
    if token.is_empty() {
        return Err(());
    }
    if token == "*" {
        return Ok(None);
    }
    let trimmed = token
        .strip_prefix("W/")
        .or_else(|| token.strip_prefix("w/"))
        .unwrap_or(token)
        .trim();
    let inner = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed)
        .trim();
    inner.parse::<u64>().map(Some).map_err(|_| ())
}

#[derive(Debug, Clone)]
pub struct AuthUser {
    pub username: String,
    pub role: String,
    pub display_name: String,
    /// Machine bearer (MCP / worker) vs human session.
    pub kind: AuthKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuthKind {
    Session,
    Machine,
    /// Local/dev with auth disabled.
    Open,
}

impl AuthUser {
    pub fn is_admin(&self) -> bool {
        self.role.eq_ignore_ascii_case(ROLE_ADMIN) || matches!(self.kind, AuthKind::Open)
    }

    pub fn open_dev() -> Self {
        Self {
            username: "local".into(),
            role: ROLE_ADMIN.into(),
            display_name: "Local".into(),
            kind: AuthKind::Open,
        }
    }
}

tokio::task_local! {
    /// Set by auth middleware for the request lifetime (gallery ownership, etc.).
    pub static CURRENT_USER: AuthUser;
}

pub fn current_username() -> Option<String> {
    CURRENT_USER.try_with(|u| u.username.clone()).ok()
}

pub struct UserStore {
    root: PathBuf,
    users: RwLock<UsersFile>,
    sessions: RwLock<SessionsFile>,
    /// Identity of `sessions.json` when memory was last replaced from disk.
    sessions_loaded_id: tokio::sync::Mutex<Option<SessionsFileId>>,
    /// Set when rename succeeded but parent-dir sync failed — retry must re-persist
    /// before treating an absent token as a durable verified miss.
    sessions_dir_sync_pending: tokio::sync::Mutex<bool>,
    /// Serializes sessions.json reload / mint / revoke within one process.
    sessions_io: tokio::sync::Mutex<()>,
    /// Serializes read-modify-write for per-user workspace blobs (multi-device PUT safety).
    workspace_lock: tokio::sync::Mutex<()>,
}

/// Cross-replica exclusive lock for shared `sessions.json` (PVC / multi-pod).
struct SessionsFileLock {
    file: std::fs::File,
}

impl SessionsFileLock {
    /// Non-blocking try; returns `Ok(None)` when another process holds the lock.
    fn try_acquire(root: &Path) -> anyhow::Result<Option<Self>> {
        let path = root.join("sessions.lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .open(&path)
            .map_err(|e| anyhow::anyhow!("open sessions.lock: {e}"))?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            return Ok(Some(Self { file }));
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::WouldBlock
            || err.raw_os_error() == Some(libc::EWOULDBLOCK)
            || err.raw_os_error() == Some(libc::EAGAIN)
        {
            return Ok(None);
        }
        Err(anyhow::anyhow!("flock sessions.lock: {err}"))
    }

    /// Acquire without parking a Tokio worker on a blocking `LOCK_EX` wait.
    async fn acquire_async(root: PathBuf) -> anyhow::Result<Self> {
        for attempt in 0..120u32 {
            let root_try = root.clone();
            let got = tokio::task::spawn_blocking(move || Self::try_acquire(&root_try))
                .await
                .map_err(|e| anyhow::anyhow!("sessions.lock join: {e}"))??;
            if let Some(lock) = got {
                return Ok(lock);
            }
            let delay_ms = 5 + u64::from(attempt.min(40));
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        }
        anyhow::bail!("timeout waiting for sessions.lock")
    }
}

impl Drop for SessionsFileLock {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

impl UserStore {
    pub async fn open(root: PathBuf) -> anyhow::Result<Self> {
        tokio::fs::create_dir_all(&root).await?;
        let users = load_users(&root).await?;
        // One flock covers map + file id so a peer revoke cannot desync freshness.
        let file_lock = SessionsFileLock::acquire_async(root.clone()).await?;
        let sessions = load_sessions(&root).await?;
        let loaded_id = sessions_file_id(&root).await?;
        let pending_on_disk = sessions_dir_sync_pending_on_disk(&root).await?;
        let store = Self {
            root: root.clone(),
            users: RwLock::new(users),
            sessions: RwLock::new(sessions),
            sessions_loaded_id: tokio::sync::Mutex::new(loaded_id),
            sessions_dir_sync_pending: tokio::sync::Mutex::new(pending_on_disk),
            sessions_io: tokio::sync::Mutex::new(()),
            workspace_lock: tokio::sync::Mutex::new(()),
        };
        // Complete a peer's interrupted rename durability before serving traffic.
        if pending_on_disk {
            store.persist_sessions_holding_lock(file_lock).await?;
        } else {
            drop(file_lock);
        }
        store.ensure_bootstrap_admins().await?;
        Ok(store)
    }

    fn sessions_dir_sync_marker_path(&self) -> PathBuf {
        sessions_dir_sync_marker(&self.root)
    }

    /// In-memory flag or on-disk marker (visible to peer replicas / after cancel).
    /// `Err` = marker metadata unavailable (fail closed — do not report verified miss).
    async fn sessions_repair_pending(&self) -> anyhow::Result<bool> {
        if *self.sessions_dir_sync_pending.lock().await {
            return Ok(true);
        }
        sessions_dir_sync_pending_on_disk(&self.root).await
    }

    fn auth_user_from_session(rec: &SessionRecord) -> AuthUser {
        AuthUser {
            username: rec.username.clone(),
            role: rec.role.clone(),
            display_name: if rec.display_name.is_empty() {
                rec.username.clone()
            } else {
                rec.display_name.clone()
            },
            kind: AuthKind::Session,
        }
    }

    fn sessions_path(&self) -> PathBuf {
        self.root.join("sessions.json")
    }

    /// Replace in-memory sessions with the on-disk map (disk is authoritative).
    /// Call only while holding `sessions_io` and preferably `SessionsFileLock`.
    async fn replace_sessions_from_disk(&self) -> anyhow::Result<()> {
        let disk = load_sessions(&self.root).await?;
        let id = sessions_file_id(&self.root).await?;
        {
            let mut sessions = self.sessions.write().await;
            *sessions = disk;
        }
        *self.sessions_loaded_id.lock().await = id;
        Ok(())
    }

    /// `Ok(true)` = on-disk generation differs from the loaded snapshot (reload).
    /// `Err` = cannot stat the file (caller must fail closed / 503).
    async fn sessions_disk_changed(&self) -> anyhow::Result<bool> {
        let disk = sessions_file_id(&self.root).await?;
        let loaded = *self.sessions_loaded_id.lock().await;
        Ok(match (loaded, disk) {
            (Some(a), Some(b)) => a != b,
            (None, None) => false,
            _ => true,
        })
    }

    async fn ensure_bootstrap_admins(&self) -> anyhow::Result<()> {
        // Seed well-known admins; existing roles are not downgraded.
        for name in ["admin", "lee"] {
            let _ = self.upsert_user(name, Some(ROLE_ADMIN), Some(name)).await?;
        }
        Ok(())
    }

    pub async fn list_users(&self) -> Vec<UserRecord> {
        let mut list = self.users.read().await.users.clone();
        list.sort_by(|a, b| a.username.cmp(&b.username));
        list
    }

    pub async fn get_user(&self, username: &str) -> Option<UserRecord> {
        let key = normalize_username(username);
        self.users
            .read()
            .await
            .users
            .iter()
            .find(|u| u.username == key)
            .cloned()
    }

    /// Create or update a user. Role defaults to `user` on first create unless provided.
    pub async fn upsert_user(
        &self,
        username: &str,
        role: Option<&str>,
        display_name: Option<&str>,
    ) -> anyhow::Result<UserRecord> {
        let key = normalize_username(username);
        if key.is_empty() {
            anyhow::bail!("username required");
        }
        let mut file = self.users.write().await;
        if let Some(existing) = file.users.iter_mut().find(|u| u.username == key) {
            if let Some(r) = role {
                let r = normalize_role(r)?;
                existing.role = r;
            }
            if let Some(d) = display_name {
                let d = d.trim();
                if !d.is_empty() {
                    existing.display_name = d.to_string();
                }
            }
            let out = existing.clone();
            drop(file);
            self.persist_users().await?;
            return Ok(out);
        }
        let role = match role {
            Some(r) => normalize_role(r)?,
            None => {
                // First-seen lee/admin are admins; everyone else is user.
                if key == "lee" || key == "admin" {
                    ROLE_ADMIN.to_string()
                } else {
                    ROLE_USER.to_string()
                }
            }
        };
        let rec = UserRecord {
            username: key.clone(),
            role,
            display_name: display_name
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(key.as_str())
                .to_string(),
            created_at: chrono::Utc::now().to_rfc3339(),
        };
        file.users.push(rec.clone());
        drop(file);
        self.persist_users().await?;
        Ok(rec)
    }

    pub async fn set_role(&self, username: &str, role: &str) -> anyhow::Result<UserRecord> {
        self.upsert_user(username, Some(role), None).await
    }

    pub async fn delete_user(&self, username: &str) -> anyhow::Result<bool> {
        let key = normalize_username(username);
        if key == "admin" || key == "lee" {
            anyhow::bail!("cannot delete bootstrap admin {key}");
        }
        // Drop the in-memory row first so mint_session's delete fence cannot race
        // a new bearer in after purge. Persist users only after sessions are gone
        // so a crash mid-delete cannot leave a committed account removal with live
        // shared-volume bearers.
        let removed_row = {
            let mut file = self.users.write().await;
            let idx = file.users.iter().position(|u| u.username == key);
            idx.map(|i| file.users.remove(i))
        };
        let removed = removed_row.is_some();
        if let Err(e) = self.purge_user_sessions(&key).await {
            if let Some(row) = removed_row {
                let mut file = self.users.write().await;
                file.users.push(row);
            }
            return Err(e);
        }
        if removed {
            self.persist_users().await?;
        }
        Ok(removed)
    }

    /// Disk-authoritative remove of every session for `username`.
    async fn purge_user_sessions(&self, username: &str) -> anyhow::Result<()> {
        let _io = self.sessions_io.lock().await;
        let file_lock = SessionsFileLock::acquire_async(self.root.clone()).await?;
        self.replace_sessions_from_disk().await?;
        {
            let mut sessions = self.sessions.write().await;
            // Force reload if persist fails or the request is cancelled mid-write.
            *self.sessions_loaded_id.lock().await = None;
            sessions.sessions.retain(|_, s| s.username != username);
        }
        self.persist_sessions_holding_lock(file_lock).await
    }

    pub async fn mint_session(&self, user: &UserRecord) -> anyhow::Result<String> {
        let token = format!(
            "s_{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        let rec = SessionRecord {
            username: user.username.clone(),
            role: user.role.clone(),
            display_name: user.display_name.clone(),
            created_at: chrono::Utc::now().to_rfc3339(),
        };
        // Cross-replica flock + disk replace before write so peers cannot clobber
        // or resurrect revoked sessions from stale memory.
        // Rollout: drain pre-lock writers before this build mints (see README
        // "Multi-replica sessions / rollout") — old pods still overwrite without flock.
        let _io = self.sessions_io.lock().await;
        // Fence delete↔mint races: a caller may have loaded UserRecord before
        // delete_user removed the account; refuse once the row is gone.
        {
            let file = self.users.read().await;
            if !file.users.iter().any(|u| u.username == user.username) {
                anyhow::bail!("cannot mint session for deleted user {}", user.username);
            }
        }
        let file_lock = SessionsFileLock::acquire_async(self.root.clone()).await?;
        self.replace_sessions_from_disk().await?;
        {
            let mut sessions = self.sessions.write().await;
            // Force reload if persist fails or the request is cancelled mid-write.
            *self.sessions_loaded_id.lock().await = None;
            sessions.sessions.insert(token.clone(), rec);
        }
        self.persist_sessions_holding_lock(file_lock).await?;
        Ok(token)
    }

    /// `Ok(true)` = on-disk generation still matches `loaded_id` and that id was not
    /// invalidated in-process. Used by resolve/revoke fast paths.
    async fn sessions_generation_stable(
        &self,
        loaded_id: Option<SessionsFileId>,
    ) -> anyhow::Result<bool> {
        let disk_id = sessions_file_id(&self.root).await?;
        let generation_unchanged = match (loaded_id, disk_id) {
            (Some(a), Some(b)) => a == b,
            (None, None) => true,
            _ => false,
        };
        if !generation_unchanged {
            return Ok(false);
        }
        // Failed/cancelled persist clears `sessions_loaded_id` before rename.
        let loaded_now = *self.sessions_loaded_id.lock().await;
        Ok(loaded_now == loaded_id)
    }

    /// Revoke a session bearer. `Ok(false)` = unknown token; `Err` = store failure
    /// (caller must not report successful logout).
    pub async fn revoke_session(&self, token: &str) -> anyhow::Result<bool> {
        let tok = token.trim();
        if tok.is_empty() {
            return Ok(false);
        }
        // Verified miss on a stable generation: no flock / full reload (open-dev
        // logout of unknown s_… tokens must not contend with SSO mint). Skip only
        // when rename+dir-sync durability is confirmed (no repair marker/flag).
        {
            // Snapshot token/id first, then repair flag — so a failed persist that
            // sets the flag before publishing a new id cannot race a false miss.
            let (present, loaded_id) = {
                let sessions = self.sessions.read().await;
                let present = sessions.sessions.contains_key(tok);
                let loaded_id = *self.sessions_loaded_id.lock().await;
                (present, loaded_id)
            };
            let pending = self.sessions_repair_pending().await?;
            if !pending && !present && self.sessions_generation_stable(loaded_id).await? {
                return Ok(false);
            }
        }
        let _io = self.sessions_io.lock().await;
        // After the replica mutex, recheck: a peer/reload may already show a
        // verified miss for this generation (avoids thundering flock on open-dev).
        {
            let (present, loaded_id) = {
                let sessions = self.sessions.read().await;
                let present = sessions.sessions.contains_key(tok);
                let loaded_id = *self.sessions_loaded_id.lock().await;
                (present, loaded_id)
            };
            let pending = self.sessions_repair_pending().await?;
            if !pending && !present && self.sessions_generation_stable(loaded_id).await? {
                return Ok(false);
            }
        }
        let file_lock = SessionsFileLock::acquire_async(self.root.clone()).await?;
        self.replace_sessions_from_disk().await?;
        let removed = {
            let mut sessions = self.sessions.write().await;
            if !sessions.sessions.contains_key(tok) {
                false
            } else {
                // Invalidate generation *before* mutating memory so a cancelled
                // request cannot leave a verified-miss against an unchanged disk id
                // while peers still accept the bearer.
                *self.sessions_loaded_id.lock().await = None;
                sessions.sessions.remove(tok);
                true
            }
        };
        let pending = self.sessions_repair_pending().await?;
        // Absent after reload still re-persists when durability repair is owed
        // (local flag or peer-visible on-disk marker).
        if removed || pending {
            self.persist_sessions_holding_lock(file_lock).await?;
        }
        Ok(removed)
    }

    /// Snapshot memory hit + loaded generation under the read lock, then compare to
    /// disk without holding that lock across metadata I/O. If the loaded id was
    /// cleared/changed while we stated (failed mutate), force the reload path.
    async fn resolve_session_fast_path(
        &self,
        tok: &str,
    ) -> anyhow::Result<Option<Option<AuthUser>>> {
        let (present, loaded_id) = {
            let sessions = self.sessions.read().await;
            let present = sessions.sessions.get(tok).cloned();
            let loaded_id = *self.sessions_loaded_id.lock().await;
            (present, loaded_id)
        };
        if !self.sessions_generation_stable(loaded_id).await? {
            return Ok(None);
        }
        Ok(Some(present.map(|rec| Self::auth_user_from_session(&rec))))
    }

    /// Resolve a human session bearer.
    /// `Ok(None)` = verified miss (401). `Err` = store unavailable (503 — do not wipe client bearer).
    pub async fn resolve_session(&self, token: &str) -> anyhow::Result<Option<AuthUser>> {
        let tok = token.trim();
        if tok.is_empty() {
            return Ok(None);
        }
        // Machine tokens and garbage bearers must not hammer shared sessions I/O
        // (no metadata lookup / flock). Session-shaped tokens only below.
        let looks_like_session = tok.starts_with("s_") && tok.len() > 3;
        if !looks_like_session {
            let sessions = self.sessions.read().await;
            return Ok(sessions.sessions.get(tok).map(Self::auth_user_from_session));
        }

        if let Some(answer) = self.resolve_session_fast_path(tok).await? {
            return Ok(answer);
        }
        // Authentik SSO often mints on one API pod while the next `/v1/*` lands on
        // another. Reload shared sessions.json under flock before rejecting.
        let _io = self.sessions_io.lock().await;
        if let Some(answer) = self.resolve_session_fast_path(tok).await? {
            return Ok(answer);
        }
        let file_lock = SessionsFileLock::acquire_async(self.root.clone()).await?;
        self.replace_sessions_from_disk().await?;
        drop(file_lock);
        let sessions = self.sessions.read().await;
        Ok(sessions.sessions.get(tok).map(Self::auth_user_from_session))
    }

    pub async fn load_workspace(&self, username: &str) -> UserWorkspace {
        let _guard = self.workspace_lock.lock().await;
        // Soft-default for GET: missing/unreadable → empty blob (revision 0).
        self.try_load_workspace_unlocked(username)
            .await
            .unwrap_or_default()
    }

    /// Load for conditional save: missing file → default; decode/I/O errors → Other.
    async fn try_load_workspace_unlocked(
        &self,
        username: &str,
    ) -> Result<UserWorkspace, LoadWorkspaceError> {
        let path = self.workspace_path(username);
        match tokio::fs::read(&path).await {
            Ok(raw) => match serde_json::from_slice(&raw) {
                Ok(ws) => Ok(ws),
                Err(err) => Err(LoadWorkspaceError::Decode { err, raw }),
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(UserWorkspace::default()),
            Err(e) => Err(LoadWorkspaceError::Io(e)),
        }
    }

    fn if_match_allows_heal(if_match: Option<&str>) -> bool {
        match if_match {
            None => true,
            Some(raw) => matches!(parse_workspace_if_match(raw), Ok(None)),
        }
    }

    /// Persist workspace. When `if_match` is `Some`, enforce optimistic concurrency against
    /// the current revision (`If-Match: "*"` skips the revision check). Omitting `if_match`
    /// keeps last-write-wins for older clients; revision still increments.
    ///
    /// Corrupt JSON: legacy (no `If-Match`) and `If-Match: *` may overwrite to heal;
    /// a specific revision precondition fails closed. Hard I/O errors always fail.
    pub async fn save_workspace(
        &self,
        username: &str,
        ws: &UserWorkspace,
        if_match: Option<&str>,
    ) -> Result<UserWorkspace, WorkspaceSaveError> {
        let _guard = self.workspace_lock.lock().await;
        let current = match self.try_load_workspace_unlocked(username).await {
            Ok(ws) => ws,
            Err(LoadWorkspaceError::Decode { err, raw })
                if Self::if_match_allows_heal(if_match) =>
            {
                let base = heal_revision_base(&raw);
                tracing::warn!(
                    username = %normalize_username(username),
                    error = %err,
                    heal_base = base,
                    "healing corrupt workspace via unconditional/wildcard PUT"
                );
                UserWorkspace {
                    revision: base,
                    ..UserWorkspace::default()
                }
            }
            Err(LoadWorkspaceError::Decode { err, .. }) => {
                return Err(WorkspaceSaveError::Other(anyhow::anyhow!(
                    "workspace decode: {err}"
                )));
            }
            Err(LoadWorkspaceError::Io(err)) => {
                return Err(WorkspaceSaveError::Other(err.into()));
            }
        };

        if let Some(raw) = if_match {
            match parse_workspace_if_match(raw) {
                Ok(None) => {}
                Ok(Some(expected)) if expected == current.revision => {}
                Ok(Some(_)) | Err(()) => {
                    return Err(WorkspaceSaveError::Conflict {
                        current_revision: current.revision,
                    });
                }
            }
        }

        let mut next = ws.clone();
        next.revision = current.revision.saturating_add(1);

        let path = self.workspace_path(username);
        if let Some(parent) = path.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| WorkspaceSaveError::Other(e.into()))?;
        }
        let raw =
            serde_json::to_vec_pretty(&next).map_err(|e| WorkspaceSaveError::Other(e.into()))?;
        // Atomic replace so a cancelled mid-write cannot leave a half file as "revision 0".
        let tmp = path.with_extension("json.tmp");
        tokio::fs::write(&tmp, &raw)
            .await
            .map_err(|e| WorkspaceSaveError::Other(e.into()))?;
        tokio::fs::rename(&tmp, &path)
            .await
            .map_err(|e| WorkspaceSaveError::Other(e.into()))?;
        Ok(next)
    }

    pub(crate) fn workspace_path(&self, username: &str) -> PathBuf {
        self.root
            .join("workspaces")
            .join(format!("{}.json", normalize_username(username)))
    }

    async fn persist_users(&self) -> anyhow::Result<()> {
        let file = self.users.read().await;
        let raw = serde_json::to_vec_pretty(&*file)?;
        tokio::fs::write(self.root.join("users.json"), raw).await?;
        Ok(())
    }

    /// Persist while transferring ownership of `file_lock` into a blocking task so a
    /// cancelled request cannot unlock before rename finishes.
    async fn persist_sessions_holding_lock(
        &self,
        file_lock: SessionsFileLock,
    ) -> anyhow::Result<()> {
        let raw = {
            let file = self.sessions.read().await;
            serde_json::to_vec_pretty(&*file)?
        };
        let path = self.sessions_path();
        let marker = self.sessions_dir_sync_marker_path();
        let tmp = path.with_extension(format!("json.tmp.{}", uuid::Uuid::new_v4().simple()));
        // In-memory + on-disk repair owed before dispatch so cancellation cannot
        // drop bookkeeping after rename but before this future observes the result.
        *self.sessions_dir_sync_pending.lock().await = true;
        let join = tokio::task::spawn_blocking(move || {
            let _held = file_lock;
            write_sessions_atomic(&path, &tmp, &raw, &marker)?;
            sessions_file_id_sync(&path)
        });
        match join.await {
            Ok(Ok(id)) => {
                *self.sessions_loaded_id.lock().await = id;
                *self.sessions_dir_sync_pending.lock().await = false;
                Ok(())
            }
            Ok(Err(e)) => {
                // Rename may already be visible; marker stays until a successful sync.
                *self.sessions_loaded_id.lock().await = None;
                *self.sessions_dir_sync_pending.lock().await = true;
                Err(e)
            }
            Err(join_err) => {
                // Cancelled/panicked await: trust on-disk marker (blocking task owns it).
                *self.sessions_loaded_id.lock().await = None;
                *self.sessions_dir_sync_pending.lock().await =
                    sessions_dir_sync_pending_on_disk(&self.root)
                        .await
                        .unwrap_or(true);
                Err(anyhow::anyhow!("sessions persist join: {join_err}"))
            }
        }
    }
}

fn sessions_dir_sync_marker(root: &Path) -> PathBuf {
    root.join("sessions.dirsync.pending")
}

/// Off shared-volume metadata to a blocking thread (same pattern as `sessions_file_id`).
async fn sessions_dir_sync_pending_on_disk(root: &Path) -> anyhow::Result<bool> {
    let marker = sessions_dir_sync_marker(root);
    tokio::task::spawn_blocking(move || {
        marker
            .try_exists()
            .map_err(|e| anyhow::anyhow!("stat sessions.dirsync.pending: {e}"))
    })
    .await
    .map_err(|e| anyhow::anyhow!("sessions.dirsync.pending stat join: {e}"))?
}

fn mark_sessions_dir_sync_pending(marker: &Path) -> anyhow::Result<()> {
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(marker)
        .map_err(|e| anyhow::anyhow!("create sessions.dirsync.pending: {e}"))?;
    Ok(())
}

fn clear_sessions_dir_sync_pending(marker: &Path) {
    let _ = std::fs::remove_file(marker);
}

fn write_sessions_atomic(
    path: &Path,
    tmp: &Path,
    raw: &[u8],
    dir_sync_marker: &Path,
) -> anyhow::Result<()> {
    // Owner-only mode: do not inherit a permissive umask onto bearer tokens.
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(tmp)
        .map_err(|e| anyhow::anyhow!("create sessions tmp: {e}"))?;
    struct TmpGuard<'a>(&'a Path, bool);
    impl Drop for TmpGuard<'_> {
        fn drop(&mut self) {
            if self.1 {
                let _ = std::fs::remove_file(self.0);
            }
        }
    }
    let mut guard = TmpGuard(tmp, true);
    f.write_all(raw)
        .map_err(|e| anyhow::anyhow!("write sessions tmp: {e}"))?;
    f.sync_all()
        .map_err(|e| anyhow::anyhow!("sync sessions tmp: {e}"))?;
    drop(f);
    // Marker before rename: peers/retries know durability repair is owed even if
    // this task is abandoned after rename and before dir sync completes.
    mark_sessions_dir_sync_pending(dir_sync_marker)?;
    std::fs::rename(tmp, path).map_err(|e| anyhow::anyhow!("rename sessions.json: {e}"))?;
    guard.1 = false;
    // Durability of the rename requires syncing the parent directory.
    if let Some(parent) = path.parent() {
        let dir = OpenOptions::new()
            .read(true)
            .open(parent)
            .map_err(|e| anyhow::anyhow!("open sessions dir for sync: {e}"))?;
        dir.sync_all().map_err(|e| {
            anyhow::anyhow!("sync sessions dir (rename durability unconfirmed): {e}")
        })?;
    }
    clear_sessions_dir_sync_pending(dir_sync_marker);
    Ok(())
}

fn sessions_file_id_from_meta(meta: &std::fs::Metadata) -> anyhow::Result<SessionsFileId> {
    let mtime = meta
        .modified()
        .map_err(|e| anyhow::anyhow!("sessions.json mtime: {e}"))?;
    Ok(SessionsFileId {
        mtime,
        len: meta.len(),
        dev: meta.dev(),
        ino: meta.ino(),
    })
}

fn sessions_file_id_sync(path: &Path) -> anyhow::Result<Option<SessionsFileId>> {
    match std::fs::metadata(path) {
        Ok(meta) => Ok(Some(sessions_file_id_from_meta(&meta)?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(anyhow::anyhow!("stat sessions.json: {e}")),
    }
}

/// `Ok(None)` = confirmed absent. Other metadata failures propagate (503 path).
async fn sessions_file_id(root: &Path) -> anyhow::Result<Option<SessionsFileId>> {
    let path = root.join("sessions.json");
    tokio::task::spawn_blocking(move || sessions_file_id_sync(&path))
        .await
        .map_err(|e| anyhow::anyhow!("sessions.json stat join: {e}"))?
}

fn normalize_username(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

fn normalize_role(raw: &str) -> anyhow::Result<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "admin" => Ok(ROLE_ADMIN.into()),
        "user" => Ok(ROLE_USER.into()),
        other => anyhow::bail!("role must be admin or user (got {other})"),
    }
}

async fn load_users(root: &Path) -> anyhow::Result<UsersFile> {
    let path = root.join("users.json");
    if !path.exists() {
        return Ok(UsersFile::default());
    }
    let raw = tokio::fs::read(path).await?;
    Ok(serde_json::from_slice(&raw).unwrap_or_default())
}

async fn load_sessions(root: &Path) -> anyhow::Result<SessionsFile> {
    let path = root.join("sessions.json");
    match tokio::fs::read(&path).await {
        Ok(raw) => serde_json::from_slice(&raw).map_err(|e| {
            anyhow::anyhow!(
                "decode sessions.json ({path}): {e} — refuse to start/auth against a malformed shared session snapshot; validate or quarantine before cutover (see README Multi-replica sessions / rollout)",
                path = path.display()
            )
        }),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(SessionsFile::default()),
        Err(e) => Err(e.into()),
    }
}

/// Default users dir: sibling of secrets file (`…/users`).
pub fn default_users_dir(secrets_file: &Path) -> PathBuf {
    secrets_file
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("users")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn example_workspace(active: &str) -> UserWorkspace {
        UserWorkspace {
            active_session_id: active.into(),
            sessions: json!([
                {
                    "id": "example-session-a",
                    "title": "example-title",
                    "updatedAt": "2026-01-01T00:00:00.000Z"
                }
            ]),
            favorites: vec![json!({"id": "example-fav-1"})],
            ..UserWorkspace::default()
        }
    }

    #[test]
    fn parse_if_match_accepts_quoted_weak_and_star() {
        assert_eq!(parse_workspace_if_match("\"3\"").unwrap(), Some(3));
        assert_eq!(parse_workspace_if_match("W/\"7\"").unwrap(), Some(7));
        assert_eq!(parse_workspace_if_match("w/\"7\"").unwrap(), Some(7));
        assert_eq!(parse_workspace_if_match("9").unwrap(), Some(9));
        assert_eq!(parse_workspace_if_match("*").unwrap(), None);
        assert!(parse_workspace_if_match("not-a-rev").is_err());
        assert_eq!(workspace_etag(4), "\"4\"");
    }

    #[tokio::test]
    async fn workspace_save_increments_revision_and_enforces_if_match() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-workspace-{}",
            uuid::Uuid::new_v4()
        ));
        let store = UserStore::open(root.clone()).await.expect("open store");
        let user = "example-user";

        let first = store
            .save_workspace(user, &example_workspace("example-session-a"), None)
            .await
            .expect("unconditional first save");
        assert_eq!(first.revision, 1);
        assert_eq!(first.active_session_id, "example-session-a");

        let loaded = store.load_workspace(user).await;
        assert_eq!(loaded.revision, 1);

        let conflict = store
            .save_workspace(user, &example_workspace("example-session-b"), Some("\"0\""))
            .await;
        match conflict {
            Err(WorkspaceSaveError::Conflict { current_revision }) => {
                assert_eq!(current_revision, 1);
            }
            other => panic!("expected conflict, got {other:?}"),
        }

        let second = store
            .save_workspace(user, &example_workspace("example-session-b"), Some("\"1\""))
            .await
            .expect("matching If-Match");
        assert_eq!(second.revision, 2);
        assert_eq!(second.active_session_id, "example-session-b");

        let star = store
            .save_workspace(user, &example_workspace("example-session-c"), Some("*"))
            .await
            .expect("If-Match star");
        assert_eq!(star.revision, 3);

        let _ = tokio::fs::remove_dir_all(root).await;
    }

    #[tokio::test]
    async fn workspace_session_fork_fields_round_trip() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-workspace-fork-{}",
            uuid::Uuid::new_v4()
        ));
        let store = UserStore::open(root.clone()).await.expect("open store");
        let user = "example-user";
        let mut ws = example_workspace("example-session-fork");
        ws.sessions = json!([
            {
                "id": "example-session-fork",
                "title": "example-red-fox",
                "session": {
                    "goal": "example-red-fox still",
                    "subject": "example-red-fox",
                    "pinnedLoras": [{ "name": "example-style-pin", "path": "loras/example-style-pin.safetensors" }],
                    "messages": [],
                    "draft": { "prompt": "example-red-fox on a mossy log", "status": "idle" },
                    "fork": {
                        "declinedFor": "example-blue-teapot",
                        "suggestion": {
                            "kind": "fork",
                            "newSubject": "example-blue-teapot",
                            "currentSubject": "example-red-fox"
                        }
                    }
                }
            }
        ]);
        store
            .save_workspace(user, &ws, None)
            .await
            .expect("save fork session");
        let loaded = store.load_workspace(user).await;
        let row = loaded
            .sessions
            .as_array()
            .and_then(|a| a.first())
            .expect("session row");
        let fork = row
            .get("session")
            .and_then(|s| s.get("fork"))
            .expect("fork blob");
        assert_eq!(
            fork.get("declinedFor").and_then(|v| v.as_str()),
            Some("example-blue-teapot")
        );
        assert_eq!(
            fork.get("suggestion")
                .and_then(|s| s.get("newSubject"))
                .and_then(|v| v.as_str()),
            Some("example-blue-teapot")
        );
        let _ = tokio::fs::remove_dir_all(root).await;
    }

    #[tokio::test]
    async fn workspace_ui_round_trips_through_save_and_load() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-workspace-ui-{}",
            uuid::Uuid::new_v4()
        ));
        let store = UserStore::open(root.clone()).await.expect("open store");
        let user = "example-user";

        let mut ws = example_workspace("example-session-a");
        ws.ui = json!({
            "agentFocus": "favorites",
            "gallery": { "query": "example-query", "sort": "name" }
        });

        let saved = store
            .save_workspace(user, &ws, None)
            .await
            .expect("save with ui");
        assert_eq!(saved.ui["agentFocus"], "favorites");
        assert_eq!(saved.ui["gallery"]["query"], "example-query");

        let loaded = store.load_workspace(user).await;
        assert_eq!(loaded.ui, ws.ui);
        assert_eq!(loaded.active_session_id, "example-session-a");
        assert_eq!(loaded.favorites, ws.favorites);

        let _ = tokio::fs::remove_dir_all(root).await;
    }

    #[test]
    fn workspace_deserializes_legacy_payload_without_ui() {
        let raw = json!({
            "activeSessionId": "example-session-a",
            "sessions": [{"id": "example-session-a"}],
            "favorites": [{"id": "example-fav-1"}],
            "revision": 3
        });
        let ws: UserWorkspace = serde_json::from_value(raw).expect("legacy workspace");
        assert!(ws.ui.is_null(), "missing ui must default to null");
        assert_eq!(ws.active_session_id, "example-session-a");
        assert_eq!(ws.revision, 3);
        assert_eq!(ws.favorites.len(), 1);
    }

    #[tokio::test]
    async fn workspace_ui_save_leaves_other_fields_unchanged() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-workspace-ui-other-{}",
            uuid::Uuid::new_v4()
        ));
        let store = UserStore::open(root.clone()).await.expect("open store");
        let user = "example-user";

        let base = example_workspace("example-session-a");
        let first = store
            .save_workspace(user, &base, None)
            .await
            .expect("initial save");
        assert!(first.ui.is_null());

        let mut with_ui = store.load_workspace(user).await;
        let sessions_before = with_ui.sessions.clone();
        let favorites_before = with_ui.favorites.clone();
        let active_before = with_ui.active_session_id.clone();
        with_ui.ui = json!({ "search": { "query": "example-search" } });

        let saved = store
            .save_workspace(user, &with_ui, Some(&workspace_etag(first.revision)))
            .await
            .expect("save ui only");
        assert_eq!(saved.ui["search"]["query"], "example-search");
        assert_eq!(saved.active_session_id, active_before);
        assert_eq!(saved.sessions, sessions_before);
        assert_eq!(saved.favorites, favorites_before);
        assert_eq!(saved.revision, first.revision + 1);

        let loaded = store.load_workspace(user).await;
        assert_eq!(loaded.ui, saved.ui);
        assert_eq!(loaded.active_session_id, active_before);
        assert_eq!(loaded.sessions, sessions_before);
        assert_eq!(loaded.favorites, favorites_before);

        let _ = tokio::fs::remove_dir_all(root).await;
    }

    #[tokio::test]
    async fn workspace_legacy_put_without_if_match_still_last_write_wins() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-workspace-lww-{}",
            uuid::Uuid::new_v4()
        ));
        let store = UserStore::open(root.clone()).await.expect("open store");
        let user = "example-user";

        let a = store
            .save_workspace(user, &example_workspace("example-session-a"), None)
            .await
            .expect("save a");
        assert_eq!(a.revision, 1);

        let b = store
            .save_workspace(user, &example_workspace("example-session-b"), None)
            .await
            .expect("legacy LWW save");
        assert_eq!(b.revision, 2);
        assert_eq!(
            store.load_workspace(user).await.active_session_id,
            "example-session-b"
        );

        let _ = tokio::fs::remove_dir_all(root).await;
    }

    #[tokio::test]
    async fn workspace_save_heals_corrupt_file_only_without_specific_if_match() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-workspace-corrupt-{}",
            uuid::Uuid::new_v4()
        ));
        let store = UserStore::open(root.clone()).await.expect("open store");
        let user = "example-user";
        let path = store.workspace_path(user);
        tokio::fs::create_dir_all(path.parent().unwrap())
            .await
            .expect("mkdir");
        // Corrupt but still contains a prior revision hint so heal must advance past it.
        tokio::fs::write(&path, br#"{"revision": 7, "sessions": [not-json"#)
            .await
            .expect("write corrupt");

        let err = store
            .save_workspace(user, &example_workspace("example-session-a"), Some("\"0\""))
            .await;
        assert!(
            matches!(err, Err(WorkspaceSaveError::Other(_))),
            "specific If-Match must not treat corrupt file as revision 0, got {err:?}"
        );

        let healed = store
            .save_workspace(user, &example_workspace("example-session-a"), None)
            .await
            .expect("legacy PUT heals corrupt workspace");
        assert_eq!(healed.revision, 8, "heal must not reuse revision 1..=7");
        assert_eq!(store.load_workspace(user).await.revision, 8);

        let stale = store
            .save_workspace(user, &example_workspace("example-session-b"), Some("\"7\""))
            .await;
        assert!(
            matches!(
                stale,
                Err(WorkspaceSaveError::Conflict {
                    current_revision: 8
                })
            ),
            "pre-heal token must not match post-heal revision, got {stale:?}"
        );

        let _ = tokio::fs::remove_dir_all(root).await;
    }

    #[test]
    fn scrape_revision_hint_reads_embedded_token() {
        assert_eq!(
            scrape_revision_hint(br#"{"revision": 12, "sessions":"#,),
            Some(12)
        );
        assert_eq!(scrape_revision_hint(b"{not-json"), None);
    }

    #[test]
    fn empty_if_match_is_invalid_precondition() {
        assert!(parse_workspace_if_match("").is_err());
    }

    fn empty_peer_store(root: PathBuf) -> UserStore {
        UserStore {
            root,
            users: RwLock::new(UsersFile::default()),
            sessions: RwLock::new(SessionsFile::default()),
            sessions_loaded_id: tokio::sync::Mutex::new(None),
            sessions_dir_sync_pending: tokio::sync::Mutex::new(false),
            sessions_io: tokio::sync::Mutex::new(()),
            workspace_lock: tokio::sync::Mutex::new(()),
        }
    }

    #[test]
    fn sessions_file_id_treats_inode_as_generation() {
        let base = SessionsFileId {
            mtime: SystemTime::UNIX_EPOCH,
            len: 128,
            dev: 1,
            ino: 10,
        };
        let same_mtime_new_inode = SessionsFileId { ino: 11, ..base };
        assert_ne!(
            base, same_mtime_new_inode,
            "atomic replace must not look unchanged when only inode differs"
        );
        assert_eq!(base, SessionsFileId { ..base });
    }

    #[tokio::test]
    async fn resolve_session_verified_miss_without_disk_change() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-sessions-miss-{}",
            uuid::Uuid::new_v4()
        ));
        let store = UserStore::open(root.clone()).await.expect("open store");
        let user = store
            .upsert_user("example-sso", Some(ROLE_USER), Some("Example SSO"))
            .await
            .expect("upsert");
        let _ = store.mint_session(&user).await.expect("mint");

        // Unknown session-shaped bearer must be a verified miss while mtime matches.
        assert!(store
            .resolve_session("s_deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef")
            .await
            .expect("resolve")
            .is_none());

        let _ = tokio::fs::remove_dir_all(root).await;
    }

    #[tokio::test]
    async fn resolve_session_reloads_peer_mint_from_disk() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-sessions-reload-{}",
            uuid::Uuid::new_v4()
        ));
        let store_a = UserStore::open(root.clone()).await.expect("open store a");
        let user = store_a
            .upsert_user("example-sso", Some(ROLE_USER), Some("Example SSO"))
            .await
            .expect("upsert");
        let token = store_a.mint_session(&user).await.expect("mint on a");

        // Simulate another API replica that started before the mint (empty memory).
        let store_b = empty_peer_store(root.clone());
        assert!(
            store_b
                .resolve_session(&token)
                .await
                .expect("resolve")
                .is_some(),
            "peer pod must accept a session minted to shared sessions.json"
        );
        let me = store_b
            .resolve_session(&token)
            .await
            .expect("resolve")
            .expect("resolved");
        assert_eq!(me.username, "example-sso");
        assert_eq!(me.kind, AuthKind::Session);

        let _ = tokio::fs::remove_dir_all(root).await;
    }

    #[tokio::test]
    async fn mint_session_merges_peer_disk_before_persist() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-sessions-merge-{}",
            uuid::Uuid::new_v4()
        ));
        let store_a = UserStore::open(root.clone()).await.expect("open store a");
        let user_a = store_a
            .upsert_user("example-a", Some(ROLE_USER), Some("A"))
            .await
            .expect("upsert a");
        let token_a = store_a.mint_session(&user_a).await.expect("mint a");

        // Second replica with stale empty memory must not clobber token_a on mint.
        let store_b = empty_peer_store(root.clone());
        let user_b = store_b
            .upsert_user("example-b", Some(ROLE_USER), Some("B"))
            .await
            .expect("upsert b");
        let token_b = store_b.mint_session(&user_b).await.expect("mint b");

        let disk = load_sessions(&root).await.expect("load disk");
        assert!(
            disk.sessions.contains_key(&token_a),
            "peer mint must keep earlier session on disk"
        );
        assert!(disk.sessions.contains_key(&token_b));
        assert!(store_a
            .resolve_session(&token_b)
            .await
            .expect("resolve")
            .is_some());

        let _ = tokio::fs::remove_dir_all(root).await;
    }

    #[tokio::test]
    async fn revoke_is_not_resurrected_by_peer_mint() {
        let root = std::env::temp_dir().join(format!(
            "freya-api-example-sessions-revoke-{}",
            uuid::Uuid::new_v4()
        ));
        let store_a = UserStore::open(root.clone()).await.expect("open store a");
        let user = store_a
            .upsert_user("example-sso", Some(ROLE_USER), Some("Example SSO"))
            .await
            .expect("upsert");
        let token = store_a.mint_session(&user).await.expect("mint");

        let store_b = empty_peer_store(root.clone());
        assert!(store_b
            .resolve_session(&token)
            .await
            .expect("resolve")
            .is_some());

        assert!(store_a.revoke_session(&token).await.expect("revoke"));

        // Peer mint must replace from disk (not insert-only merge) so the
        // revoked bearer is not written back.
        let other = store_b
            .upsert_user("example-other", Some(ROLE_USER), Some("Other"))
            .await
            .expect("upsert other");
        let _ = store_b.mint_session(&other).await.expect("mint other");

        let disk = load_sessions(&root).await.expect("load disk");
        assert!(
            !disk.sessions.contains_key(&token),
            "revoked session must stay off disk after peer mint"
        );
        assert!(store_b
            .resolve_session(&token)
            .await
            .expect("resolve")
            .is_none());
        assert!(store_a
            .resolve_session(&token)
            .await
            .expect("resolve")
            .is_none());

        let _ = tokio::fs::remove_dir_all(root).await;
    }
}
