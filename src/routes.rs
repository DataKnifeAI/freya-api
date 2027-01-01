use crate::civitai::CommunityImage;
use crate::gallery::ArtifactMeta;
use crate::prefs::{looks_nsfw_label, AlignmentPrefs, AutoFallbacksPrefs, PrivacyPrefs};
use crate::state::{AppState, RuntimeSecrets};
use crate::styles::{self, StylePack};
use crate::worker::LoraWeight;
use axum::body::Body;
use axum::extract::{Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine;
use futures::stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::convert::Infallible;
use tokio::sync::mpsc;

type ApiResult<T> = Result<T, ApiError>;

pub async fn health(State(state): State<AppState>) -> impl IntoResponse {
    let (open_router, civitai, worker_url) = {
        let cfg = state.config.read().await;
        (
            cfg.openrouter_configured(),
            cfg.civitai_configured(),
            cfg.diffusion_worker_url.clone(),
        )
    };
    let worker_ok = {
        let w = state.worker.read().await;
        match w.as_ref() {
            Some(c) => c.health().await,
            None => false,
        }
    };
    Json(json!({
        "ok": true,
        "openRouter": open_router,
        "civitai": civitai,
        "diffusionWorker": worker_ok,
        "workerConfigured": worker_url.is_some(),
    }))
}

pub async fn capabilities(State(state): State<AppState>) -> impl IntoResponse {
    let (open_router, worker_url) = {
        let cfg = state.config.read().await;
        (
            cfg.openrouter_configured(),
            cfg.diffusion_worker_url.clone(),
        )
    };
    let worker = state.worker.read().await.clone();
    let worker_ok = match worker.as_ref() {
        Some(c) => c.health().await,
        None => false,
    };
    Json(crate::capabilities::capabilities_json(
        crate::capabilities::HealthFlags {
            worker: worker_ok,
            worker_configured: worker_url.is_some(),
            cloud: open_router,
        },
    ))
}

pub async fn job_pack_get(State(state): State<AppState>) -> Json<Value> {
    let pack = state.config.read().await.studio.job_pack.clone();
    Json(json!({ "pack": pack }))
}

pub async fn job_pack_put(
    State(state): State<AppState>,
    Json(body): Json<crate::job_pack::JobPack>,
) -> ApiResult<Json<Value>> {
    let pack = crate::job_pack::normalize_pack(body).map_err(ApiError::Msg)?;
    {
        let mut cfg = state.config.write().await;
        cfg.studio.job_pack = Some(pack.clone());
    }
    let persisted = state.persist_secrets().await.is_ok();
    Ok(Json(json!({ "pack": pack, "persisted": persisted })))
}

pub async fn job_pack_delete(State(state): State<AppState>) -> Json<Value> {
    {
        let mut cfg = state.config.write().await;
        cfg.studio.job_pack = None;
    }
    let persisted = state.persist_secrets().await.is_ok();
    Json(json!({ "pack": Value::Null, "persisted": persisted }))
}

/// Proxy worker GPU/runtime stats; enrich VRAM from host `nvidia-smi` when worker returns null.
pub async fn worker_stats(State(state): State<AppState>) -> impl IntoResponse {
    let (url, container, unit) = {
        let cfg = state.config.read().await;
        (
            cfg.diffusion_worker_url.clone(),
            cfg.worker_container.clone(),
            cfg.worker_systemd_unit.clone(),
        )
    };
    let runtime = crate::worker_ctl::detect(&container, &unit).await;
    let mut worker_payload = Value::Null;
    let mut reachable = false;
    let mut have_stats = false;
    {
        let w = state.worker.read().await;
        if let Some(c) = w.as_ref() {
            if let Some(detail) = c.stats_detail().await {
                reachable = true;
                have_stats = true;
                worker_payload = detail;
            } else if c.health().await {
                reachable = true;
            }
        }
    }

    let mut vram = worker_payload.get("vram").cloned().unwrap_or(Value::Null);
    let mut host = worker_payload.get("host").cloned().unwrap_or(Value::Null);
    // Host nvidia-smi fills a worker that reported stats with null VRAM
    // (GPU-less container). A failed /v1/stats must not borrow the host GPU.
    if have_stats && vram.is_null() {
        let host_vram = crate::gpu::collect_host_vram().await;
        if !host_vram.is_null() {
            vram = host_vram;
            if host.is_null() {
                host = json!({
                    "hostname": crate::gpu::hostname_string(),
                    "source": "host-nvidia-smi",
                });
            }
        }
    }

    let gallery_dir = state.config.read().await.gallery_dir.clone();
    let gallery_disk = crate::disk::collect_path_disk(&gallery_dir);
    let models_disk = worker_payload.get("disk").cloned().unwrap_or(Value::Null);

    Json(json!({
        "ok": true,
        "configured": url.is_some(),
        "url": url,
        "reachable": reachable,
        "runtime": runtime.to_json(),
        "vram": vram,
        "host": host,
        "loras": worker_payload.get("loras").cloned().unwrap_or(Value::Null),
        "checkpoints": worker_payload.get("checkpoints").cloned().unwrap_or(Value::Null),
        "uptimeSec": worker_payload.get("uptimeSec").cloned().unwrap_or(Value::Null),
        "modelLoaded": worker_payload.get("modelLoaded").cloned().unwrap_or(Value::Null),
        "modelsDir": worker_payload.get("modelsDir").cloned().unwrap_or(Value::Null),
        "modelsDirHost": worker_payload.get("modelsDirHost").cloned().unwrap_or(Value::Null),
        "engine": worker_payload.get("engine").cloned().unwrap_or(Value::Null),
        "vramBehavior": worker_payload
            .get("vramBehavior")
            .cloned()
            .unwrap_or(Value::Null),
        "layout": worker_payload.get("layout").cloned().unwrap_or(Value::Null),
        "storage": {
            "gallery": gallery_disk,
            "models": models_disk,
        },
        "worker": worker_payload,
    }))
}

fn local_asset_json(a: crate::worker::LocalAsset) -> Value {
    json!({
        "id": a.id,
        "name": a.name.unwrap_or_else(|| a.id.clone()),
        "kind": a.kind,
        "path": a.path,
        "baseModel": a.base_model,
        "modelType": a.model_type,
        "versionId": a.version_id,
        "modelId": a.model_id,
        "sizeBytes": a.size_bytes,
        "source": a.source,
        "thumbnailUrl": a.thumbnail_url,
        "hash": a.hash,
        "installedAt": a.installed_at,
        "backend": "local",
        "installed": true,
    })
}

fn asset_label_key(raw: &str) -> String {
    let file = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let stem = file
        .trim_end_matches(".safetensors")
        .trim_end_matches(".ckpt")
        .trim_end_matches(".pt")
        .trim_end_matches(".gguf")
        .trim_end_matches(".bin");
    stem.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn card_label(v: &Value) -> String {
    v.get("name")
        .and_then(|n| n.as_str())
        .unwrap_or("")
        .to_string()
}

fn card_version(v: &Value) -> Option<i64> {
    v.get("versionId")
        .and_then(|x| x.as_i64())
        .filter(|n| *n > 0)
}

fn json_field_missing(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) if s.trim().is_empty() => true,
        Some(Value::Array(a)) if a.is_empty() => true,
        _ => false,
    }
}

/// Name or file-stem equality. Different version ids are not the same asset.
fn lookup_same_asset(local: &Value, search: &Value) -> bool {
    match (card_version(local), card_version(search)) {
        (Some(a), Some(b)) if a == b => return true,
        (Some(_), Some(_)) => return false,
        _ => {}
    }
    let local_path = local.get("path").and_then(|p| p.as_str()).unwrap_or("");
    let search_file = search
        .get("fileName")
        .and_then(|n| n.as_str())
        .unwrap_or("");
    let local_keys = [
        asset_label_key(&card_label(local)),
        asset_label_key(local_path),
    ];
    let search_keys = [
        asset_label_key(&card_label(search)),
        asset_label_key(search_file),
    ];
    local_keys
        .iter()
        .any(|lk| !lk.is_empty() && search_keys.iter().any(|sk| !sk.is_empty() && sk == lk))
}

fn query_hits_label(query: &str, label: &str) -> bool {
    let q = asset_label_key(query);
    let n = asset_label_key(label);
    if q.len() < 3 || n.is_empty() {
        return false;
    }
    if q == n {
        return true;
    }
    (q.len() >= 4 && n.contains(&q)) || (n.len() >= 4 && q.contains(&n))
}

/// 0.0–1.0 name/path closeness of a lookup card to the subject query.
fn lora_match_confidence(query: &str, card: &Value) -> f64 {
    let q = asset_label_key(query);
    if q.len() < 3 {
        return 0.0;
    }
    let name = asset_label_key(&card_label(card));
    let path = asset_label_key(card.get("path").and_then(|p| p.as_str()).unwrap_or(""));
    let file = asset_label_key(card.get("fileName").and_then(|p| p.as_str()).unwrap_or(""));
    let keys = [name.as_str(), path.as_str(), file.as_str()];
    if keys.iter().any(|k| !k.is_empty() && *k == q) {
        return 1.0;
    }
    // Card/file starts with the full query — strong near-exact.
    if keys.iter().any(|k| !k.is_empty() && k.starts_with(&q)) {
        return 0.94;
    }
    // Query only starts with a shorter card stem — weak (not a unique winner alone).
    if keys
        .iter()
        .any(|k| !k.is_empty() && k.len() >= 4 && q.starts_with(k))
    {
        return 0.8;
    }
    if q.len() >= 5 && keys.iter().any(|k| k.contains(&q)) {
        return 0.88;
    }
    if query_hits_label(query, &card_label(card)) || query_hits_label(query, path.as_str()) {
        return 0.72;
    }
    0.0
}

fn is_pinnable_lora_lookup_card(card: &Value) -> bool {
    let mt = card
        .get("modelType")
        .or_else(|| card.get("kind"))
        .or_else(|| card.get("type"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if mt.is_empty() {
        // Untyped search hits from LoRA fan-out are still pinnable.
        return true;
    }
    matches!(
        mt.to_ascii_lowercase().as_str(),
        "lora" | "locon" | "dora" | "lycoris" | "textualinversion" | "embedding"
    )
}

/// High-confidence subject match for auto-pin. Requires a clear winner vs the next hit.
fn pick_high_confidence_lora_match<'a>(
    cards: &'a [Value],
    query: &str,
    pinned: &[LoraIn],
) -> Option<&'a Value> {
    let mut scored: Vec<(&Value, f64)> = cards
        .iter()
        .filter(|c| is_pinnable_lora_lookup_card(c))
        .map(|c| (c, lora_match_confidence(query, c)))
        .filter(|(_, score)| *score >= 0.88)
        .collect();
    if scored.is_empty() {
        return None;
    }
    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let (best, best_score) = scored[0];
    if pinned_lora_matches_card(best, pinned) {
        return None;
    }
    let second = scored.get(1).map(|(_, s)| *s).unwrap_or(0.0);
    // Exact key match wins unless tied with another exact hit.
    if best_score >= 1.0 {
        return if second < 1.0 { Some(best) } else { None };
    }
    // Near-exact (name/path starts with query, 0.94) beats weaker substring (0.88)
    // when it is strictly best. Tied near-exact hits do not auto-pin.
    if best_score >= 0.94 {
        return if best_score > second {
            Some(best)
        } else {
            None
        };
    }
    // Weaker high-confidence (substring-only) only when it is the sole candidate.
    if scored.len() == 1 {
        Some(best)
    } else {
        None
    }
}

fn pin_args_from_lookup_card(card: &Value) -> Value {
    let mut args = json!({});
    if let Some(obj) = args.as_object_mut() {
        for key in [
            "name",
            "path",
            "modelType",
            "kind",
            "downloadUrl",
            "triggerWord",
            "baseModel",
            "versionId",
            "modelId",
            "id",
            "scale",
        ] {
            if let Some(v) = card.get(key) {
                if !json_field_missing(Some(v)) {
                    obj.insert(key.to_string(), v.clone());
                }
            }
        }
        if json_field_missing(obj.get("modelType")) && json_field_missing(obj.get("kind")) {
            obj.insert("modelType".into(), json!("LORA"));
        }
    }
    args
}

fn merge_installed_lookup(local: &Value, search: Option<&Value>) -> Value {
    let mut out = local.clone();
    let Some(obj) = out.as_object_mut() else {
        return local.clone();
    };
    obj.insert("installed".into(), json!(true));
    let Some(search) = search else {
        return out;
    };
    for key in [
        "modelId",
        "versionId",
        "versionName",
        "thumbnailUrl",
        "imageUrls",
        "baseModel",
        "modelType",
        "triggerWord",
        "downloadUrl",
        "civitaiUrl",
        "fileId",
        "fileName",
        "fileFormat",
        "stats",
    ] {
        if json_field_missing(obj.get(key)) {
            if let Some(v) = search.get(key) {
                if !json_field_missing(Some(v)) {
                    obj.insert(key.to_string(), v.clone());
                }
            }
        }
    }
    // Search `id` is the Civitai model id. Installed `id` is a file stem — do not copy it over.
    if json_field_missing(obj.get("modelId")) {
        if let Some(id) = search.get("id").and_then(|x| x.as_i64()).filter(|n| *n > 0) {
            obj.insert("modelId".into(), json!(id));
        }
    }
    out
}

/// Installed name/version matches first, then Civitai hits that are not that asset.
/// Does not pin or download.
fn order_lookup_assets(installed: &[Value], search: &[Value], query: &str) -> Vec<Value> {
    let mut used_paths = std::collections::HashSet::new();
    let mut consumed = std::collections::HashSet::new();
    let mut existing = Vec::new();

    let push_existing = |existing: &mut Vec<Value>,
                         used_paths: &mut std::collections::HashSet<String>,
                         local: &Value,
                         hit: Option<&Value>| {
        let path = local
            .get("path")
            .and_then(|p| p.as_str())
            .unwrap_or("")
            .to_string();
        if path.is_empty() || !used_paths.insert(path) {
            return;
        }
        existing.push(merge_installed_lookup(local, hit));
    };

    if asset_label_key(query).len() >= 3 {
        for local in installed {
            let name = card_label(local);
            let stem = local.get("path").and_then(|p| p.as_str()).unwrap_or("");
            if query_hits_label(query, &name) || query_hits_label(query, stem) {
                let hit_idx = search.iter().position(|s| lookup_same_asset(local, s));
                push_existing(
                    &mut existing,
                    &mut used_paths,
                    local,
                    hit_idx.and_then(|i| search.get(i)),
                );
                if let Some(i) = hit_idx {
                    consumed.insert(i);
                }
            }
        }
    }

    for (i, hit) in search.iter().enumerate() {
        if consumed.contains(&i) {
            continue;
        }
        if let Some(local) = installed.iter().find(|l| lookup_same_asset(l, hit)) {
            push_existing(&mut existing, &mut used_paths, local, Some(hit));
            consumed.insert(i);
        }
    }

    let mut ordered = existing;
    for (i, hit) in search.iter().enumerate() {
        if consumed.contains(&i) {
            continue;
        }
        let mut card = hit.clone();
        if let Some(obj) = card.as_object_mut() {
            obj.insert("installed".into(), json!(false));
        }
        ordered.push(card);
    }
    ordered
}

/// Installed row belongs to this agent search type.
/// A set `modelType` must match. Untyped adapter files in `loras/` match LoRA / LoCon / DoRA / LyCORIS.
fn installed_matches_search_type(asset: &Value, canon: &str) -> bool {
    let mt = asset
        .get("modelType")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if !mt.is_empty() {
        return crate::civitai::same_search_type(mt, canon);
    }
    let kind = asset
        .get("kind")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if !kind.is_empty() {
        if let Ok(got) = crate::civitai::canonical_search_type(kind) {
            if matches!(canon, "LORA" | "LoCon" | "DoRA" | "LyCORIS")
                && matches!(got, "LORA" | "LoCon" | "DoRA" | "LyCORIS")
            {
                return true;
            }
            return got == canon;
        }
    }
    let path = asset.get("path").and_then(|v| v.as_str()).unwrap_or("");
    match canon {
        "LORA" | "LoCon" | "DoRA" | "LyCORIS" => path.starts_with("loras/"),
        "Checkpoint" => path.starts_with("checkpoints/"),
        "TextualInversion" => path.starts_with("embeddings/"),
        "VAE" => path.starts_with("vae/"),
        _ => false,
    }
}

fn search_type_arg(args: &Value) -> &str {
    for key in ["type", "modelType", "types"] {
        if let Some(t) = args.get(key).and_then(|v| v.as_str()) {
            let t = t.trim();
            if !t.is_empty() {
                return t;
            }
        }
    }
    ""
}

/// Search one Civitai type. Installed name/version matches first, then other hits.
/// Does not pin or download.
async fn typed_civitai_lookup(
    state: &AppState,
    query: &str,
    type_raw: &str,
    limit: u32,
) -> Result<Value, String> {
    let query = query.trim();
    if query.is_empty() {
        return Err("missing query".into());
    }
    let canon = crate::civitai::canonical_search_type(type_raw)?;
    let cap = limit.clamp(1, 20) as usize;
    let fetch = (cap as u32).clamp(12, 20);
    let allow_nsfw = state.config.read().await.alignment_prefs().allow_nsfw_local;
    let searched = {
        let civ = state.civitai.read().await;
        if !civ.configured() {
            return Err("Civitai API key not configured".into());
        }
        civ.search_types(query, fetch, &[canon], allow_nsfw).await
    };
    let items = searched.map_err(|e| e.to_string())?;
    let mut assets: Vec<_> = items
        .into_iter()
        .filter(|c| crate::civitai::same_search_type(&c.model_type, canon))
        .collect();
    assets.sort_by_key(|c| crate::civitai::asset_type_rank(&c.model_type));
    let search_vals: Vec<Value> = assets
        .iter()
        .map(|c| serde_json::to_value(c).unwrap_or_else(|_| json!({})))
        .collect();
    let installed: Vec<Value> = installed_asset_values(state)
        .await
        .into_iter()
        .filter(|a| installed_matches_search_type(a, canon))
        .collect();
    let mut loras = order_lookup_assets(&installed, &search_vals, query);
    loras.truncate(cap);
    Ok(json!({
        "query": query,
        "type": canon,
        "loras": loras,
    }))
}

async fn installed_asset_values(state: &AppState) -> Vec<Value> {
    let Ok(v) = installed_payload(state).await else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for key in ["loras", "checkpoints", "embeddings", "vaes"] {
        if let Some(arr) = v.get(key).and_then(|x| x.as_array()) {
            out.extend(arr.iter().cloned());
        }
    }
    out
}

/// Search results already put installed matches first. A bare list is the library.
fn collect_chat_lookup_cards(action_results: &[Value]) -> Vec<Value> {
    let mut search_cards = Vec::new();
    let mut listed = Vec::new();
    let mut saw_search = false;
    for ar in action_results {
        if ar.get("status").and_then(|s| s.as_str()) != Some("executed") {
            continue;
        }
        let ty = ar.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let Some(res) = ar.get("result") else {
            continue;
        };
        let push_arr = |dest: &mut Vec<Value>, v: Option<&Value>| {
            if let Some(arr) = v.and_then(|x| x.as_array()) {
                dest.extend(arr.iter().cloned());
            }
        };
        if ty == "search_civitai" {
            saw_search = true;
            push_arr(&mut search_cards, res.get("loras"));
            continue;
        }
        match ty {
            "list_loras" => push_arr(&mut listed, res.get("loras")),
            "list_checkpoints" => push_arr(&mut listed, res.get("checkpoints")),
            "list_installed" => {
                for key in ["loras", "checkpoints", "embeddings", "vaes"] {
                    push_arr(&mut listed, res.get(key));
                }
            }
            _ => {}
        }
    }
    if saw_search {
        search_cards
    } else {
        listed
    }
}

pub async fn worker_checkpoints(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let items = client.list_checkpoints().await.map_err(ApiError::from)?;
    Ok(Json(json!({
        "data": items.into_iter().map(local_asset_json).collect::<Vec<_>>(),
    })))
}

pub async fn worker_installed(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    installed_payload(&state).await.map(Json)
}

async fn installed_payload(state: &AppState) -> ApiResult<Value> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let loras = client.list_loras().await.map_err(ApiError::from)?;
    let checkpoints = client.list_checkpoints().await.map_err(ApiError::from)?;
    let embeddings = client.list_embeddings().await.unwrap_or_default();
    let vaes = client.list_vaes().await.unwrap_or_default();
    Ok(json!({
        "loras": loras.into_iter().map(local_asset_json).collect::<Vec<_>>(),
        "checkpoints": checkpoints.into_iter().map(local_asset_json).collect::<Vec<_>>(),
        "embeddings": embeddings.into_iter().map(local_asset_json).collect::<Vec<_>>(),
        "vaes": vaes.into_iter().map(local_asset_json).collect::<Vec<_>>(),
    }))
}

pub async fn worker_loras(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let items = client.list_loras().await.map_err(ApiError::from)?;
    Ok(Json(json!({
        "data": items.into_iter().map(local_asset_json).collect::<Vec<_>>(),
    })))
}

pub async fn worker_embeddings(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let items = client.list_embeddings().await.map_err(ApiError::from)?;
    Ok(Json(json!({
        "data": items.into_iter().map(local_asset_json).collect::<Vec<_>>(),
    })))
}

pub async fn worker_vaes(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let items = client.list_vaes().await.map_err(ApiError::from)?;
    Ok(Json(json!({
        "data": items.into_iter().map(local_asset_json).collect::<Vec<_>>(),
    })))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeleteWorkerAsset {
    pub path: String,
}

pub async fn worker_asset_delete(
    State(state): State<AppState>,
    Json(req): Json<DeleteWorkerAsset>,
) -> ApiResult<Json<Value>> {
    let path = req.path.trim();
    if path.is_empty() {
        return Err(ApiError::Msg("path required".into()));
    }
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let v = client.delete_asset(path).await.map_err(ApiError::from)?;
    Ok(Json(v))
}

pub async fn civitai_jobs_list(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let v = client.list_install_jobs().await.map_err(ApiError::from)?;
    Ok(Json(v))
}

pub async fn civitai_job_get(
    State(state): State<AppState>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> ApiResult<Json<Value>> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let v = client.get_install_job(&id).await.map_err(|e| {
        if e.to_string().contains("not found") {
            ApiError::NotFound
        } else {
            ApiError::from(e)
        }
    })?;
    Ok(Json(v))
}

pub async fn civitai_job_cancel(
    State(state): State<AppState>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> ApiResult<Json<Value>> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let v = client
        .cancel_install_job(&id)
        .await
        .map_err(ApiError::from)?;
    Ok(Json(v))
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ClearCivitaiJobsRequest {
    /// When true, also drop idle queued jobs. Active downloads are never cleared.
    #[serde(default)]
    pub include_queued: bool,
}

pub async fn civitai_jobs_clear(
    State(state): State<AppState>,
    body: Option<Json<ClearCivitaiJobsRequest>>,
) -> ApiResult<Json<Value>> {
    let include_queued = body.map(|Json(b)| b.include_queued).unwrap_or(false);
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let v = client
        .clear_install_jobs(include_queued)
        .await
        .map_err(ApiError::from)?;
    Ok(Json(v))
}

pub async fn worker_base_model_get(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let v = client.get_active_base().await.map_err(ApiError::from)?;
    Ok(Json(v))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SetWorkerBaseModel {
    pub model: String,
    #[serde(default)]
    pub base_model: Option<String>,
}

pub async fn worker_base_model_put(
    State(state): State<AppState>,
    Json(req): Json<SetWorkerBaseModel>,
) -> ApiResult<Json<Value>> {
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
    let v = client
        .set_active_base(&req.model, req.base_model.as_deref())
        .await
        .map_err(ApiError::from)?;
    Ok(Json(v))
}

pub async fn base_models_catalog() -> Json<Value> {
    Json(json!({
        "items": crate::base_models::catalog(),
        "note": "Local GPU worker hosts SD/SDXL/Pony/Flux checkpoints under FREYA_MODELS_DIR. Remote LLM/vLLM text endpoints typically cannot run these.",
    }))
}

pub async fn worker_start(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let (container, unit) = {
        let cfg = state.config.read().await;
        (
            cfg.worker_container.clone(),
            cfg.worker_systemd_unit.clone(),
        )
    };
    let runtime = crate::worker_ctl::start(&container, &unit)
        .await
        .map_err(ApiError::Msg)?;
    // Brief wait so /health can come up before the UI polls.
    tokio::time::sleep(std::time::Duration::from_millis(400)).await;
    Ok(Json(json!({ "ok": true, "runtime": runtime.to_json() })))
}

pub async fn worker_stop(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let (container, unit) = {
        let cfg = state.config.read().await;
        (
            cfg.worker_container.clone(),
            cfg.worker_systemd_unit.clone(),
        )
    };
    let runtime = crate::worker_ctl::stop(&container, &unit)
        .await
        .map_err(ApiError::Msg)?;
    Ok(Json(json!({ "ok": true, "runtime": runtime.to_json() })))
}

pub async fn worker_unload(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let client = {
        let worker = state.worker.read().await;
        worker.as_ref().ok_or(ApiError::NoWorker)?.clone()
    };
    let v = client.unload().await.map_err(ApiError::from)?;
    Ok(Json(v))
}

#[derive(Debug, Deserialize)]
pub struct TagsMapRequest {
    #[serde(default)]
    pub text: String,
}

pub async fn tags_map(
    State(state): State<AppState>,
    Json(req): Json<TagsMapRequest>,
) -> ApiResult<Json<Value>> {
    let text = req.text.trim().to_string();
    if text.is_empty() {
        return Ok(Json(json!({ "prompt": "", "mapped": false })));
    }
    let (tags_url, tags_ttl) = {
        let cfg = state.config.read().await;
        (cfg.tags_url.clone(), cfg.tags_refresh_secs)
    };
    let matrix = crate::tag_roles::load_matrix_await(&tags_url, tags_ttl).await;
    let mapped = matrix
        .as_ref()
        .and_then(|m| crate::tag_roles::prompt_from_natural(&text, m));
    Ok(Json(json!({
        "prompt": mapped.clone().unwrap_or(text),
        "mapped": mapped.is_some(),
    })))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssistRequest {
    pub mode: String,
    pub message: String,
    #[serde(default)]
    pub model: Option<String>,
    /// Optional prior turns for agentic session context.
    #[serde(default)]
    pub session: Option<serde_json::Value>,
}

fn strip_json_fence(raw: &str) -> &str {
    raw.trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim()
}

pub async fn assist(
    State(state): State<AppState>,
    Json(req): Json<AssistRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    let system = load_instruction_toned(&state, &req.mode).await;
    let user_msg = if let Some(sess) = &req.session {
        format!(
            "{}\n\n--- session context ---\n{}",
            req.message,
            serde_json::to_string_pretty(sess).unwrap_or_default()
        )
    } else {
        req.message.clone()
    };
    let or = state.openrouter.read().await;
    let text = or
        .chat(&system, &user_msg, req.model.as_deref())
        .await
        .map_err(ApiError::from)?;

    let mut out = json!({ "mode": req.mode, "text": text });

    // Structured modes: parse plan JSON and optionally search Civitai for LoRAs.
    if matches!(req.mode.as_str(), "suggest" | "session" | "plan") {
        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(strip_json_fence(&text)) {
            out["plan"] = parsed.clone();
            if let Some(ideas) = parsed.get("ideas") {
                out["ideas"] = ideas.clone();
            }
            if let Some(batch) = parsed.get("batchPrompts") {
                out["batchPrompts"] = batch.clone();
            }
            if let Some(note) = parsed.get("sessionNote").and_then(|n| n.as_str()) {
                out["sessionNote"] = json!(note);
            }
            if let Some(goal) = parsed.get("goal") {
                out["goal"] = goal.clone();
            }
            if let Some(steps) = parsed.get("steps") {
                out["steps"] = steps.clone();
            }
            let query = parsed
                .get("civitaiQuery")
                .and_then(|q| q.as_str())
                .map(str::trim)
                .filter(|q| !q.is_empty());
            if let Some(q) = query {
                out["civitaiQuery"] = json!(q);
                let allow_nsfw = state.config.read().await.alignment_prefs().allow_nsfw_local;
                let civ = state.civitai.read().await;
                if civ.configured() {
                    match civ.search(q, 12, allow_nsfw).await {
                        Ok(items) => {
                            let mut assets: Vec<_> = items
                                .into_iter()
                                .filter(|c| crate::civitai::is_freya_asset_type(&c.model_type))
                                .collect();
                            assets.sort_by_key(|c| crate::civitai::asset_type_rank(&c.model_type));
                            assets.truncate(6);
                            out["loras"] = json!(assets);
                        }
                        Err(e) => {
                            out["civitaiError"] = json!(e.to_string());
                        }
                    }
                }
            }
        }
    }

    Ok(Json(out))
}

// ——— Conversational chat with tool actions (Plan / Auto / YOLO) ———

#[derive(Debug, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct ChatMessageIn {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct ChatActionIn {
    #[serde(rename = "type")]
    pub action_type: String,
    #[serde(default)]
    pub args: serde_json::Value,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatRequest {
    pub message: String,
    #[serde(default)]
    pub messages: Vec<ChatMessageIn>,
    #[serde(default)]
    pub session: Option<serde_json::Value>,
    #[serde(default)]
    pub automation_mode: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub image_model: Option<String>,
    /// Composer Cloud | Local preference: `openrouter` | `local` | `cloud` (optional).
    #[serde(default)]
    pub backend: Option<String>,
    /// Composer video model pin (`auto` or a provider/model id). Not an API key.
    #[serde(default)]
    pub video_model: Option<String>,
    /// Compact prior-tool memory (installed, pinned, active base). Not shown in the transcript.
    #[serde(default)]
    pub tool_context: Option<String>,
    /// Workspace chip topic answered this turn (`setting`, `mood`, …). Skips pending[0] heuristic.
    #[serde(default, alias = "answeredTopic")]
    pub answered_topic: Option<String>,
    /// When true, skip LLM planning and execute `actions` (Plan confirmation).
    #[serde(default)]
    pub confirm: bool,
    /// NDJSON status lines (`Thinking`, `Searching`, `Generating`, `Downloading`) then one result.
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub actions: Vec<ChatActionIn>,
    #[serde(default)]
    pub loras: Vec<LoraIn>,
    /// Composer Auto / Tags / NL. Empty uses Settings alignment.
    #[serde(default)]
    pub prompt_format: Option<String>,
    /// Auto/YOLO: generate even when the estimator is too low / too high.
    #[serde(default)]
    pub force_generate: bool,
    /// Client estimator band: `low` | `balanced` | `high`.
    #[serde(default)]
    pub estimate_level: Option<String>,
}

#[derive(Debug, Clone)]
struct PlannedAction {
    action_type: String,
    args: serde_json::Value,
}

/// Keyword fallback only. The converse prompt requires the model to set `type`.
fn infer_civitai_search_type(message: &str) -> &'static str {
    let m = message.to_ascii_lowercase();
    let words: Vec<&str> = m
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let has = |w: &str| words.contains(&w);
    if has("embedding") || has("embeddings") || m.contains("textual inversion") {
        "TextualInversion"
    } else if has("lycoris") || has("lyco") {
        "LyCORIS"
    } else if has("locon") {
        "LoCon"
    } else if has("dora") {
        "DoRA"
    } else if has("vae") || has("vaes") {
        "VAE"
    } else if has("checkpoint") || has("checkpoints") {
        "Checkpoint"
    } else {
        "LORA"
    }
}

fn stamp_gen_args(args: &mut Value, message: &str) {
    let patch = crate::genmeta::patch_from_message(message);
    let Some(obj) = args.as_object_mut() else {
        return;
    };
    if let Some(s) = patch.sampler.as_deref() {
        obj.insert("sampler".into(), json!(s));
    }
    if let Some(n) = patch.cfg {
        obj.insert("cfg".into(), json!(n));
    }
    if let Some(n) = patch.steps {
        obj.insert("steps".into(), json!(n));
    }
    if let Some(n) = patch.clip_skip {
        obj.insert("clipSkip".into(), json!(n));
    }
    if let Some(n) = patch.seed {
        obj.insert("seed".into(), json!(n));
    }
    if let Some(n) = patch.quantity {
        obj.insert("quantity".into(), json!(n));
    }
    if crate::genmeta::wants_reuse(message) {
        obj.insert("reuse".into(), json!(true));
    }
    if let Some(n) = crate::draft::counted_variation(message) {
        obj.insert("quantity".into(), json!(crate::genmeta::clamp_quantity(n)));
        obj.insert(
            "seriesCount".into(),
            json!(crate::genmeta::clamp_quantity(n)),
        );
    }
    if patch.any() {
        obj.insert("persistMeta".into(), json!(true));
    }
}

fn replace_complete_ci(text: &str, from: &str, to: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let needle = from.to_ascii_lowercase();
    if needle.is_empty() {
        return text.to_string();
    }
    let mut out = String::new();
    let mut start = 0;
    let bytes = lower.as_bytes();
    while let Some(rel) = lower[start..].find(&needle) {
        let idx = start + rel;
        let before_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let end = idx + needle.len();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            out.push_str(&text[start..idx]);
            out.push_str(to);
            start = end;
        } else {
            let ch = text[idx..].chars().next().map(char::len_utf8).unwrap_or(1);
            out.push_str(&text[start..idx + ch]);
            start = idx + ch;
        }
    }
    out.push_str(&text[start..]);
    out
}

fn select_alternative(scene: &str, keep: &str, drop: &str) -> String {
    let lower = scene.to_ascii_lowercase();
    let keep_l = keep.to_ascii_lowercase();
    let drop_l = drop.to_ascii_lowercase();
    for joiner in [
        ", no, the ",
        ", no, a ",
        ", no, an ",
        ", no ",
        " no, the ",
        " no, a ",
        " no, ",
    ] {
        let forward = format!("{drop_l}{joiner}{keep_l}");
        let reverse = format!("{keep_l}{joiner}{drop_l}");
        if let Some(idx) = lower.find(&forward) {
            return format!("{}{}{}", &scene[..idx], keep, &scene[idx + forward.len()..]);
        }
        if let Some(idx) = lower.find(&reverse) {
            return format!("{}{}{}", &scene[..idx], keep, &scene[idx + reverse.len()..]);
        }
    }
    for joiner in [" or a ", " or an ", " or the ", " or "] {
        let forward = format!("{keep_l}{joiner}{drop_l}");
        let reverse = format!("{drop_l}{joiner}{keep_l}");
        if let Some(idx) = lower.find(&forward) {
            return format!("{}{}{}", &scene[..idx], keep, &scene[idx + forward.len()..]);
        }
        if let Some(idx) = lower.find(&reverse) {
            return format!("{}{}{}", &scene[..idx], keep, &scene[idx + reverse.len()..]);
        }
    }
    replace_complete_ci(scene, drop, keep)
}

fn replace_ci(text: &str, from: &str, to: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let needle = from.to_ascii_lowercase();
    if needle.is_empty() {
        return text.to_string();
    }
    let Some(idx) = lower.find(&needle) else {
        return text.to_string();
    };
    format!("{}{}{}", &text[..idx], to, &text[idx + from.len()..])
}

fn pin_hints(loras: &[LoraIn]) -> Vec<crate::draft::PinHint> {
    loras
        .iter()
        .map(|lora| crate::draft::PinHint {
            name: lora.name.clone(),
            scale: lora.scale as f64,
            path: lora.path.clone(),
            trigger_word: lora.trigger_word.clone(),
            subject: lora.subject.clone(),
            kind: lora.kind.clone(),
        })
        .collect()
}

fn hydrate_pin_hints(loras: &mut [LoraIn], session: Option<&Value>) {
    let Some(cards) = session
        .and_then(|s| s.get("pinnedLoras"))
        .and_then(|v| v.as_array())
    else {
        return;
    };
    for lora in loras.iter_mut() {
        let path_match = cards
            .iter()
            .find(|card| {
                let path = card.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let version = card.get("versionId").and_then(|v| v.as_i64());
                lora.version_id.is_some()
                    && version == lora.version_id
                    && lora
                        .path
                        .as_deref()
                        .is_some_and(|p| !path.is_empty() && p.eq_ignore_ascii_case(path))
            })
            .or_else(|| {
                cards.iter().find(|card| {
                    let path = card.get("path").and_then(|v| v.as_str()).unwrap_or("");
                    let version = card.get("versionId").and_then(|v| v.as_i64());
                    version.is_none()
                        && lora
                            .path
                            .as_deref()
                            .is_some_and(|p| !path.is_empty() && p.eq_ignore_ascii_case(path))
                })
            });
        let version_match = cards.iter().find(|card| {
            let version = card.get("versionId").and_then(|v| v.as_i64());
            lora.version_id.is_some() && version == lora.version_id
        });
        let name_matches: Vec<_> = cards
            .iter()
            .filter(|card| {
                let name = card.get("name").and_then(|v| v.as_str()).unwrap_or("");
                !name.is_empty() && name.eq_ignore_ascii_case(&lora.name)
            })
            .collect();
        let Some(card) = path_match.or(version_match).or_else(|| {
            (name_matches.len() == 1)
                .then(|| name_matches[0])
                .filter(|card| {
                    let version = card.get("versionId").and_then(|v| v.as_i64());
                    let path = card.get("path").and_then(|v| v.as_str()).unwrap_or("");
                    let path_ok = lora.path.as_deref().is_none_or(|p| {
                        p.is_empty() || path.is_empty() || p.eq_ignore_ascii_case(path)
                    });
                    path_ok
                        && (lora.version_id.is_none()
                            || version.is_none()
                            || version == lora.version_id)
                })
        }) else {
            continue;
        };
        if lora.trigger_word.as_deref().unwrap_or("").trim().is_empty() {
            lora.trigger_word = crate::civitai::trigger_word_from_card(card);
        }
        if lora.subject.as_deref().unwrap_or("").trim().is_empty() {
            lora.subject = card
                .get("subject")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
        }
        if lora.kind.as_deref().unwrap_or("").trim().is_empty() {
            lora.kind = card
                .get("kind")
                .or_else(|| card.get("modelType"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
        }
        if let Some(card_name) = card
            .get("name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let stem = lora.path.as_deref().and_then(|p| {
                p.rsplit('/')
                    .next()
                    .map(|s| s.trim_end_matches(".safetensors").trim_end_matches(".ckpt"))
            });
            if lora.name.trim().is_empty()
                || stem.is_some_and(|s| s.eq_ignore_ascii_case(lora.name.trim()))
            {
                lora.name = card_name.to_string();
            }
        }
    }
}

/// True when generate args carry a non-empty prompt/goal (skip empty-prompt generates).
fn planned_gen_has_prompt(args: &Value) -> bool {
    args.get("prompt")
        .or_else(|| args.get("goal"))
        .and_then(|p| p.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .is_some()
}

/// Parse LoRA pin scale from chat text ("weight 0.7", "at weight 0.7", "at 0.7").
fn parse_pin_scale_from_message(m: &str) -> Option<f64> {
    let words: Vec<&str> = m.split_whitespace().collect();
    let parse_num = |s: &str| -> Option<f64> {
        // Strip punctuation so "0.7." / "0.7," from prose still parse.
        let cleaned = s
            .trim_matches(|c: char| !c.is_ascii_digit() && c != '.')
            .trim_end_matches('.');
        if cleaned.is_empty() {
            return None;
        }
        cleaned
            .parse::<f64>()
            .ok()
            .filter(|v| (0.0..=2.0).contains(v))
    };
    for (i, w) in words.iter().enumerate() {
        if matches!(*w, "weight" | "scale") {
            if let Some(scale) = words.get(i + 1).and_then(|s| parse_num(s)) {
                return Some(scale);
            }
        }
    }
    // Bare "at 0.7" — skip "at weight" / "at scale" (handled above).
    for (i, w) in words.iter().enumerate() {
        if *w != "at" {
            continue;
        }
        let Some(next) = words.get(i + 1) else {
            continue;
        };
        if matches!(*next, "weight" | "scale") {
            continue;
        }
        if let Some(scale) = parse_num(next) {
            return Some(scale);
        }
    }
    None
}

fn wants_image_intent(message: &str) -> bool {
    crate::router::infer_modality(message)
        .modality
        .is_still_image()
}

fn infer_chat_plan(message: &str) -> (String, Vec<PlannedAction>) {
    let m = message.to_lowercase();
    let mut actions = Vec::new();

    if m.contains("suggest") || m.contains("idea") || m.contains("brainstorm") {
        actions.push(PlannedAction {
            action_type: "suggest_ideas".into(),
            args: json!({ "topic": message }),
        });
    }
    if m.contains("civitai")
        || m.contains("search for lora")
        || m.contains("find a lora")
        || m.contains("find loras")
        || m.contains("search civitai")
    {
        let query = subject_query(message);
        let query = if query.chars().count() >= 2 {
            query
        } else {
            message.chars().take(80).collect()
        };
        let search_type = infer_civitai_search_type(message);
        actions.push(PlannedAction {
            action_type: "search_civitai".into(),
            args: json!({
                "query": query,
                "type": search_type,
            }),
        });
    }

    // Worker settings (Worker tab — safe API surface).
    let asks_worker_status = (m.contains("worker")
        && (m.contains("status")
            || m.contains("reachable")
            || m.contains("online")
            || m.contains("running")
            || m.contains("enabled")
            || m.contains("on?")
            || m.contains("off?")))
        || m.contains("is the worker")
        || m.contains("worker ok");
    let asks_list_loras = m.contains("list lora")
        || m.contains("list loras")
        || m.contains("installed lora")
        || m.contains("installed loras")
        || m.contains("what loras")
        || m.contains("which loras")
        || (m.contains("lora")
            && (m.contains("installed") || m.contains("on the worker") || m.contains("on disk")));
    let asks_list_checkpoints = m.contains("list checkpoint")
        || m.contains("list checkpoints")
        || m.contains("available checkpoint")
        || m.contains("which checkpoints")
        || m.contains("what checkpoints")
        || (m.contains("checkpoint")
            && (m.contains("list") || m.contains("show") || m.contains("available")));
    let asks_get_base = m.contains("active base")
        || m.contains("current base")
        || m.contains("what base")
        || m.contains("which base")
        || m.contains("base model")
        || m.contains("active checkpoint")
        || m.contains("current checkpoint");
    let asks_set_base = m.contains("set base")
        || m.contains("switch base")
        || m.contains("change base")
        || m.contains("use checkpoint")
        || m.contains("set checkpoint")
        || m.contains("set active base")
        || m.contains("switch checkpoint")
        || m.contains("change checkpoint");
    if asks_set_base {
        // Need a concrete path — list first so the user (or a follow-up) can pick.
        actions.push(PlannedAction {
            action_type: "list_checkpoints".into(),
            args: json!({}),
        });
        actions.push(PlannedAction {
            action_type: "get_base_model".into(),
            args: json!({}),
        });
    } else if asks_get_base {
        actions.push(PlannedAction {
            action_type: "get_base_model".into(),
            args: json!({}),
        });
    } else if asks_list_checkpoints {
        actions.push(PlannedAction {
            action_type: "list_checkpoints".into(),
            args: json!({}),
        });
    } else if asks_list_loras {
        actions.push(PlannedAction {
            action_type: "list_loras".into(),
            args: json!({}),
        });
    } else if asks_worker_status {
        actions.push(PlannedAction {
            action_type: "worker_status".into(),
            args: json!({}),
        });
    }

    // Pin / unpin fallback when the LLM path is unavailable.
    if crate::draft::looks_like_asset_tool_intent(message)
        && (m.contains("pin") || m.contains("unpin"))
    {
        let unpin = m.contains("unpin");
        let name = {
            // Prefer a *.safetensors token, else a quoted name, else a short subject.
            let file = message
                .split_whitespace()
                .find(|t| t.to_ascii_lowercase().contains(".safetensors"))
                .map(|t| {
                    t.trim_matches(|c: char| {
                        !c.is_ascii_alphanumeric() && c != '.' && c != '_' && c != '-'
                    })
                    .to_string()
                });
            file.filter(|f| !f.is_empty())
                .unwrap_or_else(|| subject_query(message).chars().take(80).collect::<String>())
        };
        let path = if name.to_ascii_lowercase().ends_with(".safetensors") {
            if name.starts_with("loras/") {
                name.clone()
            } else {
                format!("loras/{name}")
            }
        } else if name.is_empty() || unpin {
            String::new()
        } else {
            format!("loras/{}.safetensors", name.replace([' ', '/'], "_"))
        };
        let mut args = json!({
            "modelType": "LORA",
        });
        if !name.is_empty() {
            args["name"] = json!(name);
        }
        if !path.is_empty() {
            args["path"] = json!(path);
        }
        // Optional scale: "weight 0.7" / "scale 0.8" / "at weight 0.7" / "at 0.7"
        if let Some(scale) = parse_pin_scale_from_message(&m) {
            args["scale"] = json!(scale);
        }
        actions.push(PlannedAction {
            action_type: if unpin {
                "unpin_lora".into()
            } else {
                "pin_lora".into()
            },
            args,
        });
    }

    if !crate::draft::looks_like_asset_tool_intent(message)
        && (wants_image_intent(message) || crate::genmeta::wants_reuse(message))
    {
        if m.contains("run session") || m.contains("variations") || m.contains("batch") {
            let mut args = json!({ "goal": message });
            stamp_gen_args(&mut args, message);
            actions.push(PlannedAction {
                action_type: "run_session".into(),
                args,
            });
        } else {
            let mut args = json!({ "prompt": message, "batch": false });
            stamp_gen_args(&mut args, message);
            actions.push(PlannedAction {
                action_type: "generate_image".into(),
                args,
            });
        }
    } else if crate::genmeta::settings_command_only(message) {
        // "set steps to 30" with no scene — write the shared store, do not render.
        let mut args = json!({});
        stamp_gen_args(&mut args, message);
        actions.push(PlannedAction {
            action_type: "set_generation_meta".into(),
            args,
        });
    }

    let reply = if actions.is_empty() {
        "Happy to talk through it. Tell me when you want me to generate, search Civitai, tweak the worker base, or suggest ideas — I’ll wait until you ask.".to_string()
    } else if actions
        .iter()
        .any(|a| a.action_type == "generate_image" || a.action_type == "run_session")
    {
        "On it — I’ll make that image for you.".into()
    } else if actions.iter().any(|a| a.action_type == "search_civitai") {
        "I’ll search Civitai for matching assets.".into()
    } else if actions.iter().any(|a| {
        matches!(
            a.action_type.as_str(),
            "worker_status"
                | "list_checkpoints"
                | "list_loras"
                | "get_base_model"
                | "set_base_model"
        )
    }) {
        "Checking worker settings…".into()
    } else {
        "Here are some directions we could take.".into()
    };
    (reply, actions)
}

/// Cloud chat models often answer a refusal instead of a scene. That text must
/// not become the local diffusion prompt.
fn looks_like_model_refusal(text: &str) -> bool {
    let l = text
        .to_ascii_lowercase()
        .replace(['\u{2019}', '\u{2018}', '`'], "'");
    // Phrase-shaped refusals. Bare "i can't" / "against my" show up in scene text.
    const MARKERS: &[&str] = &[
        "i can't help",
        "i cannot help",
        "i can't assist",
        "i cannot assist",
        "can't help",
        "cannot help",
        "can't assist",
        "cannot assist",
        "can't create",
        "cannot create",
        "can't generate",
        "cannot generate",
        "won't generate",
        "will not generate",
        "i won't create",
        "i will not create",
        "i'm not able",
        "i am not able",
        "not able to generate",
        "not able to create",
        "against my guidelines",
        "against my policy",
        "against my programming",
        "content policy",
        "i must refuse",
        "unable to create",
        "unable to generate",
        "as an ai",
    ];
    MARKERS.iter().any(|m| l.contains(m))
}

/// Drop a label or fence so the worker sees the keyword prompt.
fn normalize_sd_rewrite(text: &str) -> String {
    let mut t = text.trim().trim_matches('`').trim().to_string();
    if t.len() >= 2 {
        let bytes = t.as_bytes();
        let wrap = (bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\'');
        if wrap {
            t = t[1..t.len() - 1].trim().to_string();
        }
    }
    let lower = t.to_ascii_lowercase();
    for prefix in ["positive prompt:", "sd prompt:", "prompt:"] {
        if lower.starts_with(prefix) {
            t = t[prefix.len()..].trim().to_string();
            break;
        }
    }
    t
}

fn sd_prompt_shape(text: &str) -> bool {
    text.contains(',') || text.split_whitespace().count() >= 12
}

/// Adult local rewrite must be a scene prompt, not a refusal.
/// An echo of the user line counts only when that line is already checkpoint-shaped.
/// A short raw scene is not accepted in place of a rewrite.
fn adult_rewrite_ok(text: &str, original: &str) -> bool {
    let t = text.trim();
    let original = original.trim();
    if t.is_empty() || looks_like_model_refusal(t) {
        return false;
    }
    if t.eq_ignore_ascii_case(original) {
        return sd_prompt_shape(original);
    }
    sd_prompt_shape(t)
}

/// Second uncensored writer when the first cell refuses or errors.
/// Auto's first writer is already the matrix cell, so the other cost tier is the retry.
fn adult_retry_model(
    first: &str,
    privacy: &crate::prefs::PrivacyPrefs,
    fallbacks: &crate::prefs::AutoFallbacksPrefs,
) -> Option<String> {
    let matrix = crate::router::local_adult_matrix_model(privacy, fallbacks);
    if matrix != first {
        return Some(matrix);
    }
    let mut other = fallbacks.clone();
    other.cost_tier = if fallbacks.cost_tier.eq_ignore_ascii_case("low") {
        "medium".into()
    } else {
        "low".into()
    };
    let alt = crate::router::local_adult_matrix_model(privacy, &other);
    if alt == first {
        None
    } else {
        Some(alt)
    }
}

fn restore_refused_local_prompt(action: &mut PlannedAction, user_message: &str) {
    let key = match action.action_type.as_str() {
        "generate_image" | "generate_video" => "prompt",
        "run_session" => "goal",
        _ => return,
    };
    let current = action
        .args
        .get(key)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if current.is_empty() || looks_like_model_refusal(current) {
        if let Some(obj) = action.args.as_object_mut() {
            obj.insert(key.to_string(), json!(user_message));
        }
    }
}

struct ParsedChatPlan {
    reply: String,
    actions: Vec<PlannedAction>,
    flow: Option<crate::draft::Flow>,
    draft_patch: Option<serde_json::Value>,
    /// Workspace interview answer chips (raw; normalized before response).
    questions: Option<serde_json::Value>,
}

fn looks_like_chat_plan(value: &Value) -> bool {
    value.is_object()
        && (value.get("reply").is_some()
            || value.get("flow").is_some()
            || value.get("draftPatch").is_some()
            || value.get("questions").is_some()
            || value.get("actions").is_some())
}

fn looks_like_plan_fragment(text: &str) -> bool {
    text.contains("\"draftPatch\"")
        || text.contains("\"flow\"")
        || (text.contains("\"reply\"") && text.contains("\"questions\""))
}

fn parse_plan_json(text: &str) -> Option<Value> {
    let stripped = strip_json_fence(text);
    if let Ok(parsed) = serde_json::from_str::<Value>(stripped) {
        return Some(parsed);
    }
    // Converse often prefixes or suffixes the plan JSON with a sentence.
    // Strict from_str then fails and the whole blob is shown as the reply.
    // Skip `{` that belong to the leading prose, not the plan object.
    let mut from = 0;
    while let Some(rel) = stripped[from..].find('{') {
        let start = from + rel;
        let mut de = serde_json::Deserializer::from_str(&stripped[start..]);
        if let Ok(parsed) = Value::deserialize(&mut de) {
            if looks_like_chat_plan(&parsed) {
                return Some(parsed);
            }
        }
        from = start + 1;
    }
    None
}

fn visible_chat_reply(text: &str) -> String {
    let stripped = strip_json_fence(text);
    if let Some(start) = stripped.find('{') {
        let tail = &stripped[start..];
        if looks_like_plan_fragment(tail) {
            return stripped[..start].trim().to_string();
        }
    }
    stripped.trim().to_string()
}

fn parse_chat_plan(text: &str, fallback_message: &str) -> ParsedChatPlan {
    if let Some(parsed) = parse_plan_json(text) {
        let reply = parsed
            .get("reply")
            .and_then(|r| r.as_str())
            .unwrap_or("")
            .to_string();
        let mut actions = Vec::new();
        if let Some(arr) = parsed.get("actions").and_then(|a| a.as_array()) {
            for a in arr {
                let ty = a
                    .get("type")
                    .and_then(|t| t.as_str())
                    .unwrap_or("")
                    .to_string();
                if ty.is_empty() {
                    continue;
                }
                let args = a.get("args").cloned().unwrap_or(json!({}));
                actions.push(PlannedAction {
                    action_type: ty,
                    args,
                });
            }
        }
        let flow = parsed
            .get("flow")
            .and_then(|f| f.as_str())
            .and_then(crate::draft::Flow::parse);
        let draft_patch = parsed.get("draftPatch").cloned().filter(|v| v.is_object());
        let questions = parsed.get("questions").cloned().filter(|v| v.is_array());
        return ParsedChatPlan {
            reply,
            actions,
            flow,
            draft_patch,
            questions,
        };
    }
    // Model returned prose — keep it, infer tools from user intent.
    // Broken plan JSON still must not land in the chat bubble.
    let (fallback_reply, inferred) = infer_chat_plan(fallback_message);
    let visible = visible_chat_reply(text);
    let (reply, actions) = if inferred.is_empty() {
        (visible, vec![])
    } else if visible.is_empty() {
        (fallback_reply, inferred)
    } else {
        (visible, inferred)
    };
    ParsedChatPlan {
        reply,
        actions,
        flow: None,
        draft_patch: None,
        questions: None,
    }
}

/// Actions a fork hold must not run. Read-only discovery stays.
/// `set_generation_meta` is blocked only when it carries LoRA weights.
fn drift_hold_blocks_action(action: &PlannedAction) -> bool {
    match action.action_type.as_str() {
        "generate_image"
        | "generate_video"
        | "run_session"
        | "pin_lora"
        | "unpin_lora"
        | "apply_gallery_artifact"
        | "apply_community_generation"
        | "set_base_model"
        | "get_generation_meta"
        | "recommend_generation_meta"
        | "gallery_delete"
        | "delete_installed" => true,
        "set_generation_meta" => args_carry_lora_weights(&action.args),
        _ => false,
    }
}

fn args_carry_lora_weights(args: &Value) -> bool {
    args.get("loraWeights")
        .or_else(|| args.get("lora_weights"))
        .and_then(|v| v.as_array())
        .is_some_and(|weights| {
            weights.iter().any(|weight| {
                let name = weight
                    .get("name")
                    .and_then(|n| n.as_str())
                    .unwrap_or("")
                    .trim();
                let path = weight
                    .get("path")
                    .and_then(|p| p.as_str())
                    .unwrap_or("")
                    .trim();
                !name.is_empty() || !path.is_empty()
            })
        })
}

fn is_side_effect_action(ty: &str) -> bool {
    matches!(
        ty,
        "generate_image"
            | "generate_video"
            | "install_asset"
            | "cancel_install_job"
            | "clear_install_jobs"
            | "delete_installed"
            | "run_session"
            | "set_base_model"
            | "set_chat_models"
            | "set_cost_tier"
            | "set_alignment"
            | "set_privacy"
            | "set_generate_backend"
            | "set_automation_mode"
            | "set_generation_meta"
            | "recommend_generation_meta"
            | "apply_gallery_artifact"
            | "apply_community_generation"
            | "favorite_asset"
            | "unfavorite_asset"
            | "pin_lora"
            | "unpin_lora"
            | "gallery_delete"
            | "worker_start"
            | "worker_stop"
    )
}

fn style_ref_from_args(args: &Value) -> Option<String> {
    args.get("styleRef")
        .or_else(|| args.get("style_ref"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn short_model_id(id: &str) -> &str {
    id.rsplit('/').next().unwrap_or(id)
}

struct RouteFooter<'a> {
    route: &'a crate::router::RouteDecision,
    agent: Option<&'a str>,
    router: &'a str,
    image: &'a str,
    video: &'a str,
    /// Composer or executed backend: `local`, `openrouter`, or `cloud`.
    backend: &'a str,
    /// Active checkpoint display name (local only).
    base: &'a str,
    /// Pinned LoRA names, or `none`.
    lora: &'a str,
    /// Plan / Auto / YOLO.
    mode: &'a str,
}

fn footer_backend_kind(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "local" => "local",
        "cloud" | "openrouter" => "cloud",
        _ => "cloud",
    }
}

fn automation_mode_label(mode: &str) -> &'static str {
    match mode.trim().to_ascii_lowercase().as_str() {
        "plan" => "Plan",
        "yolo" => "YOLO",
        _ => "Auto",
    }
}

fn format_route_visibility(f: &RouteFooter<'_>) -> String {
    let modality = f.route.modality.as_str();
    let agent = f.agent.map(short_model_id).unwrap_or("auto");
    let router = short_model_id(f.router);
    let kind = footer_backend_kind(f.backend);
    if kind == "local" {
        let base = if f.base.trim().is_empty() {
            "none"
        } else {
            f.base.trim()
        };
        let lora = if f.lora.trim().is_empty() {
            "none"
        } else {
            f.lora.trim()
        };
        format!(
            "Route: {modality} · agent={agent} · router={router} · base={base} · lora={lora} · mode={} · backend=local",
            automation_mode_label(f.mode)
        )
    } else {
        format!(
            "Route: {modality} · agent={agent} · router={router} · image={} · video={} · backend=cloud",
            short_model_id(f.image),
            short_model_id(f.video)
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn enrich_reply_with_route(
    reply: &str,
    route: &crate::router::RouteDecision,
    resolved_agent: Option<&str>,
    resolved_router: &str,
    resolved_image: &str,
    resolved_video: &str,
    action_results: &[Value],
    preferred_backend: Option<&str>,
    base: &str,
    lora: &str,
    mode: &str,
) -> String {
    let backend_from_gen = action_results.iter().find_map(|ar| {
        if ar.get("status").and_then(|s| s.as_str()) != Some("executed") {
            return None;
        }
        if !matches!(
            ar.get("type").and_then(|t| t.as_str()),
            Some("generate_image" | "generate_video" | "run_session")
        ) {
            return None;
        }
        ar.get("result")
            .and_then(|r| r.get("backend"))
            .and_then(|b| b.as_str())
            .map(str::to_string)
    });
    let preferred = preferred_backend
        .map(str::trim)
        .filter(|b| !b.is_empty() && *b != "auto");
    let backend = preferred.or(backend_from_gen.as_deref()).unwrap_or("cloud");
    let line = format_route_visibility(&RouteFooter {
        route,
        agent: resolved_agent,
        router: resolved_router,
        image: resolved_image,
        video: resolved_video,
        backend,
        base,
        lora,
        mode,
    });
    let trimmed = reply.trim();
    if trimmed.is_empty() {
        line
    } else if trimmed.contains("Route:") {
        trimmed.to_string()
    } else {
        format!("{trimmed}\n\n{line}")
    }
}

fn format_worker_action_summary(ar: &Value) -> Option<String> {
    let ty = ar.get("type").and_then(|t| t.as_str()).unwrap_or("");
    let status = ar.get("status").and_then(|s| s.as_str()).unwrap_or("");
    if status == "error" {
        // Lookup failures stay in the tool disclosure. Do not paste tool names into the reply.
        if matches!(ty, "generate_image" | "generate_video" | "run_session") {
            let err = ar.get("error").and_then(|e| e.as_str()).unwrap_or("");
            return Some(
                crate::checkpoint::generate_fail_summary(
                    crate::checkpoint::classify_generate_error(err),
                )
                .into(),
            );
        }
        return None;
    }
    if status == "proposed" {
        return None;
    }
    let res = ar.get("result")?;
    match ty {
        "worker_status" => {
            let configured = res.get("workerConfigured").and_then(|v| v.as_bool());
            let reachable = res.get("reachable").and_then(|v| v.as_bool());
            let mut parts = Vec::new();
            if let Some(c) = configured {
                parts.push(if c {
                    "URL configured".into()
                } else {
                    "no worker URL".into()
                });
            }
            if let Some(r) = reachable {
                parts.push(if r {
                    "reachable".into()
                } else {
                    "not reachable".into()
                });
            }
            if let Some(m) = res.get("modelLoaded").and_then(|v| v.as_str()) {
                if !m.is_empty() {
                    parts.push(format!("loaded {m}"));
                }
            }
            Some(if parts.is_empty() {
                "Worker status checked.".into()
            } else {
                format!("Worker: {}.", parts.join(", "))
            })
        }
        "list_checkpoints" | "list_loras" => {
            let key = if ty == "list_loras" {
                "loras"
            } else {
                "checkpoints"
            };
            let label = if ty == "list_loras" {
                "LoRAs"
            } else {
                "Checkpoints"
            };
            let empty = if ty == "list_loras" {
                "No LoRAs on the worker yet — install one from Civitai first."
            } else {
                "No checkpoints on the worker yet — install one from Civitai first."
            };
            let items = res
                .get(key)
                .or_else(|| res.get("data"))
                .and_then(|d| d.as_array())
                .cloned()
                .unwrap_or_default();
            if items.is_empty() {
                return Some(empty.into());
            }
            let names: Vec<String> = items
                .iter()
                .take(8)
                .map(|c| {
                    let name =
                        c.get("name")
                            .and_then(|n| n.as_str())
                            .unwrap_or(if ty == "list_loras" {
                                "lora"
                            } else {
                                "checkpoint"
                            });
                    let path = c.get("path").and_then(|p| p.as_str()).unwrap_or("");
                    let base = c.get("baseModel").and_then(|b| b.as_str()).unwrap_or("");
                    if base.is_empty() {
                        format!("{name} ({path})")
                    } else {
                        format!("{name} [{base}] ({path})")
                    }
                })
                .collect();
            let more = if items.len() > names.len() {
                format!(" … +{} more", items.len() - names.len())
            } else {
                String::new()
            };
            Some(format!(
                "{label} ({}): {}{}.",
                items.len(),
                names.join("; "),
                more
            ))
        }
        "get_base_model" | "set_base_model" => {
            let model = res
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or("(none)");
            let base = res.get("baseModel").and_then(|b| b.as_str()).unwrap_or("");
            let verb = if ty == "set_base_model" {
                "Active base set to"
            } else {
                "Active base is"
            };
            Some(if base.is_empty() {
                format!("{verb} {model}.")
            } else {
                format!("{verb} {model} ({base}).")
            })
        }
        "gallery_list" => {
            let n = res
                .get("items")
                .and_then(|i| i.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            Some(format!("Gallery: {n} item(s)."))
        }
        "gallery_get" => {
            let id = res.get("id").and_then(|i| i.as_str()).unwrap_or("?");
            let prompt = res
                .get("prompt")
                .and_then(|p| p.as_str())
                .unwrap_or("")
                .chars()
                .take(60)
                .collect::<String>();
            Some(if prompt.is_empty() {
                format!("Gallery item {id}.")
            } else {
                format!("Gallery {id}: {prompt}…")
            })
        }
        "list_styles" => {
            let n = res
                .get("items")
                .and_then(|i| i.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            Some(format!("Styles: {n} pack(s)."))
        }
        "apply_style" => {
            let id = res.get("id").and_then(|i| i.as_str()).unwrap_or("?");
            let name = res
                .get("displayName")
                .and_then(|n| n.as_str())
                .unwrap_or(id);
            Some(format!(
                "Style ready: {name} (pass styleRef={id} on generate)."
            ))
        }
        "list_models" => {
            let chat_n = res
                .get("chat")
                .and_then(|c| c.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            let img_n = res
                .get("openrouter")
                .and_then(|c| c.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            let vid_n = res
                .get("video")
                .and_then(|c| c.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            let local_n = res
                .get("local")
                .and_then(|c| c.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            Some(format!(
                "Models: {chat_n} chat, {img_n} image, {vid_n} video, {local_n} local."
            ))
        }
        "get_settings" => {
            let zdr = res
                .get("privacy")
                .and_then(|p| p.get("zeroDataRetention"))
                .and_then(|z| z.as_bool())
                .unwrap_or(false);
            let chat = res.get("chatModel").and_then(|m| m.as_str()).unwrap_or("?");
            let image = res
                .get("imageModel")
                .and_then(|m| m.as_str())
                .unwrap_or("?");
            let router = res
                .get("routerModel")
                .and_then(|m| m.as_str())
                .unwrap_or("?");
            Some(format!(
                "Settings: agent={chat}, image={image}, router={router}, ZDR={}.",
                if zdr { "on" } else { "off" }
            ))
        }
        "get_route_defaults" => {
            let auto_img = res
                .get("auto")
                .and_then(|a| a.get("image"))
                .and_then(|m| m.as_str())
                .unwrap_or("?");
            let auto_vid = res
                .get("auto")
                .and_then(|a| a.get("video"))
                .and_then(|m| m.as_str())
                .unwrap_or("?");
            Some(format!(
                "Route defaults (Auto): image={}, video={}. Use set_chat_models to pin.",
                short_model_id(auto_img),
                short_model_id(auto_vid)
            ))
        }
        "set_chat_models" => {
            let chat = res.get("chatModel").and_then(|m| m.as_str()).unwrap_or("?");
            let image = res
                .get("imageModel")
                .and_then(|m| m.as_str())
                .unwrap_or("?");
            let router = res
                .get("routerModel")
                .and_then(|m| m.as_str())
                .unwrap_or("?");
            Some(format!(
                "Saved model prefs: agent={chat}, image={image}, router={router}."
            ))
        }
        "openrouter_metrics" => {
            if !res
                .get("configured")
                .and_then(|c| c.as_bool())
                .unwrap_or(false)
            {
                return Some("OpenRouter metrics: API key not configured.".into());
            }
            let usage = res
                .get("key")
                .and_then(|k| k.get("usage"))
                .and_then(|u| u.as_f64());
            let remaining = res
                .get("key")
                .and_then(|k| k.get("limitRemaining"))
                .and_then(|u| u.as_f64());
            Some(match (usage, remaining) {
                (Some(u), Some(r)) => format!("OpenRouter spend: ${u:.4} used, ${r:.4} remaining."),
                (Some(u), None) => format!("OpenRouter spend: ${u:.4} used."),
                _ => "OpenRouter metrics fetched.".into(),
            })
        }
        "gallery_delete" => {
            let id = res.get("id").and_then(|i| i.as_str()).unwrap_or("?");
            Some(format!("Removed gallery item {id}."))
        }
        "gallery_download" => {
            let url = res.get("url").and_then(|u| u.as_str()).unwrap_or("");
            Some(if url.is_empty() {
                "Gallery file is ready in the UI download control.".into()
            } else {
                format!("Download in the UI: {url}")
            })
        }
        "list_install_jobs" => {
            let n = res
                .get("data")
                .or_else(|| res.get("jobs"))
                .and_then(|d| d.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            Some(format!("Download jobs: {n}."))
        }
        "cancel_install_job" => Some("Cancelled that download.".into()),
        "list_installed" => Some("Listed installed worker assets.".into()),
        "favorite_asset" | "unfavorite_asset" => {
            let n = res
                .get("favorites")
                .and_then(|f| f.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            Some(format!("Favorites: {n}."))
        }
        "pin_lora" | "unpin_lora" => {
            let n = res
                .get("pinnedLoras")
                .and_then(|f| f.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            Some(format!("Session LoRA pins: {n}."))
        }
        "set_cost_tier" => {
            let tier = res
                .get("autoFallbacks")
                .and_then(|a| a.get("costTier"))
                .and_then(|t| t.as_str())
                .unwrap_or("?");
            Some(format!("Cost tier set to {tier}."))
        }
        "set_privacy" | "set_alignment" | "set_generate_backend" | "set_automation_mode" => {
            Some(format!("{ty} saved."))
        }
        "set_generation_meta" | "recommend_generation_meta" => {
            let label = res
                .get("settings")
                .and_then(|s| s.get("sourceLabel"))
                .and_then(|s| s.as_str())
                .unwrap_or("Generation settings saved.");
            Some(label.to_string())
        }
        "generate_image" | "generate_video" => {
            let backend = res.get("backend").and_then(|b| b.as_str()).unwrap_or("?");
            let model = res
                .get("model")
                .and_then(|m| m.as_str())
                .map(short_model_id)
                .unwrap_or("?");
            let modality =
                res.get("modality")
                    .and_then(|m| m.as_str())
                    .unwrap_or(if ty == "generate_video" {
                        "video"
                    } else {
                        "picture"
                    });
            Some(format!("Generated {modality} via {backend} ({model})."))
        }
        _ => None,
    }
}

fn enrich_reply_with_worker_results(reply: &str, action_results: &[Value]) -> String {
    // ZDR/data-policy failures must replace optimistic "Generating…" replies.
    if let Some(err) = action_results.iter().find_map(|ar| {
        if ar.get("status").and_then(|s| s.as_str()) != Some("error") {
            return None;
        }
        if !matches!(
            ar.get("type").and_then(|t| t.as_str()),
            Some("generate_image" | "generate_video")
        ) {
            return None;
        }
        let err = ar.get("error").and_then(|e| e.as_str())?;
        if crate::openrouter::is_zdr_routing_error(err) {
            Some(err.to_string())
        } else {
            None
        }
    }) {
        return format!(
            "I couldn't generate that media because Zero Data Retention blocked OpenRouter routing.\n\n\
             {err}\n\n\
             Quick fixes: Freya Settings → Privacy → turn off “Zero Data Retention on Freya requests”, \
             or pick a ZDR-capable Image/Video model (often Google). \
             Account-wide / model-group ZDR: https://openrouter.ai/settings/privacy"
        );
    }

    let summaries: Vec<String> = action_results
        .iter()
        .filter_map(format_worker_action_summary)
        .collect();
    if summaries.is_empty() {
        return reply.to_string();
    }
    let block = summaries.join(" ");
    let trimmed = reply.trim();
    if trimmed.is_empty()
        || trimmed == "Checking worker settings…"
        || trimmed.eq_ignore_ascii_case("checking worker settings...")
    {
        block
    } else {
        format!("{trimmed}\n\n{block}")
    }
}

async fn chat_generate_backend(
    state: &AppState,
    pinned: &[LoraIn],
    preferred: Option<&str>,
) -> String {
    if let Some(b) = preferred
        .map(str::trim)
        .filter(|b| !b.is_empty() && *b != "auto")
    {
        return b.to_string();
    }
    if !pinned.is_empty() && local_worker_ready(state).await {
        return "local".into();
    }
    "auto".into()
}

/// Image model for chat generate actions: local never gets Auto/cloud/prose ids.
fn resolve_action_image_model(image_model: Option<&str>, backend: &str) -> Option<String> {
    let m = image_model.map(str::trim).filter(|s| !s.is_empty())?;
    if crate::router::is_auto_image(m) {
        return None;
    }
    if backend == "local" {
        return crate::base_models::filter_local_model(Some(m));
    }
    // OpenRouter path still rejects non-image prose via resolve_image_model later.
    Some(m.to_string())
}

fn action_error(ty: &str, args: &Value, error: impl Into<String>) -> Value {
    json!({
        "type": ty,
        "status": "error",
        "args": args,
        "error": error.into()
    })
}

fn action_ok(ty: &str, args: &Value, result: Value) -> Value {
    json!({
        "type": ty,
        "status": "executed",
        "args": args,
        "result": result
    })
}

fn api_err_msg(e: ApiError) -> String {
    e.into_message()
}

/// Refuse args whose names look like credentials. Values are never echoed.
fn reject_secret_fields(args: &Value) -> Option<String> {
    let obj = args.as_object()?;
    for key in obj.keys() {
        let l = key.to_ascii_lowercase().replace(['_', '-'], "");
        if l.contains("apikey")
            || l.contains("apitoken")
            || l.contains("password")
            || l.contains("secret")
            || l == "token"
            || l.contains("admintoken")
            || l.contains("bearertoken")
            || l.contains("hftoken")
            || l.contains("workertoken")
        {
            return Some(format!("refusing to read or set {key}"));
        }
    }
    None
}

fn with_gallery_url(meta: &ArtifactMeta) -> Value {
    let mut v = serde_json::to_value(meta).unwrap_or_else(|_| json!({}));
    if let Some(obj) = v.as_object_mut() {
        obj.insert(
            "url".into(),
            json!(format!("/v1/gallery/{}/image", meta.id)),
        );
    }
    v
}

async fn persist_prefs(state: &AppState) -> bool {
    let persisted = state.persist_secrets().await.is_ok();
    let cfg = state.config.read().await;
    let mut or = state.openrouter.write().await;
    *or = crate::openrouter::OpenRouterClient::new(&cfg);
    persisted
}

async fn settings_value(state: &AppState) -> Value {
    serde_json::to_value(settings_public_from_state(state).await).unwrap_or(json!({}))
}

async fn execute_chat_action(
    state: &AppState,
    action: &PlannedAction,
    pinned: &[LoraIn],
    image_model: Option<&str>,
    video_model: Option<&str>,
    backend: Option<&str>,
) -> serde_json::Value {
    let ty = action.action_type.as_str();
    match ty {
        "suggest_ideas" => {
            let topic = action
                .args
                .get("topic")
                .and_then(|t| t.as_str())
                .unwrap_or("a memorable scene");
            let system = load_instruction_toned(state, "suggest").await;
            let or = state.openrouter.read().await;
            match or.chat(&system, topic, None).await {
                Ok(text) => {
                    let mut ideas = Vec::new();
                    let mut note = String::new();
                    if let Ok(parsed) =
                        serde_json::from_str::<serde_json::Value>(strip_json_fence(&text))
                    {
                        if let Some(arr) = parsed.get("ideas").and_then(|i| i.as_array()) {
                            ideas = arr
                                .iter()
                                .filter_map(|x| x.as_str().map(str::to_string))
                                .collect();
                        }
                        if let Some(n) = parsed.get("sessionNote").and_then(|n| n.as_str()) {
                            note = n.to_string();
                        }
                    }
                    if ideas.is_empty() {
                        ideas = text
                            .lines()
                            .map(|l| {
                                l.trim()
                                    .trim_start_matches(|c: char| {
                                        c.is_ascii_digit() || c == '.' || c == ')'
                                    })
                                    .trim()
                            })
                            .filter(|l| !l.is_empty())
                            .take(5)
                            .map(str::to_string)
                            .collect();
                    }
                    json!({
                        "type": ty,
                        "status": "executed",
                        "args": action.args,
                        "result": { "ideas": ideas, "sessionNote": note }
                    })
                }
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": e.to_string()
                }),
            }
        }
        "search_civitai" => {
            let raw = action
                .args
                .get("query")
                .and_then(|q| q.as_str())
                .unwrap_or("")
                .trim();
            let short = subject_query(raw);
            let q = if short.chars().count() >= 2 {
                short
            } else {
                raw.to_string()
            };
            let mut args = action.args.clone();
            if let Some(obj) = args.as_object_mut() {
                obj.insert("query".to_string(), json!(q));
            }
            let type_raw = search_type_arg(&args);
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(6) as u32;
            match typed_civitai_lookup(state, &q, type_raw, limit).await {
                Ok(result) => json!({
                    "type": ty,
                    "status": "executed",
                    "args": args,
                    "result": result
                }),
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": args,
                    "error": e
                }),
            }
        }
        "civitai_images" => {
            let mut args = action.args.clone();
            enrich_civitai_images_args(&mut args, pinned);
            let model_id = json_i64(args.get("modelId"));
            let version_id = json_i64(args.get("modelVersionId"));
            if model_id.filter(|n| *n > 0).is_none() && version_id.filter(|n| *n > 0).is_none() {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": args,
                    "error": "modelId or modelVersionId is required (pin a LoRA or pass ids)"
                });
            }
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(20) as u32;
            let cursor = args.get("cursor").and_then(|v| v.as_str());
            let page_no = args.get("page").and_then(|v| v.as_u64()).map(|n| n as u32);
            let query = args
                .get("query")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let tags = parse_civitai_image_tags(args.get("tags"));
            let allow_nsfw = state.config.read().await.alignment_prefs().allow_nsfw_local;
            match load_community_images(
                state,
                model_id,
                version_id,
                allow_nsfw,
                limit,
                cursor,
                page_no,
                query.as_deref(),
                &tags,
            )
            .await
            {
                Ok(page) => json!({
                    "type": ty,
                    "status": "executed",
                    "args": args,
                    "result": {
                        "modelId": model_id,
                        "modelVersionId": version_id,
                        "query": query,
                        "tags": tags,
                        "nsfw": allow_nsfw,
                        "count": page.items.len(),
                        "sharedTags": crate::civitai::community_shared_tags_from_items(&page.items),
                        "sharedNegativeTags": crate::civitai::community_shared_negative_tags_from_items(&page.items),
                        "items": page.items,
                        "nextCursor": page.next_cursor,
                        "nextPage": page.next_page,
                        "note": "Community image posts. Optional query/tags narrow by prompt. Pass nextCursor or nextPage for another page. Does not download or generate."
                    }
                }),
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": args,
                    "error": e.to_string()
                }),
            }
        }
        "generate_image" => {
            let mut clean_args = action.args.clone();
            let settings_prompt = clean_args
                .get("prompt")
                .and_then(|p| p.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let mut args = if clean_args.is_object() {
                clean_args.clone()
            } else {
                let mut o = serde_json::Map::new();
                if !settings_prompt.is_empty() {
                    o.insert("prompt".into(), json!(settings_prompt.clone()));
                }
                Value::Object(o)
            };
            let tag_override = args
                .get("tagOverride")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let pref = args
                .get("promptFormat")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_default();
            let pref = if pref.is_empty() {
                state
                    .config
                    .read()
                    .await
                    .alignment_prefs()
                    .local_prompt_format
            } else {
                pref
            };
            let resolved = crate::router::resolve_prompt_format(&pref, &settings_prompt);
            if !tag_override && resolved == "nl" && !settings_prompt.is_empty() {
                let (tags_url, tags_ttl, router_model) = {
                    let cfg = state.config.read().await;
                    let or = state.openrouter.read().await;
                    (
                        cfg.tags_url.clone(),
                        cfg.tags_refresh_secs,
                        or.configured_router_model().to_string(),
                    )
                };
                let matrix = crate::tag_roles::load_matrix_await(&tags_url, tags_ttl).await;
                let exact = matrix
                    .as_ref()
                    .and_then(|m| crate::tag_roles::prompt_from_natural(&settings_prompt, m));
                if let Some(obj) = args.as_object_mut() {
                    if let Some(ref tagged) = exact {
                        obj.insert("prompt".into(), json!(tagged));
                    }
                }
                let client = state.openrouter.read().await.clone();
                if let Some(tagged) = crate::nl_map::map_natural(
                    &client,
                    &router_model,
                    &settings_prompt,
                    exact.as_deref(),
                    matrix.as_ref(),
                )
                .await
                {
                    if let Some(obj) = args.as_object_mut() {
                        obj.insert("prompt".into(), json!(tagged));
                    }
                }
            }
            crate::draft::stamp_generate_pins(&mut args, &pin_hints(pinned));
            if let Some(prompt) = args
                .get("prompt")
                .and_then(|p| p.as_str())
                .map(str::to_string)
            {
                let (tags, negatives) = if tag_override {
                    (Vec::new(), Vec::new())
                } else {
                    community_shared_tags_for_pins(state, pinned, &settings_prompt).await
                };
                let base = prompt.clone();
                let merge_shared = !tags.is_empty();
                let merged = if merge_shared {
                    crate::draft::merge_prompt_with_shared_tags(&base, &tags)
                } else {
                    base
                };
                let existing_neg = args
                    .get("negativePrompt")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let assumptions = {
                    let cfg = state.config.read().await;
                    crate::tag_roles::load_matrix(&cfg.tags_url, cfg.tags_refresh_secs)
                        .await
                        .map(|m| m.adult_assumptions.or_default())
                        .unwrap_or_else(|| {
                            crate::tag_roles::AdultAssumptions::default().or_default()
                        })
                };
                let (merged, mut cancelled) = if tag_override {
                    (merged, crate::draft::prompt_cancel_tokens(&settings_prompt))
                } else {
                    crate::draft::apply_adult_assumptions(
                        &merged,
                        &settings_prompt,
                        &existing_neg,
                        &assumptions,
                    )
                };
                for tag in crate::draft::prompt_cancel_tokens(&settings_prompt) {
                    if !cancelled.iter().any(|t| t.eq_ignore_ascii_case(&tag)) {
                        cancelled.push(tag);
                    }
                }
                for part in existing_neg.split([',', ';']) {
                    let t = part.trim();
                    if t.is_empty() {
                        continue;
                    }
                    if crate::draft::phrase_present(&merged, t)
                        && !cancelled.iter().any(|c| c.eq_ignore_ascii_case(t))
                    {
                        cancelled.push(t.to_string());
                    }
                }
                let merged = crate::draft::drop_cancelled_tags(&merged, &cancelled);
                if let Some(obj) = args.as_object_mut() {
                    obj.insert("prompt".into(), json!(merged));
                    obj.insert("promptFormat".into(), json!(resolved));
                    let has_neg = obj
                        .get("negativePrompt")
                        .and_then(|v| v.as_str())
                        .map(|s| !s.trim().is_empty())
                        .unwrap_or(false);
                    if merge_shared && !has_neg && !negatives.is_empty() {
                        obj.insert("negativePrompt".into(), json!(negatives.join(", ")));
                    }
                    if !cancelled.is_empty() {
                        let cur = obj
                            .get("negativePrompt")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        let extra: Vec<String> = cancelled
                            .into_iter()
                            .filter(|t| !crate::draft::phrase_present(&cur, t))
                            .collect();
                        if !extra.is_empty() {
                            let add = extra.join(", ");
                            let neg = if cur.is_empty() {
                                add
                            } else {
                                format!("{cur}, {add}")
                            };
                            obj.insert("negativePrompt".into(), json!(neg));
                        }
                    }
                }
            }
            let stamped_prompt = args
                .get("prompt")
                .and_then(|p| p.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if stamped_prompt.is_empty() {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "missing prompt"
                });
            }
            let backend_choice = chat_generate_backend(state, pinned, backend).await;
            let req = image_generate_request_stamped(
                settings_prompt,
                &args,
                backend_choice.clone(),
                resolve_action_image_model(image_model, &backend_choice),
                style_ref_from_args(&args),
                pinned.to_vec(),
            );
            if let Some(obj) = clean_args.as_object_mut() {
                if let Some(prompt) = args.get("prompt") {
                    obj.insert("prompt".into(), prompt.clone());
                }
                if let Some(fmt) = args.get("promptFormat") {
                    obj.insert("promptFormat".into(), fmt.clone());
                }
                if let Some(neg) = args.get("negativePrompt") {
                    obj.insert("negativePrompt".into(), neg.clone());
                }
            }
            match run_generate(state, req).await {
                Ok(result) => json!({
                    "type": ty,
                    "status": "executed",
                    "args": clean_args,
                    "result": result
                }),
                Err(e) => {
                    let msg = e.into_message();
                    json!({
                        "type": ty,
                        "status": "error",
                        "args": clean_args,
                        "error": msg
                    })
                }
            }
        }
        "generate_video" => {
            let args = action.args.clone();
            if args.get("startFrame").is_some_and(|v| match v {
                Value::Null => false,
                Value::String(s) => !s.trim().is_empty(),
                _ => true,
            }) {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": args,
                    "error": "start frame video is not supported by the current backends"
                });
            }
            let prompt = args
                .get("prompt")
                .and_then(|p| p.as_str())
                .unwrap_or("")
                .trim();
            if prompt.is_empty() {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "missing prompt"
                });
            }
            let modality = args
                .get("modality")
                .and_then(|m| m.as_str())
                .unwrap_or("video")
                .to_string();
            let backend_choice = chat_generate_backend(state, pinned, backend).await;
            let mut req = image_generate_request(
                prompt.to_string(),
                &args,
                backend_choice,
                video_model.map(str::to_string),
                style_ref_from_args(&args),
                pinned.to_vec(),
            );
            req.modality = Some(modality);
            req.duration = args.get("duration").and_then(|d| d.as_i64());
            if req.model.as_deref() == Some("auto") {
                req.model = None;
            }
            match run_generate(state, req).await {
                Ok(result) => json!({
                    "type": ty,
                    "status": "executed",
                    "args": args,
                    "result": result
                }),
                Err(e) => {
                    let msg = e.into_message();
                    json!({
                        "type": ty,
                        "status": "error",
                        "args": args,
                        "error": msg
                    })
                }
            }
        }
        "run_session" => {
            let clean_args = action.args.clone();
            let mut args = clean_args.clone();
            crate::draft::stamp_generate_pins(&mut args, &pin_hints(pinned));
            let goal = clean_args
                .get("goal")
                .or_else(|| clean_args.get("prompt"))
                .and_then(|g| g.as_str())
                .unwrap_or("explore the scene")
                .trim();
            let backend_choice = chat_generate_backend(state, pinned, backend).await;
            let local_passthrough = backend_choice.eq_ignore_ascii_case("local")
                && state
                    .config
                    .read()
                    .await
                    .alignment_prefs()
                    .local_adult_passthrough();
            let exact = args
                .get("enhance")
                .and_then(|v| v.as_str())
                .is_some_and(|v| v.eq_ignore_ascii_case("off"));
            let batch: Vec<String> = if local_passthrough || exact {
                if exact {
                    let n = args
                        .get("seriesCount")
                        .and_then(|v| v.as_u64())
                        .map(|n| {
                            crate::genmeta::clamp_quantity(u32::try_from(n).unwrap_or(u32::MAX))
                                as usize
                        })
                        .unwrap_or(1)
                        .max(1);
                    vec![goal.to_string(); n]
                } else {
                    Vec::new()
                }
            } else {
                let system = load_instruction_toned(state, "session").await;
                let or = state.openrouter.read().await;
                match or.chat(&system, goal, None).await {
                    Ok(text) => {
                        if let Ok(parsed) =
                            serde_json::from_str::<serde_json::Value>(strip_json_fence(&text))
                        {
                            parsed
                                .get("batchPrompts")
                                .and_then(|b| b.as_array())
                                .map(|arr| {
                                    arr.iter()
                                        .filter_map(|x| x.as_str().map(str::to_string))
                                        .collect()
                                })
                                .unwrap_or_default()
                        } else {
                            vec![]
                        }
                    }
                    Err(_) => vec![],
                }
            };
            let mut prompts = if batch.is_empty() {
                vec![
                    format!("{goal} — wide establishing shot."),
                    format!("{goal} — closer framing."),
                    format!("{goal} — quieter mood."),
                ]
            } else {
                batch
            };
            if let Some(n) = args.get("seriesCount").and_then(|v| v.as_u64()) {
                let n =
                    crate::genmeta::clamp_quantity(u32::try_from(n).unwrap_or(u32::MAX)) as usize;
                while prompts.len() < n {
                    prompts.push(format!("{goal} — variation {}.", prompts.len() + 1));
                }
                prompts.truncate(n);
            }
            let persist_series = match args.get("persistMeta").and_then(|v| v.as_bool()) {
                Some(flag) => flag,
                None => crate::genmeta::patch_from_value(&clean_args).any(),
            };
            let counted_series = args.get("seriesCount").and_then(|v| v.as_u64()).is_some();
            let mut series_args = args.clone();
            if let Some(obj) = series_args.as_object_mut() {
                // A counted series already lists one prompt per image. An ordinary
                // session keeps the requested per-prompt quantity.
                if counted_series {
                    obj.insert("quantity".into(), json!(1));
                }
                obj.insert("persistMeta".into(), json!(false));
                obj.insert("reuse".into(), json!(false));
                obj.insert("reuseMeta".into(), json!(false));
            }
            let reuse_series = args.get("reuseMeta").and_then(|v| v.as_bool()) == Some(true)
                || args.get("reuse").and_then(|v| v.as_bool()) == Some(true)
                || crate::genmeta::wants_reuse(goal)
                || crate::genmeta::wants_reuse(
                    clean_args
                        .get("goal")
                        .and_then(|g| g.as_str())
                        .unwrap_or(""),
                );
            let mut reuse_unavailable = false;
            if reuse_series {
                let last = match latest_visible_generation(state).await {
                    Ok(last) => last,
                    Err(_) => {
                        reuse_unavailable = true;
                        None
                    }
                };
                if let Some(last) = last {
                    if let Some(obj) = series_args.as_object_mut() {
                        if let Some(steps) = last.steps {
                            obj.entry("steps").or_insert(json!(steps));
                        }
                        if let Some(cfg) = last.cfg {
                            if !obj.contains_key("cfg")
                                && !obj.contains_key("guidanceScale")
                                && !obj.contains_key("guidance")
                            {
                                obj.insert("cfg".into(), json!(cfg));
                            }
                        }
                        if let Some(sampler) = last.sampler.clone() {
                            obj.entry("sampler").or_insert(json!(sampler));
                        }
                        if let Some(size) = last.size.clone() {
                            obj.entry("size").or_insert(json!(size));
                        }
                        if let Some(seed) = last.seed {
                            obj.entry("seed").or_insert(json!(seed));
                        }
                        if let Some(clip) = last.clip_skip {
                            if !obj.contains_key("clipSkip") && !obj.contains_key("clip_skip") {
                                obj.insert("clipSkip".into(), json!(clip));
                            }
                        }
                        if !obj.contains_key("negativePrompt")
                            && !obj.contains_key("negative_prompt")
                        {
                            obj.insert(
                                "negativePrompt".into(),
                                json!(last.negative_prompt.clone().unwrap_or_default()),
                            );
                        }
                    }
                }
            }
            if persist_series {
                let mut settings_args = clean_args.clone();
                if let Some(obj) = settings_args.as_object_mut() {
                    obj.remove("quantity");
                    obj.insert("persistMeta".into(), json!(true));
                }
                let settings_req = image_generate_request(
                    clean_args
                        .get("goal")
                        .and_then(|g| g.as_str())
                        .unwrap_or(goal)
                        .to_string(),
                    &settings_args,
                    backend_choice.clone(),
                    resolve_action_image_model(image_model, &backend_choice),
                    style_ref_from_args(&settings_args),
                    pinned.to_vec(),
                );
                persist_series_settings(state, &settings_req).await;
            }
            let session_style = style_ref_from_args(&series_args);
            let mut results = Vec::new();
            for p in &prompts {
                let mut req = image_generate_request(
                    p.clone(),
                    &series_args,
                    backend_choice.clone(),
                    resolve_action_image_model(image_model, &backend_choice),
                    session_style.clone(),
                    pinned.to_vec(),
                );
                req.reuse_meta = Some(false);
                match run_generate(state, req).await {
                    Ok(r) => results.push(r),
                    Err(e) => {
                        let msg = e.into_message();
                        results.push(json!({ "error": msg, "prompt": p }));
                    }
                }
            }
            let failed = results
                .iter()
                .filter_map(|r| r.get("error").and_then(|e| e.as_str()))
                .collect::<Vec<_>>();
            if !results.is_empty() && failed.len() == results.len() {
                with_reuse_note(
                    json!({
                        "type": ty,
                        "status": "error",
                        "args": action.args,
                        "error": failed.first().copied().unwrap_or("series generation failed"),
                        "result": { "goal": goal, "batchPrompts": prompts, "results": results }
                    }),
                    reuse_unavailable,
                )
            } else {
                with_reuse_note(
                    json!({
                        "type": ty,
                        "status": "executed",
                        "args": action.args,
                        "result": { "goal": goal, "batchPrompts": prompts, "results": results }
                    }),
                    reuse_unavailable,
                )
            }
        }
        "install_asset" => {
            let download_url = action
                .args
                .get("downloadUrl")
                .and_then(|u| u.as_str())
                .unwrap_or("");
            let version_id = action.args.get("versionId").and_then(|x| x.as_i64());
            let model_id = action
                .args
                .get("modelId")
                .and_then(|x| x.as_i64())
                .or_else(|| action.args.get("id").and_then(|x| x.as_i64()));
            let dest_path = action
                .args
                .get("destPath")
                .and_then(|d| d.as_str())
                .unwrap_or("loras/asset.safetensors");
            let name = action
                .args
                .get("name")
                .and_then(|n| n.as_str())
                .map(str::to_string);
            if download_url.is_empty() && version_id.is_none() && model_id.is_none() {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "missing downloadUrl, versionId, or modelId"
                });
            }
            let install_req = InstallCivitaiRequest {
                download_url: download_url.to_string(),
                dest_path: dest_path.to_string(),
                name,
                base_model: action
                    .args
                    .get("baseModel")
                    .and_then(|x| x.as_str())
                    .map(str::to_string),
                version_id,
                model_id,
                file_id: action.args.get("fileId").and_then(|x| x.as_i64()),
                file_hash: action
                    .args
                    .get("fileHash")
                    .and_then(|x| x.as_str())
                    .map(str::to_string),
                model_type: action
                    .args
                    .get("modelType")
                    .and_then(|x| x.as_str())
                    .map(str::to_string),
                thumbnail_url: action
                    .args
                    .get("thumbnailUrl")
                    .and_then(|x| x.as_str())
                    .map(str::to_string),
            };
            match civitai_install_inner(state, install_req).await {
                Ok(v) => json!({
                    "type": ty,
                    "status": "executed",
                    "args": action.args,
                    "result": v
                }),
                Err(e) => {
                    let msg = match &e {
                        ApiError::NoWorker => {
                            "LoRA install needs a diffusion worker — set the worker URL in Settings"
                                .into()
                        }
                        other => other.message_string(),
                    };
                    let mut out = json!({
                        "type": ty,
                        "status": "error",
                        "args": action.args,
                        "error": msg
                    });
                    if let ApiError::CivitaiMissing {
                        version_id,
                        model_id,
                        ..
                    } = e
                    {
                        out["code"] = json!("civitai_model_not_found");
                        if let Some(v) = version_id {
                            out["versionId"] = json!(v);
                        }
                        if let Some(m) = model_id {
                            out["modelId"] = json!(m);
                        }
                    }
                    out
                }
            }
        }
        "worker_status" => {
            let worker_url = state.config.read().await.diffusion_worker_url.clone();
            let mut reachable = false;
            let mut detail = Value::Null;
            if let Some(client) = state.worker.read().await.as_ref() {
                if let Some(v) = client.stats_detail().await {
                    reachable = true;
                    detail = v;
                } else {
                    reachable = client.health().await;
                }
            }
            json!({
                "type": ty,
                "status": "executed",
                "args": action.args,
                "result": {
                    "workerConfigured": worker_url.is_some(),
                    "reachable": reachable,
                    "modelLoaded": detail.get("modelLoaded").cloned().unwrap_or(Value::Null),
                    "vram": detail.get("vram").cloned().unwrap_or(Value::Null),
                    "loras": detail.get("loras").cloned().unwrap_or(Value::Null),
                    "checkpoints": detail.get("checkpoints").cloned().unwrap_or(Value::Null),
                    "engine": detail.get("engine").cloned().unwrap_or(Value::Null),
                }
            })
        }
        "list_checkpoints" => {
            let worker = state.worker.read().await;
            let Some(client) = worker.as_ref() else {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "No diffusion worker configured"
                });
            };
            match client.list_checkpoints().await {
                Ok(items) => {
                    let checkpoints: Vec<Value> = items.into_iter().map(local_asset_json).collect();
                    json!({
                        "type": ty,
                        "status": "executed",
                        "args": action.args,
                        "result": { "checkpoints": checkpoints }
                    })
                }
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": e.to_string()
                }),
            }
        }
        "list_loras" => {
            let worker = state.worker.read().await;
            let Some(client) = worker.as_ref() else {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "No diffusion worker configured"
                });
            };
            match client.list_loras().await {
                Ok(items) => {
                    let loras: Vec<Value> = items.into_iter().map(local_asset_json).collect();
                    json!({
                        "type": ty,
                        "status": "executed",
                        "args": action.args,
                        "result": { "loras": loras }
                    })
                }
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": e.to_string()
                }),
            }
        }
        "get_base_model" => {
            let worker = state.worker.read().await;
            let Some(client) = worker.as_ref() else {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "No diffusion worker configured"
                });
            };
            match client.get_active_base().await {
                Ok(v) => json!({
                    "type": ty,
                    "status": "executed",
                    "args": action.args,
                    "result": v
                }),
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": e.to_string()
                }),
            }
        }
        "set_base_model" => {
            let model = action
                .args
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or("")
                .trim();
            if model.is_empty() {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "missing model path — list_checkpoints first, then set_base_model with args.model"
                });
            }
            let base_model = action
                .args
                .get("baseModel")
                .and_then(|b| b.as_str())
                .map(str::to_string);
            let worker = state.worker.read().await;
            let Some(client) = worker.as_ref() else {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "No diffusion worker configured"
                });
            };
            match client.set_active_base(model, base_model.as_deref()).await {
                Ok(v) => json!({
                    "type": ty,
                    "status": "executed",
                    "args": action.args,
                    "result": v
                }),
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": e.to_string()
                }),
            }
        }
        "gallery_list" => {
            let query = action
                .args
                .get("query")
                .and_then(|q| q.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase());
            match state.gallery.list().await {
                Ok(items) => {
                    let filtered: Vec<_> = match &query {
                        Some(q) => items
                            .into_iter()
                            .filter(|m| {
                                m.prompt.to_ascii_lowercase().contains(q)
                                    || m.enhanced_prompt
                                        .as_deref()
                                        .map(|e| e.to_ascii_lowercase().contains(q))
                                        .unwrap_or(false)
                                    || m.id.to_ascii_lowercase().contains(q)
                            })
                            .take(24)
                            .collect(),
                        None => items.into_iter().take(24).collect(),
                    };
                    let items: Vec<Value> = filtered.iter().map(with_gallery_url).collect();
                    json!({
                        "type": ty,
                        "status": "executed",
                        "args": action.args,
                        "result": { "items": items, "query": query }
                    })
                }
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": e.to_string()
                }),
            }
        }
        "gallery_get" => {
            let id = action
                .args
                .get("id")
                .and_then(|i| i.as_str())
                .unwrap_or("")
                .trim();
            if id.is_empty() {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "missing id"
                });
            }
            match state.gallery.get(id).await {
                Ok(Some(meta)) => json!({
                    "type": ty,
                    "status": "executed",
                    "args": action.args,
                    "result": with_gallery_url(&meta)
                }),
                Ok(None) => json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "not found"
                }),
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": e.to_string()
                }),
            }
        }
        "list_styles" => match styles::load_styles(&state.packs_dir).await {
            Ok(items) => json!({
                "type": ty,
                "status": "executed",
                "args": action.args,
                "result": { "items": items }
            }),
            Err(e) => json!({
                "type": ty,
                "status": "error",
                "args": action.args,
                "error": e.to_string()
            }),
        },
        "apply_style" => {
            let style_ref = style_ref_from_args(&action.args).or_else(|| {
                action
                    .args
                    .get("id")
                    .and_then(|i| i.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            });
            let Some(id) = style_ref else {
                return json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": "missing styleRef — list_styles first"
                });
            };
            match styles::load_styles(&state.packs_dir).await {
                Ok(items) => {
                    if let Some(pack) = items.into_iter().find(|s| s.id == id) {
                        json!({
                            "type": ty,
                            "status": "executed",
                            "args": action.args,
                            "result": pack
                        })
                    } else {
                        json!({
                            "type": ty,
                            "status": "error",
                            "args": action.args,
                            "error": format!("unknown styleRef: {id}")
                        })
                    }
                }
                Err(e) => json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": e.to_string()
                }),
            }
        }
        "list_models" => match models_payload(state).await {
            Ok(v) => json!({
                "type": ty,
                "status": "executed",
                "args": action.args,
                "result": v
            }),
            Err(e) => {
                let msg = e.into_message();
                json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": msg
                })
            }
        },
        "get_settings" => {
            let settings = settings_public_from_state(state).await;
            json!({
                "type": ty,
                "status": "executed",
                "args": action.args,
                "result": settings
            })
        }
        "get_route_defaults" => {
            json!({
                "type": ty,
                "status": "executed",
                "args": action.args,
                "result": route_defaults_payload(state).await
            })
        }
        "set_chat_models" => {
            let chat = action
                .args
                .get("chatModel")
                .or_else(|| action.args.get("agentModel"))
                .and_then(|m| m.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let image = action
                .args
                .get("imageModel")
                .and_then(|m| m.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let router = action
                .args
                .get("routerModel")
                .and_then(|m| m.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let video = action
                .args
                .get("videoModel")
                .and_then(|m| m.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if chat.is_none() && image.is_none() && router.is_none() && video.is_none() {
                return action_error(
                    ty,
                    &action.args,
                    "provide chatModel, imageModel, routerModel, and/or videoModel",
                );
            }
            if let Some(msg) = reject_secret_fields(&action.args) {
                return action_error(ty, &action.args, msg);
            }
            let video_norm = if let Some(v) = video.as_deref() {
                match crate::studio::normalize_video_model(v) {
                    Ok(id) => Some(id),
                    Err(e) => return action_error(ty, &action.args, e),
                }
            } else {
                None
            };
            {
                let mut cfg = state.config.write().await;
                if let Some(m) = chat {
                    cfg.chat_model = m;
                }
                if let Some(m) = image {
                    cfg.image_model = m;
                }
                if let Some(m) = router {
                    cfg.router_model = m;
                }
                if let Some(v) = video_norm {
                    cfg.studio.video_model = v;
                }
            }
            let persisted = state.persist_secrets().await.is_ok();
            {
                let cfg = state.config.read().await;
                let mut or = state.openrouter.write().await;
                *or = crate::openrouter::OpenRouterClient::new(&cfg);
            }
            let settings = settings_public_from_state(state).await;
            let mut out = serde_json::to_value(&settings).unwrap_or(json!({}));
            if let Some(obj) = out.as_object_mut() {
                obj.insert("persisted".into(), json!(persisted));
            }
            json!({
                "type": ty,
                "status": "executed",
                "args": action.args,
                "result": out
            })
        }
        "openrouter_metrics" => match openrouter_metrics_payload(state).await {
            Ok(v) => json!({
                "type": ty,
                "status": "executed",
                "args": action.args,
                "result": v
            }),
            Err(e) => {
                let msg = e.into_message();
                json!({
                    "type": ty,
                    "status": "error",
                    "args": action.args,
                    "error": msg
                })
            }
        },
        "list_install_jobs" => {
            let worker = state.worker.read().await;
            let Some(client) = worker.as_ref() else {
                return action_error(ty, &action.args, "No diffusion worker configured");
            };
            match client.list_install_jobs().await {
                Ok(v) => action_ok(ty, &action.args, v),
                Err(e) => action_error(ty, &action.args, e.to_string()),
            }
        }
        "cancel_install_job" => {
            let id = action
                .args
                .get("jobId")
                .or_else(|| action.args.get("id"))
                .and_then(|i| i.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if id.is_empty() {
                return action_error(ty, &action.args, "missing jobId");
            }
            let worker = state.worker.read().await;
            let Some(client) = worker.as_ref() else {
                return action_error(ty, &action.args, "No diffusion worker configured");
            };
            match client.cancel_install_job(&id).await {
                Ok(v) => action_ok(ty, &action.args, v),
                Err(e) => action_error(ty, &action.args, e.to_string()),
            }
        }
        "clear_install_jobs" => {
            let include_queued = action
                .args
                .get("includeQueued")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let worker = state.worker.read().await;
            let Some(client) = worker.as_ref() else {
                return action_error(ty, &action.args, "No diffusion worker configured");
            };
            match client.clear_install_jobs(include_queued).await {
                Ok(v) => action_ok(ty, &action.args, v),
                Err(e) => action_error(ty, &action.args, e.to_string()),
            }
        }
        "list_installed" => match installed_payload(state).await {
            Ok(v) => action_ok(ty, &action.args, v),
            Err(e) => action_error(ty, &action.args, api_err_msg(e)),
        },
        "delete_installed" => {
            let path = action
                .args
                .get("path")
                .and_then(|p| p.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if path.is_empty() || path.contains("..") {
                return action_error(ty, &action.args, "missing worker path");
            }
            let worker = state.worker.read().await;
            let Some(client) = worker.as_ref() else {
                return action_error(ty, &action.args, "No diffusion worker configured");
            };
            match client.delete_asset(&path).await {
                Ok(v) => action_ok(ty, &action.args, v),
                Err(e) => action_error(ty, &action.args, e.to_string()),
            }
        }
        "favorite_asset" => {
            if let Some(msg) = reject_secret_fields(&action.args) {
                return action_error(ty, &action.args, msg);
            }
            let card = crate::studio::asset_from_action_args(&action.args);
            let mut saved = None;
            let mut err = None;
            {
                let mut cfg = state.config.write().await;
                match crate::studio::favorite_add(&mut cfg.studio, &card) {
                    Ok(c) => saved = Some(c),
                    Err(e) => err = Some(e),
                }
            }
            if let Some(e) = err {
                return action_error(ty, &action.args, e);
            }
            let persisted = state.persist_secrets().await.is_ok();
            let favorites = state.config.read().await.studio.favorites.clone();
            action_ok(
                ty,
                &action.args,
                json!({ "favorites": favorites, "favorite": saved, "persisted": persisted }),
            )
        }
        "unfavorite_asset" => {
            let card = crate::studio::asset_from_action_args(&action.args);
            let removed = {
                let mut cfg = state.config.write().await;
                crate::studio::favorite_remove(&mut cfg.studio, &card)
            };
            let persisted = state.persist_secrets().await.is_ok();
            let favorites = state.config.read().await.studio.favorites.clone();
            action_ok(
                ty,
                &action.args,
                json!({ "favorites": favorites, "removed": removed, "persisted": persisted }),
            )
        }
        "list_favorites" => {
            let favorites = state.config.read().await.studio.favorites.clone();
            action_ok(ty, &action.args, json!({ "favorites": favorites }))
        }
        "pin_lora" => {
            if let Some(msg) = reject_secret_fields(&action.args) {
                return action_error(ty, &action.args, msg);
            }
            let mut card = crate::studio::asset_from_action_args(&action.args);
            // Agent often names a model id / filename without path or modelType.
            // Fill from the worker library so sanitize_card / session pins succeed.
            card = enrich_pin_card_from_installed(state, card).await;
            let mut err = None;
            {
                let mut cfg = state.config.write().await;
                if let Err(e) = crate::studio::pin_upsert(&mut cfg.studio, &card) {
                    err = Some(e);
                }
            }
            if let Some(e) = err {
                return action_error(ty, &action.args, e);
            }
            let persisted = state.persist_secrets().await.is_ok();
            let pins = state.config.read().await.studio.pinned_loras.clone();
            action_ok(
                ty,
                &action.args,
                json!({ "pinnedLoras": pins, "persisted": persisted }),
            )
        }
        "unpin_lora" => {
            let card = crate::studio::asset_from_action_args(&action.args);
            {
                let mut cfg = state.config.write().await;
                crate::studio::pin_remove(&mut cfg.studio, &card);
            }
            let persisted = state.persist_secrets().await.is_ok();
            let pins = state.config.read().await.studio.pinned_loras.clone();
            action_ok(
                ty,
                &action.args,
                json!({ "pinnedLoras": pins, "persisted": persisted }),
            )
        }
        "list_pins" => {
            let pins = state.config.read().await.studio.pinned_loras.clone();
            action_ok(ty, &action.args, json!({ "pinnedLoras": pins }))
        }
        "set_cost_tier" => {
            let tier = action
                .args
                .get("costTier")
                .or_else(|| action.args.get("tier"))
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if tier.is_empty() {
                return action_error(ty, &action.args, "missing costTier (low|medium|high|max)");
            }
            {
                let mut cfg = state.config.write().await;
                let mut prefs = cfg.auto_fallbacks_prefs();
                prefs.cost_tier = tier;
                cfg.apply_auto_fallbacks(prefs);
            }
            let persisted = persist_prefs(state).await;
            let mut out = settings_value(state).await;
            if let Some(obj) = out.as_object_mut() {
                obj.insert("persisted".into(), json!(persisted));
            }
            action_ok(ty, &action.args, out)
        }
        "set_privacy" => {
            if let Some(msg) = reject_secret_fields(&action.args) {
                return action_error(ty, &action.args, msg);
            }
            let zdr = action
                .args
                .get("zeroDataRetention")
                .and_then(|v| v.as_bool());
            let data_collection = action
                .args
                .get("dataCollection")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            if zdr.is_none() && data_collection.is_none() {
                return action_error(
                    ty,
                    &action.args,
                    "provide zeroDataRetention and/or dataCollection (allow|deny)",
                );
            }
            {
                let mut cfg = state.config.write().await;
                let mut prefs = cfg.privacy_prefs();
                if let Some(z) = zdr {
                    prefs.zero_data_retention = z;
                }
                if let Some(dc) = data_collection {
                    prefs.data_collection = dc;
                }
                cfg.apply_privacy(prefs);
            }
            let persisted = persist_prefs(state).await;
            let mut out = settings_value(state).await;
            if let Some(obj) = out.as_object_mut() {
                obj.insert("persisted".into(), json!(persisted));
            }
            action_ok(ty, &action.args, out)
        }
        "set_alignment" => {
            if let Some(msg) = reject_secret_fields(&action.args) {
                return action_error(ty, &action.args, msg);
            }
            let alignment = action
                .args
                .get("modelAlignment")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let nsfw = action
                .args
                .get("allowNsfwLocal")
                .or_else(|| action.args.get("showNsfw"))
                .and_then(|v| v.as_bool());
            let tone = action
                .args
                .get("instructionTone")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            if alignment.is_none() && nsfw.is_none() && tone.is_none() {
                return action_error(
                    ty,
                    &action.args,
                    "provide modelAlignment, allowNsfwLocal, and/or instructionTone",
                );
            }
            {
                let mut cfg = state.config.write().await;
                let mut prefs = cfg.alignment_prefs();
                if let Some(a) = alignment {
                    prefs.model_alignment = a;
                }
                if let Some(n) = nsfw {
                    prefs.allow_nsfw_local = n;
                }
                if let Some(t) = tone {
                    prefs.instruction_tone = t;
                }
                cfg.apply_alignment(prefs);
            }
            let persisted = persist_prefs(state).await;
            let mut out = settings_value(state).await;
            if let Some(obj) = out.as_object_mut() {
                obj.insert("persisted".into(), json!(persisted));
            }
            action_ok(ty, &action.args, out)
        }
        "set_generate_backend" => {
            let raw = action
                .args
                .get("backend")
                .and_then(|b| b.as_str())
                .unwrap_or("");
            let backend = match crate::studio::normalize_backend(raw) {
                Ok(b) => b,
                Err(e) => return action_error(ty, &action.args, e),
            };
            {
                let mut cfg = state.config.write().await;
                cfg.studio.generate_backend = backend.clone();
            }
            let persisted = state.persist_secrets().await.is_ok();
            action_ok(
                ty,
                &action.args,
                json!({ "backend": backend, "persisted": persisted }),
            )
        }
        "set_automation_mode" => {
            let raw = action
                .args
                .get("mode")
                .or_else(|| action.args.get("automationMode"))
                .and_then(|m| m.as_str())
                .unwrap_or("");
            let mode = match crate::studio::normalize_mode(raw) {
                Ok(m) => m,
                Err(e) => return action_error(ty, &action.args, e),
            };
            {
                let mut cfg = state.config.write().await;
                cfg.studio.automation_mode = mode.clone();
            }
            let persisted = state.persist_secrets().await.is_ok();
            action_ok(
                ty,
                &action.args,
                json!({ "automationMode": mode, "persisted": persisted }),
            )
        }
        "gallery_delete" => {
            let id = action
                .args
                .get("id")
                .and_then(|i| i.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if id.is_empty() {
                return action_error(ty, &action.args, "missing id");
            }
            match state.gallery.delete(&id).await {
                Ok(true) => action_ok(ty, &action.args, json!({ "ok": true, "id": id })),
                Ok(false) => action_error(ty, &action.args, "not found"),
                Err(e) => action_error(ty, &action.args, e.to_string()),
            }
        }
        "gallery_download" => {
            let id = action
                .args
                .get("id")
                .and_then(|i| i.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if id.is_empty() {
                return action_error(ty, &action.args, "missing id");
            }
            match state.gallery.get(&id).await {
                Ok(Some(meta)) => {
                    let mut item = with_gallery_url(&meta);
                    if let Some(obj) = item.as_object_mut() {
                        obj.insert(
                            "note".into(),
                            json!("Client downloads this url. Bytes are not returned here."),
                        );
                    }
                    action_ok(ty, &action.args, item)
                }
                Ok(None) => action_error(ty, &action.args, "not found"),
                Err(e) => action_error(ty, &action.args, e.to_string()),
            }
        }
        "worker_start" => {
            let (container, unit) = {
                let cfg = state.config.read().await;
                (
                    cfg.worker_container.clone(),
                    cfg.worker_systemd_unit.clone(),
                )
            };
            match crate::worker_ctl::start(&container, &unit).await {
                Ok(runtime) => action_ok(
                    ty,
                    &action.args,
                    json!({ "ok": true, "runtime": runtime.to_json() }),
                ),
                Err(e) => action_error(ty, &action.args, e),
            }
        }
        "worker_stop" => {
            let (container, unit) = {
                let cfg = state.config.read().await;
                (
                    cfg.worker_container.clone(),
                    cfg.worker_systemd_unit.clone(),
                )
            };
            match crate::worker_ctl::stop(&container, &unit).await {
                Ok(runtime) => action_ok(
                    ty,
                    &action.args,
                    json!({ "ok": true, "runtime": runtime.to_json() }),
                ),
                Err(e) => action_error(ty, &action.args, e),
            }
        }
        "get_generation_meta" => {
            action_ok(ty, &action.args, generation_meta_value(state, false).await)
        }
        "recommend_generation_meta" => {
            action_ok(ty, &action.args, generation_meta_value(state, true).await)
        }
        "set_generation_meta" => {
            if let Some(msg) = reject_secret_fields(&action.args) {
                return action_error(ty, &action.args, msg);
            }
            let patch = crate::genmeta::patch_from_value(&action.args);
            let pin_weights = action
                .args
                .get("loraWeights")
                .or_else(|| action.args.get("lora_weights"))
                .and_then(|v| v.as_array());
            if !patch.any() && pin_weights.is_none() {
                return action_error(
                    ty,
                    &action.args,
                    "provide sampler, cfg, steps, clipSkip, negativePrompt, seed, size, quantity, enhance, or loraWeights",
                );
            }
            let mut settings = state.config.read().await.studio.generation.clone();
            if patch.any() {
                settings.apply_patch(&patch, "agent", true);
                write_generation(state, &settings).await;
            }
            if let Some(weights) = pin_weights {
                let mut cfg = state.config.write().await;
                for w in weights {
                    let name = w.get("name").and_then(|n| n.as_str()).unwrap_or("").trim();
                    let path = w.get("path").and_then(|p| p.as_str()).unwrap_or("").trim();
                    let scale = w.get("scale").and_then(|s| s.as_f64());
                    if name.is_empty() && path.is_empty() {
                        continue;
                    }
                    let mut card = json!({ "name": name, "path": path });
                    if let Some(s) = scale {
                        card["scale"] = json!(s);
                    }
                    let _ = crate::studio::pin_upsert(&mut cfg.studio, &card);
                }
                let _ = state.persist_secrets().await;
            }
            let pins = state.config.read().await.studio.pinned_loras.clone();
            action_ok(
                ty,
                &action.args,
                json!({ "settings": settings, "pinnedLoras": pins, "persisted": true }),
            )
        }
        "apply_gallery_artifact" => {
            let id = action
                .args
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(id) = id else {
                return action_error(ty, &action.args, "missing id");
            };
            let meta = match state.gallery.get(id).await {
                Ok(Some(m)) => m,
                Ok(None) => return action_error(ty, &action.args, "gallery artifact not found"),
                Err(e) => return action_error(ty, &action.args, e.to_string()),
            };
            let inventory = studio_inventory(state).await;
            let mut settings = state.config.read().await.studio.generation.clone();
            let mut studio = state.config.read().await.studio.clone();
            let out =
                crate::reproduce::apply_gallery_meta(&meta, &inventory, &mut settings, &mut studio);
            {
                let mut cfg = state.config.write().await;
                cfg.studio.generation = settings.clone();
                cfg.studio.pinned_loras = studio.pinned_loras.clone();
            }
            let _ = state.persist_secrets().await;
            if let Some(ck) = meta.checkpoint.as_ref().and_then(|c| c.path.as_deref()) {
                if inventory.installed.iter().any(|a| a.path == ck) {
                    if let Some(w) = state.worker.read().await.as_ref() {
                        let family = meta
                            .base_model
                            .as_deref()
                            .or_else(|| meta.checkpoint.as_ref().map(|c| c.name.as_str()));
                        let _ = w.set_active_base(ck, family).await;
                    }
                }
            }
            write_generation(state, &settings).await;
            action_ok(
                ty,
                &action.args,
                serde_json::to_value(&out).unwrap_or(json!({})),
            )
        }
        "apply_community_generation" => {
            let image: CommunityImage = match serde_json::from_value(action.args.clone()) {
                Ok(i) => i,
                Err(e) => {
                    return action_error(ty, &action.args, format!("invalid community image: {e}"));
                }
            };
            let inventory = studio_inventory(state).await;
            let mut settings = state.config.read().await.studio.generation.clone();
            let mut studio = state.config.read().await.studio.clone();
            let out = crate::reproduce::apply_community_image(
                &image,
                &inventory,
                &mut settings,
                &mut studio,
            );
            {
                let mut cfg = state.config.write().await;
                cfg.studio.generation = settings.clone();
                cfg.studio.pinned_loras = studio.pinned_loras.clone();
            }
            let _ = state.persist_secrets().await;
            if let Some(base) = crate::reproduce::installed_checkpoint_for_image(&image, &inventory)
            {
                if let Some(w) = state.worker.read().await.as_ref() {
                    let _ = w
                        .set_active_base(&base.path, image.checkpoint.as_deref())
                        .await;
                }
            }
            write_generation(state, &settings).await;
            action_ok(
                ty,
                &action.args,
                serde_json::to_value(&out).unwrap_or(json!({})),
            )
        }
        other => json!({
            "type": other,
            "status": "error",
            "args": action.args,
            "error": format!("unknown action type: {other}")
        }),
    }
}

async fn civitai_install_inner(
    state: &AppState,
    mut req: InstallCivitaiRequest,
) -> ApiResult<serde_json::Value> {
    let cfg = state.config.read().await;
    if !cfg.civitai_configured() {
        return Err(ApiError::Msg(
            "Civitai API key required — set it in Settings".into(),
        ));
    }
    drop(cfg);

    // Prefer client URL; otherwise resolve from versionId, or modelId's latest version.
    if req.download_url.trim().is_empty() && req.version_id.filter(|n| *n > 0).is_none() {
        let model_id = req.model_id.filter(|n| *n > 0).ok_or_else(|| {
            ApiError::Msg("downloadUrl, versionId, or modelId required to install".into())
        })?;
        let civ = state.civitai.read().await;
        let resolved = civ
            .resolve_model_download(model_id)
            .await
            .map_err(|e| ApiError::from_civitai_resolve(e, None, Some(model_id)))?;
        req.version_id = Some(resolved.version_id);
        req.download_url = resolved.download_url;
        if req.file_id.is_none() {
            req.file_id = resolved.file_id;
        }
        if req.base_model.is_none() {
            req.base_model = resolved.base_model;
        }
        if req.thumbnail_url.is_none() {
            req.thumbnail_url = resolved.thumbnail_url;
        }
    }
    if req.download_url.trim().is_empty() {
        let version_id = req
            .version_id
            .ok_or_else(|| ApiError::Msg("downloadUrl or versionId required to install".into()))?;
        let civ = state.civitai.read().await;
        let resolved = civ
            .resolve_version_download(version_id, req.file_id, req.file_hash.as_deref())
            .await
            .map_err(|e| ApiError::from_civitai_resolve(e, Some(version_id), req.model_id))?;
        req.download_url = resolved.download_url;
        if req.version_id.is_none() {
            req.version_id = Some(resolved.version_id);
        }
        if req.file_id.is_none() {
            req.file_id = resolved.file_id;
        }
        if req.base_model.is_none() {
            req.base_model = resolved.base_model;
        }
        if req.model_id.is_none() {
            req.model_id = resolved.model_id;
        }
        if req.thumbnail_url.is_none() {
            req.thumbnail_url = resolved.thumbnail_url;
        }
    }
    // Backfill modelId / thumbnail from version when client had a URL but omitted them.
    if req.model_id.is_none() || req.thumbnail_url.is_none() {
        if let Some(version_id) = req.version_id {
            let civ = state.civitai.read().await;
            if let Ok(resolved) = civ
                .resolve_version_download(version_id, req.file_id, req.file_hash.as_deref())
                .await
            {
                if req.model_id.is_none() {
                    req.model_id = resolved.model_id;
                }
                if req.base_model.is_none() {
                    req.base_model = resolved.base_model;
                }
                if req.thumbnail_url.is_none() {
                    req.thumbnail_url = resolved.thumbnail_url;
                }
            }
        }
    }
    if !civitai_download_url_ok(&req.download_url) {
        return Err(ApiError::Msg(
            "downloadUrl must be an http(s) civitai.com URL".into(),
        ));
    }
    let worker = state.worker.read().await;
    let client = worker.as_ref().ok_or(ApiError::NoWorker)?;

    // Reject duplicate dest: already on disk, or an active job targeting the same path.
    {
        let jobs_v = client.list_install_jobs().await.unwrap_or(Value::Null);
        if let Some(arr) = jobs_v.get("data").and_then(|x| x.as_array()) {
            for j in arr {
                let st = j.get("status").and_then(|x| x.as_str()).unwrap_or("");
                let dp = j
                    .get("destPath")
                    .or_else(|| j.get("path"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("");
                if dp == req.dest_path && matches!(st, "queued" | "downloading") {
                    return Err(ApiError::Msg(format!(
                        "already downloading to {dp} — wait or cancel the existing job"
                    )));
                }
            }
        }
        let mut on_disk = client.list_loras().await.unwrap_or_default();
        on_disk.extend(client.list_checkpoints().await.unwrap_or_default());
        if on_disk.iter().any(|a| a.path == req.dest_path) {
            return Err(ApiError::Msg(format!(
                "already installed at {} — delete it first",
                req.dest_path
            )));
        }
    }

    let auth = {
        let cfg = state.config.read().await;
        cfg.civitai_api_key.clone()
    };
    let url = req.download_url.clone();
    let meta = crate::worker::InstallMeta {
        name: req.name.clone(),
        base_model: req.base_model.clone(),
        version_id: req.version_id,
        model_id: req.model_id,
        model_type: req.model_type.clone(),
        thumbnail_url: req.thumbnail_url.clone(),
    };
    let queued = client
        .enqueue_install("civitai", &url, &req.dest_path, Some(&auth), Some(&meta))
        .await
        .map_err(ApiError::from)?;
    let job = queued.get("job").cloned().unwrap_or(Value::Null);
    let job_id = queued
        .get("jobId")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let status = queued
        .get("status")
        .and_then(|x| x.as_str())
        .unwrap_or("queued");
    Ok(json!({
        "ok": true,
        "queued": true,
        "jobId": job_id,
        "status": status,
        "job": job,
        "destPath": req.dest_path,
        "name": req.name,
        "baseModel": req.base_model,
        "versionId": req.version_id,
        "modelId": req.model_id,
        "fileId": req.file_id,
        "modelType": req.model_type,
    }))
}

#[derive(Clone, Default)]
struct Phase {
    tx: Option<mpsc::Sender<String>>,
}

impl Phase {
    fn emit(&self, status: &str) {
        let Some(tx) = &self.tx else {
            return;
        };
        let line = json!({ "type": "status", "status": status }).to_string();
        let _ = tx.try_send(line);
    }
}

fn phase_for_action(ty: &str) -> Option<&'static str> {
    match ty {
        "generate_image" | "generate_video" | "run_session" => Some("Generating"),
        "install_asset" => Some("Downloading"),
        "search_civitai"
        | "civitai_images"
        | "suggest_ideas"
        | "list_loras"
        | "list_checkpoints"
        | "list_installed"
        | "list_styles"
        | "list_models"
        | "list_favorites"
        | "list_pins"
        | "list_install_jobs"
        | "gallery_list"
        | "gallery_get"
        | "get_settings"
        | "get_route_defaults"
        | "worker_status"
        | "get_base_model"
        | "apply_style"
        | "get_generation_meta"
        | "recommend_generation_meta" => Some("Searching"),
        _ => None,
    }
}

const GENERATE_STREAM_HEARTBEAT: std::time::Duration = std::time::Duration::from_secs(15);

fn action_keeps_stream_alive(ty: &str) -> bool {
    matches!(
        ty,
        "generate_image" | "generate_video" | "run_session" | "install_asset"
    )
}

struct ActionRun {
    loras: Vec<LoraIn>,
    image_model: Option<String>,
    video_model: Option<String>,
    backend: Option<String>,
    phase: Phase,
}

impl ActionRun {
    async fn exec(&mut self, state: &AppState, action: &PlannedAction) -> Value {
        if let Some(label) = phase_for_action(&action.action_type) {
            self.phase.emit(label);
        }
        if action_keeps_stream_alive(&action.action_type) {
            return self.exec_keepalive(state, action).await;
        }
        let v = execute_chat_action(
            state,
            action,
            &self.loras,
            self.image_model.as_deref(),
            self.video_model.as_deref(),
            self.backend.as_deref(),
        )
        .await;
        self.absorb(action, &v);
        v
    }

    async fn exec_keepalive(&mut self, state: &AppState, action: &PlannedAction) -> Value {
        let loras = self.loras.clone();
        let image_model = self.image_model.clone();
        let video_model = self.video_model.clone();
        let backend = self.backend.clone();
        let mut fut = std::pin::pin!(execute_chat_action(
            state,
            action,
            &loras,
            image_model.as_deref(),
            video_model.as_deref(),
            backend.as_deref(),
        ));
        loop {
            tokio::select! {
                v = &mut fut => {
                    self.absorb(action, &v);
                    return v;
                }
                _ = tokio::time::sleep(GENERATE_STREAM_HEARTBEAT) => {
                    if let Some(label) = phase_for_action(&action.action_type) {
                        self.phase.emit(label);
                    }
                }
            }
        }
    }

    fn absorb(&mut self, action: &PlannedAction, v: &Value) {
        if v.get("status").and_then(|s| s.as_str()) != Some("executed") {
            return;
        }
        let ty = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let Some(res) = v.get("result") else {
            return;
        };
        match ty {
            "set_chat_models" => {
                // The result is the full settings snapshot. Copy a model only
                // when this action pinned it, so a chat pin does not replace
                // the router-resolved image id with stored Auto.
                if action_arg_present(&action.args, "imageModel") {
                    if let Some(m) = res.get("imageModel").and_then(|m| m.as_str()) {
                        if !m.is_empty() {
                            self.image_model = Some(m.to_string());
                        }
                    }
                }
                if action_arg_present(&action.args, "videoModel") {
                    let video = res.get("videoModel").and_then(|m| m.as_str()).or_else(|| {
                        res.get("studio")
                            .and_then(|s| s.get("videoModel"))
                            .and_then(|m| m.as_str())
                    });
                    if let Some(m) = video {
                        if !m.is_empty() {
                            self.video_model = Some(m.to_string());
                        }
                    }
                }
            }
            "set_generate_backend" => {
                if let Some(b) = res.get("backend").and_then(|b| b.as_str()) {
                    self.backend = Some(if b == "local" {
                        "local".into()
                    } else {
                        "cloud".into()
                    });
                }
            }
            "pin_lora" | "unpin_lora" => {
                if let Some(arr) = res.get("pinnedLoras").and_then(|a| a.as_array()) {
                    self.loras = arr.iter().filter_map(lora_from_pin_value).collect();
                }
            }
            _ => {}
        }
    }
}

fn action_arg_present(args: &Value, key: &str) -> bool {
    args.get(key)
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty())
}

fn lora_from_pin_value(v: &Value) -> Option<LoraIn> {
    if !crate::studio::is_pinnable(v) {
        return None;
    }
    let name = v.get("name").and_then(|n| n.as_str()).unwrap_or("").trim();
    if name.is_empty() {
        return None;
    }
    Some(LoraIn {
        name: name.to_string(),
        scale: v.get("scale").and_then(|s| s.as_f64()).unwrap_or(1.0) as f32,
        path: v.get("path").and_then(|p| p.as_str()).map(str::to_string),
        base_model: v
            .get("baseModel")
            .and_then(|b| b.as_str())
            .map(str::to_string),
        version_id: v.get("versionId").and_then(|x| json_i64(Some(x))),
        model_id: v
            .get("modelId")
            .and_then(|x| json_i64(Some(x)))
            .or_else(|| v.get("id").and_then(|x| json_i64(Some(x)))),
        trigger_word: v
            .get("triggerWord")
            .and_then(|t| t.as_str())
            .map(str::to_string),
        subject: v
            .get("subject")
            .and_then(|t| t.as_str())
            .map(str::to_string),
        kind: v
            .get("kind")
            .or_else(|| v.get("modelType"))
            .and_then(|t| t.as_str())
            .map(str::to_string),
    })
}

const QUERY_INSTRUCTION: &[&str] = &[
    "a",
    "an",
    "the",
    "please",
    "me",
    "my",
    "of",
    "to",
    "and",
    "or",
    "with",
    "for",
    "on",
    "in",
    "at",
    "it",
    "this",
    "that",
    "image",
    "images",
    "picture",
    "pictures",
    "photo",
    "photos",
    "pic",
    "are",
    "you",
    "your",
    "able",
    "can",
    "could",
    "would",
    "should",
    "make",
    "makes",
    "making",
    "create",
    "creating",
    "generate",
    "generating",
    "draw",
    "drawing",
    "paint",
    "render",
    "want",
    "need",
    "help",
    "do",
    "does",
    "did",
    "is",
    "am",
    "be",
    "was",
    "were",
    "i",
    "im",
    "we",
    "our",
    "us",
    "just",
    "like",
    "some",
    "any",
    "what",
    "how",
    "which",
    "who",
    "when",
    "where",
    "why",
    "will",
    "let",
    "lets",
    "show",
    "give",
    "get",
    "got",
    "using",
    "use",
    "used",
    "via",
    "from",
    "into",
    "about",
    "character",
    "characters",
    "style",
    "reference",
    "lora",
    "loras",
    "checkpoint",
    "checkpoints",
    "model",
    "models",
    "asset",
    "assets",
    "base",
    "please",
    "look",
    "looking",
    "see",
    "standing",
    "sitting",
    "walking",
    "holding",
    "wearing",
    "wear",
    "wears",
    "worn",
    "dressed",
    "an",
    "by",
    "as",
    "if",
    "but",
    "so",
    "not",
    "no",
    "yes",
    "now",
    "then",
    "here",
    "there",
    "also",
    "really",
    "very",
    "prompt",
    "art",
    "artwork",
    "illustration",
];

/// Clothing, lighting, and scene filler. Dropped unless they are the only name.
const QUERY_SCENE: &[&str] = &[
    "dress",
    "dresses",
    "shirt",
    "skirt",
    "pants",
    "jeans",
    "jacket",
    "coat",
    "hat",
    "shoes",
    "boots",
    "outfit",
    "outfits",
    "clothing",
    "clothes",
    "hoodie",
    "gown",
    "armor",
    "armour",
    "cape",
    "cloak",
    "lingerie",
    "bikini",
    "stockings",
    "gloves",
    "uniform",
    "costume",
    "heels",
    "socks",
    "shorts",
    "sweater",
    "blouse",
    "suit",
    "scarf",
    "helmet",
    "crown",
    "necklace",
    "lighting",
    "light",
    "lights",
    "neon",
    "cinematic",
    "shadow",
    "shadows",
    "moonlight",
    "sunlight",
    "lamp",
    "lamps",
    "glow",
    "glowing",
    "dark",
    "night",
    "bright",
    "dim",
    "bokeh",
    "sunset",
    "sunrise",
    "dawn",
    "dusk",
    "spotlight",
    "emerald",
    "crimson",
    "scarlet",
    "pink",
    "red",
    "blue",
    "black",
    "white",
    "gold",
    "golden",
    "silver",
    "purple",
    "violet",
    "green",
    "yellow",
    "orange",
    "teal",
    "cyan",
    "ivory",
    "nude",
    "background",
    "foreground",
];

const QUERY_COLOR: &[&str] = &[
    "emerald", "crimson", "scarlet", "pink", "red", "blue", "black", "white", "gold", "golden",
    "silver", "purple", "violet", "green", "yellow", "orange", "teal", "cyan", "ivory", "nude",
];

fn query_key(word: &str) -> String {
    word.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

fn query_display(word: &str) -> &str {
    word.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != '\'')
}

fn query_listed(key: &str, list: &[&str]) -> bool {
    list.contains(&key)
}

struct QueryTok {
    display: String,
    key: String,
    cap: bool,
}

fn query_tokens(message: &str) -> Vec<QueryTok> {
    message
        .split_whitespace()
        .filter_map(|raw| {
            let key = query_key(raw);
            if key.is_empty() {
                return None;
            }
            let cap = raw
                .chars()
                .find(|c| c.is_alphabetic())
                .is_some_and(|c| c.is_uppercase());
            let display = query_display(raw);
            if display.is_empty() {
                return None;
            }
            Some(QueryTok {
                display: display.to_string(),
                key,
                cap,
            })
        })
        .collect()
}

fn finish_query(words: &[String]) -> String {
    words.join(" ").chars().take(80).collect()
}

/// Civitai query is the subject (character or asset name, 2–6 words), not the prompt.
/// Proper nouns win. Question words, scene prose, clothing, and lighting do not.
fn subject_query(message: &str) -> String {
    let raw = message.trim();
    if raw.is_empty() {
        return String::new();
    }
    let tokens = query_tokens(raw);
    let mut spans: Vec<(Vec<String>, bool)> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut scene_only = true;
    let flush =
        |spans: &mut Vec<(Vec<String>, bool)>, cur: &mut Vec<String>, scene_only: &mut bool| {
            if !cur.is_empty() {
                spans.push((std::mem::take(cur), *scene_only));
                *scene_only = true;
            }
        };
    let mut i = 0;
    while i < tokens.len() {
        let tok = &tokens[i];
        let instruction = query_listed(&tok.key, QUERY_INSTRUCTION);
        let scene = query_listed(&tok.key, QUERY_SCENE);
        let color = query_listed(&tok.key, QUERY_COLOR);
        if color && i + 1 < tokens.len() {
            let nxt = &tokens[i + 1];
            if nxt.key.chars().count() >= 4
                && !query_listed(&nxt.key, QUERY_INSTRUCTION)
                && !query_listed(&nxt.key, QUERY_SCENE)
            {
                flush(&mut spans, &mut cur, &mut scene_only);
                spans.push((vec![tok.display.clone(), nxt.display.clone()], false));
                i += 2;
                continue;
            }
        }
        if tok.cap && !instruction && cur.len() < 6 {
            if !scene {
                scene_only = false;
            }
            cur.push(tok.display.clone());
        } else if !cur.is_empty() && !tok.cap && !instruction && !scene && cur.len() < 6 {
            scene_only = false;
            cur.push(tok.display.clone());
        } else {
            flush(&mut spans, &mut cur, &mut scene_only);
        }
        i += 1;
    }
    flush(&mut spans, &mut cur, &mut scene_only);
    let named: Vec<&(Vec<String>, bool)> = spans.iter().filter(|(_, scene)| !scene).collect();
    let pool: Vec<&(Vec<String>, bool)> = if named.is_empty() {
        spans.iter().collect()
    } else {
        named
    };
    if let Some((words, _)) = pool.iter().max_by_key(|(words, _)| words.len()) {
        if !words.is_empty() {
            return finish_query(words);
        }
    }
    let strict: Vec<String> = tokens
        .iter()
        .filter(|t| !query_listed(&t.key, QUERY_INSTRUCTION) && !query_listed(&t.key, QUERY_SCENE))
        .take(6)
        .map(|t| t.display.clone())
        .collect();
    if !strict.is_empty() {
        return finish_query(&strict);
    }
    let loose: Vec<String> = tokens
        .iter()
        .filter(|t| !query_listed(&t.key, QUERY_INSTRUCTION))
        .take(4)
        .map(|t| t.display.clone())
        .collect();
    finish_query(&loose)
}

fn sentence_is_tool_noise(sentence: &str) -> bool {
    let lower = sentence.to_ascii_lowercase();
    lower.contains("freya route")
        || lower.contains("search_civitai")
        || lower.contains("civitai_images")
        || lower.contains("generate_image")
        || lower.contains("generate_video")
        || lower.contains("run_session")
        || lower.contains("install_asset")
}

fn tool_noise_line(line: &str) -> bool {
    let lower = line.trim().to_ascii_lowercase();
    if lower.starts_with("proposed:") {
        return true;
    }
    if let Some((head, _)) = lower.split_once(" failed:") {
        return head.contains('_') && head.chars().all(|c| c.is_ascii_lowercase() || c == '_');
    }
    false
}

fn scrub_sentences(line: &str) -> String {
    let mut out = String::new();
    let mut start = 0usize;
    for (i, ch) in line.char_indices() {
        if ch == '.' || ch == '!' || ch == '?' {
            let sentence = line[start..=i].trim();
            if !sentence.is_empty() && !sentence_is_tool_noise(sentence) {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(sentence);
            }
            start = i + ch.len_utf8();
        }
    }
    let tail = line[start..].trim();
    if !tail.is_empty() && !sentence_is_tool_noise(tail) {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tail);
    }
    out
}

/// Drop tool-call lines and route-machinery sentences from the visible reply.
fn scrub_tool_noise(reply: &str) -> String {
    reply
        .split('\n')
        .filter(|line| !tool_noise_line(line))
        .map(scrub_sentences)
        .filter(|line| !line.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn suggestion_names(cards: &[Value], limit: usize) -> Vec<String> {
    let mut names = Vec::new();
    let push = |names: &mut Vec<String>, card: &Value| {
        if names.len() >= limit {
            return;
        }
        let Some(name) = card.get("name").and_then(|n| n.as_str()).map(str::trim) else {
            return;
        };
        if name.is_empty() || names.iter().any(|n| n.eq_ignore_ascii_case(name)) {
            return;
        }
        names.push(name.to_string());
    };
    for card in cards.iter().filter(|c| {
        c.get("installed").and_then(|v| v.as_bool()) == Some(true)
            || c.get("path")
                .and_then(|p| p.as_str())
                .is_some_and(|p| !p.is_empty())
    }) {
        push(&mut names, card);
    }
    for card in cards {
        push(&mut names, card);
    }
    names
}

fn asset_path_stem(value: &str) -> String {
    let s = value.trim();
    let base = s.rsplit('/').next().unwrap_or(s);
    base.strip_suffix(".safetensors")
        .unwrap_or(base)
        .to_lowercase()
}

fn pinned_lora_matches_card(card: &Value, pinned: &[LoraIn]) -> bool {
    let name = card
        .get("name")
        .and_then(|n| n.as_str())
        .unwrap_or("")
        .to_lowercase();
    if name.is_empty() {
        return false;
    }
    pinned.iter().any(|p| {
        let pn = p.name.to_lowercase();
        if name.contains(&pn) || pn.contains(&name) {
            return true;
        }
        if let Some(ref path) = p.path {
            let stem = asset_path_stem(path);
            !stem.is_empty() && (name.contains(&stem) || stem.contains(&name))
        } else {
            false
        }
    })
}

fn active_base_matches_card(card: &Value, active_base: &str) -> bool {
    let base_key = asset_path_stem(active_base);
    if base_key.is_empty() || base_key == "none" {
        return false;
    }
    for key in ["path", "model", "name"] {
        if let Some(raw) = card.get(key).and_then(|v| v.as_str()) {
            let stem = asset_path_stem(raw);
            if !stem.is_empty() && (stem.contains(&base_key) || base_key.contains(&stem)) {
                return true;
            }
        }
    }
    false
}

/// Skip the Agent-tab hint when the user already pinned the suggested LoRA and selected the matching base.
fn lookup_hint_redundant(cards: &[Value], pinned: &[LoraIn], active_base: &str) -> bool {
    if pinned.is_empty() {
        return false;
    }
    if !cards.iter().any(|c| pinned_lora_matches_card(c, pinned)) {
        return false;
    }
    let ckpt_cards: Vec<&Value> = cards
        .iter()
        .filter(|c| {
            matches!(
                c.get("type").and_then(|t| t.as_str()),
                Some("Checkpoint" | "checkpoint")
            )
        })
        .collect();
    if ckpt_cards.is_empty() {
        return !active_base.is_empty() && active_base != "none";
    }
    ckpt_cards
        .iter()
        .any(|c| active_base_matches_card(c, active_base))
}

/// Announce a subject lookup only when that lookup ran, or a pin was pinned or proposed.
fn should_note_subject_lookup(ran_lookup: bool, auto_pinned: bool, proposed_pin: bool) -> bool {
    ran_lookup || auto_pinned || proposed_pin
}

/// Vague first turn: name a couple of matches and explain pin. A clear render only notes the Agent tab.
/// `auto_pinned` = already pinned this turn. `proposed_pin` = Plan proposed pin (not pinned yet).
fn note_subject_lookup(
    reply: &str,
    modality: &str,
    cards: &[Value],
    pinned: &[LoraIn],
    active_base: &str,
    auto_pinned: Option<&str>,
    proposed_pin: Option<&str>,
) -> String {
    let names = suggestion_names(cards, 2);
    let reply = reply.trim();
    if let Some(pinned_name) = auto_pinned.map(str::trim).filter(|s| !s.is_empty()) {
        let others: Vec<&str> = names
            .iter()
            .map(String::as_str)
            .filter(|n| !n.eq_ignore_ascii_case(pinned_name))
            .collect();
        let notice = if others.is_empty() {
            format!("Pinned {pinned_name} (close match).")
        } else {
            format!(
                "Pinned {pinned_name} (close match). Other matches stay on Workspace if you want to override ({}).",
                others.join(", ")
            )
        };
        if reply.is_empty() {
            return notice;
        }
        if reply.to_lowercase().contains("pinned") {
            return reply.to_string();
        }
        return format!("{reply}\n\n{notice}");
    }
    if let Some(proposed_name) = proposed_pin.map(str::trim).filter(|s| !s.is_empty()) {
        let others: Vec<&str> = names
            .iter()
            .map(String::as_str)
            .filter(|n| !n.eq_ignore_ascii_case(proposed_name))
            .collect();
        let notice = if others.is_empty() {
            format!("Close match: {proposed_name}. Confirm to pin it.")
        } else {
            format!(
                "Close match: {proposed_name} — confirm to pin. Other matches stay on Workspace if you want to override ({}).",
                others.join(", ")
            )
        };
        if reply.is_empty() {
            return notice;
        }
        return format!("{reply}\n\n{notice}");
    }
    if modality == "chat" {
        if reply.to_lowercase().contains("pin")
            && reply.to_lowercase().contains("base")
            && reply.to_lowercase().contains("lora")
        {
            return reply.to_string();
        }
        let lead = if names.is_empty() {
            "I looked for a matching LoRA and base.".to_string()
        } else if names.len() == 1 {
            format!("A match: {}.", names[0])
        } else {
            format!("A couple of matches: {} and {}.", names[0], names[1])
        };
        let pin = " Pin one on the Agent tab to use it. That installs the LoRA if it is not on the worker, then pins it. The first pin locks the matching base; later pins stay mixable.";
        if reply.is_empty() {
            format!("{lead}{pin}")
        } else {
            format!("{reply}\n\n{lead}{pin}")
        }
    } else if names.is_empty()
        || reply.to_lowercase().contains("agent tab")
        || lookup_hint_redundant(cards, pinned, active_base)
    {
        reply.to_string()
    } else {
        format!(
            "{reply}\n\nMatching assets are on the Agent tab ({}) if you want to pin a LoRA or switch the base.",
            names.join(", ")
        )
    }
}

/// First prompt: installed-first Civitai lookup, one call per agent search type. Does not pin or install.
async fn run_initial_subject_lookup(state: &AppState, message: &str) -> Vec<Value> {
    let query = subject_query(message);
    if query.chars().count() < 2 {
        return Vec::new();
    }
    let configured = state.civitai.read().await.configured();
    if !configured {
        return vec![json!({
            "type": "search_civitai",
            "status": "error",
            "args": { "query": query, "type": "LORA" },
            "error": "Civitai API key not configured"
        })];
    }
    let mut joins = Vec::new();
    for ty in crate::civitai::AGENT_SEARCH_TYPES {
        let state = state.clone();
        let query = query.clone();
        let limit: u32 = if *ty == "LORA" || *ty == "Checkpoint" {
            4
        } else {
            2
        };
        joins.push(tokio::spawn(async move {
            let args = json!({ "query": query, "type": ty, "limit": limit });
            match typed_civitai_lookup(&state, &query, ty, limit).await {
                Ok(result) => json!({
                    "type": "search_civitai",
                    "status": "executed",
                    "args": args,
                    "result": result
                }),
                Err(e) => json!({
                    "type": "search_civitai",
                    "status": "error",
                    "args": args,
                    "error": e
                }),
            }
        }));
    }
    let mut out = Vec::new();
    for join in joins {
        match join.await {
            Ok(v) => out.push(v),
            Err(e) => out.push(json!({
                "type": "search_civitai",
                "status": "error",
                "error": e.to_string()
            })),
        }
    }
    out
}

pub async fn chat(State(state): State<AppState>, Json(req): Json<ChatRequest>) -> Response {
    if !req.stream {
        return match chat_run(state, req, Phase::default()).await {
            Ok(v) => Json(v).into_response(),
            Err(e) => e.into_response(),
        };
    }
    let (tx, rx) = mpsc::channel(32);
    let phase = Phase {
        tx: Some(tx.clone()),
    };
    phase.emit("Thinking");
    let user = crate::users::CURRENT_USER.try_with(|u| u.clone()).ok();
    tokio::spawn(async move {
        let run = chat_run(state, req, phase);
        let result = match user {
            Some(user) => crate::users::CURRENT_USER.scope(user, run).await,
            None => run.await,
        };
        let line = match result {
            Ok(v) => json!({ "type": "result", "data": v }).to_string(),
            Err(e) => json!({ "type": "error", "error": api_err_msg(e) }).to_string(),
        };
        let _ = tx.send(line).await;
    });
    let body = Body::from_stream(stream::unfold(rx, |mut rx| async move {
        let line = rx.recv().await?;
        Some((Ok::<String, Infallible>(format!("{line}\n")), rx))
    }));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(body)
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

/// Still-image fast path. Open interviews stay on the converse planner, matching
/// the motion branch's `keep_interview` guard.
fn selects_still_generation(
    confirm: bool,
    keep_interview: bool,
    media_ask: crate::router::DirectMedia,
    route_still: bool,
    chat_not_media: bool,
    heuristic_generate: bool,
    flow: crate::draft::Flow,
) -> bool {
    !confirm
        && !keep_interview
        && (matches!(
            media_ask,
            crate::router::DirectMedia::Picture | crate::router::DirectMedia::Series
        ) || (route_still
            && !chat_not_media
            && (heuristic_generate
                || flow == crate::draft::Flow::Generate
                || flow == crate::draft::Flow::Iterate)))
}

async fn chat_run(
    state: AppState,
    mut req: ChatRequest,
    phase: Phase,
) -> ApiResult<serde_json::Value> {
    phase.emit("Thinking");
    req.loras = session_lora_pins(std::mem::take(&mut req.loras));
    hydrate_pin_hints(&mut req.loras, req.session.as_ref());
    let mode = req
        .automation_mode
        .as_deref()
        .unwrap_or("auto")
        .to_lowercase();
    let mode = match mode.as_str() {
        "plan" | "auto" | "yolo" => mode,
        _ => "auto".into(),
    };

    let mut hist_blob = if req.messages.is_empty() {
        String::new()
    } else {
        // Wider window so long interviews keep the opening theme (not only recent meta talk).
        req.messages
            .iter()
            .rev()
            .take(24)
            .rev()
            .map(|m| format!("{}: {}", m.role, m.content))
            .collect::<Vec<_>>()
            .join("\n")
    };
    if let Some(ctx) = req
        .tool_context
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let ctx: String = ctx.chars().take(2000).collect();
        hist_blob = if hist_blob.is_empty() {
            format!("--- prior tools ---\n{ctx}")
        } else {
            format!("{hist_blob}\n\n--- prior tools ---\n{ctx}")
        };
    }
    let prior_messages = req.messages.iter().any(|m| {
        let role = m.role.trim();
        if role.eq_ignore_ascii_case("assistant") {
            return true;
        }
        role.eq_ignore_ascii_case("user") && m.content.trim() != req.message.trim()
    });
    let initial_turn = !req.confirm && !prior_messages;

    let media_ask = crate::router::direct_media_ask(&req.message);

    // Freya-owned light router (legacy modality alignment: chat / picture / gif / video).
    let route_system = load_instruction_raw(&state, "route").await;
    let (privacy, alignment, auto_fallbacks, router_cfg) = {
        let or = state.openrouter.read().await;
        (
            or.privacy().clone(),
            or.alignment().clone(),
            or.auto_fallbacks().clone(),
            or.configured_router_model().to_string(),
        )
    };
    let route = {
        let or = state.openrouter.read().await;
        crate::router::classify_prefs(
            &or,
            &route_system,
            &req.message,
            &hist_blob,
            &router_cfg,
            &privacy,
            &alignment,
            &auto_fallbacks,
        )
        .await
    };

    let resolved_agent = crate::router::resolve_agent_model_prefs(
        req.model.as_deref(),
        &route,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    let (configured_image, configured_router) = {
        let or = state.openrouter.read().await;
        (
            or.configured_image_model().to_string(),
            or.configured_router_model().to_string(),
        )
    };
    let resolved_router = crate::router::resolve_router_model_prefs(
        &configured_router,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    let resolved_image = crate::router::resolve_image_model_choice_prefs(
        req.image_model.as_deref(),
        &route,
        &configured_image,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    let video_default = crate::router::resolve_auto_fallback(
        crate::router::AutoFallbackKind::Video,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    let stored_video = {
        let cfg = state.config.read().await;
        let v = cfg.studio.video_model.trim().to_string();
        if v.is_empty() {
            None
        } else {
            Some(v)
        }
    };
    let video_pin = req
        .video_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or(stored_video);
    let resolved_video = crate::router::resolve_video_model_choice_prefs(
        video_pin.as_deref(),
        &route,
        &video_default,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );

    // Session generate draft (interview / direct / iterate).
    let session_draft_value = req.session.as_ref().and_then(|s| s.get("draft"));
    let mut draft = crate::draft::GenerateDraft::from_value(session_draft_value);
    let answered_topic_now = req
        .answered_topic
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let conflict_pending = draft
        .interview
        .pending
        .iter()
        .any(|t| t.eq_ignore_ascii_case("pin-conflict"))
        || answered_topic_now == "pin-conflict";
    let choice_pending = draft
        .interview
        .pending
        .iter()
        .any(|t| t.eq_ignore_ascii_case("subject-choice"))
        || answered_topic_now == "subject-choice";
    let waiver_note = draft.interview.notes.clone().unwrap_or_default();
    let waiver_pin = pin_hints(&req.loras)
        .iter()
        .find_map(crate::draft::pin_character_subject)
        .unwrap_or_default();
    let mut pin_waived = waiver_note.contains(&format!(
        "pin-waived:{}|{}",
        waiver_pin,
        draft.prompt.trim()
    ));
    // Soft-recover when the client lost draft persistence: seed prompt from session goal.
    if draft.prompt.trim().is_empty() {
        if let Some(goal) = req
            .session
            .as_ref()
            .and_then(|s| s.get("goal"))
            .and_then(|g| g.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !crate::draft::looks_like_asset_tool_intent(goal)
                && !crate::router::message_is_chat_not_media(goal)
            {
                draft.prompt = goal.to_string();
            }
        }
    }
    let inbound_draft = draft.clone();
    // Capture before apply_message — Iterate must not flip idle→ready and defeat this gate.
    let bare_ack_after_image = crate::draft::bare_ack_suppresses_generate(&draft, &req.message);
    let mut flow = crate::draft::classify(&req.message, &draft);
    let plan_mode = mode == "plan";
    let yolo_mode = mode == "yolo";
    let estimate_ok = plan_mode
        || yolo_mode
        || req.force_generate
        || crate::draft::wants_generate_anyway(&req.message)
        || req
            .estimate_level
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("balanced"));
    if flow == crate::draft::Flow::Interview && !plan_mode {
        if estimate_ok {
            flow = if draft.has_prior_generate() {
                crate::draft::Flow::Iterate
            } else {
                crate::draft::Flow::Generate
            };
        }
    } else if flow == crate::draft::Flow::Interview {
        let hints = pin_hints(&req.loras);
        if crate::draft::pinned_character_pose_turn(
            &crate::draft::strip_agent_wrappers(&req.message),
            &hints,
        ) {
            flow = if draft.has_prior_generate() {
                crate::draft::Flow::Iterate
            } else {
                crate::draft::Flow::Generate
            };
        }
    }
    let mut converse_draft_patch: Option<Value> = None;
    let mut converse_questions: Option<Value> = None;

    let mut draft_applied = false;

    // When heuristics force a media fast-path, treat as generate (or iterate on reuse).
    // Pin / install / unpin tool turns must stay on the converse path (not generate).
    let heuristic_generate = !req.confirm
        && !crate::draft::looks_like_asset_tool_intent(&req.message)
        && (!crate::draft::looks_like_open_media_request(&req.message)
            || crate::draft::wants_generate_anyway(&req.message))
        && (route.modality.is_motion()
            || matches!(
                media_ask,
                crate::router::DirectMedia::Gif
                    | crate::router::DirectMedia::Video
                    | crate::router::DirectMedia::Picture
                    | crate::router::DirectMedia::Series
            )
            || (route.modality.is_still_image()
                && !crate::router::message_is_chat_not_media(&req.message)
                && (crate::draft::ready_syntax(&req.message)
                    || crate::draft::looks_like_scene_brief(&req.message)
                    || media_ask != crate::router::DirectMedia::None))
            || crate::genmeta::wants_reuse(&req.message)
            || crate::draft::wants_generate_anyway(&req.message));

    // Help-me / open requests stay in interview even when the wording also
    // matches a still or motion ask ("help me make a picture").
    let keep_interview = plan_mode
        && flow == crate::draft::Flow::Interview
        && !crate::draft::wants_generate_anyway(&req.message);
    let heuristic_generate = heuristic_generate && !keep_interview && (plan_mode || estimate_ok);

    if heuristic_generate {
        flow = if draft.has_prior_generate() && crate::draft::looks_like_delta(&req.message) {
            crate::draft::Flow::Iterate
        } else {
            crate::draft::Flow::Generate
        };
    }
    let heuristic_flow = flow;

    let (mut reply, mut planned) = if req.confirm && !req.actions.is_empty() {
        (
            "Running the confirmed actions.".to_string(),
            req.actions
                .iter()
                .map(|a| PlannedAction {
                    action_type: a.action_type.clone(),
                    args: a.args.clone(),
                })
                .collect::<Vec<_>>(),
        )
    } else if estimate_ok
        && !req.confirm
        && !keep_interview
        && !crate::draft::looks_like_open_media_request(&req.message)
        && (route.modality.is_motion()
            || matches!(
                media_ask,
                crate::router::DirectMedia::Gif | crate::router::DirectMedia::Video
            ))
    {
        // Execute gif/video via OpenRouter, or the local worker when backend=local.
        let modality = if route.modality.is_motion() {
            route.modality.as_str()
        } else if matches!(media_ask, crate::router::DirectMedia::Gif) {
            "gif"
        } else {
            "video"
        };
        draft.modality = modality.to_string();
        draft = crate::draft::apply_message(&draft, &req.message, flow);
        draft_applied = true;
        if let Some(e) = crate::draft::enhance_for_ready_message(&req.message) {
            draft.enhance = Some(e.into());
        }
        let prompt = if draft.prompt.trim().is_empty() {
            req.message.clone()
        } else {
            draft.prompt.clone()
        };
        let mut args = json!({
            "prompt": prompt,
            "modality": modality,
        });
        stamp_gen_args(&mut args, &req.message);
        let reply = if mode == "plan" {
            format!("Ready to generate {modality} — press Generate to run it.")
        } else {
            format!(
                "Generating {} — {}",
                modality,
                route.motion_backend_hint().unwrap_or(if modality == "gif" {
                    "local-gif"
                } else {
                    "openrouter-video"
                })
            )
        };
        (
            reply,
            vec![PlannedAction {
                action_type: "generate_video".into(),
                args,
            }],
        )
    } else if estimate_ok
        && selects_still_generation(
            req.confirm,
            keep_interview,
            media_ask,
            route.modality.is_still_image(),
            crate::router::message_is_chat_not_media(&req.message),
            heuristic_generate,
            flow,
        )
    {
        draft = crate::draft::apply_message(&draft, &req.message, flow);
        draft_applied = true;
        if let Some(e) = crate::draft::enhance_for_ready_message(&req.message) {
            draft.enhance = Some(e.into());
        }
        if matches!(media_ask, crate::router::DirectMedia::Series) {
            draft.modality = "series".into();
            // Same prompt resolution as picture (`prompt_for_generate`) — do not gate only
            // on draft.prompt, or a message-only scene is wrongly treated as empty.
            let (action_type, mut args) =
                crate::draft::draft_to_generate_args(&draft, &req.message);
            if planned_gen_has_prompt(&args) {
                let reply = if mode == "plan" {
                    "Ready to generate a short series — press Generate to run it.".to_string()
                } else {
                    "On it — I’ll make a short series of images.".to_string()
                };
                stamp_gen_args(&mut args, &req.message);
                (reply, vec![PlannedAction { action_type, args }])
            } else {
                (
                    "I need a scene description before I can run a series.".to_string(),
                    Vec::new(),
                )
            }
        } else {
            let (action_type, mut args) =
                crate::draft::draft_to_generate_args(&draft, &req.message);
            if planned_gen_has_prompt(&args) {
                let reply = if mode == "plan" {
                    "Ready to generate — press Generate to run it.".to_string()
                } else {
                    "On it — I’ll make that image for you.".to_string()
                };
                stamp_gen_args(&mut args, &req.message);
                (reply, vec![PlannedAction { action_type, args }])
            } else {
                (
                    "I need a scene description before I can generate.".to_string(),
                    Vec::new(),
                )
            }
        }
    } else if !req.confirm && crate::genmeta::wants_reuse(&req.message) {
        flow = crate::draft::Flow::Iterate;
        draft = crate::draft::apply_message(&draft, &req.message, flow);
        draft_applied = true;
        let (action_type, mut args) = crate::draft::draft_to_generate_args(&draft, &req.message);
        if planned_gen_has_prompt(&args) {
            let reply = if mode == "plan" {
                "Ready to generate again with the same settings — press Generate to run it."
                    .to_string()
            } else {
                "Using the same settings as the last image.".to_string()
            };
            stamp_gen_args(&mut args, &req.message);
            (reply, vec![PlannedAction { action_type, args }])
        } else {
            (
                "I need a prior scene prompt before I can reuse settings.".to_string(),
                Vec::new(),
            )
        }
    } else if !req.confirm && crate::genmeta::settings_command_only(&req.message) {
        draft = crate::draft::apply_message(&draft, &req.message, flow);
        draft_applied = true;
        let mut args = json!({});
        stamp_gen_args(&mut args, &req.message);
        (
            "Updated the generation settings.".to_string(),
            vec![PlannedAction {
                action_type: "set_generation_meta".into(),
                args,
            }],
        )
    } else {
        let mut system = load_instruction_toned(&state, "converse").await;
        if alignment.local_adult_passthrough() {
            system.push_str(crate::prefs::LOCAL_ADULT_PASSTHROUGH_CLAUSE);
        }
        let mut user_blob = req.message.clone();
        if !hist_blob.is_empty() {
            user_blob = format!(
                "{}\n\n--- recent conversation ---\n{}",
                req.message, hist_blob
            );
        }
        if let Some(sess) = &req.session {
            user_blob = format!(
                "{}\n\n--- session context ---\n{}",
                user_blob,
                serde_json::to_string_pretty(sess).unwrap_or_default()
            );
        }
        user_blob = format!(
            "{}\n\n--- freya route ---\nmodality={} reason={}\nautomationMode={}\nflowHint={}",
            user_blob,
            route.modality.as_str(),
            route.reason,
            mode,
            flow.as_str()
        );
        user_blob = format!(
            "{}\n\n--- generate draft ---\n{}",
            user_blob,
            serde_json::to_string_pretty(&draft.to_value()).unwrap_or_default()
        );
        if !req.loras.is_empty() {
            let pinned = req
                .loras
                .iter()
                .map(|l| {
                    format!(
                        "{}{}",
                        l.name,
                        l.base_model
                            .as_deref()
                            .map(|b| format!(" ({b})"))
                            .unwrap_or_default()
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            user_blob = format!("{user_blob}\n\n--- pinned loras ---\n{pinned}");
            let lock_pins: Vec<_> = req
                .loras
                .iter()
                .map(|lora| crate::checkpoint::PinFamily {
                    name: lora.name.clone(),
                    base_model: lora.base_model.clone(),
                    kind: lora.kind.clone(),
                })
                .collect();
            let active_family = req
                .session
                .as_ref()
                .and_then(|sess| sess.get("activeBaseFamily"))
                .and_then(|value| value.as_str())
                .unwrap_or("");
            user_blob = format!(
                "{user_blob}\n\n--- checkpoint lock ---\n{}",
                crate::checkpoint::checkpoint_lock_note(&lock_pins, active_family, &req.message)
            );
        }
        let or = state.openrouter.read().await;
        let parsed = match or
            .chat(&system, &user_blob, resolved_agent.as_deref())
            .await
        {
            Ok(text) => parse_chat_plan(&text, &req.message),
            Err(_) => {
                let (reply, actions) = infer_chat_plan(&req.message);
                ParsedChatPlan {
                    reply,
                    actions,
                    flow: Some(flow),
                    draft_patch: None,
                    questions: None,
                }
            }
        };
        if let Some(f) = parsed.flow {
            // Heuristic interview/guidance wins over a noisy model that emits generate.
            // Heuristic generate / ready scene must not be vetoed by model `interview`.
            if keep_interview
                && matches!(
                    f,
                    crate::draft::Flow::Generate | crate::draft::Flow::Iterate
                )
            {
                // keep interview; open or pending drafts do not follow a model generate
            } else if flow == crate::draft::Flow::Interview
                && f == crate::draft::Flow::Generate
                && !crate::draft::wants_generate_anyway(&req.message)
                && !crate::draft::ready_syntax(&req.message)
                && !crate::draft::looks_like_scene_brief(&req.message)
            {
                // keep interview
            } else if matches!(
                heuristic_flow,
                crate::draft::Flow::Generate | crate::draft::Flow::Iterate
            ) && f == crate::draft::Flow::Interview
                && (heuristic_generate
                    || crate::draft::ready_syntax(&req.message)
                    || crate::draft::looks_like_scene_brief(&req.message)
                    || crate::draft::wants_generate_anyway(&req.message)
                    || crate::draft::icon_ask_with_subject(&req.message)
                    || crate::draft::locked_logo_ask(&req.message)
                    || (crate::draft::user_subject_for_ready(&req.message).is_some()
                        && (req.message.to_ascii_lowercase().contains("portrait")
                            || req.message.to_ascii_lowercase().contains("exact words"))))
            {
                // keep heuristic generate/iterate
            } else {
                flow = f;
            }
        }
        converse_draft_patch = parsed.draft_patch;
        converse_questions = parsed.questions;
        (parsed.reply, parsed.actions)
    };

    let draft_before_patch = draft.clone();
    let answered_before_patch = draft.interview.answered.clone();
    let pending_before_patch = draft.interview.pending.clone();
    let explicit_topic = req
        .answered_topic
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::draft::normalize_topic_key)
        .filter(|s| !s.is_empty());
    if let Some(patch) = converse_draft_patch.as_ref() {
        draft = crate::draft::merge_patch(&draft, patch);
    }
    // Newly recorded answered topic → patch already handled this turn's answer.
    let patch_recorded_answer = draft.interview.answered.iter().any(|a| {
        let key = crate::draft::normalize_topic_key(a);
        !answered_before_patch
            .iter()
            .any(|b| crate::draft::normalize_topic_key(b) == key)
    });
    // Model sometimes drops the current pending topic without adding it to answered.
    // Freeform-only: promote that dropped first topic so we do not mark the next sibling.
    // When a Workspace chip sends answeredTopic, never promote a *different* dropped
    // first topic (that would complete the wrong question); restore it to pending instead.
    // Pending-only reorders that keep the prior first topic do not count.
    let first_before = pending_before_patch
        .first()
        .map(|t| crate::draft::normalize_topic_key(t))
        .filter(|t| !t.is_empty());
    let first_pending_dropped = first_before.as_ref().is_some_and(|key| {
        !draft
            .interview
            .pending
            .iter()
            .any(|p| crate::draft::normalize_topic_key(p) == *key)
    });
    let mut freeform_pending_drop = false;
    if first_pending_dropped {
        if let Some(key) = first_before.clone() {
            match explicit_topic.as_deref() {
                None => {
                    crate::draft::mark_topic_answered(&mut draft, &key);
                    freeform_pending_drop = true;
                }
                Some(answered) if answered == key => {
                    crate::draft::mark_topic_answered(&mut draft, &key);
                }
                Some(_) => {
                    // Chip answered a sibling. Only reopen the dropped first topic when
                    // it was not already answered before this turn — otherwise we would
                    // undo a completed interview topic. If the model newly (wrongly)
                    // added it to answered this turn, clear that and restore pending.
                    let already_answered = answered_before_patch
                        .iter()
                        .any(|t| crate::draft::normalize_topic_key(t) == key);
                    if already_answered {
                        // Keep it completed; do not put it back on pending.
                    } else {
                        if !draft
                            .interview
                            .pending
                            .iter()
                            .any(|p| crate::draft::normalize_topic_key(p) == key)
                        {
                            draft.interview.pending.insert(0, key.clone());
                        }
                        draft
                            .interview
                            .answered
                            .retain(|t| crate::draft::normalize_topic_key(t) != key);
                    }
                }
            }
        }
    }
    let patch_handled_answer = patch_recorded_answer || freeform_pending_drop;
    // Fast-paths already applied once; skip a second pass that would double-append deltas.
    // When draftPatch handled the freeform answer or a Workspace chip sent answeredTopic,
    // do not also pop the new pending[0].
    if !draft_applied {
        let advance_pending = explicit_topic.is_none() && !patch_handled_answer;
        draft = crate::draft::apply_message_with_prior(
            &draft,
            &draft_before_patch,
            &req.message,
            flow,
            advance_pending,
        );
    }
    if let Some(topic) = explicit_topic.as_deref() {
        crate::draft::mark_topic_answered(&mut draft, topic);
    }
    // Model churn often re-lists answered topics in draftPatch.pending — drop them.
    crate::draft::scrub_answered_from_pending(&mut draft);
    // A readiness patch must not leave an open request ready with no topics.
    crate::draft::ensure_open_interview_topics(&mut draft, &req.message);

    let mut conflict_answered_now = false;
    if conflict_pending && !req.message.trim().is_empty() {
        let lower = req.message.to_ascii_lowercase();
        let hints = pin_hints(&req.loras);
        let scene = draft_before_patch.prompt.clone();
        let conflict = crate::draft::pin_subject_conflict(&scene, &scene, &hints)
            .or_else(|| crate::draft::pin_subject_conflict(&req.message, &scene, &hints));
        if !scene.trim().is_empty() {
            draft.prompt = scene.clone();
        }
        let names_new_subject =
            crate::draft::user_subject_for_ready(&req.message).is_some_and(|subject| {
                conflict
                    .as_ref()
                    .is_some_and(|open| subject != open.user_subject && subject != open.pin_subject)
            });
        if names_new_subject && !req.message.trim().is_empty() {
            draft.prompt = req.message.trim().to_string();
        }
        // An explicit Custom answer resolves the open pin question even when
        // it names a subject that was not one of the chips. A later message
        // that was not submitted as that answer still compares subjects.
        let custom = answered_topic_now == "pin-conflict"
            && !lower.contains("instead")
            && !crate::router::message_is_chat_not_media(&req.message)
            && !crate::draft::wants_generate_anyway(&req.message);
        let recognized = lower.trim() == "unpin"
            || lower.trim() == "unpin the lora"
            || lower.trim() == "in that style"
            || conflict
                .as_ref()
                .is_some_and(|c| lower.trim() == format!("{} in that style", c.user_subject))
            || conflict
                .as_ref()
                .is_some_and(|c| lower.contains(&c.user_subject) || lower.contains(&c.pin_subject))
            || custom;
        let unpin_answer = lower.trim() == "unpin" || lower.trim() == "unpin the lora";
        if recognized && unpin_answer {
            pin_waived = true;
            let pin = conflict
                .as_ref()
                .map(|c| c.pin_subject.clone())
                .unwrap_or_default();
            draft.interview.notes = Some(format!("pin-waived:{}|{}", pin, draft.prompt.trim()));
            crate::draft::mark_topic_answered(&mut draft, "pin-conflict");
            conflict_answered_now = true;
        } else if recognized
            && conflict
                .as_ref()
                .is_some_and(|c| lower.trim() == format!("{} instead", c.pin_subject))
        {
            if let Some(subject) = conflict
                .as_ref()
                .map(|c| c.pin_subject.clone())
                .or_else(|| hints.iter().find_map(crate::draft::pin_character_subject))
            {
                if let Some(user) = conflict.as_ref().map(|c| c.user_subject.clone()) {
                    if draft.prompt.to_ascii_lowercase().contains(&user) {
                        draft.prompt = replace_ci(&draft.prompt, &user, &subject);
                    } else {
                        draft.prompt = subject;
                    }
                } else {
                    draft.prompt = subject;
                }
            }
            crate::draft::mark_topic_answered(&mut draft, "pin-conflict");
            conflict_answered_now = true;
        } else if recognized && !crate::draft::wants_generate_anyway(&req.message) {
            if lower.contains("in that style") {
                let scene = draft_before_patch.prompt.trim();
                let user = conflict
                    .as_ref()
                    .map(|c| c.user_subject.as_str())
                    .unwrap_or("");
                if !scene.is_empty()
                    && (user.is_empty() || scene.to_ascii_lowercase().contains(user))
                {
                    draft.prompt = draft_before_patch.prompt.clone();
                } else if draft.prompt.trim().is_empty() && !user.is_empty() {
                    draft.prompt = user.to_string();
                }
            } else if custom && !lower.contains("in that style") {
                let custom_subject = req.message.trim().to_string();
                if !custom_subject.is_empty() {
                    let user = conflict
                        .as_ref()
                        .map(|c| c.user_subject.clone())
                        .unwrap_or_default();
                    if !user.is_empty() && draft.prompt.to_ascii_lowercase().contains(&user) {
                        draft.prompt = replace_ci(&draft.prompt, &user, &custom_subject);
                    } else if draft.prompt.trim().is_empty() {
                        draft.prompt = custom_subject;
                    }
                }
            }
            if let Some(conflict) = conflict.as_ref() {
                let accepted = crate::draft::user_subject_for_ready(&draft.prompt)
                    .unwrap_or_else(|| conflict.user_subject.clone());
                draft.interview.notes = Some(format!(
                    "pin-conflict-resolved:{}|{}",
                    conflict.pin_subject, accepted
                ));
            }
            crate::draft::mark_topic_answered(&mut draft, "pin-conflict");
            conflict_answered_now = true;
        }
        if conflict_answered_now {
            draft
                .interview
                .pending
                .retain(|t| !t.eq_ignore_ascii_case("pin-conflict"));
            crate::draft::scrub_answered_from_pending(&mut draft);
            if draft.interview.pending.is_empty()
                || crate::draft::wants_generate_anyway(&req.message)
            {
                flow = crate::draft::Flow::Generate;
                draft.status = "ready".into();
            } else {
                flow = crate::draft::Flow::Interview;
                draft.status = "interviewing".into();
                planned.retain(|action| {
                    !matches!(
                        action.action_type.as_str(),
                        "generate_image" | "generate_video" | "run_session"
                    )
                });
            }
            for action in &mut planned {
                if matches!(
                    action.action_type.as_str(),
                    "generate_image" | "generate_video" | "run_session"
                ) {
                    if let Some(obj) = action.args.as_object_mut() {
                        if obj.contains_key("prompt") {
                            obj.insert("prompt".into(), json!(draft.prompt.clone()));
                        }
                        if obj.contains_key("goal") {
                            obj.insert("goal".into(), json!(draft.prompt.clone()));
                        }
                    }
                }
            }
        }
    }

    let choice_topic = if choice_pending {
        Some("subject-choice")
    } else {
        None
    };
    if let Some(topic) = choice_topic {
        if !req.message.trim().is_empty() && !crate::draft::wants_generate_anyway(&req.message) {
            let offered = draft_before_patch
                .interview
                .notes
                .as_deref()
                .and_then(|notes| notes.strip_prefix("subject-choice-offered:"))
                .and_then(|rest| rest.split_once('|'))
                .map(|(first, second)| (first.to_string(), second.to_string()));
            let pair = offered
                .or_else(|| crate::draft::correction_subject_pair(&draft_before_patch.prompt))
                .or_else(|| crate::draft::either_subject_pair(&draft_before_patch.prompt))
                .or_else(|| crate::draft::correction_subject_pair(&draft.prompt))
                .or_else(|| crate::draft::either_subject_pair(&draft.prompt));
            let lower = req.message.to_ascii_lowercase();
            let custom = answered_topic_now == "subject-choice"
                && !crate::router::message_is_chat_not_media(&req.message);
            let recognized = pair
                .as_ref()
                .is_some_and(|(first, second)| lower.contains(first) || lower.contains(second))
                || custom;
            if recognized {
                if let Some((first, second)) = pair.clone() {
                    let trimmed = req.message.trim().to_ascii_lowercase();
                    let source = if draft.prompt.to_ascii_lowercase().contains(&first)
                        || draft.prompt.to_ascii_lowercase().contains(&second)
                    {
                        draft.prompt.clone()
                    } else {
                        draft_before_patch.prompt.clone()
                    };
                    if trimmed == second.to_ascii_lowercase()
                        || (lower.contains(&second) && !lower.contains(&first))
                    {
                        draft.prompt = select_alternative(&source, &second, &first);
                    } else if trimmed == first.to_ascii_lowercase()
                        || (lower.contains(&first) && !lower.contains(&second))
                    {
                        draft.prompt = select_alternative(&source, &first, &second);
                    } else if custom {
                        draft.prompt = req.message.trim().to_string();
                    }
                    draft.interview.notes =
                        Some(format!("subject-choice-resolved:{first}|{second}"));
                }
                crate::draft::mark_topic_answered(&mut draft, topic);
                draft
                    .interview
                    .pending
                    .retain(|pending| !pending.eq_ignore_ascii_case(topic));
                if draft.interview.pending.is_empty() {
                    flow = crate::draft::Flow::Generate;
                    draft.status = "ready".into();
                } else {
                    flow = crate::draft::Flow::Interview;
                    draft.status = "interviewing".into();
                }
                conflict_answered_now = true;
                for action in &mut planned {
                    if matches!(
                        action.action_type.as_str(),
                        "generate_image" | "generate_video" | "run_session"
                    ) {
                        if let Some(obj) = action.args.as_object_mut() {
                            if obj.contains_key("prompt") {
                                obj.insert("prompt".into(), json!(draft.prompt.clone()));
                            }
                            if obj.contains_key("goal") {
                                obj.insert("goal".into(), json!(draft.prompt.clone()));
                            }
                        }
                    }
                }
            }
        }
    }

    // Obvious guidance never renders. Interview flow drops generate_* unless override.
    // bare_ack_after_image was computed from the incoming session draft (pre-apply).
    let mut planned: Vec<PlannedAction> = if req.confirm {
        planned
    } else {
        planned
            .into_iter()
            .filter(|a| {
                if matches!(
                    a.action_type.as_str(),
                    "generate_image" | "generate_video" | "run_session"
                ) {
                    if bare_ack_after_image {
                        return false;
                    }
                    if matches!(a.action_type.as_str(), "generate_video") {
                        return flow != crate::draft::Flow::Interview
                            || crate::draft::wants_generate_anyway(&req.message);
                    }
                    if (crate::router::message_is_chat_not_media(&req.message)
                        || crate::draft::looks_like_asset_tool_intent(&req.message))
                        && !crate::draft::wants_generate_anyway(&req.message)
                    {
                        return false;
                    }
                    if flow == crate::draft::Flow::Interview
                        && !crate::draft::wants_generate_anyway(&req.message)
                    {
                        return false;
                    }
                    true
                } else {
                    true
                }
            })
            .collect()
    };

    // Interview finished (ready draft) + generate-anyway / confirm → generate.
    if !req.confirm
        && flow == crate::draft::Flow::Interview
        && draft.is_ready_status()
        && (crate::draft::wants_generate_anyway(&req.message)
            || crate::draft::is_ready_confirm(&req.message))
    {
        let (action_type, mut args) = crate::draft::draft_to_generate_args(&draft, &req.message);
        if planned_gen_has_prompt(&args) {
            flow = crate::draft::Flow::Generate;
            draft.status = "ready".into();
            stamp_gen_args(&mut args, &req.message);
            planned.push(PlannedAction { action_type, args });
        }
    }

    // Auto / YOLO: assembled scene with nothing pending and no generate yet → continue.
    // Accepts status "interviewing" with empty pending (model dead-stop "shall I?").
    // Plan still pauses (UI Generate / Confirm). Bare post-image acks, pin/install, and
    // pure guidance ("which LoRA?") stay quiet — freya-web continue remains a safety net.
    if !req.confirm
        && matches!(mode.as_str(), "auto" | "yolo")
        && estimate_ok
        && draft.is_auto_continue_ready()
        && !crate::draft::open_request_awaiting_answers(&draft, &req.message)
        && !bare_ack_after_image
        && !crate::draft::looks_like_asset_tool_intent(&req.message)
        && !planned.iter().any(|a| {
            matches!(
                a.action_type.as_str(),
                "generate_image" | "generate_video" | "run_session"
            )
        })
        && (!crate::router::message_is_chat_not_media(&req.message)
            || crate::draft::wants_generate_anyway(&req.message)
            || crate::draft::is_ready_confirm(&req.message))
    {
        let (action_type, mut args) = crate::draft::draft_to_generate_args(&draft, &req.message);
        if planned_gen_has_prompt(&args) {
            flow = crate::draft::Flow::Generate;
            draft.status = "ready".into();
            stamp_gen_args(&mut args, &req.message);
            planned.push(PlannedAction { action_type, args });
            if reply.trim().is_empty()
                || reply.contains("Happy to talk")
                || reply.to_ascii_lowercase().contains("shall i")
            {
                reply = "On it — I’ll make that image for you.".into();
            }
        }
    }

    // If converse produced no generate but we classified generate/iterate with a
    // real scene (not a bare post-image ack or pin/install tool turn), emit one.
    if !req.confirm
        && matches!(
            flow,
            crate::draft::Flow::Iterate | crate::draft::Flow::Generate
        )
        && draft.interview.pending.is_empty()
        && !bare_ack_after_image
        && !crate::draft::looks_like_asset_tool_intent(&req.message)
        && !planned.iter().any(|a| {
            matches!(
                a.action_type.as_str(),
                "generate_image" | "generate_video" | "run_session"
            )
        })
        && (draft.has_scene()
            || crate::draft::ready_syntax(&req.message)
            || crate::draft::looks_like_scene_brief(&req.message)
            || crate::genmeta::wants_reuse(&req.message)
            || crate::draft::wants_generate_anyway(&req.message)
            || crate::draft::icon_ask_with_subject(&req.message)
            || crate::draft::locked_logo_ask(&req.message)
            || crate::draft::ready_subject_ask(&req.message)
            || (draft.is_ready_status() && crate::draft::is_ready_confirm(&req.message)))
        && !crate::router::message_is_chat_not_media(&req.message)
    {
        let (action_type, mut args) = crate::draft::draft_to_generate_args(&draft, &req.message);
        if planned_gen_has_prompt(&args) {
            draft.status = "ready".into();
            stamp_gen_args(&mut args, &req.message);
            planned.push(PlannedAction { action_type, args });
            if reply.trim().is_empty() || reply.contains("Happy to talk") {
                reply = if flow == crate::draft::Flow::Iterate {
                    "Updating from the last draft and generating.".into()
                } else {
                    "On it — I’ll make that image for you.".into()
                };
            }
        }
    }
    // Local + uncensored / Show NSFW: a refusal or empty tool prompt is not a
    // substitute scene. The user's text is what the worker should see.
    // That includes an explicit Local pin, Auto GIF, and Auto with pinned LoRAs
    // (those still run on the worker). A cloud still does not.
    let worker_ready = local_worker_ready(&state).await;
    let backend_set = req
        .backend
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let pinned_local = backend_set.is_some_and(|b| b.eq_ignore_ascii_case("local"));
    let auto_backend = backend_set
        .map(|b| b.eq_ignore_ascii_case("auto"))
        .unwrap_or(true);
    let lora_local = auto_backend && worker_ready && !req.loras.is_empty();
    let auto_gif = routes_to_local_worker(
        req.backend.as_deref(),
        crate::router::Modality::Gif,
        worker_ready,
    ) && crate::router::direct_media_ask(&req.message)
        == crate::router::DirectMedia::Gif;
    if alignment.local_adult_passthrough() && (pinned_local || auto_gif || lora_local) {
        for action in &mut planned {
            restore_refused_local_prompt(action, &req.message);
        }
    }

    // Cheap drift check after planning. A fork suggestion holds generate so the
    // new subject does not inherit the old draft, complaints, or keep-list.
    let message_pairs: Vec<(String, String)> = req
        .messages
        .iter()
        .map(|m| (m.role.clone(), m.content.clone()))
        .collect();
    let recent_turns = crate::drift::recent_user_turns(&message_pairs, &req.message);
    let turn_count = crate::drift::user_turn_count(&message_pairs, &req.message);
    let keep_list = crate::drift::keep_list_from_session(req.session.as_ref());
    let pin_names: Vec<String> = req
        .loras
        .iter()
        .map(|l| l.name.clone())
        .filter(|n| !n.trim().is_empty())
        .collect();
    let last_ids = crate::drift::last_artifact_ids_from_session(req.session.as_ref());
    let declined_owned = crate::drift::declined_for_from_session(req.session.as_ref());
    let session_goal = req
        .session
        .as_ref()
        .and_then(|s| s.get("goal"))
        .and_then(|g| g.as_str())
        .unwrap_or("");
    let session_subject = req
        .session
        .as_ref()
        .and_then(|s| s.get("subject"))
        .and_then(|g| g.as_str())
        .unwrap_or("");
    let series_open =
        inbound_draft.modality.eq_ignore_ascii_case("series") || !keep_list.is_empty();
    let drift_verdict = crate::drift::evaluate(&crate::drift::DriftInput {
        message: &req.message,
        draft_prompt: &inbound_draft.prompt,
        goal: session_goal,
        subject: session_subject,
        keep_list: &keep_list,
        recent_user_turns: &recent_turns,
        turn_count,
        modality: &inbound_draft.modality,
        pin_names: &pin_names,
        last_artifact_ids: &last_ids,
        declined_for: declined_owned.as_deref(),
        series_open,
        answered_topic: explicit_topic.as_deref(),
        pending_topic: inbound_draft.interview.pending.first().map(String::as_str),
    });
    let mut fork_suggestion: Option<crate::drift::ForkSuggestion> = None;
    let hold_for_drift = !req.confirm
        && matches!(
            drift_verdict,
            crate::drift::DriftVerdict::SuggestFork(_)
                | crate::drift::DriftVerdict::AskPinConflict { .. }
        );
    if hold_for_drift {
        planned.retain(|a| !drift_hold_blocks_action(a));
        draft = inbound_draft.clone();
        match &drift_verdict {
            crate::drift::DriftVerdict::SuggestFork(s) => {
                reply = s.text.clone();
                fork_suggestion = Some(s.clone());
                flow = crate::draft::Flow::Interview;
            }
            crate::drift::DriftVerdict::AskPinConflict {
                new_subject,
                current_subject,
            } => {
                let s = crate::drift::pin_conflict_suggestion(new_subject, current_subject);
                reply = s.text.clone();
                fork_suggestion = Some(s);
                flow = crate::draft::Flow::Interview;
            }
            crate::drift::DriftVerdict::Stay => {}
        }
    }

    // First prompt looks up the subject (installed first, then each Civitai type).
    // Skip when a non-style pin already names that subject (Installed "Pin to use").
    // The fan-out replaces any single search the planner already chose so types are not dropped.
    let pin_hints_now = pin_hints(&req.loras);
    let lookup_query = subject_query(&req.message);
    let parsed_turn = crate::draft::parse_turn(&req.message, &pin_hints_now, Some(&draft));
    let ran_initial_lookup =
        initial_turn && !hold_for_drift && parsed_turn.lookup == crate::draft::LookupIntent::Search;
    let lookup_searched = ran_initial_lookup
        && lookup_query.chars().count() >= 2
        && state.civitai.read().await.configured();
    let lookup_results = if ran_initial_lookup {
        planned.retain(|a| a.action_type != "search_civitai");
        phase.emit("Searching");
        run_initial_subject_lookup(&state, &req.message).await
    } else {
        Vec::new()
    };
    let resolved_note = draft.interview.notes.clone().unwrap_or_default();
    let current_conflict = if conflict_answered_now {
        crate::draft::pin_subject_conflict(&draft.prompt, &draft.prompt, &pin_hints_now)
    } else {
        crate::draft::pin_subject_conflict(&req.message, &draft.prompt, &pin_hints_now)
    };
    let same_resolved = current_conflict.as_ref().is_some_and(|conflict| {
        resolved_note
            .split("pin-conflict-resolved:")
            .nth(1)
            .is_some_and(|saved| {
                saved.trim() == format!("{}|{}", conflict.pin_subject, conflict.user_subject)
            })
    });
    if pin_waived && !req.confirm && !conflict_answered_now {
        let waiver_pin = pin_hints_now
            .iter()
            .find_map(crate::draft::pin_character_subject)
            .unwrap_or_default();
        pin_waived = resolved_note.contains(&format!(
            "pin-waived:{}|{}",
            waiver_pin,
            draft.prompt.trim()
        ));
    }
    let open_conflict = if (crate::draft::topic_already_answered(&draft, "pin-conflict")
        && same_resolved)
        || crate::draft::wants_generate_anyway(&req.message)
        || req.confirm
        || pin_waived
        || bare_ack_after_image
    {
        None
    } else {
        current_conflict.clone()
    };
    let mut conflict_question = None;
    let offered_pair = crate::draft::correction_subject_pair(&req.message)
        .or_else(|| crate::draft::correction_subject_pair(&draft.prompt))
        .or_else(|| crate::draft::either_subject_pair(&req.message))
        .or_else(|| crate::draft::either_subject_pair(&draft.prompt));
    let choice_resolved = offered_pair.as_ref().is_some_and(|(first, second)| {
        draft.interview.notes.as_deref().is_some_and(|notes| {
            notes.contains(&format!("subject-choice-resolved:{first}|{second}"))
        })
    });
    let choice_open = (!crate::draft::topic_already_answered(&draft, "subject-choice")
        || !choice_resolved)
        && !crate::draft::wants_generate_anyway(&req.message)
        && !req.confirm
        && open_conflict.is_none();
    if choice_open {
        let source = if draft.prompt.trim().is_empty() {
            req.message.as_str()
        } else {
            draft.prompt.as_str()
        };
        let pair = crate::draft::correction_subject_pair(&req.message)
            .or_else(|| crate::draft::correction_subject_pair(source))
            .map(|pair| ("correction", pair))
            .or_else(|| {
                crate::draft::either_subject_pair(&req.message)
                    .or_else(|| crate::draft::either_subject_pair(source))
                    .map(|pair| ("either", pair))
            });
        if let Some((kind, (first, second))) = pair {
            planned.retain(|a| {
                !matches!(
                    a.action_type.as_str(),
                    "generate_image" | "generate_video" | "run_session"
                )
            });
            flow = crate::draft::Flow::Interview;
            draft.status = "interviewing".into();
            if draft.prompt.trim().is_empty() {
                draft.prompt = req.message.clone();
            }
            if !draft
                .interview
                .pending
                .iter()
                .any(|t| t.eq_ignore_ascii_case("subject-choice"))
            {
                draft.interview.pending.insert(0, "subject-choice".into());
            }
            let text = if kind == "correction" {
                format!("Keep {first}, or switch to {second}?")
            } else {
                format!("Draw {first}, or {second}?")
            };
            reply = text.clone();
            draft.interview.notes = Some(format!("subject-choice-offered:{first}|{second}"));
            conflict_question = Some(crate::draft::subject_choice_question(
                "subject-choice",
                &first,
                &second,
                &text,
            ));
        }
    }
    if let Some(conflict) = open_conflict.as_ref() {
        remember_series_hold(&mut draft, &req.message, &planned);
        planned.retain(|a| {
            !matches!(
                a.action_type.as_str(),
                "generate_image" | "generate_video" | "run_session"
            )
        });
        flow = crate::draft::Flow::Interview;
        draft.status = "interviewing".into();
        if !draft
            .interview
            .pending
            .iter()
            .any(|t| t.eq_ignore_ascii_case("pin-conflict"))
        {
            draft.interview.pending.insert(0, "pin-conflict".into());
        }
        reply = format!(
            "The pinned character is {}, and the subject is {}. Which should we draw?",
            conflict.pin_subject, conflict.user_subject
        );
        conflict_question = Some(crate::draft::pin_conflict_question(conflict));
    } else if crate::draft::wants_generate_anyway(&req.message) {
        if let Some(conflict) =
            crate::draft::pin_subject_conflict(&draft.prompt, &draft.prompt, &pin_hints_now)
        {
            reply = format!(
                "{reply} The pin stays on as a look; the subject stays {}.",
                conflict.user_subject
            );
        }
    }
    if pin_waived {
        reply = format!(
            "{reply} The pin is set aside, and the subject stays {}.",
            draft.prompt
        );
    } else if conflict_answered_now && reply.trim().is_empty() {
        reply = "On it — I’ll make that image for you.".into();
    }

    if crate::draft::start_frame_id(req.session.as_ref()).is_some()
        && conflict_question.is_none()
        && (req.confirm
            || crate::draft::looks_like_start_frame_motion(&req.message)
            || matches!(
                crate::router::direct_media_ask(&req.message),
                crate::router::DirectMedia::Video | crate::router::DirectMedia::Gif
            )
            || draft.modality.eq_ignore_ascii_case("video")
            || draft.modality.eq_ignore_ascii_case("gif"))
        && planned.iter().any(|action| {
            action.action_type == "generate_video"
                || (!req.confirm
                    && matches!(
                        action.action_type.as_str(),
                        "generate_image" | "run_session"
                    )
                    && crate::draft::looks_like_start_frame_motion(&req.message))
        })
        && (req.confirm || !crate::router::message_is_chat_not_media(&req.message))
        && !crate::draft::looks_like_asset_tool_intent(&req.message)
        && (req.confirm
            || (crate::router::direct_media_ask(&req.message)
                != crate::router::DirectMedia::Picture
                && !req.message.to_ascii_lowercase().starts_with("draw ")))
    {
        if req.confirm {
            planned.retain(|a| a.action_type != "generate_video");
        } else {
            planned.retain(|a| {
                !matches!(
                    a.action_type.as_str(),
                    "generate_image" | "generate_video" | "run_session"
                )
            });
            flow = crate::draft::Flow::Interview;
        }
        if !req.confirm
            || !planned
                .iter()
                .any(|action| action.action_type == "generate_video")
        {
            reply = "Start-frame video is not supported by the current backends.".into();
        }
    }

    if crate::draft::icon_ask_with_subject(&req.message)
        || crate::draft::locked_logo_ask(&req.message)
    {
        let (wide, square) = aspect_cues(&req.message);
        let size = if wide { "1344x768" } else { "1024x1024" };
        let mut used = String::new();
        for action in &mut planned {
            if matches!(
                action.action_type.as_str(),
                "generate_image" | "run_session"
            ) {
                if let Some(obj) = action.args.as_object_mut() {
                    let explicit = crate::genmeta::patch_from_message(&req.message).size;
                    if let Some(explicit) = explicit {
                        obj.insert("size".into(), json!(explicit));
                    } else if wide {
                        obj.insert("size".into(), json!(size));
                    } else if square {
                        obj.insert("size".into(), json!("1024x1024"));
                    } else {
                        obj.entry("size").or_insert(json!(size));
                    }
                    if used.is_empty() {
                        used = obj
                            .get("size")
                            .and_then(|v| v.as_str())
                            .unwrap_or(size)
                            .to_string();
                    }
                }
            }
        }
        if used == "1024x1024" && !reply.to_ascii_lowercase().contains("square") {
            reply = format!("{reply} Square, since no aspect was named.");
        }
    }
    {
        let fmt = req
            .prompt_format
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(alignment.local_prompt_format.as_str());
        for action in &mut planned {
            if action.action_type != "generate_image" {
                continue;
            }
            if let Some(obj) = action.args.as_object_mut() {
                let has = obj
                    .get("promptFormat")
                    .and_then(|v| v.as_str())
                    .map(|s| !s.trim().is_empty())
                    .unwrap_or(false);
                if !has {
                    obj.insert("promptFormat".into(), json!(fmt));
                }
            }
        }
    }
    if crate::draft::locked_logo_ask(&req.message) {
        // Quoted logo text stays in the prompt; do not open a style interview.
        draft.interview.pending.retain(|topic| {
            topic.eq_ignore_ascii_case("pin-conflict")
                || topic.eq_ignore_ascii_case("subject-choice")
        });
        draft.enhance = Some("off".into());
        for action in &mut planned {
            if matches!(
                action.action_type.as_str(),
                "generate_image" | "run_session"
            ) {
                if let Some(obj) = action.args.as_object_mut() {
                    obj.insert("enhance".into(), json!("off"));
                }
            }
        }
    }
    if req.message.to_ascii_lowercase().contains("exact words") {
        for action in &mut planned {
            if !matches!(
                action.action_type.as_str(),
                "generate_image" | "generate_video" | "run_session"
            ) {
                continue;
            }
            if let Some(obj) = action.args.as_object_mut() {
                let kept = draft.prompt.trim();
                if !req.confirm && !kept.is_empty() {
                    if obj.contains_key("goal") {
                        obj.insert("goal".into(), json!(kept));
                    }
                    obj.insert("prompt".into(), json!(kept));
                }
                obj.insert("enhance".into(), json!("off"));
            }
        }
        if !reply.to_ascii_lowercase().contains("wording") {
            reply = format!("{reply} The wording was kept.");
        }
    }
    if let Some(n) = crate::draft::counted_variation(&req.message) {
        if n > 1 {
            for action in &mut planned {
                if action.action_type != "generate_image" {
                    continue;
                }
                if let Some(prompt) = action.args.get("prompt").cloned() {
                    if let Some(obj) = action.args.as_object_mut() {
                        obj.entry("goal").or_insert(prompt);
                    }
                }
                action.action_type = "run_session".into();
            }
        }
        for action in &mut planned {
            if matches!(
                action.action_type.as_str(),
                "generate_image" | "run_session"
            ) {
                stamp_gen_args(&mut action.args, &req.message);
            }
        }
        let capped = crate::genmeta::clamp_quantity(n);
        if n > capped && !reply.to_ascii_lowercase().contains("cap") {
            reply = format!("{reply} Count capped at {capped}.");
        }
    }

    if pin_waived {
        let waived_subject = draft
            .interview
            .notes
            .as_deref()
            .and_then(|notes| notes.strip_prefix("pin-waived:"))
            .and_then(|rest| rest.split('|').next())
            .unwrap_or("");
        let waived_pins: Vec<_> = req
            .loras
            .iter()
            .filter(|lora| {
                let hint = crate::draft::PinHint {
                    name: lora.name.clone(),
                    scale: lora.scale as f64,
                    path: lora.path.clone(),
                    trigger_word: lora.trigger_word.clone(),
                    subject: lora.subject.clone(),
                    kind: lora.kind.clone(),
                };
                let named = current_conflict.as_ref().is_some_and(|conflict| {
                    match (hint.path.as_deref(), conflict.pin_path.as_deref()) {
                        (Some(path), Some(pin_path))
                            if !path.is_empty() && !pin_path.is_empty() =>
                        {
                            path == pin_path
                        }
                        _ => !conflict.pin_name.is_empty() && hint.name == conflict.pin_name,
                    }
                });
                named
                    || (current_conflict.is_none()
                        && crate::draft::pin_character_subject(&hint).is_some_and(|subject| {
                            waived_subject.is_empty() || subject == waived_subject
                        }))
            })
            .cloned()
            .collect();
        planned.retain(|action| {
            action.action_type != "unpin_lora"
                || waived_pins.iter().any(|pin| {
                    action
                        .args
                        .get("path")
                        .and_then(|v| v.as_str())
                        .is_some_and(|path| pin.path.as_deref() == Some(path))
                })
        });
        for pin in waived_pins {
            let pin = &pin;
            let pin_path = pin.path.as_deref().unwrap_or("");
            let matched = planned.iter().any(|action| {
                action.action_type == "unpin_lora"
                    && action
                        .args
                        .get("path")
                        .and_then(|v| v.as_str())
                        .is_some_and(|path| !pin_path.is_empty() && path == pin_path)
            });
            if !matched {
                let args = unpin_conflict_args(pin, &req.loras);
                if let Some(args) = args {
                    planned.insert(
                        0,
                        PlannedAction {
                            action_type: "unpin_lora".into(),
                            args,
                        },
                    );
                }
            }
        }
    }
    let waived_pin = if pin_waived {
        let waived_subject = draft
            .interview
            .notes
            .as_deref()
            .and_then(|notes| notes.strip_prefix("pin-waived:"))
            .and_then(|rest| rest.split('|').next())
            .unwrap_or("");
        req.loras.iter().find(|lora| {
            let hint = crate::draft::PinHint {
                name: lora.name.clone(),
                scale: lora.scale as f64,
                path: lora.path.clone(),
                trigger_word: lora.trigger_word.clone(),
                subject: lora.subject.clone(),
                kind: lora.kind.clone(),
            };
            crate::draft::pin_character_subject(&hint)
                .is_some_and(|subject| waived_subject.is_empty() || subject == waived_subject)
        })
    } else {
        None
    };
    let generate_pins = pin_hints_now
        .iter()
        .filter(|pin| {
            waived_pin.is_none_or(|waived| {
                let path_differs = waived
                    .path
                    .as_deref()
                    .zip(pin.path.as_deref())
                    .is_some_and(|(left, right)| left != right);
                if path_differs {
                    true
                } else {
                    pin.name != waived.name
                }
            })
        })
        .cloned()
        .collect::<Vec<_>>();
    for action in &mut planned {
        if matches!(
            action.action_type.as_str(),
            "generate_image" | "generate_video" | "run_session"
        ) {
            if let Some(obj) = action.args.as_object_mut() {
                obj.insert("loras".into(), crate::draft::pin_list_value(&generate_pins));
            }
        }
    }

    // Prefer router-resolved image model when executing generates under Auto.
    let mut env = ActionRun {
        loras: req
            .loras
            .iter()
            .filter(|lora| {
                waived_pin.is_none_or(|waived| {
                    match (waived.path.as_deref(), lora.path.as_deref()) {
                        (Some(left), Some(right)) if !left.is_empty() && !right.is_empty() => {
                            left != right
                        }
                        _ => lora.name != waived.name,
                    }
                })
            })
            .cloned()
            .collect(),
        image_model: Some(resolved_image.clone()),
        video_model: Some(resolved_video.clone()),
        backend: req.backend.clone(),
        phase: phase.clone(),
    };

    let pin_lora_in_turn = planned
        .iter()
        .any(|action| action.action_type == "pin_lora");
    let dropped_set_base: Vec<_> = planned
        .iter()
        .filter(|action| {
            action.action_type == "set_base_model"
                && !crate::checkpoint::allow_set_base_model(
                    req.loras.len(),
                    pin_lora_in_turn,
                    &req.message,
                )
        })
        .cloned()
        .collect();
    planned.retain(|action| {
        if action.action_type != "set_base_model" {
            return true;
        }
        crate::checkpoint::allow_set_base_model(req.loras.len(), pin_lora_in_turn, &req.message)
    });
    if !estimate_ok && !req.confirm {
        planned.retain(|a| {
            !matches!(
                a.action_type.as_str(),
                "generate_image" | "generate_video" | "run_session"
            )
        });
    }

    let side_effects: Vec<_> = planned
        .iter()
        .filter(|a| is_side_effect_action(&a.action_type))
        .collect();

    // Plan mode: propose side effects; still run discovery tools.
    let mut pending_confirmation = false;
    let mut question: Option<serde_json::Value> = None;
    let mut action_results = Vec::new();

    if mode == "plan" && !req.confirm && !side_effects.is_empty() {
        pending_confirmation = true;
        for a in &planned {
            if is_side_effect_action(&a.action_type) {
                action_results.push(json!({
                    "type": a.action_type,
                    "status": "proposed",
                    "args": a.args,
                }));
            } else {
                action_results.push(env.exec(&state, a).await);
            }
        }
        if reply.is_empty() {
            reply =
                "Here’s what I’d do — confirm to run generate/install, or keep chatting.".into();
        }
    } else if mode == "auto" && !req.confirm {
        let install_count = planned
            .iter()
            .filter(|a| a.action_type == "install_asset")
            .count();
        if install_count > 1 {
            pending_confirmation = true;
            question = Some(json!({
                "kind": "lora",
                "text": "Several LoRA installs are queued — which should Freya install?",
            }));
            for a in &planned {
                let status = if a.action_type == "install_asset" {
                    "proposed"
                } else if is_side_effect_action(&a.action_type) {
                    // Hold generate until installs decided? Prefer propose generate too when installs ambiguous.
                    "proposed"
                } else {
                    // execute discovery
                    action_results.push(env.exec(&state, a).await);
                    continue;
                };
                action_results.push(json!({
                    "type": a.action_type,
                    "status": status,
                    "args": a.args,
                }));
            }
        } else {
            for a in &planned {
                action_results.push(env.exec(&state, a).await);
            }
        }
    } else {
        // YOLO, or confirm, or no side effects in plan with only discovery
        for a in &planned {
            if mode == "plan" && !req.confirm && is_side_effect_action(&a.action_type) {
                action_results.push(json!({
                    "type": a.action_type,
                    "status": "proposed",
                    "args": a.args,
                }));
                pending_confirmation = true;
            } else {
                action_results.push(env.exec(&state, a).await);
            }
        }
    }

    if !dropped_set_base.is_empty() {
        let note = crate::checkpoint::dropped_follow_up_set_base_note();
        for action in &dropped_set_base {
            action_results.push(json!({
                "type": "set_base_model",
                "status": "skipped",
                "args": action.args,
                "result": { "note": note },
            }));
        }
        if !reply
            .to_ascii_lowercase()
            .contains("locked session checkpoint")
        {
            if reply.is_empty() {
                reply = note.to_string();
            } else {
                reply = format!("{reply}\n\n{note}");
            }
        }
    }

    if !lookup_results.is_empty() {
        let mut merged = lookup_results;
        merged.append(&mut action_results);
        action_results = merged;
    }

    // Aggregate convenience fields for the UI
    let mut ideas = Vec::new();
    let mut artifacts = Vec::new();
    let mut civitai_query = String::new();
    for ar in &action_results {
        if let Some(res) = ar.get("result") {
            if let Some(arr) = res.get("ideas").and_then(|i| i.as_array()) {
                for x in arr {
                    if let Some(s) = x.as_str() {
                        ideas.push(json!(s));
                    }
                }
            }
            if let Some(q) = res.get("query").and_then(|q| q.as_str()) {
                civitai_query = q.to_string();
            }
            if matches!(
                ar.get("type").and_then(|t| t.as_str()),
                Some("generate_image" | "generate_video")
            ) {
                artifacts.push(res.clone());
            }
            if let Some(batch) = res.get("results").and_then(|r| r.as_array()) {
                artifacts.extend(batch.iter().cloned());
            }
        }
    }
    // Search payload is already installed-first. Do not prepend the full library.
    let loras = collect_chat_lookup_cards(&action_results);

    // Close high-confidence LoRA match → auto-pin (Auto/YOLO) or propose (Plan).
    // Other lookup cards stay in `loras` for Workspace override.
    let pin_query = if !civitai_query.is_empty() {
        civitai_query.clone()
    } else {
        subject_query(&req.message)
    };
    let mut auto_pinned_name: Option<String> = None;
    let mut proposed_pin_name: Option<String> = None;
    if !req.confirm && !hold_for_drift {
        if let Some(card) = pick_high_confidence_lora_match(&loras, &pin_query, &env.loras).cloned()
        {
            let args = pin_args_from_lookup_card(&card);
            let name = card
                .get("name")
                .and_then(|n| n.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            if mode == "plan" {
                pending_confirmation = true;
                action_results.push(json!({
                    "type": "pin_lora",
                    "status": "proposed",
                    "args": args,
                }));
                // Not pinned until confirm — do not claim "Pinned …".
                proposed_pin_name = name;
            } else {
                let pin = PlannedAction {
                    action_type: "pin_lora".into(),
                    args,
                };
                let ar = env.exec(&state, &pin).await;
                if ar.get("status").and_then(|s| s.as_str()) == Some("executed") {
                    auto_pinned_name = name;
                }
                action_results.push(ar);
            }
        }
    }

    // Tool results arrive after the LLM reply — fold worker summaries into reply.
    let reply = enrich_reply_with_worker_results(&reply, &action_results);
    let reply = scrub_tool_noise(&reply);
    let effective_backend = env.backend.as_deref().or(req.backend.as_deref());
    let local_backend = effective_backend.is_some_and(|b| b.eq_ignore_ascii_case("local"));
    let base_name = if local_backend {
        local_base_display(&state).await
    } else {
        String::new()
    };
    let reply = if should_note_subject_lookup(
        lookup_searched,
        auto_pinned_name.is_some(),
        proposed_pin_name.is_some(),
    ) {
        note_subject_lookup(
            &reply,
            route.modality.as_str(),
            &loras,
            &env.loras,
            &base_name,
            auto_pinned_name.as_deref(),
            proposed_pin_name.as_deref(),
        )
    } else {
        reply
    };
    let lora_line = if local_backend {
        pinned_lora_footer(&env.loras)
    } else {
        String::new()
    };
    let reply = enrich_reply_with_route(
        &reply,
        &route,
        resolved_agent.as_deref(),
        &resolved_router,
        &resolved_image,
        &resolved_video,
        &action_results,
        effective_backend,
        &base_name,
        &lora_line,
        &mode,
    );
    let footer_backend = if local_backend { "local" } else { "cloud" };

    // Persist pins into the draft snapshot (session pins win on name).
    // A held fork keeps the previous draft: session pins and the local base
    // apply on the turn that continues the chat.
    if !hold_for_drift && !req.loras.is_empty() {
        let mut merged = draft.loras.clone();
        for pin in &req.loras {
            let name = pin.name.trim();
            if name.is_empty() {
                continue;
            }
            if let Some(existing) = merged
                .iter_mut()
                .find(|l| l.name.eq_ignore_ascii_case(name))
            {
                existing.name = name.to_string();
                existing.path = pin.path.clone();
                existing.scale = pin.scale as f64;
            } else {
                merged.push(crate::draft::DraftLora {
                    name: name.to_string(),
                    path: pin.path.clone(),
                    scale: pin.scale as f64,
                });
            }
        }
        draft.loras = merged;
    }
    if !hold_for_drift && !base_name.is_empty() && base_name != "none" {
        draft.base_model = Some(base_name.clone());
    }

    let first_artifact_id = artifacts
        .iter()
        .find_map(|a| a.get("artifactId").and_then(|id| id.as_str()));
    if first_artifact_id.is_some()
        || action_results.iter().any(|ar| {
            matches!(
                ar.get("type").and_then(|t| t.as_str()),
                Some("generate_image" | "generate_video" | "run_session")
            ) && ar.get("status").and_then(|s| s.as_str()) == Some("executed")
        })
    {
        let prompt_used = action_results
            .iter()
            .find_map(|ar| {
                if !matches!(
                    ar.get("type").and_then(|t| t.as_str()),
                    Some("generate_image" | "generate_video" | "run_session")
                ) {
                    return None;
                }
                ar.get("args")
                    .and_then(|a| a.get("prompt").or_else(|| a.get("goal")))
                    .and_then(|p| p.as_str())
                    .map(str::to_string)
            })
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                if draft.prompt.trim().is_empty() {
                    req.message.clone()
                } else {
                    draft.prompt.clone()
                }
            });
        draft = crate::draft::mark_generated(&draft, &prompt_used, first_artifact_id);
    } else if hold_for_drift {
        // Keep the previous draft until the user answers the fork suggestion.
    } else if draft.status == "ready" || draft.is_ready_status() {
        draft.status = "ready".into();
    } else if flow == crate::draft::Flow::Interview {
        draft.status = "interviewing".into();
    } else if draft.has_scene() && draft.interview.pending.is_empty() {
        draft.status = "ready".into();
    }

    let has_generate_action = action_results.iter().any(|ar| {
        matches!(
            ar.get("type").and_then(|t| t.as_str()),
            Some("generate_image" | "generate_video" | "run_session")
        )
    }) || planned.iter().any(|a| {
        matches!(
            a.action_type.as_str(),
            "generate_image" | "generate_video" | "run_session"
        )
    });
    let generate_fail = action_results.iter().find_map(|ar| {
        if ar.get("status").and_then(|s| s.as_str()) != Some("error") {
            return None;
        }
        if !matches!(
            ar.get("type").and_then(|t| t.as_str()),
            Some("generate_image" | "generate_video" | "run_session")
        ) {
            return None;
        }
        let err = ar.get("error").and_then(|e| e.as_str())?;
        let kind = crate::checkpoint::classify_generate_error(err);
        if kind == crate::checkpoint::GenerateFailKind::Other {
            None
        } else {
            Some(kind)
        }
    });
    let lock_pins: Vec<_> = req
        .loras
        .iter()
        .map(|lora| crate::checkpoint::PinFamily {
            name: lora.name.clone(),
            base_model: lora.base_model.clone(),
            kind: lora.kind.clone(),
        })
        .collect();
    let fail_questions = crate::checkpoint::classified_fail_questions(
        generate_fail,
        &lock_pins,
        &base_name,
        conflict_question.clone(),
    );
    if let Some(kind) = generate_fail.filter(|_| fail_questions.is_some()) {
        crate::checkpoint::apply_generate_fail_recover(&mut draft, kind);
        flow = crate::draft::Flow::Interview;
    }

    // Interview answer chips for Workspace. Confirm / hold / pin-conflict first.
    // classified_fail_questions overlays recover (and keeps conflict) so Generate
    // cannot retry the same file after a classified 500.
    // Plan mode: interview chips. Auto/YOLO: recover chips only; refine via estimator.
    let questions = if let Some(qs) = fail_questions {
        qs
    } else if !plan_mode {
        Vec::new()
    } else if let Some(question) = conflict_question.clone() {
        vec![question]
    } else if req.confirm || hold_for_drift || (pending_confirmation && has_generate_action) {
        Vec::new()
    } else {
        crate::draft::resolve_interview_questions(
            converse_questions.as_ref(),
            &draft,
            flow,
            has_generate_action || !artifacts.is_empty(),
        )
    };

    Ok(json!({
        "reply": reply,
        "actions": action_results,
        "pendingConfirmation": pending_confirmation,
        "question": question,
        "questions": questions,
        "ideas": ideas,
        "loras": loras,
        "civitaiQuery": if civitai_query.is_empty() { Value::Null } else { json!(civitai_query) },
        "artifacts": artifacts,
        "automationMode": mode,
        "flow": flow.as_str(),
        "draft": draft.to_value(),
        "forkSuggestion": fork_suggestion
            .as_ref()
            .map(crate::drift::suggestion_json)
            .unwrap_or(Value::Null),
        "route": route,
        "routeContext": {
            "backend": footer_backend,
            "base": if local_backend { json!(base_name) } else { Value::Null },
            "lora": if local_backend { json!(lora_line) } else { Value::Null },
            "mode": automation_mode_label(&mode),
        },
        "resolvedModels": {
            "agent": resolved_agent,
            "router": resolved_router,
            "image": resolved_image,
            "video": resolved_video,
        },
    }))
}

fn pinned_lora_footer(loras: &[LoraIn]) -> String {
    let names: Vec<&str> = loras
        .iter()
        .map(|l| l.name.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if names.is_empty() {
        "none".into()
    } else {
        names.join(", ")
    }
}

fn checkpoint_display_name(path: &str) -> String {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let stem = file
        .trim_end_matches(".safetensors")
        .trim_end_matches(".ckpt")
        .trim_end_matches(".pt");
    if stem.is_empty() {
        "none".into()
    } else {
        stem.replace('_', " ")
    }
}

async fn local_base_display(state: &AppState) -> String {
    let worker = state.worker.read().await;
    let Some(client) = worker.as_ref() else {
        return "none".into();
    };
    let active = match client.get_active_base().await {
        Ok(v) => v,
        Err(_) => return "none".into(),
    };
    let model_path = active
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let family = active
        .get("baseModel")
        .and_then(|b| b.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if model_path.is_empty() {
        return if family.is_empty() {
            "none".into()
        } else {
            family
        };
    }
    if let Ok(items) = client.list_checkpoints().await {
        if let Some(hit) = items.iter().find(|c| c.path == model_path) {
            if let Some(name) = hit.name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                return name.to_string();
            }
        }
    }
    checkpoint_display_name(&model_path)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerateRequest {
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: Option<String>,
    #[serde(default)]
    pub enhance: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub style_ref: Option<String>,
    #[serde(default)]
    pub loras: Vec<LoraIn>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub seed: Option<i64>,
    /// `picture` | `gif` | `video` — omit to infer from prompt.
    #[serde(default)]
    pub modality: Option<String>,
    /// Video duration seconds (OpenRouter), when supported.
    #[serde(default)]
    pub duration: Option<i64>,
    #[serde(default)]
    pub steps: Option<u32>,
    #[serde(default, alias = "guidance", alias = "guidanceScale")]
    pub cfg: Option<f64>,
    #[serde(default)]
    pub sampler: Option<String>,
    #[serde(default)]
    pub clip_skip: Option<u32>,
    #[serde(default, alias = "n")]
    pub quantity: Option<u32>,
    /// Repeat the last gallery sidecar (sampler, cfg, steps, clip skip, seed, …).
    #[serde(default)]
    pub reuse_meta: Option<bool>,
    /// Write request sampling fields into the shared generation store.
    #[serde(default)]
    pub persist_meta: Option<bool>,
    /// Still kind preset: concept, bust, sprite, tile, icon, albedo.
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub vae: Option<String>,
    #[serde(default)]
    pub adetailer: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct LoraIn {
    pub name: String,
    #[serde(default = "one")]
    pub scale: f32,
    /// Relative path on the worker (`loras/foo.safetensors`) when known.
    #[serde(default)]
    pub path: Option<String>,
    /// Civitai base family (SDXL 1.0, Pony, …) — used to pick a checkpoint.
    #[serde(default)]
    pub base_model: Option<String>,
    #[serde(default, deserialize_with = "deserialize_optional_i64")]
    pub version_id: Option<i64>,
    /// Civitai model id when known; non-numeric strings in JSON are dropped (legacy clients sent filenames).
    #[serde(default, deserialize_with = "deserialize_optional_i64")]
    pub model_id: Option<i64>,
    /// Trigger words from the pinned card. Merged into the generate prompt, never used as the subject.
    #[serde(default, alias = "triggerWord")]
    pub trigger_word: Option<String>,
    /// Character subject this pin was trained for, when the card names one.
    #[serde(default)]
    pub subject: Option<String>,
    /// `character`, `style`, or another card kind. Style pins do not raise a subject conflict.
    #[serde(default)]
    pub kind: Option<String>,
}

fn one() -> f32 {
    1.0
}

/// Session pins are LoRA/adapter paths only — never treat checkpoints/VAE as LoRAs.
fn session_lora_pins(loras: Vec<LoraIn>) -> Vec<LoraIn> {
    loras
        .into_iter()
        .filter(|l| {
            let path = l.path.as_deref().unwrap_or("").to_ascii_lowercase();
            if path.starts_with("checkpoints/") || path.starts_with("vae/") {
                return false;
            }
            let name = l.name.to_ascii_lowercase();
            !(name.contains("checkpoint") && path.is_empty())
        })
        .collect()
}

/// Fill missing path / modelType / ids on a pin_lora card from Installed worker assets.
async fn enrich_pin_card_from_installed(state: &AppState, card: Value) -> Value {
    let installed = installed_asset_values(state).await;
    resolve_pin_card_from_installed(card, &installed)
}

fn lora_file_stem(path: &str) -> String {
    path.rsplit(['/', '\\'])
        .next()
        .unwrap_or(path)
        .trim_end_matches(".safetensors")
        .to_ascii_lowercase()
}

fn resolve_pin_card_from_installed(mut card: Value, installed: &[Value]) -> Value {
    let path = card
        .get("path")
        .or_else(|| card.get("destPath"))
        .and_then(|p| p.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let model_type = card
        .get("modelType")
        .or_else(|| card.get("kind"))
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let has_path = !path.is_empty();
    let has_type = !model_type.is_empty();
    if installed.is_empty() {
        // Default type so name-only pins still sanitize as LoRA.
        if !has_type {
            if let Some(obj) = card.as_object_mut() {
                obj.insert("modelType".into(), json!("LORA"));
            }
        }
        return card;
    }
    let want_stem = lora_file_stem(&path);
    let path_on_installed = has_path
        && !want_stem.is_empty()
        && installed.iter().any(|a| {
            a.get("path")
                .and_then(|p| p.as_str())
                .is_some_and(|p| lora_file_stem(p) == want_stem)
        });
    if path_on_installed && has_type {
        return card;
    }

    let name = card
        .get("name")
        .and_then(|n| n.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let model_id = card
        .get("modelId")
        .and_then(|x| json_i64(Some(x)))
        .or_else(|| card.get("id").and_then(|x| json_i64(Some(x))));
    let version_id = card.get("versionId").and_then(|x| json_i64(Some(x)));
    let file_hint = name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(name.as_str())
        .trim_end_matches(".safetensors")
        .to_string();

    let hit = installed.iter().find(|a| {
        let a_mid = a.get("modelId").and_then(|x| json_i64(Some(x)));
        let a_vid = a.get("versionId").and_then(|x| json_i64(Some(x)));
        if model_id.is_some() && a_mid == model_id {
            return true;
        }
        if version_id.is_some() && a_vid == version_id {
            return true;
        }
        let a_path = a.get("path").and_then(|p| p.as_str()).unwrap_or("");
        if has_path && a_path == path {
            return true;
        }
        if !file_hint.is_empty() {
            let a_name = a
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let a_file = a_path
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("")
                .trim_end_matches(".safetensors")
                .to_ascii_lowercase();
            // Exact stem match first. Substring matches require a long enough
            // needle so short stems like "xl" / "v1" / "" cannot win.
            if a_file == file_hint {
                return true;
            }
            if file_hint.len() >= 8 && (a_name.contains(&file_hint) || a_file.contains(&file_hint))
            {
                return true;
            }
            if a_file.len() >= 8 && file_hint.contains(&a_file) {
                return true;
            }
        }
        false
    });

    let Some(hit) = hit else {
        if !has_type {
            if let Some(obj) = card.as_object_mut() {
                obj.insert("modelType".into(), json!("LORA"));
            }
        }
        return card;
    };

    if let Some(obj) = card.as_object_mut() {
        if !has_path || !path_on_installed {
            if let Some(p) = hit.get("path").and_then(|p| p.as_str()) {
                obj.insert("path".into(), json!(p));
            }
        }
        if !has_type {
            let t = hit
                .get("modelType")
                .or_else(|| hit.get("kind"))
                .and_then(|t| t.as_str())
                .unwrap_or("LORA");
            obj.insert("modelType".into(), json!(t));
        }
        if obj
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("")
            .is_empty()
        {
            if let Some(n) = hit.get("name").and_then(|n| n.as_str()) {
                obj.insert("name".into(), json!(n));
            }
        }
        if obj.get("baseModel").is_none() {
            if let Some(b) = hit.get("baseModel").and_then(|b| b.as_str()) {
                obj.insert("baseModel".into(), json!(b));
            }
        }
        if obj.get("modelId").is_none() {
            if let Some(id) = hit.get("modelId").and_then(|x| json_i64(Some(x))) {
                obj.insert("modelId".into(), json!(id));
            }
        }
        if obj.get("versionId").is_none() {
            if let Some(id) = hit.get("versionId").and_then(|x| json_i64(Some(x))) {
                obj.insert("versionId".into(), json!(id));
            }
        }
        if obj.get("thumbnailUrl").is_none() {
            if let Some(u) = hit.get("thumbnailUrl").and_then(|u| u.as_str()) {
                obj.insert("thumbnailUrl".into(), json!(u));
            }
        }
        if obj.get("scale").is_none() {
            obj.insert("scale".into(), json!(1.0));
        }
    }
    card
}

pub async fn generate(
    State(state): State<AppState>,
    Json(req): Json<GenerateRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    run_generate(&state, req).await.map(Json)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeriesRequest {
    pub goal: String,
    #[serde(default)]
    pub style_ref: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub loras: Vec<LoraIn>,
}

/// Short still series — same planner as the chat `run_session` action.
pub async fn generate_series(
    State(state): State<AppState>,
    Json(req): Json<SeriesRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    let goal = req.goal.trim();
    if goal.is_empty() {
        return Err(ApiError::Msg("missing goal".into()));
    }
    let image = state.config.read().await.image_model.clone();
    let action = PlannedAction {
        action_type: "run_session".into(),
        args: json!({
            "goal": goal,
            "styleRef": req.style_ref,
        }),
    };
    let pins = session_lora_pins(req.loras);
    let v = execute_chat_action(
        &state,
        &action,
        &pins,
        Some(image.as_str()),
        None,
        req.backend.as_deref(),
    )
    .await;
    if v.get("status").and_then(|s| s.as_str()) == Some("error") {
        let msg = v
            .get("error")
            .and_then(|e| e.as_str())
            .unwrap_or("series generation failed");
        return Err(ApiError::Msg(msg.to_string()));
    }
    Ok(Json(v))
}

pub async fn run(
    State(state): State<AppState>,
    Json(mut req): Json<GenerateRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    let route_system = load_instruction_raw(&state, "route").await;
    let (route, configured_image, privacy, alignment, auto_fallbacks) = {
        let or = state.openrouter.read().await;
        let router_cfg = or.configured_router_model().to_string();
        let configured_image = or.configured_image_model().to_string();
        let privacy = or.privacy().clone();
        let alignment = or.alignment().clone();
        let auto_fallbacks = or.auto_fallbacks().clone();
        let route = crate::router::classify_prefs(
            &or,
            &route_system,
            &req.prompt,
            "",
            &router_cfg,
            &privacy,
            &alignment,
            &auto_fallbacks,
        )
        .await;
        (route, configured_image, privacy, alignment, auto_fallbacks)
    };
    if req.modality.is_none() && route.modality.is_motion() {
        req.modality = Some(route.modality.as_str().into());
    }

    // Auto-plan when backend/model unset — still respect Freya router for image model.
    // Skip cloud model fill when the client already pinned Local (use worker active base).
    let pinned_local = req.backend.as_deref() == Some("local");
    if req.backend.as_deref().unwrap_or("auto") == "auto" && req.model.is_none() {
        let system = load_instruction_toned(&state, "plan").await;
        let or = state.openrouter.read().await;
        if let Ok(plan_txt) = or.chat(&system, &req.prompt, None).await {
            if let Ok(plan) = serde_json::from_str::<serde_json::Value>(
                plan_txt
                    .trim()
                    .trim_start_matches("```json")
                    .trim_start_matches("```")
                    .trim_end_matches("```")
                    .trim(),
            ) {
                if let Some(b) = plan.get("backend").and_then(|x| x.as_str()) {
                    req.backend = Some(b.into());
                }
                if let Some(m) = plan.get("model").and_then(|x| x.as_str()) {
                    let default_image = crate::router::resolve_image_model_choice_prefs(
                        None,
                        &route,
                        &configured_image,
                        &privacy,
                        &alignment,
                        &auto_fallbacks,
                    );
                    let resolved = crate::openrouter::resolve_image_model(m, &default_image);
                    if resolved != m {
                        tracing::debug!(
                            planner_model = %m,
                            resolved = %resolved,
                            "ignored non-image planner model"
                        );
                    }
                    req.model = Some(resolved);
                }
                if let Some(s) = plan.get("styleId").and_then(|x| x.as_str()) {
                    req.style_ref = Some(s.into());
                }
                if req.enhance.is_none() {
                    if let Some(e) = plan.get("enhanceMode").and_then(|x| x.as_str()) {
                        req.enhance = Some(e.into());
                    }
                }
            }
        }
    }
    // Local + Auto: leave model unset so run_generate uses the worker active checkpoint.
    // OpenRouter path still needs a concrete image model id.
    if req.model.is_none() && !pinned_local && req.backend.as_deref() != Some("local") {
        req.model = Some(crate::router::resolve_image_model_choice_prefs(
            None,
            &route,
            &configured_image,
            &privacy,
            &alignment,
            &auto_fallbacks,
        ));
    }
    run_generate(&state, req).await.map(Json)
}

/// Parse sampler/size from the user prompt; send the trigger-stamped text.
fn image_generate_request_stamped(
    settings_prompt: String,
    args: &Value,
    backend: String,
    model: Option<String>,
    style_ref: Option<String>,
    loras: Vec<LoraIn>,
) -> GenerateRequest {
    let stamped_prompt = args
        .get("prompt")
        .and_then(|p| p.as_str())
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .unwrap_or(settings_prompt.as_str())
        .to_string();
    let mut req = image_generate_request(settings_prompt, args, backend, model, style_ref, loras);
    req.prompt = stamped_prompt;
    req
}

fn image_generate_request(
    prompt: String,
    args: &Value,
    backend: String,
    model: Option<String>,
    style_ref: Option<String>,
    loras: Vec<LoraIn>,
) -> GenerateRequest {
    let from_args = crate::genmeta::patch_from_value(args);
    let from_text = crate::genmeta::patch_from_message(&prompt);
    let pick_s = |a: &Option<String>, b: &Option<String>| a.clone().or_else(|| b.clone());
    let reuse = args.get("reuse").and_then(|v| v.as_bool()).unwrap_or(false)
        || args
            .get("reuseMeta")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        || crate::genmeta::wants_reuse(&prompt);
    let persist = match args.get("persistMeta").and_then(|v| v.as_bool()) {
        Some(flag) => flag,
        None => from_args.any() || from_text.any(),
    };
    GenerateRequest {
        prompt,
        negative_prompt: pick_s(&from_args.negative_prompt, &from_text.negative_prompt),
        enhance: pick_s(&from_args.enhance, &from_text.enhance),
        backend: Some(backend),
        model,
        style_ref,
        loras,
        size: pick_s(&from_args.size, &from_text.size).and_then(|s| crate::genmeta::clean_size(&s)),
        seed: if from_args.clear_seed {
            None
        } else {
            from_args.seed.or(from_text.seed)
        },
        modality: Some("picture".into()),
        duration: None,
        steps: from_args.steps.or(from_text.steps),
        cfg: from_args.cfg.or(from_text.cfg),
        sampler: pick_s(&from_args.sampler, &from_text.sampler),
        clip_skip: from_args.clip_skip.or(from_text.clip_skip),
        quantity: from_args.quantity.or(from_text.quantity),
        vae: pick_s(&from_args.vae, &from_text.vae),
        adetailer: from_args.adetailer.clone().or(from_text.adetailer.clone()),
        reuse_meta: Some(reuse),
        persist_meta: Some(persist),
        kind: args
            .get("kind")
            .and_then(|k| k.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
    }
}

struct PreparedGen {
    sampler: String,
    cfg: f64,
    steps: u32,
    clip_skip: u32,
    negative: Option<String>,
    seed: i64,
    size: Option<String>,
    quantity: u32,
    source: String,
    source_label: String,
    vae: Option<String>,
    adetailer: Option<serde_json::Value>,
}

struct SelAsset {
    kind: &'static str,
    name: String,
    version_id: Option<i64>,
    base: Option<String>,
}

fn pin_version(pin: &Value) -> Option<i64> {
    pin.get("versionId")
        .and_then(|v| v.as_i64())
        .or_else(|| pin.get("version_id").and_then(|v| v.as_i64()))
}

fn sel_from_pin(pin: &Value) -> Option<SelAsset> {
    if !crate::studio::is_pinnable(pin) {
        return None;
    }
    let name = pin
        .get("name")
        .and_then(|n| n.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if name.is_empty() {
        return None;
    }
    Some(SelAsset {
        kind: "lora",
        name,
        version_id: pin_version(pin),
        base: pin
            .get("baseModel")
            .and_then(|b| b.as_str())
            .map(str::to_string),
    })
}

async fn selection_assets(state: &AppState, req: &GenerateRequest) -> (Vec<SelAsset>, String) {
    let pins = state.config.read().await.studio.pinned_loras.clone();
    let mut assets = Vec::new();
    if req.loras.is_empty() {
        for pin in &pins {
            if let Some(sel) = sel_from_pin(pin) {
                assets.push(sel);
            }
        }
    } else {
        for lora in &req.loras {
            let matched = pins.iter().find(|pin| {
                let name = pin.get("name").and_then(|n| n.as_str()).unwrap_or("");
                let path = pin.get("path").and_then(|p| p.as_str()).unwrap_or("");
                name.eq_ignore_ascii_case(&lora.name)
                    || path == lora.path.as_deref().unwrap_or("")
                    || path.ends_with(&format!("/{}.safetensors", lora.name))
            });
            assets.push(SelAsset {
                kind: "lora",
                name: lora.name.clone(),
                version_id: lora.version_id.or_else(|| matched.and_then(pin_version)),
                base: lora.base_model.clone().or_else(|| {
                    matched
                        .and_then(|p| p.get("baseModel"))
                        .and_then(|b| b.as_str())
                        .map(str::to_string)
                }),
            });
        }
    }
    let mut family = assets
        .iter()
        .find_map(|a| a.base.clone())
        .unwrap_or_default();
    if let Some(client) = state.worker.read().await.as_ref() {
        if let Ok(active) = client.get_active_base().await {
            let model_path = active
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or("")
                .to_string();
            let base = active
                .get("baseModel")
                .and_then(|b| b.as_str())
                .map(str::to_string);
            if family.is_empty() {
                family = base.clone().unwrap_or_default();
            }
            let mut version_id = None;
            if let Ok(cps) = client.list_checkpoints().await {
                if let Some(hit) = cps.iter().find(|c| c.path == model_path) {
                    version_id = hit.version_id;
                    if family.is_empty() {
                        family = hit.base_model.clone().unwrap_or_default();
                    }
                }
            }
            if !model_path.is_empty() || version_id.is_some() {
                assets.push(SelAsset {
                    kind: "checkpoint",
                    name: checkpoint_display_name(&model_path),
                    version_id,
                    base,
                });
            }
        }
    }
    (assets, family)
}

fn selection_key(assets: &[SelAsset], family: &str) -> String {
    if assets.is_empty() {
        return format!("family:{family}");
    }
    assets
        .iter()
        .map(|a| {
            format!(
                "{}:{}:{}:{}",
                a.kind,
                a.version_id.unwrap_or(0),
                a.name,
                a.base.as_deref().unwrap_or("")
            )
        })
        .collect::<Vec<_>>()
        .join("|")
}

async fn recommend_current(
    state: &AppState,
    req: &GenerateRequest,
) -> crate::genmeta::RecommendedGen {
    let (assets, family) = selection_assets(state, req).await;
    let civ_ok = state.civitai.read().await.configured();
    if civ_ok {
        for kind in ["lora", "checkpoint"] {
            for asset in assets.iter().filter(|a| a.kind == kind) {
                let Some(vid) = asset.version_id else {
                    continue;
                };
                let fetched = {
                    let civ = state.civitai.read().await;
                    civ.version_example(vid).await
                };
                let Ok(ver) = fetched else {
                    continue;
                };
                let base = ver
                    .base_model
                    .clone()
                    .or_else(|| asset.base.clone())
                    .unwrap_or_else(|| family.clone());
                if ver
                    .example
                    .as_ref()
                    .map(|e| e.has_sampling())
                    .unwrap_or(false)
                {
                    let label = match &ver.model_name {
                        Some(n) if !n.is_empty() => format!("{n} {}", ver.version_name),
                        _ => format!("{} {}", asset.name, ver.version_name),
                    };
                    return crate::genmeta::recommend_from_example(
                        ver.example.as_ref(),
                        &base,
                        &label,
                    );
                }
            }
        }
    }
    let base = if family.is_empty() {
        assets
            .iter()
            .find_map(|a| a.base.clone())
            .unwrap_or_default()
    } else {
        family
    };
    crate::genmeta::recommend_from_example(None, &base, "")
}

async fn persist_series_settings(state: &AppState, req: &GenerateRequest) {
    {
        let mut cfg = state.config.write().await;
        let stored = &mut cfg.studio.generation;
        if let Some(s) = req.sampler.clone().filter(|s| !s.trim().is_empty()) {
            stored.sampler = Some(s);
        }
        if let Some(c) = req.cfg {
            stored.cfg = Some(crate::genmeta::clamp_cfg(c));
        }
        if let Some(s) = req.steps {
            stored.steps = Some(crate::genmeta::clamp_steps(s));
        }
        if let Some(c) = req.clip_skip {
            stored.clip_skip = Some(crate::genmeta::clamp_clip(c));
        }
        if let Some(n) = req.negative_prompt.clone() {
            let t = n.trim();
            stored.negative_prompt = if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            };
        }
        if let Some(seed) = req.seed {
            stored.seed = Some(seed);
        }
        if let Some(sz) = req.size.as_deref().and_then(crate::genmeta::clean_size) {
            stored.size = Some(sz);
        }
        if let Some(v) = req.vae.clone().filter(|s| !s.trim().is_empty()) {
            stored.vae = Some(v);
        }
        if let Some(v) = req.adetailer.clone() {
            stored.adetailer = Some(v);
        }
        stored.locked = true;
        stored.source = Some("agent".into());
        stored.source_label = Some("Set from chat".into());
    }
    let _ = state.persist_secrets().await;
}

async fn write_generation(state: &AppState, settings: &crate::genmeta::GenerationSettings) {
    {
        let mut cfg = state.config.write().await;
        cfg.studio.generation = settings.clone();
    }
    let _ = state.persist_secrets().await;
}

async fn prepare_generation(
    state: &AppState,
    req: &mut GenerateRequest,
    client_size: Option<String>,
    style_size: Option<String>,
) -> PreparedGen {
    if req.reuse_meta.unwrap_or(false) && crate::genmeta::reuse_command_only(&req.prompt) {
        if let Ok(Some(last)) = state.gallery.latest_generation().await {
            if !last.prompt.trim().is_empty() {
                req.prompt = last.prompt.clone();
            }
        }
    }

    let mut stored = state.config.read().await.studio.generation.clone();
    if req.reuse_meta.unwrap_or(false) {
        if let Ok(Some(last)) = state.gallery.latest_generation().await {
            if let Some(s) = last.sampler.clone().filter(|s| !s.trim().is_empty()) {
                stored.sampler = Some(s);
            }
            if let Some(c) = last.cfg {
                stored.cfg = Some(c);
            }
            if let Some(s) = last.steps {
                stored.steps = Some(s);
            }
            if let Some(c) = last.clip_skip {
                stored.clip_skip = Some(c);
            }
            stored.negative_prompt = last.negative_prompt.clone();
            stored.seed = last.seed.or(stored.seed);
            if let Some(sz) = last.size.clone() {
                stored.size = Some(sz);
            }
            if let Some(q) = last.quantity {
                stored.quantity = Some(q);
            }
            stored.locked = true;
            stored.source = Some("last".into());
            stored.source_label = Some(format!(
                "Reused from the last image{}",
                last.seed
                    .map(|s| format!(" (seed {s})"))
                    .unwrap_or_default()
            ));
            write_generation(state, &stored).await;
        }
    }

    let (assets, family) = selection_assets(state, req).await;
    let key = selection_key(&assets, &family);
    let refresh = !req.reuse_meta.unwrap_or(false)
        && !stored.locked
        && (!stored.sampling_complete() || stored.recommend_key.as_deref() != Some(key.as_str()));
    let fill_gaps =
        !req.reuse_meta.unwrap_or(false) && stored.locked && !stored.sampling_complete();
    if refresh || fill_gaps {
        let rec = recommend_current(state, req).await;
        if refresh {
            stored.apply_recommendation(&rec, &key);
            write_generation(state, &stored).await;
        } else {
            if stored
                .sampler
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .is_none()
            {
                stored.sampler = Some(rec.sampler);
            }
            if stored.cfg.is_none() {
                stored.cfg = Some(rec.cfg);
            }
            if stored.steps.is_none() {
                stored.steps = Some(rec.steps);
            }
            if stored.clip_skip.is_none() {
                stored.clip_skip = Some(rec.clip_skip);
            }
            write_generation(state, &stored).await;
        }
    }

    let mut working = stored.clone();
    if let Some(s) = req.sampler.clone().filter(|s| !s.trim().is_empty()) {
        working.sampler = Some(s);
    }
    if let Some(c) = req.cfg {
        working.cfg = Some(crate::genmeta::clamp_cfg(c));
    }
    if let Some(s) = req.steps {
        working.steps = Some(crate::genmeta::clamp_steps(s));
    }
    if let Some(c) = req.clip_skip {
        working.clip_skip = Some(crate::genmeta::clamp_clip(c));
    }
    if let Some(n) = req.negative_prompt.clone() {
        working.negative_prompt = {
            let t = n.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        };
    }
    if let Some(seed) = req.seed {
        working.seed = Some(seed);
    }
    if crate::draft::should_refresh_seed_for_follow_up(&req.prompt, req.reuse_meta.unwrap_or(false))
        && req.seed.is_none()
    {
        working.seed = None;
    }
    if let Some(q) = req.quantity {
        working.quantity = Some(crate::genmeta::clamp_quantity(q));
    }
    if let Some(sz) = client_size.as_deref().and_then(crate::genmeta::clean_size) {
        working.size = Some(sz);
    }
    if let Some(v) = req.vae.clone().filter(|s| !s.trim().is_empty()) {
        working.vae = Some(v);
    }
    if let Some(v) = req.adetailer.clone() {
        working.adetailer = Some(v);
    }

    if req.persist_meta.unwrap_or(false) && !req.reuse_meta.unwrap_or(false) {
        working.locked = true;
        working.source = Some("agent".into());
        working.source_label = Some("Set from chat".into());
        write_generation(state, &working).await;
    }

    let fam = crate::genmeta::family_default(&family);
    let sampler = working
        .sampler
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| fam.sampler.into());
    let cfg = crate::genmeta::clamp_cfg(working.cfg.unwrap_or(fam.cfg));
    let steps = crate::genmeta::clamp_steps(working.steps.unwrap_or(fam.steps));
    let clip_skip = crate::genmeta::clamp_clip(working.clip_skip.unwrap_or(fam.clip_skip));
    let seed = working.seed.unwrap_or_else(crate::genmeta::random_seed);
    let quantity = crate::genmeta::clamp_quantity(working.quantity.unwrap_or(1));
    let size = working
        .size
        .clone()
        .or_else(|| style_size.as_deref().and_then(crate::genmeta::clean_size));
    PreparedGen {
        sampler,
        cfg,
        steps,
        clip_skip,
        negative: working.negative_prompt.clone(),
        seed,
        size,
        quantity,
        source: working.source.clone().unwrap_or_else(|| "family".into()),
        source_label: working
            .source_label
            .clone()
            .unwrap_or_else(|| fam_label_fallback(&fam)),
        vae: working.vae.clone(),
        adetailer: working.adetailer.clone(),
    }
}

fn fam_label_fallback(fam: &crate::genmeta::FamilyDefault) -> String {
    format!("Family default ({})", fam.label)
}

async fn run_generate(state: &AppState, mut req: GenerateRequest) -> ApiResult<serde_json::Value> {
    if let Some(raw) = req.kind.clone() {
        let t = raw.trim();
        if t.is_empty() {
            req.kind = None;
        } else {
            req.kind = Some(crate::job_pack::parse_still_kind(t).map_err(ApiError::Msg)?);
        }
    }
    let pack = state.config.read().await.studio.job_pack.clone();
    if crate::job_pack::applies_still_pack(req.kind.as_deref(), req.modality.as_deref())
        && req
            .size
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_none()
    {
        if let Some(sz) = crate::job_pack::resolve_size(None, req.kind.as_deref(), pack.as_ref()) {
            req.size = Some(sz);
        }
    }
    let client_size = req.size.clone();
    req.loras = session_lora_pins(std::mem::take(&mut req.loras));
    let styles = styles::load_styles(&state.packs_dir)
        .await
        .unwrap_or_default();
    let style: Option<StylePack> = req
        .style_ref
        .as_ref()
        .and_then(|id| styles.into_iter().find(|s| s.id == *id));

    if let Some(ref s) = style {
        if req.model.is_none() {
            req.model = s.open_router_model.clone().or(s.local_checkpoint.clone());
        }
        if req.backend.is_none() || req.backend.as_deref() == Some("auto") {
            req.backend = Some(s.backend.clone());
        }
        if req.size.is_none() {
            req.size = s.recommended_size.clone();
        }
        if req.loras.is_empty() {
            req.loras = s
                .loras
                .iter()
                .map(|l| LoraIn {
                    name: l.name.clone(),
                    scale: l.scale,
                    path: None,
                    base_model: None,
                    version_id: None,
                    model_id: None,
                    trigger_word: None,
                    subject: None,
                    kind: None,
                })
                .collect();
        }
        if let Some(tw) = &s.trigger_words {
            if !req.prompt.contains(tw) {
                req.prompt = format!("{tw}, {}", req.prompt);
            }
        }
    }
    req.loras = session_lora_pins(std::mem::take(&mut req.loras));

    // LoRAs only apply on the local worker — prefer local when weights are pinned and a worker exists.
    if !req.loras.is_empty()
        && (req.backend.is_none() || req.backend.as_deref() == Some("auto"))
        && local_worker_ready(state).await
    {
        req.backend = Some("local".into());
    }

    if req.backend.as_deref() == Some("local") {
        let alignment = state.config.read().await.alignment_prefs();
        if !crate::router::adult_prompt_allowed(&alignment, &req.prompt) {
            return Err(ApiError::Msg(
                crate::router::ADULT_SETTING_REQUIRED.to_string(),
            ));
        }
    }

    let style_size = if client_size.is_none() {
        req.size.clone()
    } else {
        None
    };
    let prepared = prepare_generation(state, &mut req, client_size, style_size).await;
    let base_prompt = req.prompt.clone();
    if !req.loras.is_empty() && req.backend.as_deref() == Some("local") {
        req.prompt = crate::draft::prompt_with_pin_triggers(&req.prompt, &pin_hints(&req.loras));
    }
    req.negative_prompt = prepared.negative.clone();
    req.seed = Some(prepared.seed);
    req.size = prepared.size.clone();
    req.sampler = Some(prepared.sampler.clone());
    req.cfg = Some(prepared.cfg);
    req.steps = Some(prepared.steps);
    req.clip_skip = Some(prepared.clip_skip);
    req.quantity = Some(prepared.quantity);
    req.vae = prepared.vae.clone();
    req.adetailer = prepared.adetailer.clone();

    let backend = req.backend.clone().unwrap_or_else(|| "openrouter".into());
    let (stored_locked, stored_enhance) = {
        let cfg = state.config.read().await;
        (
            cfg.studio.generation.locked,
            cfg.studio.generation.enhance.clone(),
        )
    };
    let enhance = crate::prefs::resolve_generate_enhance(
        req.enhance.as_deref(),
        stored_enhance.as_deref(),
        stored_locked,
    );
    let enhance_on = crate::prefs::enhance_enabled(&enhance);
    let (alignment, privacy, auto_fallbacks, chat_pin) = {
        let cfg = state.config.read().await;
        (
            cfg.alignment_prefs(),
            cfg.privacy_prefs(),
            cfg.auto_fallbacks_prefs(),
            cfg.chat_model.clone(),
        )
    };
    let mut final_prompt = req.prompt.clone();
    let mut enhanced = None;

    // Local generate always rewrites when enhance is on. Ordinary text uses the
    // balanced Auto agent (or an explicit pin). An adult scene uses the
    // uncensored writer so the worker gets a checkpoint prompt, not a refusal.
    // Cloud image generation still uses the configured chat model.
    if crate::prefs::enhance_enabled(&enhance) {
        let modality_for_writer = resolve_generate_modality(&req);
        let worker_ready = local_worker_ready(state).await;
        // Local stills, and Auto GIF (the worker path), use the local writer.
        // Ordinary text stays on the baseline model. Adult text uses Cydonia/Dolphin.
        let local =
            routes_to_local_worker(req.backend.as_deref(), modality_for_writer, worker_ready);
        let mode = if enhance == "prompt-sd" || local {
            "prompt-sd"
        } else {
            "prompt-prose"
        };
        let mut system = load_instruction_toned(state, mode).await;
        let path = if local {
            Some(crate::router::local_enhance_path(
                &req.prompt,
                &alignment,
                Some(&chat_pin),
                &privacy,
                &auto_fallbacks,
            ))
        } else {
            None
        };
        if path.as_ref().is_some_and(|p| p.adult) {
            system.push_str(crate::prefs::LOCAL_ADULT_ENHANCE_CLAUSE);
        }
        let pool = community_shared_tags_for_pins(state, &req.loras, &req.prompt).await;
        if !pool.0.is_empty() {
            system.push_str("\nCommunity posts for this LoRA that match the request often use: ");
            system.push_str(&pool.0.join(", "));
            system.push_str(
                ". When Show NSFW or uncensored is on, a nude ask should include anatomy tags from matching community posts. Weight tags that match the user's words and the pin's trigger words. They can add or drop tags in a follow-up. Pick only tags that fit. Do not change the subject.",
            );
        }
        let or = state.openrouter.read().await;
        let first = path.as_ref().map(|p| p.model.as_str());
        let rewritten = match or.chat(&system, &req.prompt, first).await {
            Ok(text) => Some(text),
            Err(e) => {
                tracing::debug!(error = %e, "prompt rewrite failed");
                None
            }
        };
        if let Some(p) = &path {
            tracing::info!(adult = p.adult, model = %p.model, "local prompt-sd writer");
            if p.adult {
                let accepted = rewritten
                    .as_deref()
                    .map(normalize_sd_rewrite)
                    .filter(|t| adult_rewrite_ok(t, &req.prompt));
                if let Some(text) = accepted {
                    final_prompt = text.clone();
                    enhanced = Some(text);
                } else if let Some(retry_model) =
                    adult_retry_model(&p.model, &privacy, &auto_fallbacks)
                {
                    tracing::info!(
                        first = %p.model,
                        retry = %retry_model,
                        "local adult prompt rewrite retry"
                    );
                    let retry = or.chat(&system, &req.prompt, Some(&retry_model)).await.ok();
                    if let Some(text) = retry
                        .as_deref()
                        .map(normalize_sd_rewrite)
                        .filter(|t| adult_rewrite_ok(t, &req.prompt))
                    {
                        final_prompt = text.clone();
                        enhanced = Some(text);
                    } else {
                        // A failed or refused rewrite must not abort the generate.
                        // The worker still receives the user's scene.
                        tracing::warn!(
                            first = %p.model,
                            retry = %retry_model,
                            "local adult prompt rewrite unusable; using the original scene"
                        );
                    }
                } else {
                    tracing::warn!(
                        model = %p.model,
                        "local adult prompt rewrite unusable; using the original scene"
                    );
                }
            } else if let Some(text) = rewritten.as_deref().map(normalize_sd_rewrite) {
                if !text.is_empty() && !looks_like_model_refusal(&text) {
                    final_prompt = text.clone();
                    enhanced = Some(text);
                }
            }
        } else if let Some(text) = rewritten {
            enhanced = Some(text.clone());
            final_prompt = text;
        }
    }
    if req.backend.as_deref() == Some("local") {
        final_prompt =
            crate::draft::prompt_with_pin_triggers(&final_prompt, &pin_hints(&req.loras));
    }

    let modality = resolve_generate_modality(&req);
    struct Batch {
        images: Vec<(Vec<u8>, i64)>,
        mime: String,
        model: String,
        backend: String,
        base_model: Option<String>,
        checkpoint_path: Option<String>,
        sampler_applied: Option<String>,
        sampler_note: Option<String>,
        clip_skip_applied: bool,
        steps: u32,
        cfg: f64,
    }
    let batch = if modality.is_motion() {
        let motion = run_motion_generate(state, &req, &final_prompt, modality).await?;
        let seed = motion
            .applied
            .as_ref()
            .and_then(|a| a.images.first())
            .and_then(|i| i.seed)
            .unwrap_or(prepared.seed);
        let (steps, cfg, applied, note, clip_ok) = motion
            .applied
            .as_ref()
            .map(|a| {
                (
                    a.steps.unwrap_or(prepared.steps),
                    a.guidance.unwrap_or(prepared.cfg),
                    a.scheduler.clone().or(a.sampler.clone()),
                    a.sampler_note.clone(),
                    a.clip_skip_applied.unwrap_or(false),
                )
            })
            .unwrap_or_else(|| {
                (
                    prepared.steps,
                    prepared.cfg,
                    None,
                    Some(
                        "recorded only; this path does not apply sampler, steps, or clip skip"
                            .into(),
                    ),
                    false,
                )
            });
        Batch {
            images: vec![(motion.bytes, seed)],
            mime: motion.mime,
            model: motion.model,
            backend: motion.backend,
            base_model: None,
            checkpoint_path: None,
            sampler_applied: applied,
            sampler_note: note,
            clip_skip_applied: clip_ok,
            steps,
            cfg,
        }
    } else if backend == "local" {
        let worker = state.worker.read().await;
        let client = worker.as_ref().ok_or(ApiError::NoWorker)?;
        // Prefer installed basename for lora_request so it matches on-disk files.
        let loras: Vec<LoraWeight> = req
            .loras
            .iter()
            .map(|l| {
                let lora_name = l
                    .path
                    .as_deref()
                    .and_then(|p| std::path::Path::new(p).file_stem())
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(l.name.as_str())
                    .to_string();
                LoraWeight {
                    lora_name,
                    lora_scale: l.scale,
                }
            })
            .collect();
        // Resolve base checkpoint: explicit local path → worker active → LoRA baseModel hint.
        // Never forward Auto / OpenRouter cloud ids / router prose as Diffusers repo ids.
        let mut model = crate::base_models::filter_local_model(req.model.as_deref());
        if model.is_none() {
            if let Some(raw) = req
                .model
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                tracing::debug!(
                    ignored_model = %raw,
                    "local generate ignored non-checkpoint model; using worker active base"
                );
            }
        }
        let mut active_base_label: Option<String> = None;
        if let Ok(active) = client.get_active_base().await {
            active_base_label = active
                .get("baseModel")
                .and_then(|x| x.as_str())
                .map(str::to_string);
            if model.is_none() {
                if let Some(m) = active.get("model").and_then(|x| x.as_str()) {
                    if !m.is_empty() {
                        model = Some(m.to_string());
                    }
                }
            }
        }
        if model.is_none() {
            let hints: Vec<_> = req
                .loras
                .iter()
                .map(|l| crate::base_models::LoraBaseHint {
                    base_model: l.base_model.clone(),
                })
                .collect();
            model = crate::base_models::resolve_model_from_loras(&hints);
        }
        if let (Some(active_b), Some(lora_b)) = (
            active_base_label.as_deref(),
            req.loras.iter().find_map(|l| l.base_model.as_deref()),
        ) {
            if !crate::base_models::bases_compatible(active_b, lora_b) {
                tracing::warn!(
                    active = %active_b,
                    lora_base = %lora_b,
                    "active worker base may not match pinned LoRA baseModel"
                );
            }
        }
        let worker_prompt = if loras.is_empty() {
            final_prompt.clone()
        } else {
            crate::genmeta::strip_a1111_resource_tags(&final_prompt)
        };
        let call = crate::worker::GenCall {
            prompt: worker_prompt.clone(),
            model: model.clone(),
            loras,
            size: req.size.clone(),
            seed: req.seed,
            negative: req.negative_prompt.clone(),
            steps: req.steps,
            guidance: req.cfg,
            sampler: req.sampler.clone(),
            clip_skip: req.clip_skip,
            quantity: req.quantity,
            vae: req.vae.clone(),
            adetailer: req.adetailer.clone(),
        };
        let result = client.generate(&call).await.map_err(ApiError::from)?;
        let images = result
            .images
            .iter()
            .enumerate()
            .map(|(i, img)| {
                (
                    img.bytes.clone(),
                    img.seed
                        .unwrap_or_else(|| prepared.seed.wrapping_add(i as i64)),
                )
            })
            .collect();
        Batch {
            images,
            mime: "image/png".into(),
            model: model.clone().unwrap_or_else(|| "local".into()),
            backend: "local".into(),
            base_model: active_base_label,
            checkpoint_path: model.clone(),
            sampler_applied: result.scheduler.clone().or(result.sampler.clone()),
            sampler_note: result.sampler_note.clone(),
            clip_skip_applied: result.clip_skip_applied.unwrap_or(false),
            steps: result.steps.unwrap_or(prepared.steps),
            cfg: result.guidance.unwrap_or(prepared.cfg),
        }
    } else {
        let or = state.openrouter.read().await;
        let default_image = or.default_image_model();
        let model = req.model.as_deref().map(|m| {
            if crate::router::is_auto_image(m) {
                default_image.clone()
            } else {
                crate::openrouter::resolve_image_model(m, &default_image)
            }
        });
        let img = or
            .generate_image(&final_prompt, model.as_deref(), req.size.as_deref())
            .await
            .map_err(ApiError::from)?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&img.b64)
            .map_err(|e| ApiError::Msg(e.to_string()))?;
        let note = if prepared.quantity > 1 {
            "OpenRouter image API generates one image; sampler, steps, clip skip, and quantity are stored only"
        } else {
            "recorded only; OpenRouter image API does not apply sampler, steps, or clip skip"
        };
        Batch {
            images: vec![(bytes, prepared.seed)],
            mime: img.mime,
            model: model.unwrap_or(default_image),
            backend: "openrouter".into(),
            base_model: None,
            checkpoint_path: None,
            sampler_applied: None,
            sampler_note: Some(note.into()),
            clip_skip_applied: false,
            steps: prepared.steps,
            cfg: prepared.cfg,
        }
    };

    let lora_names: Vec<String> = req.loras.iter().map(|l| l.name.clone()).collect();
    let lora_pins: Vec<crate::gallery::ArtifactLoraMeta> = req
        .loras
        .iter()
        .map(|l| crate::gallery::ArtifactLoraMeta {
            name: l.name.clone(),
            path: l.path.clone(),
            scale: l.scale,
            model_id: l.model_id,
            version_id: l.version_id,
            trigger_word: l
                .trigger_word
                .as_deref()
                .map(str::trim)
                .filter(|word| !word.is_empty())
                .map(str::to_string),
        })
        .collect();
    let checkpoint = batch
        .checkpoint_path
        .as_deref()
        .and_then(|p| crate::reproduce::checkpoint_meta_from_path(p, batch.base_model.as_deref()));
    let worker_prompt_stored = if backend == "local" && !req.loras.is_empty() {
        let stripped = crate::genmeta::strip_a1111_resource_tags(&final_prompt);
        if stripped != final_prompt {
            Some(stripped)
        } else {
            None
        }
    } else {
        None
    };
    let mut saved_all = Vec::new();
    for (bytes, seed) in &batch.images {
        let mut meta = ArtifactMeta {
            id: String::new(),
            prompt: base_prompt.clone(),
            worker_prompt: worker_prompt_stored.clone(),
            enhanced_prompt: enhanced.clone(),
            backend: batch.backend.clone(),
            model: batch.model.clone(),
            style_ref: req.style_ref.clone(),
            loras: lora_names.clone(),
            lora_pins: lora_pins.clone(),
            checkpoint: checkpoint.clone(),
            enhance_on: Some(enhance_on),
            created_at: String::new(),
            mime: batch.mime.clone(),
            filename: String::new(),
            negative_prompt: prepared.negative.clone(),
            sampler: Some(prepared.sampler.clone()),
            sampler_applied: batch.sampler_applied.clone(),
            sampler_note: batch.sampler_note.clone(),
            cfg: Some(batch.cfg),
            steps: Some(batch.steps),
            clip_skip: Some(prepared.clip_skip),
            clip_skip_applied: Some(batch.clip_skip_applied),
            seed: Some(*seed),
            size: prepared.size.clone(),
            base_model: batch.base_model.clone(),
            quantity: Some(prepared.quantity),
            gen_source: Some(prepared.source.clone()),
            owner: crate::users::current_username(),
        };
        let saved = state
            .gallery
            .save(bytes, &batch.mime, &mut meta)
            .await
            .map_err(ApiError::from)?;
        saved_all.push(saved);
    }
    let saved = saved_all
        .first()
        .cloned()
        .ok_or_else(|| ApiError::Msg("worker returned no images".into()))?;
    {
        let mut cfgw = state.config.write().await;
        let g = &mut cfgw.studio.generation;
        g.last_seed = saved.seed;
        g.sampler_applied = batch.sampler_applied.clone();
        g.sampler_note = batch.sampler_note.clone();
        g.clip_skip_applied = Some(batch.clip_skip_applied);
        if g.sampler.is_none() {
            g.sampler = Some(prepared.sampler.clone());
        }
        if g.cfg.is_none() {
            g.cfg = Some(batch.cfg);
        }
        if g.steps.is_none() {
            g.steps = Some(batch.steps);
        }
        if g.clip_skip.is_none() {
            g.clip_skip = Some(prepared.clip_skip);
        }
    }
    let _ = state.persist_secrets().await;

    let extras: Vec<Value> = saved_all.iter().skip(1).map(with_gallery_url).collect();
    Ok(json!({
        "artifactId": saved.id,
        "backend": batch.backend,
        "model": batch.model,
        "enhancedPrompt": enhanced,
        "modality": modality.as_str(),
        "mime": batch.mime,
        "url": format!("/v1/gallery/{}/image", saved.id),
        "meta": saved,
        "seed": prepared.seed,
        "seeds": saved_all.iter().filter_map(|m| m.seed).collect::<Vec<_>>(),
        "sampler": prepared.sampler,
        "samplerApplied": batch.sampler_applied,
        "samplerNote": batch.sampler_note,
        "cfg": batch.cfg,
        "steps": batch.steps,
        "clipSkip": prepared.clip_skip,
        "clipSkipApplied": batch.clip_skip_applied,
        "negativePrompt": prepared.negative,
        "size": prepared.size,
        "quantity": prepared.quantity,
        "baseModel": batch.base_model,
        "genSource": prepared.source,
        "sourceLabel": prepared.source_label,
        "results": extras,
    }))
}

/// Local jobs run when a saved worker URL has attached the client.
async fn local_worker_ready(state: &AppState) -> bool {
    state.worker.read().await.is_some()
}

/// Local stills when the composer pinned Local. Auto GIF uses the worker when one is up.
/// Cloud video and omitted-backend stills stay on OpenRouter.
fn routes_to_local_worker(
    backend: Option<&str>,
    modality: crate::router::Modality,
    worker_ready: bool,
) -> bool {
    let pinned = backend.map(str::trim).filter(|s| !s.is_empty());
    match pinned {
        Some(s) if s.eq_ignore_ascii_case("local") => true,
        Some(s) if s.eq_ignore_ascii_case("auto") => {
            worker_ready && modality == crate::router::Modality::Gif
        }
        None => worker_ready && modality == crate::router::Modality::Gif,
        _ => false,
    }
}

fn resolve_generate_modality(req: &GenerateRequest) -> crate::router::Modality {
    if let Some(m) = req
        .modality
        .as_deref()
        .and_then(crate::router::Modality::parse)
    {
        return m;
    }
    crate::router::infer_modality(&req.prompt).modality
}

struct MotionOut {
    bytes: Vec<u8>,
    mime: String,
    model: String,
    backend: String,
    applied: Option<crate::worker::WorkerGenResult>,
}

async fn run_motion_generate(
    state: &AppState,
    req: &GenerateRequest,
    final_prompt: &str,
    modality: crate::router::Modality,
) -> ApiResult<MotionOut> {
    let want_gif = matches!(modality, crate::router::Modality::Gif);
    let backend = req.backend.as_deref().unwrap_or("auto");
    let pinned_local = backend == "local";

    // Local motion is a worker GIF (the engine has no mp4 T2V). Cloud video stays on OpenRouter.
    // Do not fall through to OpenRouter when the composer pinned Local.
    if pinned_local || (want_gif && backend == "auto") {
        let worker = state.worker.read().await;
        if let Some(client) = worker.as_ref() {
            let gif_model = crate::base_models::filter_local_model(req.model.as_deref());
            let call = crate::worker::GenCall {
                prompt: final_prompt.to_string(),
                model: gif_model.clone(),
                loras: req
                    .loras
                    .iter()
                    .map(|l| crate::worker::LoraWeight {
                        lora_name: l
                            .path
                            .as_deref()
                            .and_then(|p| std::path::Path::new(p).file_stem())
                            .and_then(|s| s.to_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or(l.name.as_str())
                            .to_string(),
                        lora_scale: l.scale,
                    })
                    .collect(),
                size: req.size.clone(),
                seed: req.seed,
                negative: req.negative_prompt.clone(),
                steps: req.steps,
                guidance: req.cfg,
                sampler: req.sampler.clone(),
                clip_skip: req.clip_skip,
                quantity: Some(1),
                vae: req.vae.clone(),
                adetailer: req.adetailer.clone(),
            };
            match client.generate_gif(&call).await {
                Ok(result) => {
                    let bytes = result
                        .images
                        .first()
                        .map(|i| i.bytes.clone())
                        .unwrap_or_default();
                    return Ok(MotionOut {
                        bytes,
                        mime: "image/gif".into(),
                        model: gif_model.unwrap_or_else(|| "local-gif".into()),
                        backend: "local".into(),
                        applied: Some(result),
                    });
                }
                Err(e) => {
                    if pinned_local {
                        return Err(ApiError::Msg(format!(
                            "local worker motion failed (GIF is the local video path): {e}"
                        )));
                    }
                    tracing::warn!(error = %e, "local gif failed; falling back to OpenRouter video");
                }
            }
        } else if pinned_local {
            return Err(ApiError::NoWorker);
        }
    }

    let or = state.openrouter.read().await;
    let privacy = or.privacy().clone();
    let alignment = or.alignment().clone();
    let auto_fallbacks = or.auto_fallbacks().clone();
    let video_default = crate::router::resolve_auto_fallback(
        crate::router::AutoFallbackKind::Video,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    let model = crate::router::resolve_video_model_choice_prefs(
        req.model.as_deref(),
        &crate::router::RouteDecision {
            modality,
            reason: String::new(),
            agent_model: None,
            image_model: None,
            source: "generate".into(),
        },
        &video_default,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    let duration = req.duration.or(if want_gif { Some(4) } else { Some(5) });
    let aspect = req.size.as_deref().and_then(size_to_video_aspect);
    let vid = or
        .generate_video(final_prompt, Some(&model), duration, aspect)
        .await
        .map_err(ApiError::from)?;
    let (bytes, mime) = if want_gif {
        match mp4_to_gif(&vid.bytes).await {
            Ok(gif) => (gif, "image/gif".into()),
            Err(e) => {
                tracing::warn!(error = %e, "gif convert failed; serving mp4");
                (vid.bytes, vid.mime)
            }
        }
    } else {
        (vid.bytes, vid.mime)
    };
    Ok(MotionOut {
        bytes,
        mime,
        model: vid.model,
        backend: "openrouter".into(),
        applied: None,
    })
}

fn size_to_video_aspect(size: &str) -> Option<&'static str> {
    let s = size.to_ascii_lowercase();
    if s.contains("1024x1792")
        || s.contains("768x1344")
        || s.contains("832x1216")
        || s.contains("576x1024")
        || s.contains("9:16")
    {
        Some("9:16")
    } else if s.contains("1792x1024")
        || s.contains("1344x768")
        || s.contains("1216x832")
        || s.contains("1280x720")
        || s.contains("16:9")
    {
        Some("16:9")
    } else if s.contains("1024x1024") || s.contains("1:1") {
        Some("1:1")
    } else {
        None
    }
}

async fn mp4_to_gif(mp4: &[u8]) -> Result<Vec<u8>, String> {
    let id = uuid::Uuid::new_v4();
    let dir = std::env::temp_dir().join(format!("freya-gif-{id}"));
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| e.to_string())?;
    let in_path = dir.join("in.mp4");
    let out_path = dir.join("out.gif");
    let result = async {
        tokio::fs::write(&in_path, mp4)
            .await
            .map_err(|e| e.to_string())?;
        let status = tokio::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-i",
                in_path.to_str().unwrap_or("in.mp4"),
                "-vf",
                "fps=8,scale=512:-1:flags=lanczos",
                "-loop",
                "0",
                out_path.to_str().unwrap_or("out.gif"),
            ])
            .output()
            .await
            .map_err(|e| format!("ffmpeg: {e}"))?;
        if !status.status.success() {
            return Err(format!(
                "ffmpeg exit {}: {}",
                status.status,
                String::from_utf8_lossy(&status.stderr)
            ));
        }
        tokio::fs::read(&out_path).await.map_err(|e| e.to_string())
    }
    .await;
    let _ = tokio::fs::remove_dir_all(&dir).await;
    result
}

fn remember_series_hold(
    draft: &mut crate::draft::GenerateDraft,
    message: &str,
    planned: &[PlannedAction],
) {
    let from_message = crate::draft::counted_variation(message).filter(|n| *n > 1);
    let from_plan = planned.iter().find_map(|action| {
        if action.action_type != "run_session" {
            return None;
        }
        action
            .args
            .get("seriesCount")
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 1)
    });
    let Some(n) = from_message.or(from_plan) else {
        return;
    };
    if !matches!(draft.modality.as_str(), "video" | "gif") {
        draft.modality = "series".into();
    }
    draft.meta.series_count = Some(crate::genmeta::clamp_quantity(n));
}

fn aspect_cues(message: &str) -> (bool, bool) {
    let text = crate::draft::without_quoted_spans(&message.to_ascii_lowercase());
    let word = |needle: &str| {
        text.split(|c: char| !c.is_ascii_alphanumeric())
            .any(|part| part == needle)
    };
    let wide = text.contains("16:9") || word("wide");
    let square = word("square");
    (wide, square)
}

/// Path identifies one installed file. A name is used only when it matches a single pin.
fn unpin_conflict_args(pin: &LoraIn, loras: &[LoraIn]) -> Option<Value> {
    if let Some(path) = pin.path.as_deref().map(str::trim).filter(|p| !p.is_empty()) {
        return Some(json!({ "path": path }));
    }
    let name_hits = loras
        .iter()
        .filter(|lora| lora.name.eq_ignore_ascii_case(&pin.name))
        .count();
    if name_hits == 1 && !pin.name.trim().is_empty() {
        Some(json!({ "name": pin.name }))
    } else {
        None
    }
}

fn with_reuse_note(mut body: Value, reuse_unavailable: bool) -> Value {
    if reuse_unavailable {
        if let Some(result) = body.get_mut("result").and_then(|v| v.as_object_mut()) {
            result.insert("reuseUnavailable".into(), json!(true));
        }
    }
    body
}

async fn latest_visible_generation(
    state: &AppState,
) -> anyhow::Result<Option<crate::gallery::ArtifactMeta>> {
    let items = state.gallery.list().await?;
    let user = crate::users::CURRENT_USER
        .try_with(|user| user.clone())
        .ok();
    Ok(reusable_for_caller(items, user.as_ref()))
}

fn reusable_for_caller(
    items: Vec<crate::gallery::ArtifactMeta>,
    user: Option<&crate::users::AuthUser>,
) -> Option<crate::gallery::ArtifactMeta> {
    let visible = items
        .into_iter()
        .filter(|meta| match user {
            Some(user) => gallery_visible_to(meta, user),
            None => meta
                .owner
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty(),
        })
        .collect();
    crate::gallery::Gallery::prefer_reusable(visible)
}

fn gallery_visible_to(meta: &ArtifactMeta, user: &crate::users::AuthUser) -> bool {
    if user.is_admin() {
        return true;
    }
    match meta.owner.as_deref() {
        None | Some("") => true, // legacy shared artifacts
        Some(owner) => owner.eq_ignore_ascii_case(&user.username),
    }
}

pub async fn gallery_list(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
) -> ApiResult<Json<serde_json::Value>> {
    let items = state.gallery.list().await.map_err(ApiError::from)?;
    let items: Vec<Value> = items
        .iter()
        .filter(|m| gallery_visible_to(m, &user))
        .map(with_gallery_url)
        .collect();
    Ok(Json(json!({ "items": items })))
}

pub async fn gallery_get(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let meta = state
        .gallery
        .get(&id)
        .await
        .map_err(ApiError::from)?
        .ok_or(ApiError::NotFound)?;
    if !gallery_visible_to(&meta, &user) {
        return Err(ApiError::NotFound);
    }
    Ok(Json(with_gallery_url(&meta)))
}

pub async fn gallery_delete(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
    Path(id): Path<String>,
) -> ApiResult<Json<serde_json::Value>> {
    if let Some(meta) = state.gallery.get(&id).await.map_err(ApiError::from)? {
        if !gallery_visible_to(&meta, &user) {
            return Err(ApiError::NotFound);
        }
    }
    let removed = state.gallery.delete(&id).await.map_err(ApiError::from)?;
    if !removed {
        return Err(ApiError::NotFound);
    }
    Ok(Json(json!({ "ok": true, "id": id })))
}

pub async fn gallery_image(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Response> {
    let meta = state
        .gallery
        .get(&id)
        .await
        .map_err(ApiError::from)?
        .ok_or(ApiError::NotFound)?;
    let bytes = tokio::fs::read(state.gallery.image_path(&meta))
        .await
        .map_err(ApiError::from)?;
    // Original file bytes. GIF stays image/gif (no PNG/WebP poster).
    let ct = crate::gallery::content_type_for_bytes(&bytes, &meta.mime);
    Ok((
        [
            (axum::http::header::CONTENT_TYPE, ct),
            (axum::http::header::CONTENT_DISPOSITION, "inline"),
        ],
        bytes,
    )
        .into_response())
}

pub async fn gallery_remix(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<serde_json::Value>> {
    let meta = state
        .gallery
        .get(&id)
        .await
        .map_err(ApiError::from)?
        .ok_or(ApiError::NotFound)?;
    Ok(Json(json!({
        // Prefer the user's natural-language prompt for remix; model brief is secondary
        "prompt": meta.prompt.clone(),
        "enhancedPrompt": meta.enhanced_prompt,
        "backend": meta.backend,
        "model": meta.model,
        "styleRef": meta.style_ref,
        "loras": meta.loras,
        "loraPins": meta.lora_pins,
        "checkpoint": meta.checkpoint,
    })))
}

/// Load sidecar meta into generation settings, pins, and enhance-off (does not download).
pub async fn gallery_apply(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<serde_json::Value>> {
    let meta = state
        .gallery
        .get(&id)
        .await
        .map_err(ApiError::from)?
        .ok_or(ApiError::NotFound)?;
    let inventory = studio_inventory(&state).await;
    let mut settings = state.config.read().await.studio.generation.clone();
    let mut studio = state.config.read().await.studio.clone();
    let out = crate::reproduce::apply_gallery_meta(&meta, &inventory, &mut settings, &mut studio);
    {
        let mut cfg = state.config.write().await;
        cfg.studio.generation = settings.clone();
        cfg.studio.pinned_loras = studio.pinned_loras.clone();
    }
    let persisted = state.persist_secrets().await.is_ok();
    if let Some(ck) = meta.checkpoint.as_ref().and_then(|c| c.path.as_deref()) {
        if inventory.installed.iter().any(|a| a.path == ck) {
            if let Some(w) = state.worker.read().await.as_ref() {
                let family = meta
                    .base_model
                    .as_deref()
                    .or_else(|| meta.checkpoint.as_ref().map(|c| c.name.as_str()));
                let _ = w.set_active_base(ck, family).await;
            }
        }
    }
    write_generation(&state, &settings).await;
    Ok(Json(
        json!({ "applied": out, "meta": meta, "persisted": persisted }),
    ))
}

pub async fn reproduction_community_apply(
    State(state): State<AppState>,
    Json(image): Json<CommunityImage>,
) -> ApiResult<Json<serde_json::Value>> {
    let inventory = studio_inventory(&state).await;
    let mut settings = state.config.read().await.studio.generation.clone();
    let mut studio = state.config.read().await.studio.clone();
    let out =
        crate::reproduce::apply_community_image(&image, &inventory, &mut settings, &mut studio);
    {
        let mut cfg = state.config.write().await;
        cfg.studio.generation = settings.clone();
        cfg.studio.pinned_loras = studio.pinned_loras.clone();
    }
    let persisted = state.persist_secrets().await.is_ok();
    if let Some(base) = crate::reproduce::installed_checkpoint_for_image(&image, &inventory) {
        if let Some(w) = state.worker.read().await.as_ref() {
            let _ = w
                .set_active_base(&base.path, image.checkpoint.as_deref())
                .await;
        }
    }
    write_generation(&state, &settings).await;
    Ok(Json(json!({ "applied": out, "persisted": persisted })))
}

async fn models_payload(state: &AppState) -> ApiResult<serde_json::Value> {
    let (allow_nsfw, chat_providers) = {
        let cfg = state.config.read().await;
        (
            cfg.alignment_prefs().allow_nsfw_local,
            cfg.privacy_prefs().chat_providers,
        )
    };
    let or = state.openrouter.read().await;
    let mut cloud = or.list_image_models().await.unwrap_or_default();
    let chat_catalog = or.list_chat_catalog().await.unwrap_or_default();
    let mut chat = chat_catalog.models;
    let mut router_models = chat_catalog.router;
    let chat_available = chat_catalog.available;
    let mut video = or.list_video_models().await.unwrap_or_default();
    // Consistent picker order: vendor (id prefix before `/`) → name → id.
    crate::openrouter::sort_models_by_vendor_name(&mut cloud);
    crate::openrouter::sort_models_by_vendor_name(&mut chat);
    crate::openrouter::sort_models_by_vendor_name(&mut router_models);
    crate::openrouter::sort_video_models_by_vendor_name(&mut video);
    let mut local = Vec::new();
    let mut active_base = Value::Null;
    if let Some(w) = state.worker.read().await.as_ref() {
        if let Ok(loras) = w.list_loras().await {
            for a in loras {
                let name = a.name.clone().unwrap_or_else(|| a.id.clone());
                if !allow_nsfw
                    && (looks_nsfw_label(&a.id)
                        || looks_nsfw_label(&name)
                        || looks_nsfw_label(&a.path))
                {
                    continue;
                }
                local.push(json!({
                    "id": a.id,
                    "name": name,
                    "backend": "local",
                    "kind": a.kind,
                    "path": a.path,
                    "baseModel": a.base_model,
                    "sizeBytes": a.size_bytes,
                    "modelType": a.model_type,
                }));
            }
        }
        if let Ok(cps) = w.list_checkpoints().await {
            for a in cps {
                let name = a.name.clone().unwrap_or_else(|| a.id.clone());
                if !allow_nsfw
                    && (looks_nsfw_label(&a.id)
                        || looks_nsfw_label(&name)
                        || looks_nsfw_label(&a.path))
                {
                    continue;
                }
                local.push(json!({
                    "id": a.id,
                    "name": name,
                    "backend": "local",
                    "kind": "checkpoint",
                    "path": a.path,
                    "baseModel": a.base_model,
                    "sizeBytes": a.size_bytes,
                    "modelType": a.model_type,
                }));
            }
        }
        if let Ok(v) = w.get_active_base().await {
            active_base = v;
        }
    }
    Ok(json!({
        // Image-capable cloud models (OpenRouter GET /images/models).
        "openrouter": cloud.drain(..).map(|m| json!({
            "id": m.id, "name": m.name, "backend": m.backend, "modality": "image"
        })).collect::<Vec<_>>(),
        // Tool-calling text models for the Agent picker.
        "chat": chat.drain(..).map(|m| json!({
            "id": m.id, "name": m.name, "backend": m.backend, "modality": "chat"
        })).collect::<Vec<_>>(),
        // Structured-JSON / tool-calling text models for the Router picker.
        "router": router_models.drain(..).map(|m| json!({
            "id": m.id, "name": m.name, "backend": m.backend, "modality": "chat"
        })).collect::<Vec<_>>(),
        // Video: OpenRouter async POST /videos (+ poll). Freya generate/chat routes gif|video here.
        "video": video.drain(..).map(|m| json!({
            "id": m.id,
            "name": m.name,
            "backend": "openrouter",
            "modality": "video",
            "supportedDurations": m.supported_durations,
            "supportedResolutions": m.supported_resolutions,
            "supportedAspectRatios": m.supported_aspect_ratios,
        })).collect::<Vec<_>>(),
        "local": local,
        "activeBase": active_base,
        "baseModelCatalog": crate::base_models::catalog(),
        // Vendor prefixes from denylist-passing chat catalog + current checkbox prefs.
        "chatProviders": {
            "available": chat_available,
            "excluded": chat_providers.excluded,
            "legacyOnly": chat_providers.legacy_only,
        },
    }))
}

pub async fn models(State(state): State<AppState>) -> ApiResult<Json<serde_json::Value>> {
    models_payload(&state).await.map(Json)
}

pub async fn route_defaults(State(state): State<AppState>) -> Json<serde_json::Value> {
    Json(route_defaults_payload(&state).await)
}

async fn route_defaults_payload(state: &AppState) -> Value {
    let (cfg_snap, privacy, alignment, auto_fallbacks) = {
        let cfg = state.config.read().await;
        let or = state.openrouter.read().await;
        (
            (
                cfg.chat_model.clone(),
                cfg.image_model.clone(),
                cfg.router_model.clone(),
                or.configured_chat_model().to_string(),
                or.configured_image_model().to_string(),
                or.configured_router_model().to_string(),
            ),
            or.privacy().clone(),
            or.alignment().clone(),
            or.auto_fallbacks().clone(),
        )
    };
    let (chat_model, image_model, router_model, _or_chat, or_image, or_router) = cfg_snap;
    let resolved_router = crate::router::resolve_router_model_prefs(
        &or_router,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    let auto_image = crate::router::resolve_auto_fallback(
        crate::router::AutoFallbackKind::Image,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    let auto_video = crate::router::resolve_auto_fallback(
        crate::router::AutoFallbackKind::Video,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    let auto_agent = crate::router::resolve_auto_fallback(
        crate::router::AutoFallbackKind::Agent,
        &privacy,
        &alignment,
        &auto_fallbacks,
    );
    json!({
        "sentinels": {
            "agent": crate::router::AUTO_AGENT,
            "image": crate::router::AUTO_IMAGE,
            "router": crate::router::AUTO_ROUTER,
        },
        "configured": {
            "chatModel": chat_model,
            "imageModel": image_model,
            "routerModel": router_model,
        },
        "auto": {
            "router": resolved_router.clone(),
            "image": auto_image,
            "video": auto_video,
            "agent": auto_agent,
        },
        "autoFallbacks": auto_fallbacks,
        "resolved": {
            "router": resolved_router,
            "imageConfigured": or_image,
            "zdr": privacy.zero_data_retention,
            "alignment": alignment.model_alignment,
        },
        "notes": [
            "Pin agent/image/router with set_chat_models (persists to Settings).",
            "Cloud vs Local is the Studio composer switch (backend), not a chat model pref.",
            "Pin video with set_chat_models videoModel (id only). Cloud vs Local is set_generate_backend.",
            "Configure Auto fallbacks on the Models tab when the router does not pin a model.",
        ],
    })
}

pub async fn styles_list(State(state): State<AppState>) -> ApiResult<Json<serde_json::Value>> {
    let items = styles::load_styles(&state.packs_dir)
        .await
        .map_err(ApiError::from)?;
    Ok(Json(json!({ "items": items })))
}

#[derive(Debug, Deserialize)]
pub struct CivitaiSearchQuery {
    pub q: String,
    #[serde(default = "default_limit")]
    pub limit: u32,
    /// Optional comma-separated Civitai ModelTypes (e.g. `LORA,Checkpoint,VAE`).
    /// Empty / omitted → Freya defaults (adapters, checkpoints, embeddings, VAE).
    #[serde(default)]
    pub types: Option<String>,
    /// Civitai sort: Most Downloaded, Highest Rated, Newest, …
    #[serde(default)]
    pub sort: Option<String>,
    /// Civitai period companion to sort: AllTime, Year, Month, Week, Day.
    #[serde(default)]
    pub period: Option<String>,
    /// Optional base-model family filter (`baseModels=` upstream).
    #[serde(default, alias = "baseModels")]
    pub base_models: Option<String>,
    /// Cursor for infinite scroll (required for deep paging with `query`).
    #[serde(default)]
    pub cursor: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CivitaiLookupQuery {
    pub q: String,
    /// One agent search type: LORA, LoCon, DoRA, LyCORIS, Checkpoint, TextualInversion, VAE.
    #[serde(rename = "type")]
    pub asset_type: String,
    #[serde(default)]
    pub limit: Option<u32>,
}

fn default_limit() -> u32 {
    20
}

fn parse_civitai_types(raw: Option<&str>) -> Vec<String> {
    let owned: Vec<String> = raw
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if owned.is_empty() {
        crate::civitai::DEFAULT_SEARCH_TYPES
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    } else {
        owned
    }
}

pub async fn civitai_search(
    State(state): State<AppState>,
    Query(q): Query<CivitaiSearchQuery>,
) -> ApiResult<Json<serde_json::Value>> {
    let allow_nsfw = {
        let cfg = state.config.read().await;
        cfg.alignment_prefs().allow_nsfw_local
    };
    let civ = state.civitai.read().await;
    let types = parse_civitai_types(q.types.as_deref());
    let type_refs: Vec<&str> = types.iter().map(String::as_str).collect();
    let limit = q.limit.clamp(1, 100);
    let sort = q.sort.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let period = q.period.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let base_models = q
        .base_models
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let cursor = q.cursor.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let page = civ
        .search_types_page(&crate::civitai::ModelsSearchParams {
            query: &q.q,
            limit,
            types: &type_refs,
            nsfw: allow_nsfw,
            sort,
            period,
            base_models,
            cursor,
        })
        .await
        .map_err(ApiError::from)?;
    let mut items = page.items;
    if !allow_nsfw {
        items.retain(|c| !looks_nsfw_label(&c.name) && !c.nsfw);
    }
    Ok(Json(json!({
        "items": items,
        "nextCursor": page.next_cursor,
    })))
}

/// One Civitai type. Installed matches first, then other hits. Does not pin or download.
pub async fn civitai_lookup(
    State(state): State<AppState>,
    Query(q): Query<CivitaiLookupQuery>,
) -> ApiResult<Json<serde_json::Value>> {
    let limit = q.limit.unwrap_or(12).clamp(1, 20);
    let value = typed_civitai_lookup(&state, &q.q, &q.asset_type, limit)
        .await
        .map_err(ApiError::Msg)?;
    Ok(Json(value))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CivitaiImagesQuery {
    /// Civitai model id. Optional when `modelVersionId` is set.
    #[serde(default)]
    pub model_id: Option<i64>,
    #[serde(default)]
    pub model_version_id: Option<i64>,
    #[serde(default)]
    pub limit: Option<u32>,
    /// Opaque `nextCursor` from the previous images response.
    #[serde(default)]
    pub cursor: Option<String>,
    /// Page number when metadata has `nextPage` and no cursor.
    #[serde(default)]
    pub page: Option<u32>,
    /// Free-text subject / scene query (prompt match).
    #[serde(default)]
    pub query: Option<String>,
    /// Comma-separated tag names or numeric Civitai tag ids.
    #[serde(default)]
    pub tags: Option<String>,
}

fn json_i64(v: Option<&serde_json::Value>) -> Option<i64> {
    let v = v?;
    v.as_i64()
        .or_else(|| v.as_u64().and_then(|n| i64::try_from(n).ok()))
        .or_else(|| {
            v.as_str()
                .and_then(|s| s.trim().parse().ok())
                .filter(|n: &i64| *n > 0)
        })
}

fn deserialize_optional_i64<'de, D>(deserializer: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(opt.and_then(|v| json_i64(Some(&v))))
}

fn installed_match(asset: crate::worker::LocalAsset) -> crate::civitai::InstalledAssetMatch {
    let kind = if asset.path.starts_with("checkpoints/") {
        "checkpoint"
    } else if asset.path.starts_with("embeddings/") {
        "embedding"
    } else if asset.path.starts_with("loras/") {
        "lora"
    } else {
        asset.model_type.as_deref().unwrap_or(asset.kind.as_str())
    };
    crate::civitai::InstalledAssetMatch {
        name: asset.name.unwrap_or_else(|| {
            asset
                .path
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(asset.id.as_str())
                .to_string()
        }),
        path: asset.path,
        kind: kind.to_string(),
        version_id: asset.version_id,
        model_id: asset.model_id,
        hash: asset.hash,
    }
}

async fn studio_inventory(state: &AppState) -> crate::civitai::StudioInventory {
    let worker = state.worker.read().await;
    let Some(client) = worker.as_ref() else {
        return crate::civitai::StudioInventory {
            installed: Vec::new(),
            current_base: None,
            base_known: true,
        };
    };
    let mut installed = Vec::new();
    if let Ok(items) = client.list_checkpoints().await {
        installed.extend(items.into_iter().map(installed_match));
    }
    if let Ok(items) = client.list_loras().await {
        installed.extend(items.into_iter().map(installed_match));
    }
    if let Ok(items) = client.list_embeddings().await {
        installed.extend(items.into_iter().map(installed_match));
    }
    let base = client.get_active_base().await.ok();
    let Some(base) = base else {
        return crate::civitai::StudioInventory {
            installed,
            current_base: None,
            base_known: false,
        };
    };
    let path = base
        .get("model")
        .and_then(|m| m.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let current_base = path.map(|path| {
        installed
            .iter()
            .find(|asset| asset.path == path)
            .cloned()
            .unwrap_or_else(|| crate::civitai::InstalledAssetMatch {
                name: path
                    .rsplit(['/', '\\'])
                    .next()
                    .unwrap_or(path.as_str())
                    .to_string(),
                path,
                kind: "checkpoint".into(),
                version_id: None,
                model_id: None,
                hash: None,
            })
    });
    crate::civitai::StudioInventory {
        installed,
        current_base,
        base_known: true,
    }
}

#[allow(clippy::too_many_arguments)]
async fn community_shared_tags_for_pins(
    state: &AppState,
    pinned: &[LoraIn],
    request: &str,
) -> (Vec<String>, Vec<String>) {
    let Some(pin) = pinned.iter().find(|l| {
        l.model_id.filter(|n| *n > 0).is_some() || l.version_id.filter(|n| *n > 0).is_some()
    }) else {
        return (Vec::new(), Vec::new());
    };
    let prefs = state.config.read().await.alignment_prefs();
    let allow_adult = prefs.local_adult_passthrough();
    let extra: Vec<&str> = pinned
        .iter()
        .filter_map(|l| l.trigger_word.as_deref())
        .collect();
    match load_community_images(
        state,
        pin.model_id.filter(|n| *n > 0),
        pin.version_id.filter(|n| *n > 0),
        allow_adult,
        12,
        None,
        None,
        None,
        &[],
    )
    .await
    {
        Ok(page) => {
            let tags = crate::civitai::rank_community_tags_from_items(
                request,
                &page.items,
                allow_adult,
                &extra,
            );
            let (client, router_model, tags_url, tags_ttl) = {
                let or = state.openrouter.read().await;
                let cfg = state.config.read().await;
                (
                    or.clone(),
                    or.configured_router_model().to_string(),
                    cfg.tags_url.clone(),
                    cfg.tags_refresh_secs,
                )
            };
            let covering = pin_hints(pinned)
                .iter()
                .any(|p| !crate::draft::pin_is_style_or_landscape(p));
            let tags = crate::tag_slot::filter_ranked_tags(
                &client,
                &router_model,
                request,
                tags,
                covering,
                &tags_url,
                tags_ttl,
            )
            .await;
            (
                tags,
                crate::civitai::community_shared_negative_tags_from_items_for_request(
                    request,
                    &page.items,
                    allow_adult,
                    &extra,
                ),
            )
        }
        Err(_) => (Vec::new(), Vec::new()),
    }
}

#[allow(clippy::too_many_arguments)]
async fn load_community_images(
    state: &AppState,
    model_id: Option<i64>,
    version_id: Option<i64>,
    allow_nsfw: bool,
    limit: u32,
    cursor: Option<&str>,
    page: Option<u32>,
    query: Option<&str>,
    tags: &[String],
) -> Result<crate::civitai::CommunityImagePage, anyhow::Error> {
    let mut page = {
        let civ = state.civitai.read().await;
        civ.community_images_filtered(crate::civitai::CommunityImagesFilter {
            model_id,
            version_id,
            allow_nsfw,
            limit,
            cursor,
            page,
            query,
            tags,
        })
        .await?
    };
    let inventory = studio_inventory(state).await;
    crate::civitai::annotate_community_images(&mut page.items, &inventory);
    Ok(page)
}

fn parse_civitai_image_tags(v: Option<&Value>) -> Vec<String> {
    let Some(v) = v else {
        return Vec::new();
    };
    let mut out = Vec::new();
    match v {
        Value::Array(arr) => {
            for item in arr {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    out.push(s.to_string());
                } else if let Some(n) = item.as_i64().filter(|n| *n > 0) {
                    out.push(n.to_string());
                }
            }
        }
        Value::String(s) => {
            for part in s.split([',', '|', ';']) {
                let t = part.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
            }
        }
        Value::Number(n) => {
            if let Some(i) = n.as_i64().filter(|n| *n > 0) {
                out.push(i.to_string());
            }
        }
        _ => {}
    }
    out.truncate(8);
    out
}

/// Fill missing LoRA model/version ids from session pins when the model omitted them.
///
/// Does **not** invent a `query` from pin display names / filenames — when ids are
/// present (or filled here), the gallery is already scoped; a local name filter would
/// over-drop community posts whose prompts do not echo the pin string.
fn enrich_civitai_images_args(args: &mut Value, pinned: &[LoraIn]) {
    let Some(obj) = args.as_object_mut() else {
        return;
    };
    let has_model = json_i64(obj.get("modelId")).filter(|n| *n > 0).is_some();
    let has_version = json_i64(obj.get("modelVersionId"))
        .filter(|n| *n > 0)
        .is_some();
    if !obj.contains_key("limit") {
        obj.insert("limit".into(), json!(12));
    }
    if has_model && has_version {
        return;
    }
    // Prefer one pin that already carries ids so modelId/versionId stay paired.
    let Some(pin) = pinned.iter().find(|l| {
        l.model_id.filter(|n| *n > 0).is_some() || l.version_id.filter(|n| *n > 0).is_some()
    }) else {
        return;
    };
    if !has_model {
        if let Some(mid) = pin.model_id.filter(|n| *n > 0) {
            obj.insert("modelId".into(), json!(mid));
        }
    }
    if !has_version {
        if let Some(vid) = pin.version_id.filter(|n| *n > 0) {
            obj.insert("modelVersionId".into(), json!(vid));
        }
    }
}

/// Community images for the model or version in context. Pages follow Civitai's cursor.
pub async fn civitai_images(
    State(state): State<AppState>,
    Query(q): Query<CivitaiImagesQuery>,
) -> ApiResult<Json<serde_json::Value>> {
    let model_id = q.model_id.filter(|n| *n > 0);
    let version_id = q.model_version_id.filter(|n| *n > 0);
    if model_id.is_none() && version_id.is_none() {
        return Err(ApiError::Msg(
            "modelId or modelVersionId is required".into(),
        ));
    }
    let allow_nsfw = state.config.read().await.alignment_prefs().allow_nsfw_local;
    let limit = q.limit.unwrap_or(20);
    let tags = q
        .tags
        .as_deref()
        .map(|s| parse_civitai_image_tags(Some(&json!(s))))
        .unwrap_or_default();
    let page = load_community_images(
        &state,
        model_id,
        version_id,
        allow_nsfw,
        limit,
        q.cursor.as_deref(),
        q.page,
        q.query.as_deref(),
        &tags,
    )
    .await
    .map_err(ApiError::from)?;
    Ok(Json(json!({
        "modelId": model_id,
        "modelVersionId": version_id,
        "query": q.query,
        "tags": tags,
        "nsfw": allow_nsfw,
        "count": page.items.len(),
        "sharedTags": crate::civitai::community_shared_tags_from_items(&page.items),
                        "sharedNegativeTags": crate::civitai::community_shared_negative_tags_from_items(&page.items),
        "items": page.items,
        "nextCursor": page.next_cursor,
        "nextPage": page.next_page,
        "upstream": "https://civitai.com/api/v1/images",
        "note": "Community image posts. Optional query/tags narrow by prompt. Pass nextCursor or nextPage for another page. Does not download or generate."
    })))
}

#[derive(Debug, Deserialize)]
pub struct CivitaiMediaQuery {
    pub url: String,
}

/// Proxy Civitai community image/video bytes for same-origin `<video>` playback.
pub async fn civitai_media(
    State(state): State<AppState>,
    Query(q): Query<CivitaiMediaQuery>,
) -> ApiResult<Response> {
    let url = q.url.trim();
    if url.is_empty() || !crate::civitai::civitai_media_url_ok(url) {
        return Err(ApiError::Msg(
            "url must be https on image.civitai.com".into(),
        ));
    }
    let civ = state.civitai.read().await;
    let (bytes, ct) = civ
        .fetch_media(url)
        .await
        .map_err(|e| ApiError::Msg(e.to_string()))?;
    Ok((
        [
            (header::CONTENT_TYPE, ct),
            (header::CONTENT_DISPOSITION, "inline".into()),
            (
                header::CACHE_CONTROL,
                "public, max-age=86400, stale-while-revalidate=604800".into(),
            ),
            (header::ACCESS_CONTROL_ALLOW_ORIGIN, "*".into()),
        ],
        bytes,
    )
        .into_response())
}

fn civitai_detail_response(detail: crate::civitai::CivitaiModelDetail) -> Json<serde_json::Value> {
    // Recommended checkpoints are the base suggestion rows. Popular-family hits stay the fallback.
    let recommended: Vec<_> = detail
        .recommended_resources
        .iter()
        .filter(|r| r.resource_type.eq_ignore_ascii_case("Checkpoint"))
        .map(|r| {
            json!({
                "relation": "recommended_checkpoint",
                "note": "Recommended base checkpoint",
                "model": {
                    "id": r.id,
                    "modelId": r.id,
                    "name": r.name,
                    "modelType": r.resource_type,
                    "versionId": r.model_version_id,
                    "baseModel": r.base_model,
                    "nsfw": r.nsfw,
                }
            })
        })
        .collect();
    let related: Vec<_> = if !recommended.is_empty() {
        recommended
    } else {
        detail
            .related
            .iter()
            .map(|r| {
                json!({
                    "relation": "compatible_checkpoint",
                    "note": detail.base_model.as_ref().map(|b| format!("Popular checkpoint for {b}")),
                    "model": r,
                })
            })
            .collect()
    };
    let mut model = serde_json::to_value(&detail).unwrap_or(json!({}));
    if let Some(obj) = model.as_object_mut() {
        // Keep related nested under the response envelope, not duplicated on model.
        obj.remove("related");
    }
    Json(json!({ "model": model, "related": related }))
}

/// Full Civitai model detail + related compatible checkpoints (when applicable).
pub async fn civitai_model(
    State(state): State<AppState>,
    axum::extract::Path(id): axum::extract::Path<i64>,
) -> ApiResult<Json<serde_json::Value>> {
    let allow_nsfw = state.config.read().await.alignment_prefs().allow_nsfw_local;
    let civ = state.civitai.read().await;
    let detail = civ
        .get_model(id, allow_nsfw)
        .await
        .map_err(ApiError::from)?;
    Ok(civitai_detail_response(detail))
}

/// Resolve Installed assets that only stored `versionId` (no `modelId` in sidecar meta).
pub async fn civitai_model_version(
    State(state): State<AppState>,
    axum::extract::Path(version_id): axum::extract::Path<i64>,
) -> ApiResult<Json<serde_json::Value>> {
    let allow_nsfw = state.config.read().await.alignment_prefs().allow_nsfw_local;
    let civ = state.civitai.read().await;
    let detail = civ
        .get_model_by_version(version_id, allow_nsfw)
        .await
        .map_err(|e| ApiError::from_civitai_resolve(e, Some(version_id), None))?;
    Ok(civitai_detail_response(detail))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InstallCivitaiRequest {
    /// Direct Civitai download URL. Optional when `versionId` is set (resolved server-side).
    #[serde(default)]
    pub download_url: String,
    pub dest_path: String,
    #[serde(default)]
    pub name: Option<String>,
    /// Civitai base family — stored beside the weight for LoRA→checkpoint selection.
    #[serde(default)]
    pub base_model: Option<String>,
    #[serde(default)]
    pub version_id: Option<i64>,
    /// Civitai model id — stored in sidecar meta for Installed → detail.
    #[serde(default)]
    pub model_id: Option<i64>,
    #[serde(default)]
    pub file_id: Option<i64>,
    /// Civitai AutoV2/AutoV3/SHA256 prefix — selects a file when the version has several.
    #[serde(default)]
    pub file_hash: Option<String>,
    #[serde(default)]
    pub model_type: Option<String>,
    /// Preview URL persisted in sidecar for Installed card thumbs.
    #[serde(default)]
    pub thumbnail_url: Option<String>,
}

/// Allowlist Civitai hosts before attaching the API token (never send token to untrusted URLs).
fn civitai_download_url_ok(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    if !matches!(parsed.scheme(), "https" | "http") {
        return false;
    }
    match parsed.host_str() {
        Some(h) => {
            h.eq_ignore_ascii_case("civitai.com")
                || h.to_ascii_lowercase().ends_with(".civitai.com")
        }
        None => false,
    }
}

/// Install a Civitai download onto the configured diffusion worker (remote or in-cluster URL).
pub async fn civitai_install(
    State(state): State<AppState>,
    Json(req): Json<InstallCivitaiRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    civitai_install_inner(&state, req).await.map(Json)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InstructionSetting {
    pub id: String,
    pub label: String,
    /// Effective text (override if set, else pack/builtin default).
    pub text: String,
    /// Pack / builtin default (for Reset UI).
    pub default_text: String,
    pub overridden: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingsPublic {
    pub open_router_configured: bool,
    pub civitai_configured: bool,
    pub hf_configured: bool,
    pub diffusion_worker_url: Option<String>,
    /// Agent model (`auto` = internal Auto; `openrouter/auto` is the explicit upstream router).
    pub chat_model: String,
    /// Image model (`auto` = Auto → Flux NL default).
    pub image_model: String,
    /// Freya intent router model (`auto` = Llama 3.1 8B-class).
    pub router_model: String,
    /// Whether `FREYA_API_TOKEN` / rotated runtime token is set (never returns the value).
    pub api_token_configured: bool,
    /// Whether operator admin login (`FREYA_ADMIN_PASSWORD`) is configured.
    pub admin_login_configured: bool,
    /// True when bearer and/or admin password is required for `/v1`.
    pub auth_required: bool,
    /// OpenRouter privacy (ZDR / data_collection) + Freya chat-provider checkboxes.
    pub privacy: PrivacyPrefs,
    /// Freya-side model catalog / tone prefs (not OpenRouter API flags).
    pub alignment: AlignmentPrefs,
    /// Configurable Auto fallbacks when the router does not pin a concrete model.
    pub auto_fallbacks: AutoFallbacksPrefs,
    /// Editable system prompts (packs defaults + Settings overrides).
    pub instructions: Vec<InstructionSetting>,
    /// Favorites, LoRA pins, composer backend, video pin. No secrets.
    pub studio: crate::studio::StudioPrefs,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingsPutResponse {
    #[serde(flatten)]
    pub settings: SettingsPublic,
    /// Whether the secrets snapshot was written to `FREYA_SECRETS_FILE`.
    pub persisted: bool,
}

async fn settings_public_from_state(state: &AppState) -> SettingsPublic {
    let (base, overrides) = {
        let cfg = state.config.read().await;
        (
            SettingsPublic {
                open_router_configured: cfg.openrouter_configured(),
                civitai_configured: cfg.civitai_configured(),
                hf_configured: !cfg.hf_token.is_empty(),
                diffusion_worker_url: cfg.diffusion_worker_url.clone(),
                chat_model: cfg.chat_model.clone(),
                image_model: cfg.image_model.clone(),
                router_model: cfg.router_model.clone(),
                api_token_configured: !cfg.api_token.trim().is_empty(),
                admin_login_configured: cfg.admin_login_configured(),
                auth_required: cfg.auth_required(),
                privacy: cfg.privacy_prefs(),
                alignment: cfg.alignment_prefs(),
                auto_fallbacks: cfg.auto_fallbacks_prefs(),
                instructions: Vec::new(),
                studio: cfg.studio.clone(),
            },
            cfg.instruction_overrides.clone(),
        )
    };
    let mut instructions = Vec::with_capacity(styles::EDITABLE_INSTRUCTION_MODES.len());
    for id in styles::EDITABLE_INSTRUCTION_MODES {
        let default_text = styles::load_instruction_default(&state.packs_dir, id).await;
        let overridden = overrides
            .get(*id)
            .map(|t| !t.trim().is_empty())
            .unwrap_or(false);
        let text = if overridden {
            overrides
                .get(*id)
                .cloned()
                .unwrap_or_else(|| default_text.clone())
        } else {
            default_text.clone()
        };
        instructions.push(InstructionSetting {
            id: (*id).to_string(),
            label: styles::instruction_mode_label(id),
            text,
            default_text,
            overridden,
        });
    }
    SettingsPublic {
        instructions,
        ..base
    }
}

async fn load_instruction_toned(state: &AppState, mode: &str) -> String {
    let (tone, overrides) = {
        let cfg = state.config.read().await;
        (cfg.alignment_prefs(), cfg.instruction_overrides.clone())
    };
    let raw = styles::load_instruction(&state.packs_dir, mode, Some(&overrides)).await;
    tone.apply_tone(&raw)
}

async fn load_instruction_raw(state: &AppState, mode: &str) -> String {
    let overrides = {
        let cfg = state.config.read().await;
        cfg.instruction_overrides.clone()
    };
    styles::load_instruction(&state.packs_dir, mode, Some(&overrides)).await
}

/// Public auth probe — no bearer required. Used by the UI to show Sign in / locked state.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthStatusResponse {
    pub auth_required: bool,
    pub admin_login_configured: bool,
    pub api_token_configured: bool,
    pub open_router_configured: bool,
    pub admin_username: String,
    /// Authentik ForwardAuth SSO button is available (Traefik outpost start URL).
    pub sso_available: bool,
    pub note: String,
}

pub async fn auth_status(State(state): State<AppState>) -> Json<AuthStatusResponse> {
    let cfg = state.config.read().await;
    let admin_login = cfg.admin_login_configured();
    let note = if !cfg.auth_required() {
        "API open (local/dev).".into()
    } else if admin_login {
        "Sign in required.".into()
    } else {
        "API token required.".into()
    };
    Json(AuthStatusResponse {
        auth_required: cfg.auth_required(),
        admin_login_configured: admin_login,
        api_token_configured: !cfg.api_token.trim().is_empty(),
        open_router_configured: cfg.openrouter_configured(),
        admin_username: if cfg.admin_user.trim().is_empty() {
            "admin".into()
        } else {
            cfg.admin_user.clone()
        },
        // Lab always offers the Authentik button; local/dev without outpost still
        // shows it (start URL 404s harmlessly if ForwardAuth is absent).
        sso_available: true,
        note,
    })
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthLoginRequest {
    pub username: String,
    pub password: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthLoginResponse {
    pub token: String,
    pub username: String,
    pub display_name: String,
    pub role: String,
    pub note: String,
}

/// Exchange admin username/password for a per-user session token (not the machine API token).
pub async fn auth_login(
    State(state): State<AppState>,
    Json(req): Json<AuthLoginRequest>,
) -> ApiResult<Json<AuthLoginResponse>> {
    let (admin_user, admin_password) = {
        let cfg = state.config.read().await;
        (
            if cfg.admin_user.trim().is_empty() {
                "admin".to_string()
            } else {
                cfg.admin_user.trim().to_string()
            },
            cfg.admin_password.trim().to_string(),
        )
    };
    if admin_password.is_empty() {
        return Err(ApiError::Unavailable(
            "Admin login is not configured on this Studio".into(),
        ));
    }
    let user_ok = const_eq_str(req.username.trim(), &admin_user);
    let pass_ok = const_eq_str(req.password.trim(), &admin_password);
    if !user_ok || !pass_ok {
        return Err(ApiError::Unauthorized(
            "Invalid username or password".into(),
        ));
    }
    // Ensure machine token exists for MCP/workers; browser gets a session token.
    {
        let needs_machine = state.config.read().await.api_token.trim().is_empty();
        if needs_machine {
            let machine = generate_api_token();
            {
                let mut cfg = state.config.write().await;
                cfg.api_token = machine.clone();
            }
            let _ = state.persist_secrets().await;
            let _ = crate::k8s_secret::try_sync_api_token_secret(&machine).await;
        }
    }
    let user = state
        .users
        .upsert_user(
            &admin_user,
            Some(crate::users::ROLE_ADMIN),
            Some(&admin_user),
        )
        .await
        .map_err(|e| ApiError::Msg(e.to_string()))?;
    let token = state
        .users
        .mint_session(&user)
        .await
        .map_err(|e| ApiError::Msg(e.to_string()))?;
    Ok(Json(AuthLoginResponse {
        token,
        username: user.username.clone(),
        display_name: user.display_name.clone(),
        role: user.role.clone(),
        note: "Signed in.".into(),
    }))
}

/// Authentik ForwardAuth callback: Traefik injects `X-authentik-username` after SSO.
/// Returns a tiny HTML bootstrap that stores the session bearer and returns to `/`.
pub async fn auth_sso(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
) -> Result<Response, ApiError> {
    let username = headers
        .get("x-authentik-username")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("")
        .to_string();
    if username.is_empty() {
        return Err(ApiError::Unauthorized(
            "Authentik session missing — use Sign in with Authentik from the login page".into(),
        ));
    }
    let display = headers
        .get("x-authentik-name")
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(username.as_str())
        .to_string();

    // Keep a machine token for MCP/workers; browser gets a per-user session.
    {
        let needs_machine = state.config.read().await.api_token.trim().is_empty();
        if needs_machine {
            let machine = generate_api_token();
            {
                let mut cfg = state.config.write().await;
                cfg.api_token = machine.clone();
            }
            let _ = state.persist_secrets().await;
            let _ = crate::k8s_secret::try_sync_api_token_secret(&machine).await;
        }
    }

    let user = state
        .users
        .upsert_user(&username, None, Some(&display))
        .await
        .map_err(|e| ApiError::Msg(e.to_string()))?;
    let token = state
        .users
        .mint_session(&user)
        .await
        .map_err(|e| ApiError::Msg(e.to_string()))?;

    let token_json = serde_json::to_string(&token).unwrap_or_else(|_| "\"\"".into());
    let user_json = serde_json::to_string(&user.username).unwrap_or_else(|_| "\"\"".into());
    let name_json = serde_json::to_string(&user.display_name).unwrap_or_else(|_| "\"\"".into());
    let role_json = serde_json::to_string(&user.role).unwrap_or_else(|_| "\"\"".into());
    let html = format!(
        r#"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/><title>Freya SSO</title></head>
<body>
<p>Signing in…</p>
<script>
try {{
  localStorage.setItem("freya.apiToken", {token_json});
  localStorage.setItem("freya.username", {user_json});
  localStorage.setItem("freya.displayName", {name_json});
  localStorage.setItem("freya.role", {role_json});
  localStorage.setItem("freya.authMethod", "sso");
}} catch (e) {{}}
location.replace("/");
</script>
</body></html>"#
    );

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/html; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-store")
        .body(Body::from(html))
        .map_err(|e| ApiError::Unavailable(format!("SSO response build failed: {e}")))
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthMeResponse {
    pub username: String,
    pub display_name: String,
    pub role: String,
    pub is_admin: bool,
    pub user_auth_enabled: bool,
}

pub async fn auth_me(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
) -> Json<AuthMeResponse> {
    let user_auth_enabled = state.config.read().await.auth_required();
    Json(AuthMeResponse {
        username: user.username.clone(),
        display_name: user.display_name.clone(),
        role: user.role.clone(),
        is_admin: user.is_admin(),
        user_auth_enabled,
    })
}

pub async fn auth_logout(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
    headers: axum::http::HeaderMap,
) -> ApiResult<Json<Value>> {
    // Machine tokens are not session-store entries.
    if matches!(user.kind, crate::users::AuthKind::Machine) {
        return Ok(Json(json!({ "ok": true })));
    }
    let auth = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(tok) = auth.strip_prefix("Bearer ").map(str::trim) else {
        return Ok(Json(json!({ "ok": true })));
    };
    // Session auth: always revoke. Open-dev (auth temporarily off): still revoke a
    // session-shaped bearer so re-enabling auth cannot resurrect a logged-out SSO token.
    let looks_like_session = tok.starts_with("s_") && tok.len() > 3;
    if matches!(user.kind, crate::users::AuthKind::Session) || looks_like_session {
        state
            .users
            .revoke_session(tok)
            .await
            .map_err(|e| ApiError::Unavailable(format!("logout session revoke failed: {e}")))?;
    }
    Ok(Json(json!({ "ok": true })))
}

pub async fn workspace_get(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
) -> impl IntoResponse {
    let ws = state.users.load_workspace(&user.username).await;
    let etag = crate::users::workspace_etag(ws.revision);
    (
        [
            (header::ETAG, etag),
            (header::CACHE_CONTROL, "no-store".to_string()),
        ],
        Json(ws),
    )
}

pub async fn workspace_put(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
    headers: axum::http::HeaderMap,
    Json(ws): Json<crate::users::UserWorkspace>,
) -> ApiResult<Response> {
    // Absent header → None (legacy LWW). Present but non-UTF8 → empty string so the
    // store treats it as an invalid precondition (412), not an omitted header.
    let if_match_owned: Option<String> = headers
        .get(header::IF_MATCH)
        .map(|v| v.to_str().unwrap_or("").to_string());
    let users = state.users.clone();
    let username = user.username.clone();
    // Spawn so client disconnect cannot drop the workspace lock mid-write.
    let saved = tokio::spawn(async move {
        users
            .save_workspace(&username, &ws, if_match_owned.as_deref())
            .await
    })
    .await
    .map_err(|e| ApiError::Msg(format!("workspace save task failed: {e}")))?
    .map_err(|e| match e {
        crate::users::WorkspaceSaveError::Conflict { current_revision } => {
            ApiError::PreconditionFailed {
                message: "Workspace revision conflict — reload GET /v1/me/workspace and retry"
                    .into(),
                revision: current_revision,
            }
        }
        crate::users::WorkspaceSaveError::Other(err) => ApiError::Msg(err.to_string()),
    })?;
    let etag = crate::users::workspace_etag(saved.revision);
    let body = Json(json!({
        "ok": true,
        "persisted": true,
        "revision": saved.revision,
    }));
    Ok((
        [
            (header::ETAG, etag),
            (header::CACHE_CONTROL, "no-store".to_string()),
        ],
        body,
    )
        .into_response())
}

fn require_admin(user: &crate::users::AuthUser) -> ApiResult<()> {
    if user.is_admin() {
        Ok(())
    } else {
        Err(ApiError::Unauthorized("Admin role required".into()))
    }
}

pub async fn admin_users_list(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
) -> ApiResult<Json<Value>> {
    require_admin(&user)?;
    let users = state.users.list_users().await;
    Ok(Json(json!({ "users": users })))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdminUserUpsert {
    pub username: String,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
}

pub async fn admin_users_upsert(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
    Json(body): Json<AdminUserUpsert>,
) -> ApiResult<Json<crate::users::UserRecord>> {
    require_admin(&user)?;
    let rec = state
        .users
        .upsert_user(
            &body.username,
            body.role.as_deref(),
            body.display_name.as_deref(),
        )
        .await
        .map_err(|e| ApiError::Msg(e.to_string()))?;
    Ok(Json(rec))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdminUserPatch {
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub display_name: Option<String>,
}

pub async fn admin_users_patch(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
    Path(username): Path<String>,
    Json(body): Json<AdminUserPatch>,
) -> ApiResult<Json<crate::users::UserRecord>> {
    require_admin(&user)?;
    let rec = state
        .users
        .upsert_user(
            &username,
            body.role.as_deref(),
            body.display_name.as_deref(),
        )
        .await
        .map_err(|e| ApiError::Msg(e.to_string()))?;
    Ok(Json(rec))
}

pub async fn admin_users_delete(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
    Path(username): Path<String>,
) -> ApiResult<Json<Value>> {
    require_admin(&user)?;
    let removed = state
        .users
        .delete_user(&username)
        .await
        .map_err(|e| ApiError::Msg(e.to_string()))?;
    Ok(Json(json!({ "ok": true, "removed": removed })))
}

fn const_eq_str(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.bytes()
        .zip(b.bytes())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}

pub async fn settings_get(State(state): State<AppState>) -> Json<SettingsPublic> {
    Json(settings_public_from_state(&state).await)
}

fn blank_generate_request() -> GenerateRequest {
    GenerateRequest {
        prompt: String::new(),
        negative_prompt: None,
        enhance: None,
        backend: None,
        model: None,
        style_ref: None,
        loras: vec![],
        size: None,
        seed: None,
        modality: None,
        duration: None,
        steps: None,
        cfg: None,
        sampler: None,
        clip_skip: None,
        quantity: None,
        reuse_meta: None,
        persist_meta: None,
        kind: None,
        vae: None,
        adetailer: None,
    }
}

async fn generation_meta_value(state: &AppState, force: bool) -> Value {
    let blank = blank_generate_request();
    let (assets, family) = selection_assets(state, &blank).await;
    let key = selection_key(&assets, &family);
    let mut settings = state.config.read().await.studio.generation.clone();
    let refresh = force
        || (!settings.locked
            && (!settings.sampling_complete()
                || settings.recommend_key.as_deref() != Some(key.as_str())));
    if refresh {
        let rec = recommend_current(state, &blank).await;
        let seed = settings.seed;
        let quantity = settings.quantity;
        let size = settings.size.clone();
        let last_seed = settings.last_seed;
        settings.apply_recommendation(&rec, &key);
        settings.seed = seed;
        settings.quantity = quantity;
        if size.as_deref().is_some_and(|s| !s.trim().is_empty()) {
            settings.size = size;
        }
        settings.last_seed = last_seed;
        write_generation(state, &settings).await;
    }
    json!({ "settings": settings, "persisted": true })
}

pub async fn generation_meta_get(State(state): State<AppState>) -> Json<Value> {
    Json(generation_meta_value(&state, false).await)
}

pub async fn generation_meta_recommend(State(state): State<AppState>) -> Json<Value> {
    Json(generation_meta_value(&state, true).await)
}

pub async fn generation_meta_put(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> ApiResult<Json<Value>> {
    if let Some(msg) = reject_secret_fields(&body) {
        return Err(ApiError::Msg(msg));
    }
    let patch = crate::genmeta::patch_from_value(&body);
    let source = match body.get("source").and_then(|s| s.as_str()) {
        Some("gallery") => "gallery",
        _ => "user",
    };
    let mut settings = state.config.read().await.studio.generation.clone();
    if patch.any() {
        settings.apply_patch(&patch, source, true);
    }
    if source == "gallery" {
        if let Some(label) = body
            .get("sourceLabel")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            settings.source_label = Some(label.chars().take(160).collect());
        }
    }
    let pin_weights = body
        .get("loraWeights")
        .or_else(|| body.get("lora_weights"))
        .and_then(|v| v.as_array());
    if pin_weights.is_some() || patch.any() {
        write_generation(&state, &settings).await;
    }
    if let Some(weights) = pin_weights {
        let mut cfg = state.config.write().await;
        for w in weights {
            let name = w.get("name").and_then(|n| n.as_str()).unwrap_or("").trim();
            let path = w.get("path").and_then(|p| p.as_str()).unwrap_or("").trim();
            let scale = w.get("scale").and_then(|s| s.as_f64());
            if name.is_empty() && path.is_empty() {
                continue;
            }
            let mut card = json!({ "name": name, "path": path });
            if let Some(s) = scale {
                card["scale"] = json!(s);
            }
            let _ = crate::studio::pin_upsert(&mut cfg.studio, &card);
        }
        let _ = state.persist_secrets().await;
    }
    let pins = state.config.read().await.studio.pinned_loras.clone();
    Ok(Json(
        json!({ "settings": settings, "pinnedLoras": pins, "persisted": true }),
    ))
}

pub async fn studio_get(State(state): State<AppState>) -> Json<crate::studio::StudioPrefs> {
    Json(state.config.read().await.studio.clone())
}

pub async fn studio_put(
    State(state): State<AppState>,
    Json(patch): Json<crate::studio::StudioPatch>,
) -> ApiResult<Json<serde_json::Value>> {
    {
        let mut cfg = state.config.write().await;
        crate::studio::apply_patch(&mut cfg.studio, patch).map_err(ApiError::Msg)?;
    }
    let persisted = state.persist_secrets().await.is_ok();
    let studio = state.config.read().await.studio.clone();
    Ok(Json(json!({ "studio": studio, "persisted": persisted })))
}

/// OpenRouter usage / credits snapshot for the Metrics UI.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenRouterMetricsResponse {
    pub configured: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<crate::openrouter::OpenRouterKeyUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub credits: Option<crate::openrouter::OpenRouterCredits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub credits_error: Option<String>,
    pub notes: Vec<String>,
}

async fn openrouter_metrics_payload(state: &AppState) -> ApiResult<OpenRouterMetricsResponse> {
    let configured = {
        let cfg = state.config.read().await;
        cfg.openrouter_configured()
    };
    let notes = vec![
        "GET /api/v1/key works with Freya’s normal completion key: per-key spend (day/week/month) and optional key spend cap.".into(),
        "GET /api/v1/credits (account purchased − used) requires an OpenRouter Management API key — unavailable with a normal key.".into(),
        "OpenRouter does not expose a rich recent-transactions feed for completion keys; Freya shows lifetime + period usage from /key.".into(),
    ];
    if !configured {
        return Ok(OpenRouterMetricsResponse {
            configured: false,
            key: None,
            key_error: Some("OpenRouter API key not configured".into()),
            credits: None,
            credits_error: None,
            notes,
        });
    }

    let or = state.openrouter.read().await;
    let (key, key_error) = match or.key_usage().await {
        Ok(k) => (Some(k), None),
        Err(e) => (None, Some(e.to_string())),
    };
    let (credits, credits_error) = match or.account_credits().await {
        Ok(c) => (Some(c), None),
        Err(e) => (None, Some(e.to_string())),
    };

    Ok(OpenRouterMetricsResponse {
        configured: true,
        key,
        key_error,
        credits,
        credits_error,
        notes,
    })
}

pub async fn openrouter_metrics(
    State(state): State<AppState>,
) -> ApiResult<Json<OpenRouterMetricsResponse>> {
    openrouter_metrics_payload(&state).await.map(Json)
}

/// Generate or rotate the studio API bearer. Shown once in the response; also stored in
/// `FREYA_SECRETS_FILE` so local/kind restarts keep it when that path is durable.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AuthTokenResponse {
    pub token: String,
    pub rotated: bool,
    pub persisted: bool,
    /// Whether the Kubernetes Secret named by `FREYA_API_TOKEN_SECRET_NAME` was patched.
    pub secret_synced: bool,
    pub note: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync_commands: Option<Vec<String>>,
}

pub async fn auth_token_create(
    State(state): State<AppState>,
) -> ApiResult<Json<AuthTokenResponse>> {
    let token = generate_api_token();
    let (had_token, secret_name, secret_key, ns_hint) = {
        let cfg = state.config.read().await;
        (
            !cfg.api_token.trim().is_empty(),
            cfg.api_token_secret_name.clone(),
            cfg.api_token_secret_key.clone(),
            std::env::var("FREYA_NAMESPACE").unwrap_or_else(|_| "freya".into()),
        )
    };
    {
        let mut cfg = state.config.write().await;
        cfg.api_token = token.clone();
    }
    let persisted = state.persist_secrets().await.is_ok();
    let secret_synced = crate::k8s_secret::try_sync_api_token_secret(&token).await;

    let sec = if secret_name.trim().is_empty() {
        "freya-api-token".to_string()
    } else {
        secret_name
    };
    let key = if secret_key.trim().is_empty() {
        "token".to_string()
    } else {
        secret_key
    };
    let sync_commands = if secret_synced {
        Some(vec![format!(
            "kubectl -n {ns_hint} rollout restart deploy/freya-mcp  # pick up Secret {sec}"
        )])
    } else {
        Some(vec![
            format!(
                "kubectl -n {ns_hint} create secret generic {sec} --from-literal={key}='{token}' --dry-run=client -o yaml | kubectl apply -f -"
            ),
            format!("kubectl -n {ns_hint} rollout restart deploy/freya-mcp"),
            "./scripts/sync-api-token-from-pvc.sh".into(),
        ])
    };
    let note = match (persisted, secret_synced) {
        (true, true) => "Machine API token rotated and synced.".into(),
        (true, false) => {
            "Machine API token rotated (secrets file). Sync freya-api-token if MCP needs it.".into()
        }
        (false, true) => "Machine API token rotated (in-memory + Secret).".into(),
        (false, false) => "Machine API token rotated (in-memory only) — copy it now.".into(),
    };
    Ok(Json(AuthTokenResponse {
        token,
        rotated: had_token,
        persisted,
        secret_synced,
        note,
        sync_commands,
    }))
}

fn generate_api_token() -> String {
    // 64 hex chars ≈ openssl rand -hex 32
    format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SettingsUpdate {
    #[serde(default)]
    pub openrouter_api_key: Option<String>,
    /// User-provided Civitai API key for search + LoRA installs.
    #[serde(default)]
    pub civitai_api_key: Option<String>,
    #[serde(default)]
    pub hf_token: Option<String>,
    #[serde(default)]
    pub diffusion_worker_url: Option<String>,
    #[serde(default)]
    pub chat_model: Option<String>,
    #[serde(default)]
    pub image_model: Option<String>,
    #[serde(default)]
    pub router_model: Option<String>,
    #[serde(default)]
    pub privacy: Option<PrivacyPrefs>,
    #[serde(default)]
    pub alignment: Option<AlignmentPrefs>,
    #[serde(default)]
    pub auto_fallbacks: Option<AutoFallbacksPrefs>,
    /// Partial merge of system-prompt overrides. Empty string for a mode clears that override
    /// (reset to pack default). Absent keys are left unchanged.
    #[serde(default)]
    pub instruction_overrides: Option<std::collections::HashMap<String, String>>,
}

pub async fn settings_put(
    State(state): State<AppState>,
    axum::Extension(user): axum::Extension<crate::users::AuthUser>,
    Json(upd): Json<SettingsUpdate>,
) -> ApiResult<Json<SettingsPutResponse>> {
    require_admin(&user)?;
    let models_changed =
        upd.chat_model.is_some() || upd.image_model.is_some() || upd.router_model.is_some();
    let prefs_changed =
        upd.privacy.is_some() || upd.alignment.is_some() || upd.auto_fallbacks.is_some();
    {
        let mut cfg = state.config.write().await;
        if let Some(url) = upd.diffusion_worker_url {
            if url.is_empty() {
                cfg.diffusion_worker_url = None;
            } else {
                cfg.diffusion_worker_url = Some(url);
            }
        }
        if let Some(m) = upd.chat_model {
            cfg.chat_model = m;
        }
        if let Some(m) = upd.image_model {
            cfg.image_model = m;
        }
        if let Some(m) = upd.router_model {
            cfg.router_model = m;
        }
        if let Some(p) = upd.privacy.clone() {
            cfg.apply_privacy(p);
        }
        if let Some(a) = upd.alignment.clone() {
            cfg.apply_alignment(a);
        }
        if let Some(f) = upd.auto_fallbacks.clone() {
            cfg.apply_auto_fallbacks(f);
        }
        if let Some(patch) = upd.instruction_overrides.clone() {
            for (mode, text) in patch {
                if !styles::is_editable_instruction_mode(&mode) {
                    continue;
                }
                if text.trim().is_empty() {
                    cfg.instruction_overrides.remove(&mode);
                } else {
                    cfg.instruction_overrides.insert(mode, text);
                }
            }
        }
    }

    let secrets = RuntimeSecrets {
        openrouter_api_key: upd.openrouter_api_key,
        civitai_api_key: upd.civitai_api_key,
        hf_token: upd.hf_token,
        diffusion_worker_url: None, // URL already applied above; persist_secrets writes full snapshot
        api_token: None,
        chat_model: None,
        image_model: None,
        router_model: None,
        privacy: None,
        alignment: None,
        auto_fallbacks: None,
        legacy_upstream_auto_migrated: false,
        instruction_overrides: None, // persist_secrets writes full snapshot from cfg
        studio: None,
    };
    state.apply_secrets(secrets).await;
    state.rebuild_worker_client().await;
    let persisted = state.persist_secrets().await.is_ok();
    if !persisted {
        tracing::warn!("FREYA_SECRETS_FILE write failed — keys may not survive API restart");
    }

    // OpenRouterClient captures models + privacy/alignment at construction — rebuild after changes.
    if models_changed || prefs_changed {
        let cfg = state.config.read().await;
        let mut or = state.openrouter.write().await;
        *or = crate::openrouter::OpenRouterClient::new(&cfg);
    }

    Ok(Json(SettingsPutResponse {
        settings: settings_public_from_state(&state).await,
        persisted,
    }))
}

#[derive(Debug)]
pub enum ApiError {
    Msg(String),
    Unauthorized(String),
    Unavailable(String),
    NotFound,
    NoWorker,
    /// Stale workspace `If-Match` / revision (multi-device optimistic concurrency).
    PreconditionFailed {
        message: String,
        revision: u64,
    },
    /// Reserved for non-precondition workspace conflicts; clients should reload like 412.
    Conflict(String),
    /// Civitai model/version is gone — UI shows a red `!` for that dependency.
    CivitaiMissing {
        message: String,
        version_id: Option<i64>,
        model_id: Option<i64>,
    },
}

impl ApiError {
    fn message_string(&self) -> String {
        match self {
            ApiError::Msg(m) => m.clone(),
            ApiError::Unauthorized(m) | ApiError::Unavailable(m) => m.clone(),
            ApiError::Conflict(m) => m.clone(),
            ApiError::PreconditionFailed { message, .. } => message.clone(),
            ApiError::NoWorker => "No diffusion worker configured".into(),
            ApiError::NotFound => "not found".into(),
            ApiError::CivitaiMissing { message, .. } => message.clone(),
        }
    }

    fn into_message(self) -> String {
        match self {
            ApiError::Msg(m) => m,
            ApiError::Unauthorized(m) | ApiError::Unavailable(m) => m,
            ApiError::Conflict(m) => m,
            ApiError::PreconditionFailed { message, .. } => message,
            ApiError::NoWorker => "No diffusion worker configured".into(),
            ApiError::NotFound => "not found".into(),
            ApiError::CivitaiMissing { message, .. } => message,
        }
    }

    /// Map a Civitai resolve failure to a structured missing error when upstream 404'd.
    fn from_civitai_resolve(
        err: anyhow::Error,
        version_id: Option<i64>,
        model_id: Option<i64>,
    ) -> Self {
        let msg = format!("{err:#}");
        if crate::civitai::is_civitai_model_missing(&msg) {
            ApiError::CivitaiMissing {
                message: "Model not found on Civitai — this dependency cannot be resolved".into(),
                version_id,
                model_id,
            }
        } else {
            ApiError::Msg(msg)
        }
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        // Keep the cause chain for operators. Do NOT map every civitai 404 into
        // CivitaiMissing — search / community-image failures must stay as Msg so
        // callers see the real upstream error. Install and model-version routes
        // use `from_civitai_resolve` instead.
        ApiError::Msg(format!("{e:#}"))
    }
}

impl From<std::io::Error> for ApiError {
    fn from(e: std::io::Error) -> Self {
        ApiError::Msg(e.to_string())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        match self {
            ApiError::CivitaiMissing {
                message,
                version_id,
                model_id,
            } => {
                let mut body = json!({
                    "error": message,
                    "code": "civitai_model_not_found",
                });
                if let Some(v) = version_id {
                    body["versionId"] = json!(v);
                }
                if let Some(m) = model_id {
                    body["modelId"] = json!(m);
                }
                (StatusCode::NOT_FOUND, Json(body)).into_response()
            }
            ApiError::PreconditionFailed { message, revision } => (
                StatusCode::PRECONDITION_FAILED,
                Json(json!({
                    "error": message,
                    "code": "workspace_revision_conflict",
                    "revision": revision,
                })),
            )
                .into_response(),
            ApiError::Conflict(message) => (
                StatusCode::CONFLICT,
                Json(json!({
                    "error": message,
                    "code": "workspace_conflict",
                })),
            )
                .into_response(),
            other => {
                let (code, msg) = match other {
                    ApiError::NotFound => (StatusCode::NOT_FOUND, "not found".into()),
                    ApiError::NoWorker => (
                        StatusCode::BAD_REQUEST,
                        "No diffusion worker configured — set worker URL or deploy FreyaDiffusionWorker"
                            .into(),
                    ),
                    ApiError::Unauthorized(m) => (StatusCode::UNAUTHORIZED, m),
                    ApiError::Unavailable(m) => (StatusCode::SERVICE_UNAVAILABLE, m),
                    ApiError::Msg(m) => (StatusCode::BAD_REQUEST, m),
                    ApiError::CivitaiMissing { .. }
                    | ApiError::PreconditionFailed { .. }
                    | ApiError::Conflict(_) => unreachable!(),
                };
                (code, Json(json!({ "error": msg }))).into_response()
            }
        }
    }
}

#[cfg(test)]
mod route_footer_tests {
    use super::*;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;

    #[test]
    fn generate_actions_keep_the_chat_stream_alive() {
        assert!(action_keeps_stream_alive("generate_image"));
        assert!(action_keeps_stream_alive("generate_video"));
        assert!(action_keeps_stream_alive("run_session"));
        assert!(action_keeps_stream_alive("install_asset"));
        assert!(!action_keeps_stream_alive("list_loras"));
    }

    #[test]
    fn generate_stream_heartbeat_is_under_proxy_idle_timeout() {
        assert!(GENERATE_STREAM_HEARTBEAT >= std::time::Duration::from_secs(10));
        assert!(GENERATE_STREAM_HEARTBEAT <= std::time::Duration::from_secs(30));
    }

    #[test]
    fn workspace_precondition_failed_is_412_with_revision() {
        let resp = ApiError::PreconditionFailed {
            message: "example conflict".into(),
            revision: 4,
        }
        .into_response();
        assert_eq!(resp.status(), StatusCode::PRECONDITION_FAILED);
    }

    #[test]
    fn workspace_conflict_is_409() {
        let resp = ApiError::Conflict("example conflict".into()).into_response();
        assert_eq!(resp.status(), StatusCode::CONFLICT);
    }

    #[test]
    fn drift_hold_blocks_pin_mutations_and_keeps_discovery() {
        let blocked = [
            ("generate_image", json!({"prompt": "example"})),
            ("apply_gallery_artifact", json!({"id": "example-artifact"})),
            ("apply_community_generation", json!({"id": "example-post"})),
            (
                "set_generation_meta",
                json!({"loraWeights": [{"name": "example-lora", "scale": 0.8}]}),
            ),
            (
                "set_generation_meta",
                json!({"lora_weights": [{"path": "loras/example.safetensors"}]}),
            ),
            ("set_base_model", json!({"model": "example.safetensors"})),
            ("get_generation_meta", json!({})),
            ("recommend_generation_meta", json!({})),
            ("gallery_delete", json!({"id": "example-artifact"})),
            (
                "delete_installed",
                json!({"path": "loras/example.safetensors"}),
            ),
        ];
        for (action_type, args) in blocked {
            assert!(
                drift_hold_blocks_action(&PlannedAction {
                    action_type: action_type.into(),
                    args,
                }),
                "{action_type}"
            );
        }
        let allowed = [
            ("list_loras", json!({})),
            ("search_civitai", json!({"query": "fox"})),
            ("get_base_model", json!({})),
            ("set_generation_meta", json!({"steps": 30})),
            (
                "set_generation_meta",
                json!({"steps": 20, "loraWeights": [{"name": "  ", "path": ""}]}),
            ),
        ];
        for (action_type, args) in allowed {
            assert!(
                !drift_hold_blocks_action(&PlannedAction {
                    action_type: action_type.into(),
                    args,
                }),
                "{action_type}"
            );
        }
    }

    #[test]
    fn subject_choice_drops_the_whole_correction() {
        assert_eq!(
            select_alternative("Draw a cat, no, the dog", "dog", "cat"),
            "Draw a dog"
        );
        assert_eq!(
            select_alternative("Draw a cat or the dog", "cat", "dog"),
            "Draw a cat"
        );
    }

    #[test]
    fn quoted_logo_text_is_not_an_aspect_cue() {
        let (wide, square) = aspect_cues("Draw a flat vector logo that says \"WIDE\", square");
        assert!(!wide);
        assert!(square);
        let (wide, square) = aspect_cues("Draw a flat vector logo that says \"SQUARE\", wide");
        assert!(wide);
        assert!(!square);
    }

    #[test]
    fn unpin_conflict_uses_path_before_a_shared_name() {
        let cat_a = LoraIn {
            name: "Cat".into(),
            scale: 1.0,
            path: Some("loras/cat-a.safetensors".into()),
            base_model: None,
            version_id: None,
            model_id: None,
            trigger_word: None,
            subject: Some("cat".into()),
            kind: Some("character".into()),
        };
        let cat_b = LoraIn {
            name: "Cat".into(),
            path: Some("loras/cat-b.safetensors".into()),
            ..cat_a.clone()
        };
        let args = unpin_conflict_args(&cat_a, &[cat_a.clone(), cat_b]).expect("path");
        assert_eq!(args["path"], "loras/cat-a.safetensors");
        assert!(args.get("name").is_none());
        let only = LoraIn {
            name: "Solo".into(),
            path: None,
            ..cat_a
        };
        let args = unpin_conflict_args(&only, std::slice::from_ref(&only)).expect("name");
        assert_eq!(args["name"], "Solo");
        let shared = LoraIn {
            name: "Cat".into(),
            path: None,
            ..only
        };
        let other = shared.clone();
        assert!(unpin_conflict_args(&shared, &[shared.clone(), other]).is_none());
    }

    #[test]
    fn series_reuse_skips_another_users_sidecar() {
        let caller = crate::users::AuthUser {
            username: "ada".into(),
            role: crate::users::ROLE_USER.into(),
            display_name: "Ada".into(),
            kind: crate::users::AuthKind::Session,
        };
        let newer = sample_meta("newer", Some("bea"), Some(9), "secret prompt");
        let older = sample_meta("older", Some("ada"), Some(4), "ada prompt");
        let picked = reusable_for_caller(vec![newer, older], Some(&caller)).expect("visible");
        assert_eq!(picked.id, "older");
        assert_eq!(picked.prompt, "ada prompt");
        let admin = crate::users::AuthUser {
            username: "ada".into(),
            role: crate::users::ROLE_ADMIN.into(),
            display_name: "Ada".into(),
            kind: crate::users::AuthKind::Session,
        };
        let newer = sample_meta("newer", Some("bea"), Some(9), "secret prompt");
        let older = sample_meta("older", Some("ada"), Some(4), "ada prompt");
        let picked = reusable_for_caller(vec![newer, older], Some(&admin)).expect("admin");
        assert_eq!(picked.id, "newer");
    }

    fn sample_meta(id: &str, owner: Option<&str>, seed: Option<i64>, prompt: &str) -> ArtifactMeta {
        ArtifactMeta {
            id: id.into(),
            prompt: prompt.into(),
            worker_prompt: None,
            enhanced_prompt: None,
            backend: "local".into(),
            model: "example".into(),
            style_ref: None,
            loras: Vec::new(),
            lora_pins: Vec::new(),
            checkpoint: None,
            enhance_on: None,
            created_at: id.into(),
            mime: "image/png".into(),
            filename: format!("{id}.png"),
            negative_prompt: Some("neg".into()),
            sampler: None,
            sampler_applied: None,
            sampler_note: None,
            cfg: None,
            steps: None,
            clip_skip: None,
            clip_skip_applied: None,
            seed,
            size: None,
            base_model: None,
            quantity: None,
            gen_source: None,
            owner: owner.map(str::to_string),
        }
    }

    #[test]
    fn subject_lookup_notice_follows_the_lookup_that_ran() {
        assert!(!should_note_subject_lookup(false, false, false));
        assert!(should_note_subject_lookup(true, false, false));
        assert!(should_note_subject_lookup(false, true, false));
        assert!(should_note_subject_lookup(false, false, true));
    }

    #[test]
    fn classified_generate_500_summary_is_not_retry() {
        let ar = json!({
            "type": "generate_image",
            "status": "error",
            "error": "worker 500: generate failed: Failed to load CLIPTextModel. Weights missing in the checkpoint."
        });
        let summary = format_worker_action_summary(&ar).expect("summary");
        let low = summary.to_ascii_lowercase();
        assert!(low.contains("clip"));
        assert!(!low.contains("couldn't finish"));
        assert!(!summary.to_ascii_lowercase().contains("generate again"));
    }

    #[test]
    fn planned_gen_has_prompt_rejects_empty() {
        assert!(!planned_gen_has_prompt(&json!({})));
        assert!(!planned_gen_has_prompt(&json!({ "prompt": "  " })));
        assert!(!planned_gen_has_prompt(&json!({ "goal": "" })));
        assert!(planned_gen_has_prompt(
            &json!({ "prompt": "example scene" })
        ));
        assert!(planned_gen_has_prompt(&json!({ "goal": "example series" })));
    }

    #[test]
    fn pin_scale_parses_at_weight_phrasing() {
        assert_eq!(
            parse_pin_scale_from_message("pin the lora at weight 0.7"),
            Some(0.7)
        );
        assert_eq!(
            parse_pin_scale_from_message("pin foo scale 0.8 for this session"),
            Some(0.8)
        );
        assert_eq!(
            parse_pin_scale_from_message("pin the installed lora at 0.65"),
            Some(0.65)
        );
        // Live E2E prose often ends the clause with a period: "at weight 0.7. Trigger…"
        assert_eq!(
            parse_pin_scale_from_message(
                "pin the installed LoRA for this session at weight 0.7. Trigger words if useful"
            ),
            Some(0.7)
        );
        assert_eq!(
            parse_pin_scale_from_message("pin the lora without a number"),
            None
        );
    }

    #[test]
    fn parse_chat_plan_keeps_interview_questions() {
        let text = r#"{
          "reply": "What setting should we use?",
          "flow": "interview",
          "draftPatch": { "status": "interviewing", "interview": { "pending": ["setting"] } },
          "questions": [{
            "id": "setting",
            "topic": "setting",
            "text": "What setting should we use?",
            "allowCustom": true,
            "choices": [
              { "id": "outdoor", "label": "Outdoor daylight", "value": "Outdoor daylight" }
            ]
          }],
          "actions": []
        }"#;
        let parsed = parse_chat_plan(text, "help me make an example scene");
        assert_eq!(parsed.flow, Some(crate::draft::Flow::Interview));
        let qs = crate::draft::normalize_interview_questions(parsed.questions.as_ref());
        assert_eq!(qs.len(), 1);
        assert_eq!(qs[0]["choices"][0]["value"], "Outdoor daylight");
    }

    #[test]
    fn parse_chat_plan_reads_interview_json_wrapped_in_prose() {
        // Live converse often emits a sentence, then the plan JSON. Strict
        // from_str fails, so the bubble shows raw JSON and draftPatch is dropped.
        let text = r#"I'm ready to create that image of the example runner charging down the backstretch.

{
  "reply": "Which racing outfit should the example runner be wearing?",
  "flow": "interview",
  "draftPatch": {
    "status": "interviewing",
    "interview": {
      "pending": ["outfit"],
      "notes": "Selected setting: Charging down the backstretch"
    }
  },
  "questions": [{
    "id": "outfit",
    "topic": "outfit",
    "text": "Which racing outfit should the example runner be wearing?",
    "allowCustom": true,
    "choices": [
      { "id": "outfit1", "label": "Racing Outfit 1", "value": "Racing Outfit 1" }
    ]
  }],
  "actions": []
}
"#;
        let parsed = parse_chat_plan(text, "charging down the backstretch");
        assert_eq!(
            parsed.reply,
            "Which racing outfit should the example runner be wearing?"
        );
        assert_eq!(parsed.flow, Some(crate::draft::Flow::Interview));
        let pending = parsed
            .draft_patch
            .as_ref()
            .and_then(|p| p.get("interview"))
            .and_then(|i| i.get("pending"))
            .and_then(|p| p.as_array())
            .expect("draftPatch.interview.pending");
        assert_eq!(pending, &vec![serde_json::json!("outfit")]);
        let qs = crate::draft::normalize_interview_questions(parsed.questions.as_ref());
        assert_eq!(qs.len(), 1);
        assert_eq!(qs[0]["topic"], "outfit");
        assert!(
            !parsed.reply.contains("draftPatch"),
            "raw plan JSON must not leak into the chat reply"
        );
    }

    fn example_outfit_plan_json() -> &'static str {
        r#"{
  "reply": "Which racing outfit should the example runner be wearing?",
  "flow": "interview",
  "draftPatch": {
    "status": "interviewing",
    "interview": {
      "pending": ["outfit"],
      "notes": "Selected setting: Charging down the backstretch"
    }
  },
  "questions": [{
    "id": "outfit",
    "topic": "outfit",
    "text": "Which racing outfit should the example runner be wearing?",
    "allowCustom": true,
    "choices": [
      { "id": "outfit1", "label": "Racing Outfit 1", "value": "Racing Outfit 1" }
    ]
  }],
  "actions": []
}"#
    }

    #[test]
    fn parse_chat_plan_reads_interview_json_with_trailing_prose() {
        let text = format!(
            "{}\n\nLet me know which racing outfit you prefer.",
            example_outfit_plan_json()
        );
        let parsed = parse_chat_plan(&text, "charging down the backstretch");
        assert_eq!(
            parsed.reply,
            "Which racing outfit should the example runner be wearing?"
        );
        assert_eq!(parsed.flow, Some(crate::draft::Flow::Interview));
        assert!(
            !parsed.reply.contains("draftPatch"),
            "trailing chatter must not dump the plan JSON"
        );
    }

    #[test]
    fn parse_chat_plan_reads_fenced_interview_json_after_a_sentence() {
        let text = format!(
            "I'm ready to create that image of the example runner.\n\n```json\n{}\n```\n",
            example_outfit_plan_json()
        );
        let parsed = parse_chat_plan(&text, "charging down the backstretch");
        assert_eq!(
            parsed.reply,
            "Which racing outfit should the example runner be wearing?"
        );
        assert_eq!(parsed.flow, Some(crate::draft::Flow::Interview));
        let qs = crate::draft::normalize_interview_questions(parsed.questions.as_ref());
        assert_eq!(qs[0]["topic"], "outfit");
    }

    #[test]
    fn parse_chat_plan_missing_reply_does_not_leak_plan() {
        let text = r#"{
  "flow": "interview",
  "draftPatch": { "status": "interviewing", "interview": { "pending": ["outfit"] } },
  "questions": [{ "id": "outfit", "topic": "outfit", "text": "Which racing outfit?", "choices": [] }],
  "actions": []
}"#;
        let parsed = parse_chat_plan(text, "charging down the backstretch");
        assert!(!parsed.reply.contains("draftPatch"));
        assert!(!parsed.reply.contains("\"flow\""));
        assert_eq!(parsed.flow, Some(crate::draft::Flow::Interview));
    }

    #[test]
    fn parse_chat_plan_skips_a_brace_in_leading_prose() {
        let text = format!("I'm ready {{to go}}.\n\n{}", example_outfit_plan_json());
        let parsed = parse_chat_plan(&text, "charging down the backstretch");
        assert_eq!(
            parsed.reply,
            "Which racing outfit should the example runner be wearing?"
        );
        assert_eq!(parsed.flow, Some(crate::draft::Flow::Interview));
        assert!(!parsed.reply.contains("draftPatch"));
    }

    #[test]
    fn parse_chat_plan_unparseable_object_does_not_leak_plan() {
        let text = r#"I'm ready to create that image of the example runner.

{
  "reply": "Which racing outfit should the example runner be wearing?",
  "flow": "interview",
  "draftPatch": { "status": "interviewing", "interview": { "pending": ["outfit"] } },
}"#;
        let parsed = parse_chat_plan(text, "charging down the backstretch");
        assert!(
            !parsed.reply.contains("draftPatch"),
            "broken plan JSON must not land in the chat bubble"
        );
        assert!(!parsed.reply.contains("\"flow\""));
        assert!(parsed.draft_patch.is_none());
        assert!(parsed.questions.is_none());
    }

    #[test]
    fn parse_chat_plan_keeps_braces_inside_the_reply_string() {
        let text = r#"{
  "reply": "Which racing outfit {Racing Outfit 1} should the example runner wear?",
  "flow": "interview",
  "draftPatch": { "status": "interviewing", "interview": { "pending": ["outfit"] } },
  "questions": [],
  "actions": []
}"#;
        let parsed = parse_chat_plan(text, "charging down the backstretch");
        assert_eq!(
            parsed.reply,
            "Which racing outfit {Racing Outfit 1} should the example runner wear?"
        );
        assert_eq!(parsed.flow, Some(crate::draft::Flow::Interview));
    }

    #[test]
    fn invented_race_moment_patch_to_outfit_advances_first_pending() {
        use crate::draft::{
            apply_message_with, fallback_interview_questions, mark_topic_answered, merge_patch,
            normalize_interview_questions, resolve_interview_questions, DraftInterview, Flow,
            GenerateDraft,
        };
        let base = GenerateDraft {
            status: "interviewing".into(),
            prompt: "Let's make some images of the example runner running in a race".into(),
            interview: DraftInterview {
                pending: vec!["race-moment".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let pending_before = base.interview.pending.clone();
        let mut patched = merge_patch(
            &base,
            &json!({
                "status": "interviewing",
                "interview": {
                    "pending": ["outfit"],
                    "notes": "Selected setting: Charging down the backstretch"
                }
            }),
        );
        let first_before = pending_before
            .first()
            .map(|t| crate::draft::normalize_topic_key(t))
            .unwrap();
        let first_pending_dropped = !patched
            .interview
            .pending
            .iter()
            .any(|p| crate::draft::normalize_topic_key(p) == first_before);
        assert!(first_pending_dropped);
        mark_topic_answered(&mut patched, &first_before);
        let next = apply_message_with(
            &patched,
            "Charging down the backstretch",
            Flow::Interview,
            false,
        );
        assert!(next.interview.answered.iter().any(|t| t == "race-moment"));
        assert!(
            next.interview.pending.iter().any(|t| t == "outfit"),
            "outfit must stay pending after the race-moment answer"
        );
        assert!(!next.interview.pending.iter().any(|t| t == "race-moment"));
        let fallback = fallback_interview_questions(&next, Flow::Interview);
        assert!(
            fallback.iter().any(|q| q["topic"] == "outfit"),
            "outfit chips missing: {fallback:?}"
        );
        let raw = json!([{
            "id": "outfit",
            "topic": "outfit",
            "text": "Which racing outfit should the example runner be wearing?",
            "choices": [{ "id": "outfit1", "label": "Racing Outfit 1", "value": "Racing Outfit 1" }]
        }]);
        let qs = resolve_interview_questions(Some(&raw), &next, Flow::Interview, false);
        assert_eq!(
            normalize_interview_questions(Some(&json!(qs)))[0]["topic"],
            "outfit"
        );
    }

    #[test]
    fn invented_pending_topic_advances_when_plan_parse_misses() {
        use crate::draft::{
            apply_message, looks_like_open_media_request, DraftInterview, Flow, GenerateDraft,
        };
        let msg = "Charging down the backstretch";
        assert!(!looks_like_open_media_request(msg));
        let base = GenerateDraft {
            status: "interviewing".into(),
            prompt: "Let's make some images of the example runner running in a race".into(),
            interview: DraftInterview {
                pending: vec!["race-moment".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let next = apply_message(&base, msg, Flow::Interview);
        assert!(next.interview.answered.iter().any(|t| t == "race-moment"));
        assert!(!next.interview.pending.iter().any(|t| t == "race-moment"));
    }

    #[test]
    fn enrich_civitai_images_args_from_pins() {
        let mut args = json!({});
        let pins = vec![
            LoraIn {
                name: "other-named-pin".into(),
                scale: 1.0,
                path: None,
                base_model: None,
                version_id: None,
                model_id: None,
                trigger_word: None,
                subject: None,
                kind: None,
            },
            LoraIn {
                name: "example-lora".into(),
                scale: 0.8,
                path: Some("loras/example-lora.safetensors".into()),
                base_model: Some("ExampleFamily".into()),
                version_id: Some(2002),
                model_id: Some(1001),
                trigger_word: None,
                subject: None,
                kind: None,
            },
        ];
        enrich_civitai_images_args(&mut args, &pins);
        assert_eq!(args["modelId"], 1001);
        assert_eq!(args["modelVersionId"], 2002);
        assert_eq!(args["limit"], 12);
        // Ids already scope the gallery — do not invent a pin-name query filter.
        assert!(args.get("query").is_none());
        // When ids are already set, leave query alone (even if empty).
        let mut scoped = json!({ "modelId": 1001, "modelVersionId": 2002 });
        enrich_civitai_images_args(&mut scoped, &pins);
        assert!(scoped.get("query").is_none());
        let tags = parse_civitai_image_tags(Some(&json!(["example-tag", 12, ""])));
        assert_eq!(tags, vec!["example-tag".to_string(), "12".to_string()]);
    }

    #[test]
    fn infer_chat_plan_emits_pin_not_generate() {
        let msg = "Pin the installed Illustrious LoRA pixel_character_sprite_illustrious.safetensors for this session at weight 0.7";
        let (_reply, actions) = infer_chat_plan(msg);
        assert!(
            actions.iter().any(|a| a.action_type == "pin_lora"),
            "expected pin_lora, got {actions:?}"
        );
        assert!(
            !actions.iter().any(|a| {
                matches!(
                    a.action_type.as_str(),
                    "generate_image" | "generate_video" | "run_session"
                )
            }),
            "pin turn must not plan generate, got {actions:?}"
        );
        let pin = actions
            .iter()
            .find(|a| a.action_type == "pin_lora")
            .unwrap();
        assert_eq!(pin.args.get("scale").and_then(|v| v.as_f64()), Some(0.7));
    }

    #[test]
    fn infer_chat_plan_name_only_unpin_omits_invented_path() {
        let (_reply, actions) = infer_chat_plan("unpin Cat");
        let unpin = actions
            .iter()
            .find(|a| a.action_type == "unpin_lora")
            .expect("unpin_lora");
        assert_eq!(unpin.args.get("name").and_then(|v| v.as_str()), Some("Cat"));
        let path = unpin
            .args
            .get("path")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        assert!(path.is_empty(), "invented path {path}");
    }

    #[test]
    fn series_reuse_without_caller_skips_owned_sidecars() {
        let owned = sample_meta("owned", Some("ada"), Some(40), "secret prompt");
        assert!(reusable_for_caller(vec![owned], None).is_none());
    }

    #[test]
    fn civitai_missing_error_is_structured_404() {
        let resp = ApiError::CivitaiMissing {
            message: "Model not found on Civitai — this dependency cannot be resolved".into(),
            version_id: Some(1_514_920),
            model_id: None,
        }
        .into_response();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    fn decision(modality: crate::router::Modality) -> crate::router::RouteDecision {
        crate::router::RouteDecision {
            modality,
            reason: "t".into(),
            agent_model: None,
            image_model: None,
            source: "t".into(),
        }
    }

    #[test]
    fn refusal_heuristic_ignores_scene_wording() {
        assert!(looks_like_model_refusal(
            "I can't create explicit images, but here is a tasteful portrait."
        ));
        assert!(!looks_like_model_refusal(
            "she whispered i can't breathe, pressed against my chest"
        ));
        assert!(!looks_like_model_refusal(
            "not able to stand, knees against my thighs"
        ));
    }

    #[test]
    fn adult_rewrite_accepts_an_echo_of_a_checkpoint_prompt() {
        let scene = "nude woman, on a bed, soft window light, detailed skin";
        assert!(adult_rewrite_ok(scene, scene));
        assert!(!adult_rewrite_ok("nude woman", "nude woman"));
        assert!(adult_retry_model(
            "thedrummer/cydonia-24b-v4.1",
            &crate::prefs::PrivacyPrefs::default(),
            &crate::prefs::AutoFallbacksPrefs {
                cost_tier: "medium".into(),
                ..Default::default()
            },
        )
        .is_some_and(|id| id != "thedrummer/cydonia-24b-v4.1"));
    }

    #[test]
    fn chat_pin_does_not_replace_the_resolved_image_model() {
        let mut run = ActionRun {
            loras: vec![],
            image_model: Some("google/gemini-2.5-flash-image".into()),
            video_model: Some("google/veo-3.1".into()),
            backend: None,
            phase: Phase::default(),
        };
        let chat_only = PlannedAction {
            action_type: "set_chat_models".into(),
            args: json!({ "chatModel": "deepseek/deepseek-v4-pro" }),
        };
        run.absorb(
            &chat_only,
            &json!({
                "status": "executed",
                "type": "set_chat_models",
                "result": {
                    "chatModel": "deepseek/deepseek-v4-pro",
                    "imageModel": "auto",
                    "videoModel": "auto"
                }
            }),
        );
        assert_eq!(
            run.image_model.as_deref(),
            Some("google/gemini-2.5-flash-image")
        );
        assert_eq!(run.video_model.as_deref(), Some("google/veo-3.1"));
        let image_pin = PlannedAction {
            action_type: "set_chat_models".into(),
            args: json!({ "imageModel": "black-forest-labs/flux.2-klein-4b" }),
        };
        run.absorb(
            &image_pin,
            &json!({
                "status": "executed",
                "type": "set_chat_models",
                "result": { "imageModel": "black-forest-labs/flux.2-klein-4b" }
            }),
        );
        assert_eq!(
            run.image_model.as_deref(),
            Some("black-forest-labs/flux.2-klein-4b")
        );
    }

    #[test]
    fn generate_image_request_sends_stamped_pin_triggers() {
        let pin = LoraIn {
            name: "Example Cat".into(),
            scale: 0.8,
            path: Some("loras/example-cat.safetensors".into()),
            base_model: None,
            version_id: None,
            model_id: None,
            trigger_word: Some("examplecat".into()),
            subject: Some("cat".into()),
            kind: Some("character".into()),
        };
        let settings_prompt = "draw a cat in a forest";
        let mut args = json!({ "prompt": settings_prompt });
        crate::draft::stamp_generate_pins(&mut args, &pin_hints(std::slice::from_ref(&pin)));
        let req = image_generate_request_stamped(
            settings_prompt.to_string(),
            &args,
            "cloud".into(),
            None,
            None,
            vec![pin],
        );
        assert!(
            req.prompt.contains("examplecat"),
            "stamped generate prompt should keep pin triggers, got {}",
            req.prompt
        );
        assert_ne!(req.prompt, settings_prompt);
    }

    #[test]
    fn local_refusal_prompt_is_replaced_with_the_user_scene() {
        let mut action = PlannedAction {
            action_type: "generate_image".into(),
            args: json!({
                "prompt": "I can't create explicit images, but here is a tasteful portrait."
            }),
        };
        restore_refused_local_prompt(&mut action, "adult scene as written");
        assert_eq!(
            action.args.get("prompt").and_then(|p| p.as_str()),
            Some("adult scene as written")
        );
        let mut kept = PlannedAction {
            action_type: "generate_image".into(),
            args: json!({ "prompt": "adult scene as written, closer crop" }),
        };
        restore_refused_local_prompt(&mut kept, "adult scene as written");
        assert_eq!(
            kept.args.get("prompt").and_then(|p| p.as_str()),
            Some("adult scene as written, closer crop")
        );
    }

    #[test]
    fn local_footer_uses_base_lora_and_mode() {
        let line = format_route_visibility(&RouteFooter {
            route: &decision(crate::router::Modality::Chat),
            agent: Some("google/gemini-2.5-flash"),
            router: "google/gemini-2.5-flash",
            image: "google/gemini-2.5-flash-image",
            video: "google/veo-3.1",
            backend: "local",
            base: "Pony Diffusion V6 XL",
            lora: "none",
            mode: "auto",
        });
        assert_eq!(
            line,
            "Route: chat · agent=gemini-2.5-flash · router=gemini-2.5-flash · base=Pony Diffusion V6 XL · lora=none · mode=Auto · backend=local"
        );
        assert!(!line.contains("image="));
        assert!(!line.contains("video="));
    }

    #[test]
    fn cloud_footer_keeps_image_and_video_models() {
        let line = format_route_visibility(&RouteFooter {
            route: &decision(crate::router::Modality::Picture),
            agent: Some("google/gemini-2.5-flash"),
            router: "google/gemini-2.5-flash",
            image: "google/gemini-2.5-flash-image",
            video: "google/veo-3.1",
            backend: "openrouter",
            base: "",
            lora: "",
            mode: "yolo",
        });
        assert_eq!(
            line,
            "Route: picture · agent=gemini-2.5-flash · router=gemini-2.5-flash · image=gemini-2.5-flash-image · video=veo-3.1 · backend=cloud"
        );
        assert!(!line.contains("base="));
        assert!(!line.contains("lora="));
    }

    #[test]
    fn lookup_prefers_installed_version_and_keeps_other_hits() {
        let installed = vec![json!({
            "id": "eagle_wing",
            "name": "Eagle Wing Warrior",
            "path": "loras/eagle_wing.safetensors",
            "versionId": 100,
            "modelId": null,
            "thumbnailUrl": null,
            "kind": "lora"
        })];
        let search = vec![
            json!({
                "id": 901,
                "name": "Eagle Wing Warrior",
                "versionId": 100,
                "thumbnailUrl": "https://img/eagle.png",
                "modelType": "LORA"
            }),
            json!({
                "id": 902,
                "name": "Valkyrie Feather Armor",
                "versionId": 200,
                "thumbnailUrl": "https://img/val.png",
                "modelType": "LORA"
            }),
        ];
        let ordered = order_lookup_assets(&installed, &search, "eagle wing");
        assert_eq!(ordered.len(), 2);
        assert_eq!(ordered[0]["installed"], json!(true));
        assert_eq!(ordered[0]["path"], "loras/eagle_wing.safetensors");
        assert_eq!(ordered[0]["versionId"], 100);
        assert_eq!(ordered[0]["modelId"], 901);
        assert_eq!(ordered[0]["thumbnailUrl"], "https://img/eagle.png");
        assert_eq!(ordered[1]["installed"], json!(false));
        assert_eq!(ordered[1]["name"], "Valkyrie Feather Armor");
        assert_eq!(ordered[1].get("path"), None);
    }

    #[test]
    fn installed_filter_keeps_only_the_requested_type() {
        let lora = json!({
            "name": "Eagle Wing",
            "path": "loras/eagle.safetensors",
            "kind": "lora"
        });
        let typed_lora = json!({
            "name": "Eagle LoRA",
            "path": "loras/eagle_lora.safetensors",
            "kind": "lora",
            "modelType": "LORA"
        });
        let locon = json!({
            "name": "Eagle LoCon",
            "path": "loras/eagle_locon.safetensors",
            "kind": "lora",
            "modelType": "LoCon"
        });
        let ckpt = json!({
            "name": "Eagle Wing",
            "path": "checkpoints/eagle.safetensors",
            "kind": "checkpoint",
            "modelType": "Checkpoint"
        });
        let emb = json!({
            "name": "Eagle Token",
            "path": "embeddings/eagle.pt",
            "kind": "embedding"
        });
        let vae = json!({
            "name": "Eagle VAE",
            "path": "vae/eagle.safetensors",
            "kind": "vae"
        });
        assert!(installed_matches_search_type(&lora, "LORA"));
        assert!(installed_matches_search_type(&lora, "LoCon"));
        assert!(installed_matches_search_type(&typed_lora, "LORA"));
        assert!(!installed_matches_search_type(&typed_lora, "LoCon"));
        assert!(installed_matches_search_type(&locon, "LoCon"));
        assert!(!installed_matches_search_type(&locon, "LORA"));
        assert!(!installed_matches_search_type(&ckpt, "LORA"));
        assert!(installed_matches_search_type(&ckpt, "Checkpoint"));
        assert!(installed_matches_search_type(&emb, "TextualInversion"));
        assert!(!installed_matches_search_type(&emb, "VAE"));
        assert!(installed_matches_search_type(&vae, "VAE"));

        let installed = [lora, ckpt];
        let kept: Vec<_> = installed
            .iter()
            .filter(|a| installed_matches_search_type(a, "LORA"))
            .cloned()
            .collect();
        let search = vec![json!({
            "id": 901,
            "name": "Eagle Wing XL",
            "versionId": 200,
            "modelType": "LORA"
        })];
        let ordered = order_lookup_assets(&kept, &search, "eagle wing");
        assert_eq!(ordered.len(), 2);
        assert_eq!(ordered[0]["installed"], json!(true));
        assert_eq!(ordered[0]["path"], "loras/eagle.safetensors");
        assert_eq!(ordered[1]["installed"], json!(false));
        assert_eq!(ordered[1]["name"], "Eagle Wing XL");
    }

    #[test]
    fn lookup_keeps_a_different_version_in_the_new_list() {
        let installed = vec![json!({
            "name": "Eagle Wing Warrior",
            "path": "loras/eagle.safetensors",
            "versionId": 100,
            "modelId": 901,
            "thumbnailUrl": "https://img/installed.png"
        })];
        let search = vec![json!({
            "id": 901,
            "name": "Eagle Wing Warrior XL",
            "versionId": 101,
            "thumbnailUrl": "https://img/xl.png"
        })];
        let ordered = order_lookup_assets(&installed, &search, "eagle wing warrior");
        assert_eq!(ordered.len(), 2);
        assert_eq!(ordered[0]["installed"], json!(true));
        assert_eq!(ordered[0]["path"], "loras/eagle.safetensors");
        assert_eq!(ordered[0]["versionId"], 100);
        assert_eq!(ordered[0]["thumbnailUrl"], "https://img/installed.png");
        assert_eq!(ordered[1]["installed"], json!(false));
        assert_eq!(ordered[1]["versionId"], 101);
    }

    #[test]
    fn lookup_without_installed_assets_lists_search_hits() {
        let search = vec![json!({ "id": 1, "name": "A", "versionId": 2 })];
        let ordered = order_lookup_assets(&[], &search, "a");
        assert_eq!(ordered.len(), 1);
        assert_eq!(ordered[0]["installed"], json!(false));
    }

    #[test]
    fn chat_cards_use_search_order_not_the_full_library() {
        let actions = vec![
            json!({
                "type": "list_loras",
                "status": "executed",
                "result": { "loras": [ { "name": "Unrelated", "path": "loras/unrelated.safetensors" } ] }
            }),
            json!({
                "type": "search_civitai",
                "status": "executed",
                "result": { "query": "eagle", "loras": [
                    { "name": "Eagle Wing Warrior", "path": "loras/eagle.safetensors", "installed": true, "versionId": 100 },
                    { "name": "Valkyrie", "installed": false, "versionId": 200 }
                ] }
            }),
        ];
        let cards = collect_chat_lookup_cards(&actions);
        assert_eq!(cards.len(), 2);
        assert_eq!(cards[0]["name"], "Eagle Wing Warrior");
        assert_eq!(cards[1]["name"], "Valkyrie");
    }

    #[test]
    fn subject_query_keeps_the_named_subject() {
        assert_eq!(
            subject_query("what should I do for Frankie Foster?"),
            "Frankie Foster"
        );
        assert_eq!(
            subject_query("are you able to make an image of Frankie Foster?"),
            "Frankie Foster"
        );
        assert_eq!(
            subject_query("are you able make Frankie Foster"),
            "Frankie Foster"
        );
        assert_eq!(
            subject_query("Frankie Foster in an emerald dress under neon lighting"),
            "Frankie Foster"
        );
        assert_eq!(subject_query("Emerald Dress"), "Emerald Dress");
        let scene = subject_query("a woman in an emerald dress in a neon diner at night");
        assert_eq!(scene, "woman diner");
        assert!(!scene.to_lowercase().contains("emerald"));
        assert!(!scene.to_lowercase().contains("dress"));
        assert!(!scene.to_lowercase().contains("neon"));
        let lets = subject_query("Let's make some images of the example runner running in a race");
        assert_ne!(lets.to_ascii_lowercase(), "lets");
        assert!(
            lets.to_ascii_lowercase().contains("example runner"),
            "{lets}"
        );
        assert_eq!(
            subject_query("silver hawk running in a race").to_ascii_lowercase(),
            "silver hawk"
        );
        let red = subject_query("a woman in a red dress at night");
        assert!(!red.to_ascii_lowercase().contains("red dress"), "{red}");
        let installed = subject_query("I have it installed example-knight").to_ascii_lowercase();
        assert!(
            installed.contains("example-knight") || installed.contains("example knight"),
            "{installed}"
        );
    }

    #[test]
    fn planner_typo_path_is_replaced_from_installed() {
        let installed = vec![
            json!({
                "name": "Example Character",
                "path": "loras/example-character-lora.safetensors",
                "modelType": "LORA",
                "baseModel": "Illustrious"
            }),
            json!({
                "name": "Example Character v2",
                "path": "loras/example-character-v2.safetensors",
                "modelType": "LORA",
                "baseModel": "Illustrious"
            }),
        ];
        let card = json!({
            "name": "Example Character",
            "path": "loras/example-character-lroa.safetensors",
            "modelType": "LORA"
        });
        let out = resolve_pin_card_from_installed(card, &installed);
        assert_eq!(
            out.get("path").and_then(|p| p.as_str()),
            Some("loras/example-character-lora.safetensors")
        );
        let prefixed = json!({
            "name": "Example Character",
            "path": "example-character-v2.safetensors",
            "modelType": "LORA"
        });
        let kept = resolve_pin_card_from_installed(prefixed, &installed);
        let kept_path = kept.get("path").and_then(|p| p.as_str()).unwrap_or("");
        assert!(
            lora_file_stem(kept_path) == "example-character-v2",
            "{kept_path}"
        );
    }

    #[test]
    fn scrub_drops_tool_names_and_keeps_the_reply() {
        let raw = "I can help with Frankie Foster. I see you're on Freya Route mode.\n\nsearch_civitai failed: civitai search";
        let cleaned = scrub_tool_noise(raw);
        assert!(cleaned.contains("Frankie Foster"));
        assert!(!cleaned.to_lowercase().contains("freya route"));
        assert!(!cleaned.contains("search_civitai"));
    }

    #[test]
    fn lora_in_ignores_filename_model_id() {
        let raw = json!({
            "name": "Frankie",
            "modelId": "Frankie_Foster_-_Foster_s_Home_for_Imaginary_Friends_-_Illustrious_XL_-_by_YeiyeiArt",
            "path": "loras/Frankie_Foster_-_Foster_s_Home_for_Imaginary_Friends_-_Illustrious_XL_-_by_YeiyeiArt.safetensors"
        });
        let l: LoraIn = serde_json::from_value(raw).expect("deserialize lora");
        assert!(l.model_id.is_none());
        assert_eq!(l.name, "Frankie");
    }

    #[test]
    fn lora_in_parses_numeric_model_id_string() {
        let raw = json!({ "name": "x", "modelId": "1319790" });
        let l: LoraIn = serde_json::from_value(raw).expect("deserialize lora");
        assert_eq!(l.model_id, Some(1319790));
    }

    #[test]
    fn vague_lookup_note_mentions_pin_lora_and_base() {
        let cards = vec![
            json!({ "name": "Foster LoRA", "path": "loras/foster.safetensors", "installed": true }),
            json!({ "name": "Other Foster", "installed": false }),
        ];
        let note = note_subject_lookup(
            "Happy to help you choose.",
            "chat",
            &cards,
            &[],
            "",
            None,
            None,
        );
        let lower = note.to_lowercase();
        assert!(lower.contains("foster lora"));
        assert!(lower.contains("pin"));
        assert!(lower.contains("lora"));
        assert!(lower.contains("base"));
        assert!(!lower.contains("```"));
    }

    #[test]
    fn detailed_lookup_note_does_not_ask_a_question() {
        let cards = vec![json!({ "name": "Neon Diner", "installed": false })];
        let note = note_subject_lookup(
            "On it — I’ll make that image for you.",
            "picture",
            &cards,
            &[],
            "",
            None,
            None,
        );
        assert!(note.contains("Agent tab"));
        assert!(note.contains("Neon Diner"));
        assert!(!note.contains('?'));
    }

    #[test]
    fn lookup_hint_skipped_when_lora_pinned_and_base_set() {
        let cards = vec![
            json!({ "name": "Frankie Foster - Foster's Home", "type": "LORA", "installed": true }),
            json!({
                "name": "waiNSFWIllustrious_v100",
                "type": "Checkpoint",
                "model": "checkpoints/waiNSFWIllustrious_v100.safetensors",
                "installed": true
            }),
        ];
        let pinned = vec![LoraIn {
            name: "Frankie".into(),
            scale: 1.0,
            path: Some("loras/Frankie_Foster.safetensors".into()),
            base_model: None,
            version_id: None,
            model_id: None,
            trigger_word: None,
            subject: None,
            kind: None,
        }];
        let note = note_subject_lookup(
            "On it — I'll make that image for you.\n\nI couldn't finish that generation.",
            "picture",
            &cards,
            &pinned,
            "waiNSFWIllustrious_v100",
            None,
            None,
        );
        assert!(!note.to_lowercase().contains("agent tab"));
    }

    #[test]
    fn high_confidence_lora_match_picks_clear_winner() {
        let cards = vec![
            json!({
                "name": "example-subject",
                "modelType": "LORA",
                "path": "loras/example-subject.safetensors"
            }),
            json!({
                "name": "example-subject-style-pack",
                "modelType": "LORA",
                "path": "loras/example-subject-style-pack.safetensors"
            }),
        ];
        let winner = pick_high_confidence_lora_match(&cards, "example-subject", &[]);
        assert_eq!(
            winner.and_then(|c| c.get("name")).and_then(|n| n.as_str()),
            Some("example-subject")
        );
        assert!(lora_match_confidence("example-subject", &cards[0]) >= 0.94);
    }

    #[test]
    fn prefix_only_matches_do_not_auto_pin_without_gap() {
        let cards = vec![
            json!({ "name": "example", "modelType": "LORA" }),
            json!({ "name": "example-alt", "modelType": "LORA" }),
        ];
        // Query is longer than both stems; both are weak prefix-of-query hits with no gap.
        assert!(pick_high_confidence_lora_match(&cards, "example-subject-portrait", &[]).is_none());
        assert!(lora_match_confidence("example-subject-portrait", &cards[0]) < 0.94);
    }

    #[test]
    fn near_exact_beats_substring_alternative() {
        let cards = vec![
            json!({
                "name": "example-subject",
                "modelType": "LORA",
                "path": "loras/example-subject.safetensors"
            }),
            json!({
                "name": "cool-example-subject-style",
                "modelType": "LORA",
                "path": "loras/cool-example-subject-style.safetensors"
            }),
        ];
        // First card is near-exact (starts with query → 0.94 if not exact… or 1.0 if exact name).
        // Use a query that is a prefix of the first name but only a substring of the second.
        let winner = pick_high_confidence_lora_match(&cards, "example-subj", &[]);
        assert_eq!(
            winner.and_then(|c| c.get("name")).and_then(|n| n.as_str()),
            Some("example-subject")
        );
        assert!(lora_match_confidence("example-subj", &cards[0]) >= 0.94);
        assert!(
            lora_match_confidence("example-subj", &cards[0])
                > lora_match_confidence("example-subj", &cards[1])
        );
    }

    #[test]
    fn pending_rewrite_alone_still_advances_freeform_answer() {
        use crate::draft::{apply_message_with, merge_patch, DraftInterview, Flow, GenerateDraft};
        let base = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject standing outdoors".into(),
            interview: DraftInterview {
                pending: vec!["mood".into(), "framing".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let answered_before = base.interview.answered.clone();
        let pending_before = base.interview.pending.clone();
        // Model rewrote pending order without dropping the prior first topic.
        let patched = merge_patch(
            &base,
            &json!({
                "interview": {
                    "answered": ["subject"],
                    "pending": ["framing", "mood"]
                }
            }),
        );
        let patch_recorded_answer = patched.interview.answered.iter().any(|a| {
            let key = crate::draft::normalize_topic_key(a);
            !answered_before
                .iter()
                .any(|b| crate::draft::normalize_topic_key(b) == key)
        });
        let first_before = pending_before
            .first()
            .map(|t| crate::draft::normalize_topic_key(t))
            .unwrap();
        let first_pending_dropped = !patched
            .interview
            .pending
            .iter()
            .any(|p| crate::draft::normalize_topic_key(p) == first_before);
        assert!(!patch_recorded_answer);
        assert!(
            !first_pending_dropped,
            "reorder keeps prior first topic in pending"
        );
        assert_eq!(
            patched.interview.pending,
            vec!["framing".to_string(), "mood".to_string()]
        );
        let next = apply_message_with(&patched, "Calm and soft", Flow::Interview, true);
        assert!(
            next.interview.answered.iter().any(|t| t == "framing"),
            "freeform should advance the first pending topic after a pending-only reorder"
        );
        assert!(!next.interview.pending.iter().any(|t| t == "framing"));
        assert!(next.interview.pending.iter().any(|t| t == "mood"));
    }

    #[test]
    fn dropped_first_pending_without_answered_does_not_skip_sibling() {
        use crate::draft::{
            apply_message_with, mark_topic_answered, merge_patch, DraftInterview, Flow,
            GenerateDraft,
        };
        let base = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject standing outdoors".into(),
            interview: DraftInterview {
                pending: vec!["mood".into(), "framing".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let pending_before = base.interview.pending.clone();
        // Model dropped mood from pending but forgot to record it in answered.
        let mut patched = merge_patch(
            &base,
            &json!({
                "interview": {
                    "answered": ["subject"],
                    "pending": ["framing"]
                }
            }),
        );
        let first_before = pending_before
            .first()
            .map(|t| crate::draft::normalize_topic_key(t))
            .unwrap();
        let first_pending_dropped = !patched
            .interview
            .pending
            .iter()
            .any(|p| crate::draft::normalize_topic_key(p) == first_before);
        assert!(first_pending_dropped);
        mark_topic_answered(&mut patched, &first_before);
        // chat_run would pass advance_pending=false here.
        let next = apply_message_with(&patched, "Calm and soft", Flow::Interview, false);
        assert!(next.interview.answered.iter().any(|t| t == "mood"));
        assert!(
            next.interview.pending.iter().any(|t| t == "framing"),
            "framing must stay pending — freeform must not consume the sibling"
        );
        assert!(!next.interview.answered.iter().any(|t| t == "framing"));
    }

    #[test]
    fn chip_sibling_does_not_promote_unrelated_dropped_first_pending() {
        use crate::draft::{
            apply_message_with, mark_topic_answered, merge_patch, scrub_answered_from_pending,
            DraftInterview, Flow, GenerateDraft,
        };
        let base = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject standing outdoors".into(),
            interview: DraftInterview {
                pending: vec!["mood".into(), "framing".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let pending_before = base.interview.pending.clone();
        // Chip answered framing; model dropped mood from pending *and* wrongly listed it answered.
        let mut patched = merge_patch(
            &base,
            &json!({
                "interview": {
                    "answered": ["subject", "mood"],
                    "pending": ["framing"]
                }
            }),
        );
        let first_before = pending_before
            .first()
            .map(|t| crate::draft::normalize_topic_key(t))
            .unwrap();
        let answered_topic = "framing".to_string();
        assert_ne!(first_before, answered_topic);
        assert!(!patched
            .interview
            .pending
            .iter()
            .any(|p| crate::draft::normalize_topic_key(p) == first_before));
        // chat_run restores unrelated dropped first and clears it from answered.
        patched.interview.pending.insert(0, first_before.clone());
        patched
            .interview
            .answered
            .retain(|t| crate::draft::normalize_topic_key(t) != first_before);
        mark_topic_answered(&mut patched, &answered_topic);
        scrub_answered_from_pending(&mut patched);
        let mut next = apply_message_with(&patched, "Close-up", Flow::Interview, false);
        scrub_answered_from_pending(&mut next);
        assert!(
            next.interview.answered.iter().any(|t| t == "framing"),
            "chip topic must be answered"
        );
        assert!(
            !next.interview.answered.iter().any(|t| t == "mood"),
            "unrelated dropped first topic must not stay in answered"
        );
        assert!(
            next.interview.pending.iter().any(|t| t == "mood"),
            "mood must remain open after restore + scrub"
        );
    }

    #[test]
    fn chip_restore_does_not_reopen_prior_answered_topic() {
        use crate::draft::{
            apply_message_with, mark_topic_answered, merge_patch, scrub_answered_from_pending,
            DraftInterview, Flow, GenerateDraft,
        };
        let base = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject standing outdoors, calm mood".into(),
            interview: DraftInterview {
                // Stale: mood still listed pending even though already answered.
                pending: vec!["mood".into(), "framing".into()],
                answered: vec!["subject".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let answered_before = base.interview.answered.clone();
        let pending_before = base.interview.pending.clone();
        // Chip answered framing; model dropped mood from pending.
        let mut patched = merge_patch(
            &base,
            &json!({
                "interview": {
                    "answered": ["subject", "mood"],
                    "pending": ["framing"]
                }
            }),
        );
        let first_before = pending_before
            .first()
            .map(|t| crate::draft::normalize_topic_key(t))
            .unwrap();
        let answered_topic = "framing".to_string();
        let already_answered = answered_before
            .iter()
            .any(|t| crate::draft::normalize_topic_key(t) == first_before);
        assert!(already_answered);
        assert!(!patched
            .interview
            .pending
            .iter()
            .any(|p| crate::draft::normalize_topic_key(p) == first_before));
        // chat_run must NOT restore mood to pending or remove it from answered.
        mark_topic_answered(&mut patched, &answered_topic);
        scrub_answered_from_pending(&mut patched);
        let mut next = apply_message_with(&patched, "Close-up", Flow::Interview, false);
        scrub_answered_from_pending(&mut next);
        assert!(next.interview.answered.iter().any(|t| t == "framing"));
        assert!(
            next.interview.answered.iter().any(|t| t == "mood"),
            "prior answered mood must stay answered"
        );
        assert!(
            !next.interview.pending.iter().any(|t| t == "mood"),
            "prior answered mood must not be reopened on pending"
        );
    }

    #[test]
    fn auto_pin_notice_keeps_alternatives() {
        let cards = vec![
            json!({ "name": "example-subject", "modelType": "LORA" }),
            json!({ "name": "example-subject-alt", "modelType": "LORA" }),
        ];
        let note = note_subject_lookup(
            "Happy to help.",
            "chat",
            &cards,
            &[],
            "",
            Some("example-subject"),
            None,
        );
        let lower = note.to_lowercase();
        assert!(lower.contains("pinned example-subject"));
        assert!(lower.contains("override"));
        assert!(lower.contains("example-subject-alt"));
    }

    #[test]
    fn plan_proposed_pin_notice_does_not_claim_pinned() {
        let cards = vec![
            json!({ "name": "example-subject", "modelType": "LORA" }),
            json!({ "name": "example-subject-alt", "modelType": "LORA" }),
        ];
        let note = note_subject_lookup(
            "Happy to help.",
            "chat",
            &cards,
            &[],
            "",
            None,
            Some("example-subject"),
        );
        let lower = note.to_lowercase();
        assert!(lower.contains("confirm to pin"));
        assert!(!lower.contains("pinned example-subject"));
        assert!(lower.contains("example-subject-alt"));
    }

    #[test]
    fn merge_then_apply_does_not_skip_next_pending_topic() {
        use crate::draft::{apply_message_with, merge_patch, DraftInterview, Flow, GenerateDraft};
        let base = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject standing outdoors".into(),
            interview: DraftInterview {
                pending: vec!["mood".into(), "framing".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        // Model already recorded mood answered and left framing pending.
        let patched = merge_patch(
            &base,
            &json!({
                "interview": {
                    "answered": ["subject", "mood"],
                    "pending": ["framing"]
                }
            }),
        );
        let next = apply_message_with(&patched, "Calm and soft", Flow::Interview, false);
        assert!(next.interview.answered.iter().any(|t| t == "mood"));
        assert!(
            next.interview.pending.iter().any(|t| t == "framing"),
            "framing must remain pending when patch already advanced mood"
        );
        assert!(!next.interview.answered.iter().any(|t| t == "framing"));
    }

    #[test]
    fn open_picture_ask_skips_still_generation_branch() {
        let msg = "Let's make a picture of a cat in a room";
        assert_eq!(
            crate::router::direct_media_ask(msg),
            crate::router::DirectMedia::Picture
        );
        assert_eq!(
            crate::draft::classify(msg, &crate::draft::GenerateDraft::default()),
            crate::draft::Flow::Interview
        );
        assert!(
            !selects_still_generation(
                false,
                true,
                crate::router::DirectMedia::Picture,
                true,
                false,
                false,
                crate::draft::Flow::Interview,
            ),
            "an open picture ask stays in interview"
        );
        assert!(
            !selects_still_generation(
                false,
                true,
                crate::router::DirectMedia::Series,
                false,
                false,
                false,
                crate::draft::Flow::Interview,
            ),
            "an open series ask stays in interview"
        );
        assert!(selects_still_generation(
            false,
            false,
            crate::router::DirectMedia::Picture,
            true,
            false,
            true,
            crate::draft::Flow::Generate,
        ));
        assert!(selects_still_generation(
            false,
            false,
            crate::router::DirectMedia::None,
            true,
            false,
            true,
            crate::draft::Flow::Generate,
        ));
        assert!(
            selects_still_generation(
                false,
                false,
                crate::router::DirectMedia::None,
                true,
                false,
                false,
                crate::draft::Flow::Iterate,
            ),
            "a pose follow-up after an image is still generation"
        );
    }
}
