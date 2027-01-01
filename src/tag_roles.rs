//! Cached Freya tag-role matrix (`freya-tags` JSON). Not a copy of the catalog.
//! Fetch fails open; lookup is exact + combinators.

use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const RELEASES_LATEST: &str = "https://api.github.com/repos/DataKnifeAI/freya-tags/releases/latest";
const RAW_TMPL: &str =
    "https://raw.githubusercontent.com/DataKnifeAI/freya-tags/{tag}/dist/freya-tags.json";
const MAIN_DIST: &str =
    "https://raw.githubusercontent.com/DataKnifeAI/freya-tags/main/dist/freya-tags.json";
const DEFAULT_TTL: u64 = 900;

struct CacheInner {
    json_url: String,
    matrix: Option<TagMatrix>,
    last_attempt: Instant,
}

static CACHE: Mutex<Option<CacheInner>> = Mutex::new(None);
static REFRESHING: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Default, Deserialize, Clone)]
pub struct TagMatrix {
    #[serde(default)]
    pub by_role: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub colors: Vec<String>,
    #[serde(default)]
    pub garment_roots: Vec<String>,
    #[serde(default)]
    pub not_garment_suffix: Vec<String>,
    #[serde(default)]
    pub counts: Vec<String>,
    #[serde(default)]
    pub subjects: Vec<String>,
    #[serde(default)]
    pub keys: Vec<String>,
    #[serde(default)]
    pub values: Vec<String>,
    #[serde(default)]
    pub sizes: Vec<String>,
    #[serde(default)]
    pub body_roots: Vec<String>,
    #[serde(default)]
    pub appearance_roots: Vec<String>,
    #[serde(default)]
    pub setting_roots: Vec<String>,
    #[serde(default)]
    pub aliases: HashMap<String, String>,
}

fn norm(tag: &str) -> String {
    tag.trim().to_ascii_lowercase().replace(' ', "_")
}

fn set_of(items: &[String]) -> HashSet<String> {
    items.iter().map(|s| norm(s)).collect()
}

fn pair(unders: &str, lefts: &HashSet<String>, rights: &HashSet<String>) -> bool {
    let mut lefts_l: Vec<&String> = lefts.iter().collect();
    lefts_l.sort_by_key(|s| std::cmp::Reverse(s.len()));
    let mut rights_l: Vec<&String> = rights.iter().collect();
    rights_l.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for left in &lefts_l {
        for sep in ["_", "-", ""] {
            let prefix = format!("{left}{sep}");
            if prefix.len() >= unders.len() {
                continue;
            }
            if unders.starts_with(&prefix) && rights.contains(&unders[prefix.len()..]) {
                return true;
            }
        }
    }
    for right in &rights_l {
        for sep in ["_", "-", ""] {
            let prefix = format!("{right}{sep}");
            if prefix.len() >= unders.len() {
                continue;
            }
            if unders.starts_with(&prefix) && lefts.contains(&unders[prefix.len()..]) {
                return true;
            }
        }
    }
    false
}

pub fn lookup_role(matrix: &TagMatrix, tag: &str) -> Option<String> {
    let raw = tag.trim().to_ascii_lowercase();
    if raw.is_empty() {
        return None;
    }
    let mut idx: HashMap<String, String> = HashMap::new();
    for (role, names) in &matrix.by_role {
        for name in names {
            let n = name.to_ascii_lowercase();
            idx.insert(n.clone(), role.clone());
            idx.insert(norm(name), role.clone());
            idx.insert(n.replace('_', " "), role.clone());
        }
    }
    if let Some(r) = idx.get(&raw) {
        return Some(r.clone());
    }
    let unders = norm(&raw);
    if let Some(r) = idx.get(&unders) {
        return Some(r.clone());
    }
    let spaced = raw.replace('_', " ");
    if let Some(r) = idx.get(&spaced) {
        return Some(r.clone());
    }

    let counts = set_of(&matrix.counts);
    let subjects = set_of(&matrix.subjects);
    let mut count_l: Vec<String> = counts.into_iter().collect();
    count_l.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for c in &count_l {
        if unders.starts_with(c) && subjects.contains(&unders[c.len()..]) {
            return Some("count".into());
        }
    }
    if pair(&unders, &set_of(&matrix.keys), &set_of(&matrix.values)) {
        return Some("quality".into());
    }

    let garments = set_of(&matrix.garment_roots);
    let blocked = set_of(&matrix.not_garment_suffix);
    for sep in ['_', '-'] {
        if let Some((head, last)) = unders.rsplit_once(sep) {
            if head.is_empty() || last.is_empty() {
                continue;
            }
            if blocked.contains(last) || !garments.contains(last) {
                continue;
            }
            return Some("outfit".into());
        }
    }

    let sizes = set_of(&matrix.sizes);
    let body_roots = set_of(&matrix.body_roots);
    let words: Vec<&str> = raw.split_whitespace().collect();
    if words.len() == 2 && sizes.contains(&norm(words[0])) && body_roots.contains(&norm(words[1])) {
        return Some("body".into());
    }
    for sep in ['_', '-'] {
        if let Some((head, last)) = unders.rsplit_once(sep) {
            if head.is_empty() || last.is_empty() {
                continue;
            }
            let first = head.split(sep).next().unwrap_or("");
            if sizes.contains(first) && body_roots.contains(last) {
                return Some("body".into());
            }
        }
    }
    let colors = set_of(&matrix.colors);
    let appear = set_of(&matrix.appearance_roots);
    if words.len() == 2 && colors.contains(&norm(words[0])) && appear.contains(&norm(words[1])) {
        return Some("identity".into());
    }
    for sep in ['_', '-'] {
        if let Some((head, last)) = unders.rsplit_once(sep) {
            if head.is_empty() || last.is_empty() {
                continue;
            }
            let first = head.split(sep).next().unwrap_or("");
            if colors.contains(&norm(first)) && appear.contains(&norm(last)) {
                return Some("identity".into());
            }
        }
    }
    let settings = set_of(&matrix.setting_roots);
    if words.len() == 2 && colors.contains(&norm(words[0])) && settings.contains(&norm(words[1])) {
        return Some("setting".into());
    }
    for sep in ['_', '-'] {
        if let Some((head, last)) = unders.rsplit_once(sep) {
            if head.is_empty() || last.is_empty() {
                continue;
            }
            let first = head.split(sep).next().unwrap_or("");
            if colors.contains(&norm(first)) && settings.contains(&norm(last)) {
                return Some("setting".into());
            }
        }
    }
    None
}

fn exact_by_role(matrix: &TagMatrix, phrase: &str) -> bool {
    let n = norm(phrase);
    matrix.by_role.values().flatten().any(|t| norm(t) == n)
}

fn tokenize_nl(s: &str) -> Vec<String> {
    s.trim()
        .to_lowercase()
        .split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(|w| w.trim_matches('\'').to_string())
        .filter(|w| !w.is_empty())
        .collect()
}

fn is_nl_negation(w: &str) -> bool {
    matches!(w, "no" | "not" | "without" | "dont" | "don't")
}

fn is_nl_article(w: &str) -> bool {
    matches!(w, "a" | "an" | "the")
}

/// Pull matrix tags out of a natural-language line. None if nothing matched
/// (caller keeps the original prose).
pub fn prompt_from_natural(request: &str, matrix: &TagMatrix) -> Option<String> {
    let mut words: Vec<String> = tokenize_nl(request);
    let mut alias_pairs: Vec<(Vec<String>, Vec<String>)> = matrix
        .aliases
        .iter()
        .map(|(k, v)| (tokenize_nl(k), tokenize_nl(v)))
        .collect();
    alias_pairs.sort_by_key(|(k, _)| std::cmp::Reverse(k.len()));
    let mut i = 0;
    let mut aliased: Vec<String> = Vec::new();
    while i < words.len() {
        let mut hit = None;
        for (from, to) in &alias_pairs {
            if from.is_empty() || i + from.len() > words.len() {
                continue;
            }
            if words[i..i + from.len()] == from[..] {
                hit = Some((from.len(), to.clone()));
                break;
            }
        }
        if let Some((n, to)) = hit {
            aliased.extend(to);
            i += n;
        } else {
            aliased.push(words[i].clone());
            i += 1;
        }
    }
    words = aliased;
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < words.len() {
        if is_nl_negation(&words[i]) {
            i += 1;
            while i < words.len() && is_nl_article(&words[i]) {
                i += 1;
            }
            if i < words.len() {
                i += 1;
            }
            continue;
        }
        let mut hit: Option<(usize, String)> = None;
        let max = 4.min(words.len() - i);
        for n in (1..=max).rev() {
            let phrase = words[i..i + n].join(" ");
            if lookup_role(matrix, &phrase).is_none() {
                continue;
            }
            let first = words[i].as_str();
            if n > 1
                && matches!(
                    first,
                    "a" | "an"
                        | "the"
                        | "in"
                        | "on"
                        | "at"
                        | "with"
                        | "and"
                        | "for"
                        | "to"
                        | "of"
                        | "her"
                        | "his"
                        | "from"
                )
                && !exact_by_role(matrix, &phrase)
            {
                continue;
            }
            hit = Some((n, phrase));
            break;
        }
        if let Some((n, phrase)) = hit {
            if !out.contains(&phrase) {
                out.push(phrase);
            }
            i += n;
        } else {
            i += 1;
        }
    }
    if out.len() < 2 {
        None
    } else {
        Some(out.join(", "))
    }
}

pub fn labels_for_tags(matrix: &TagMatrix, tags: &[String]) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for tag in tags {
        if let Some(role) = lookup_role(matrix, tag) {
            out.insert(tag.trim().to_ascii_lowercase(), role);
        }
    }
    out
}

fn edit_dist(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.len().abs_diff(b.len()) > 1 {
        return 3;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

fn spoken_vocab(matrix: &TagMatrix) -> Vec<String> {
    let mut v = Vec::new();
    v.extend(matrix.colors.iter().cloned());
    v.extend(matrix.sizes.iter().cloned());
    v.extend(matrix.garment_roots.iter().cloned());
    v.extend(matrix.body_roots.iter().cloned());
    v.extend(matrix.appearance_roots.iter().cloned());
    v.extend(matrix.setting_roots.iter().cloned());
    v.extend(matrix.subjects.iter().cloned());
    for names in matrix.by_role.values() {
        for name in names {
            v.extend(name.split_whitespace().map(str::to_string));
        }
    }
    for (k, val) in &matrix.aliases {
        v.extend(k.split_whitespace().map(str::to_string));
        v.extend(val.split_whitespace().map(str::to_string));
    }
    v.sort();
    v.dedup();
    v
}

fn fix_spoken_token(vocab: &[String], w: &str) -> String {
    let w = w.trim().to_ascii_lowercase();
    if w.is_empty() {
        return w;
    }
    if vocab.iter().any(|v| v == &w) {
        return w;
    }
    if w.len() < 4 {
        return w;
    }
    vocab
        .iter()
        .filter(|v| v.len().abs_diff(w.len()) <= 1)
        .filter(|v| edit_dist(v, &w) == 1)
        .min_by_key(|v| v.len())
        .cloned()
        .unwrap_or(w)
}

/// Map a spoken/typo phrase onto a matrix tag. None if nothing is close.
pub fn resolve_spoken_tag(matrix: &TagMatrix, raw: &str) -> Option<String> {
    let raw = raw.trim().to_ascii_lowercase().replace('_', " ");
    if raw.is_empty() {
        return None;
    }
    if lookup_role(matrix, &raw).is_some() {
        return Some(raw);
    }
    if let Some(alias) = matrix.aliases.iter().find_map(|(k, v)| {
        if k.eq_ignore_ascii_case(&raw) {
            Some(v.clone())
        } else {
            None
        }
    }) {
        return Some(alias);
    }
    let vocab = spoken_vocab(matrix);
    let fixed: Vec<String> = raw
        .split_whitespace()
        .map(|w| fix_spoken_token(&vocab, w))
        .collect();
    let phrase = fixed.join(" ");
    if lookup_role(matrix, &phrase).is_some() {
        return Some(phrase);
    }
    matrix
        .aliases
        .iter()
        .find_map(|(k, v)| k.eq_ignore_ascii_case(&phrase).then(|| v.clone()))
}

fn size_figure_parts(matrix: &TagMatrix, tag: &str) -> Option<(String, String)> {
    let raw = tag.trim().to_ascii_lowercase();
    let sizes = set_of(&matrix.sizes);
    let roots = set_of(&matrix.body_roots);
    let words: Vec<&str> = raw.split_whitespace().collect();
    if words.len() == 2 {
        let size = norm(words[0]);
        let root = norm(words[1]);
        if sizes.contains(&size) && roots.contains(&root) {
            return Some((size, root));
        }
    }
    let unders = norm(&raw);
    for sep in ['_', '-'] {
        if let Some((head, last)) = unders.rsplit_once(sep) {
            let first = head.split(sep).next().unwrap_or("");
            if sizes.contains(first) && roots.contains(last) {
                return Some((first.to_string(), last.to_string()));
            }
        }
    }
    None
}

/// One size per figure root. A size the request named wins; otherwise keep the
/// first (already lift-ranked) tag. Not a user setting — two sizes of the same
/// figure fight in CLIP.
pub fn collapse_size_variants(request: &str, tags: Vec<String>, matrix: &TagMatrix) -> Vec<String> {
    let mut named: HashMap<String, String> = HashMap::new();
    for piece in request.split([',', ';']) {
        if let Some((size, root)) = size_figure_parts(matrix, piece) {
            named.entry(root).or_insert(size);
        }
    }
    let mut named_present: HashSet<String> = HashSet::new();
    for tag in &tags {
        if let Some((size, root)) = size_figure_parts(matrix, tag) {
            if named.get(&root).is_some_and(|want| want == &size) {
                named_present.insert(root);
            }
        }
    }
    let mut seen_root: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for tag in tags {
        match size_figure_parts(matrix, &tag) {
            Some((size, root)) => {
                if named_present.contains(&root)
                    && named.get(&root).is_some_and(|want| want != &size)
                {
                    continue;
                }
                if !seen_root.insert(root) {
                    continue;
                }
                out.push(tag);
            }
            None => out.push(tag),
        }
    }
    out
}

pub fn json_url_for_tag(tag: &str) -> String {
    RAW_TMPL.replace("{tag}", tag.trim().trim_start_matches('/'))
}

fn http_client() -> Option<reqwest::Client> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .user_agent("freya-api (+https://github.com/DataKnifeAI/freya-api)")
        .build()
        .ok()
}

async fn latest_release_json_url(client: &reqwest::Client) -> Option<String> {
    #[derive(Deserialize)]
    struct Rel {
        tag_name: String,
    }
    let rel: Rel = client
        .get(RELEASES_LATEST)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .json()
        .await
        .ok()?;
    if !valid_release_tag(&rel.tag_name) {
        return None;
    }
    Some(json_url_for_tag(&rel.tag_name))
}

fn valid_release_tag(tag: &str) -> bool {
    let tag = tag.trim();
    !tag.is_empty()
        && tag.len() <= 64
        && !tag.contains('/')
        && tag
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

async fn resolve_json_url(client: &reqwest::Client, configured: &str) -> Option<String> {
    let configured = configured.trim();
    if configured.is_empty() || configured.eq_ignore_ascii_case("latest") {
        Some(
            latest_release_json_url(client)
                .await
                .unwrap_or_else(|| MAIN_DIST.to_string()),
        )
    } else {
        Some(configured.to_string())
    }
}

fn mark_attempt() {
    let now = Instant::now();
    if let Ok(mut g) = CACHE.lock() {
        if let Some(inner) = g.as_mut() {
            inner.last_attempt = now;
        } else {
            *g = Some(CacheInner {
                json_url: String::new(),
                matrix: None,
                last_attempt: now,
            });
        }
    }
}

async fn fetch_into_cache(configured: &str) -> Option<TagMatrix> {
    let Some(client) = http_client() else {
        mark_attempt();
        return None;
    };
    let Some(json_url) = resolve_json_url(&client, configured).await else {
        mark_attempt();
        return None;
    };
    let Ok(resp) = client.get(&json_url).send().await else {
        mark_attempt();
        return None;
    };
    if !resp.status().is_success() {
        mark_attempt();
        return None;
    }
    let Ok(text) = resp.text().await else {
        mark_attempt();
        return None;
    };
    let Ok(matrix) = serde_json::from_str::<TagMatrix>(&text) else {
        mark_attempt();
        return None;
    };
    if let Ok(mut g) = CACHE.lock() {
        *g = Some(CacheInner {
            json_url,
            matrix: Some(matrix.clone()),
            last_attempt: Instant::now(),
        });
    }
    Some(matrix)
}

fn cached_if_fresh(configured: &str, ttl_secs: u64) -> (Option<TagMatrix>, bool) {
    let ttl = Duration::from_secs(if ttl_secs == 0 { DEFAULT_TTL } else { ttl_secs });
    let pin = configured.trim();
    if let Ok(g) = CACHE.lock() {
        if let Some(inner) = g.as_ref() {
            let stale = inner.last_attempt.elapsed() >= ttl;
            let pin_mismatch =
                !pin.is_empty() && !pin.eq_ignore_ascii_case("latest") && pin != inner.json_url;
            if pin_mismatch {
                return (inner.matrix.clone(), true);
            }
            return (inner.matrix.clone(), stale);
        }
    }
    (None, true)
}

/// Background check for a newer GitHub release. The current request keeps the
/// cached matrix; the next request sees the new file if one landed.
pub fn schedule_refresh(configured: &str, ttl_secs: u64) {
    let (_, stale) = cached_if_fresh(configured, ttl_secs);
    if !stale {
        return;
    }
    if REFRESHING
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    let configured = configured.to_string();
    tokio::spawn(async move {
        let _ = fetch_into_cache(&configured).await;
        REFRESHING.store(false, Ordering::SeqCst);
    });
}

/// Pull and cache the tag-role matrix. Never waits on GitHub: a cold miss
/// returns None (LLM fail-open) while a background fetch fills the cache
/// for the next request.
pub async fn load_matrix(configured: &str, ttl_secs: u64) -> Option<TagMatrix> {
    let (hit, stale) = cached_if_fresh(configured, ttl_secs);
    if stale {
        schedule_refresh(configured, ttl_secs);
    }
    hit
}

/// LAST IMAGE mapping cannot fail-open on a cold replica: wait for one fetch.
pub async fn load_matrix_await(configured: &str, ttl_secs: u64) -> Option<TagMatrix> {
    if let Some(hit) = load_matrix(configured, ttl_secs).await {
        return Some(hit);
    }
    fetch_into_cache(configured).await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> TagMatrix {
        serde_json::from_str(
            r#"{
              "by_role": {
                "outfit": ["shirt", "bracer", "long sleeves"],
                "body": ["navel"],
                "count": ["1girl"],
                "camera": ["cowboy shot", "standing", "full body", "looking at viewer", "smirk"],
                "setting": ["beach", "night"],
                "act": ["kissing"]
              },
              "colors": ["red", "blonde"],
              "garment_roots": ["shirt"],
              "counts": ["1", "2", "3"],
              "subjects": ["girl", "girls"],
              "keys": ["score"],
              "values": ["9"],
              "sizes": ["large", "medium"],
              "body_roots": ["breasts"],
              "appearance_roots": ["hair", "eyes", "skin"],
              "setting_roots": ["background"],
              "aliases": {
                "smirking": "smirk",
                "looking at the viewer": "looking at viewer",
                "long sleeve": "long sleeves"
              }
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn lookup_exact_and_combinators() {
        let m = fixture();
        assert_eq!(lookup_role(&m, "bracer").as_deref(), Some("outfit"));
        assert_eq!(lookup_role(&m, "3girls").as_deref(), Some("count"));
        assert_eq!(lookup_role(&m, "red_shirt").as_deref(), Some("outfit"));
        assert_eq!(lookup_role(&m, "score_9").as_deref(), Some("quality"));
        assert_eq!(lookup_role(&m, "large breasts").as_deref(), Some("body"));
        assert_eq!(lookup_role(&m, "red hair").as_deref(), Some("identity"));
        assert_eq!(lookup_role(&m, "red_eyes").as_deref(), Some("identity"));
        assert_eq!(lookup_role(&m, "Red_Hair").as_deref(), Some("identity"));
        assert_eq!(
            lookup_role(&m, "red_background").as_deref(),
            Some("setting")
        );
        assert_eq!(lookup_role(&m, "red skin").as_deref(), Some("identity"));
        assert!(lookup_role(&m, "mystery").is_none());
    }

    #[test]
    fn latest_release_builds_raw_json_url() {
        assert_eq!(
            json_url_for_tag("v0.1.1"),
            "https://raw.githubusercontent.com/DataKnifeAI/freya-tags/v0.1.1/dist/freya-tags.json"
        );
        assert!(valid_release_tag("v0.1.1"));
        assert!(!valid_release_tag("../etc"));
        assert!(!valid_release_tag("v1/foo"));
    }

    #[test]
    fn collapse_keeps_one_size_per_figure() {
        let m = fixture();
        let tags = vec![
            "medium breasts".into(),
            "large breasts".into(),
            "navel".into(),
        ];
        let first = collapse_size_variants("nude, 1girl", tags.clone(), &m);
        assert_eq!(
            first,
            vec!["medium breasts".to_string(), "navel".to_string()]
        );
        let named = collapse_size_variants("nude, large breasts, 1girl", tags, &m);
        assert_eq!(
            named,
            vec!["large breasts".to_string(), "navel".to_string()]
        );
        let missing_named = collapse_size_variants(
            "nude, large breasts",
            vec!["medium breasts".into(), "navel".into()],
            &m,
        );
        assert_eq!(
            missing_named,
            vec!["medium breasts".to_string(), "navel".to_string()]
        );
    }

    #[test]
    fn natural_line_becomes_matrix_tags_not_prose() {
        let m = fixture();
        let line = "Draw her standing on a beach at night in long sleeves, kissing, with blonde hair, smirking and looking at the viewer, full body";
        let got = prompt_from_natural(line, &m).expect("extracted tags");
        let lower = got.to_ascii_lowercase();
        assert!(!lower.contains("draw her"), "{got}");
        for want in [
            "standing",
            "beach",
            "night",
            "long sleeves",
            "kissing",
            "blonde hair",
            "smirk",
            "looking at viewer",
            "full body",
        ] {
            assert!(lower.contains(want), "missing {want} in {got}");
        }
        assert!(
            prompt_from_natural("just standing around maybe", &m).is_none(),
            "one incidental camera word must not replace the line"
        );
        let negated = prompt_from_natural(
            "standing on a beach at night without a hat, kissing, looking at the viewer",
            &m,
        )
        .expect("kept the asked tags");
        let n = negated.to_ascii_lowercase();
        assert!(!n.contains("hat"), "{negated}");
        assert!(n.contains("beach") && n.contains("kissing"), "{negated}");
        let cafe = prompt_from_natural("café beach night kissing standing", &m)
            .expect("unicode letters stay one token");
        assert!(cafe.to_ascii_lowercase().contains("beach"), "{cafe}");
    }

    #[test]
    fn spoken_typos_map_onto_matrix_tags() {
        let m = fixture();
        assert_eq!(
            resolve_spoken_tag(&m, "blond hair").as_deref(),
            Some("blonde hair")
        );
        assert_eq!(
            resolve_spoken_tag(&m, "long sleeve").as_deref(),
            Some("long sleeves")
        );
        assert_eq!(resolve_spoken_tag(&m, "beech").as_deref(), Some("beach"));
        assert_eq!(resolve_spoken_tag(&m, "smirking").as_deref(), Some("smirk"));
        assert!(resolve_spoken_tag(&m, "nipples").is_none());
    }
}
