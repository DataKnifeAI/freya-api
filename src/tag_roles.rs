//! Cached Freya tag-role matrix (`freya-tags` JSON). Not a copy of the catalog.
//! Fetch fails open; lookup is exact + combinators.

use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::Duration;

const DEFAULT_URL: &str =
    "https://raw.githubusercontent.com/DataKnifeAI/freya-tags/v0.1.1/dist/freya-tags.json";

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
}

static CACHE: Mutex<Option<(String, TagMatrix)>> = Mutex::new(None);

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
    None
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

pub async fn load_matrix(url: &str) -> Option<TagMatrix> {
    let url = if url.trim().is_empty() {
        DEFAULT_URL.to_string()
    } else {
        url.trim().to_string()
    };
    if let Ok(g) = CACHE.lock() {
        if let Some((cached_url, m)) = g.as_ref() {
            if cached_url == &url {
                return Some(m.clone());
            }
        }
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .ok()?;
    let resp = client.get(&url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let text = resp.text().await.ok()?;
    let matrix: TagMatrix = serde_json::from_str(&text).ok()?;
    if let Ok(mut g) = CACHE.lock() {
        *g = Some((url, matrix.clone()));
    }
    Some(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> TagMatrix {
        serde_json::from_str(
            r#"{
              "by_role": {
                "outfit": ["shirt", "bracer"],
                "body": ["navel"],
                "count": ["1girl"],
                "camera": ["cowboy shot"]
              },
              "colors": ["red"],
              "garment_roots": ["shirt"],
              "counts": ["1", "2", "3"],
              "subjects": ["girl", "girls"],
              "keys": ["score"],
              "values": ["9"],
              "sizes": ["large"],
              "body_roots": ["breasts"]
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
        assert!(lookup_role(&m, "mystery").is_none());
    }
}
