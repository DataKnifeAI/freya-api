//! LLM pass: spoken English (typos OK) → matrix tags. Fail open.
//! Not a catalog and not a pixel tagger. Filter every LLM tag through
//! `resolve_spoken_tag` and the user line so invented anatomy is dropped.

use crate::openrouter::OpenRouterClient;
use crate::tag_roles::{resolve_spoken_tag, TagMatrix};
use serde_json::Value;
use std::time::Duration;

pub fn nl_map_system() -> &'static str {
    "Map one English image request to Danbooru-style tags. Typos are OK — correct spelling. Reply with JSON only: {\"tags\":[\"tag\",...]}. Use short tags (blonde hair, long sleeves, looking at viewer). Do not invent people, clothes, or anatomy the request did not name. Do not write a sentence."
}

pub fn nl_map_user(request: &str, exact: Option<&str>) -> String {
    match exact.map(str::trim).filter(|s| !s.is_empty()) {
        Some(hits) => format!("Request: {}\nKnown hits: {}", request.trim(), hits),
        None => format!("Request: {}", request.trim()),
    }
}

pub fn parse_nl_map_tags(raw: &str) -> Vec<String> {
    let s = raw.trim();
    let start = match s.find('{') {
        Some(i) => i,
        None => return Vec::new(),
    };
    let end = match s.rfind('}') {
        Some(i) if i >= start => i,
        _ => return Vec::new(),
    };
    let Ok(v) = serde_json::from_str::<Value>(&s[start..=end]) else {
        return Vec::new();
    };
    let Some(tags) = v.get("tags").and_then(|t| t.as_array()) else {
        return Vec::new();
    };
    tags.iter()
        .filter_map(|t| t.as_str())
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect()
}

fn already_has(out: &[String], tag: &str) -> bool {
    out.iter().any(|x| x.eq_ignore_ascii_case(tag))
}

fn request_supports_tag(request: &str, tag: &str) -> bool {
    let req: Vec<String> = request
        .to_ascii_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .filter(|w| w.len() >= 3)
        .map(str::to_string)
        .collect();
    if req.is_empty() {
        return false;
    }
    tag.to_ascii_lowercase()
        .split_whitespace()
        .all(|tw| req.iter().any(|rw| rw == tw || edit_close(rw, tw)))
}

fn edit_close(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if a.len() < 4 || b.len() < 4 {
        return false;
    }
    if a.len().abs_diff(b.len()) > 1 {
        return false;
    }
    let (x, y) = (a.as_bytes(), b.as_bytes());
    if x.len() == y.len() {
        return x.iter().zip(y).filter(|(p, q)| p != q).count() == 1;
    }
    let (shorter, longer) = if x.len() < y.len() { (x, y) } else { (y, x) };
    let mut i = 0;
    let mut j = 0;
    let mut skipped = false;
    while i < shorter.len() && j < longer.len() {
        if shorter[i] == longer[j] {
            i += 1;
            j += 1;
            continue;
        }
        if skipped {
            return false;
        }
        skipped = true;
        j += 1;
    }
    true
}

pub fn merge_nl_map(
    request: &str,
    exact: Option<&str>,
    llm_tags: &[String],
    matrix: &TagMatrix,
) -> Option<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(exact) = exact {
        for t in exact.split(',') {
            let t = t.trim();
            if t.is_empty() || already_has(&out, t) {
                continue;
            }
            out.push(t.to_string());
        }
    }
    for raw in llm_tags {
        let Some(tag) = resolve_spoken_tag(matrix, raw) else {
            continue;
        };
        if !request_supports_tag(request, &tag) && !request_supports_tag(request, raw) {
            continue;
        }
        if already_has(&out, &tag) {
            continue;
        }
        out.push(tag);
    }
    if out.len() < 2 {
        None
    } else {
        Some(out.join(", "))
    }
}

/// LLM + spoken fuzzy. Timeout or bad JSON keeps `exact`.
/// Matrix miss still runs the LLM so LAST IMAGE is not the chat sentence.
pub async fn map_natural(
    or: &OpenRouterClient,
    router_model: &str,
    request: &str,
    exact: Option<&str>,
    matrix: Option<&TagMatrix>,
) -> Option<String> {
    let model = crate::router::resolve_router_model(router_model);
    let user = nl_map_user(request, exact);
    let fut = or.chat(nl_map_system(), &user, Some(model.as_str()));
    let llm = match tokio::time::timeout(Duration::from_secs(8), fut).await {
        Ok(Ok(text)) => parse_nl_map_tags(&text),
        _ => Vec::new(),
    };
    if let Some(matrix) = matrix {
        merge_nl_map(request, exact, &llm, matrix).or_else(|| exact.map(str::to_string))
    } else {
        merge_llm_only(request, exact, &llm).or_else(|| exact.map(str::to_string))
    }
}

pub fn merge_llm_only(request: &str, exact: Option<&str>, llm_tags: &[String]) -> Option<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(exact) = exact {
        for t in exact.split(',') {
            let t = t.trim();
            if t.is_empty() || already_has(&out, t) {
                continue;
            }
            out.push(t.to_string());
        }
    }
    for raw in llm_tags {
        let tag = raw.trim().to_ascii_lowercase().replace('_', " ");
        if tag.is_empty() {
            continue;
        }
        if !request_supports_tag(request, &tag) && !request_supports_tag(request, raw) {
            continue;
        }
        if already_has(&out, &tag) {
            continue;
        }
        out.push(tag);
    }
    if out.len() < 2 {
        None
    } else {
        Some(out.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> TagMatrix {
        serde_json::from_str(
            r#"{
              "by_role": {
                "outfit": ["long sleeves"],
                "camera": ["standing", "full body", "looking at viewer", "smirk"],
                "setting": ["beach", "night"],
                "act": ["kissing"]
              },
              "colors": ["blonde"],
              "appearance_roots": ["hair"],
              "aliases": { "smirking": "smirk", "long sleeve": "long sleeves" }
            }"#,
        )
        .unwrap()
    }

    #[test]
    fn parse_reads_json_tags() {
        let got = parse_nl_map_tags("here {\"tags\":[\"beach\",\"blond hair\"]} thanks");
        assert_eq!(got, vec!["beach", "blond hair"]);
    }

    #[test]
    fn merge_corrects_typos_and_drops_invented_anatomy() {
        let m = fixture();
        let request =
            "Draw her standing on a beech at night in long sleeve, kissing, with blond hair";
        let exact = "standing, kissing";
        let llm = [
            "beech".into(),
            "night".into(),
            "long sleeve".into(),
            "blond hair".into(),
            "nipples".into(),
        ];
        let got = merge_nl_map(request, Some(exact), &llm, &m).expect("mapped");
        let lower = got.to_ascii_lowercase();
        assert!(lower.contains("beach"), "{got}");
        assert!(lower.contains("night"), "{got}");
        assert!(lower.contains("long sleeves"), "{got}");
        assert!(lower.contains("blonde hair"), "{got}");
        assert!(lower.contains("kissing"), "{got}");
        assert!(!lower.contains("nipples"), "{got}");
    }

    #[test]
    fn edit_close_is_one_edit_not_shared_prefix() {
        assert!(edit_close("blond", "blonde"));
        assert!(edit_close("beech", "beach"));
        assert!(!edit_close("night", "nice"));
        assert!(!edit_close("beach", "bean"));
        assert!(!edit_close("nite", "night"));
    }

    #[test]
    fn merge_llm_only_stamps_without_a_matrix() {
        let request =
            "Draw her standing on a beach at night in long sleeves, kissing, with blonde hair";
        let llm = [
            "standing".into(),
            "beach".into(),
            "night".into(),
            "kissing".into(),
            "blonde hair".into(),
            "nipples".into(),
        ];
        let got = merge_llm_only(request, None, &llm).expect("mapped");
        let lower = got.to_ascii_lowercase();
        assert!(
            lower.contains("beach") && lower.contains("kissing"),
            "{got}"
        );
        assert!(!lower.contains("nipples"), "{got}");
        assert!(!lower.contains("draw her"), "{got}");
    }
}
