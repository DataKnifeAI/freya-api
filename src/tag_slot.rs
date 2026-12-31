//! Request-conditional keep/drop of ranked community tags.
//!
//! Lift ranking cannot tell outfit from body when matching adult posts *are*
//! lingerie-tagged. This is a small LLM slot pass on the already-ranked list,
//! not a trained tagger and not a growing wardrobe catalog. Fail open.

use crate::civitai::prompt_looks_adult;
use crate::draft::{
    extra_is_appearance, extra_is_composition, extra_is_identity, looks_like_wardrobe_token,
    phrase_present, scene_drops_outfit_tags,
};
use crate::openrouter::OpenRouterClient;
use serde_json::Value;
use std::collections::HashMap;
use std::time::Duration;

pub fn request_needs_slot_pass(request: &str) -> bool {
    !request.trim().is_empty()
}

pub fn slot_pass_system() -> &'static str {
    "You label Danbooru-style prompt tags for one user request. Reply with JSON only: {\"slots\": {\"<tag>\": \"outfit\"|\"body\"|\"camera\"|\"setting\"|\"identity\"|\"drop\"}}. Outfit is clothing or underwear. Body is anatomy. Camera is framing, pose, or count. Setting is place or time. Identity is character marks, not clothes. Use drop only when a tag clearly fights this request and is not one of those slots. Only classify tags from the user list. Do not invent tags."
}

pub fn slot_pass_user(request: &str, tags: &[String]) -> String {
    format!("Request: {}\nTags: {}", request.trim(), tags.join(", "))
}

pub fn parse_slot_labels(raw: &str) -> Option<HashMap<String, String>> {
    let v = extract_json_object(raw)?;
    let slots = v.get("slots")?.as_object()?;
    let mut out = HashMap::new();
    for (k, val) in slots {
        let Some(label) = val.as_str() else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        if key.is_empty() {
            continue;
        }
        out.insert(key, label.trim().to_ascii_lowercase());
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn extract_json_object(raw: &str) -> Option<Value> {
    let s = raw.trim();
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    if end < start {
        return None;
    }
    serde_json::from_str(&s[start..=end]).ok()
}

pub fn apply_slot_labels(
    request: &str,
    tags: &[String],
    labels: &HashMap<String, String>,
) -> Vec<String> {
    apply_slot_labels_for(request, tags, labels, true)
}

pub fn apply_slot_labels_for(
    request: &str,
    tags: &[String],
    labels: &HashMap<String, String>,
    covering_pin: bool,
) -> Vec<String> {
    let kept: Vec<String> = tags
        .iter()
        .filter(|tag| keep_community_tag(request, tag, labels, covering_pin))
        .cloned()
        .collect();
    if kept.is_empty() && !tags.is_empty() {
        if covering_pin {
            tags.to_vec()
        } else {
            Vec::new()
        }
    } else {
        kept
    }
}

fn keep_community_tag(
    request: &str,
    tag: &str,
    labels: &HashMap<String, String>,
    covering_pin: bool,
) -> bool {
    let t = tag.trim();
    if t.is_empty() {
        return false;
    }
    if phrase_present(request, t) {
        return true;
    }
    if extra_is_composition(t) || extra_is_appearance(t) {
        return true;
    }
    if extra_is_identity(t) {
        return covering_pin;
    }
    let label = labels
        .get(&t.to_ascii_lowercase())
        .map(String::as_str)
        .unwrap_or("");
    match label {
        "drop" => false,
        "count" | "camera" | "setting" => true,
        "act" => prompt_looks_adult(request) || !prompt_looks_adult(t),
        "outfit" => !(scene_drops_outfit_tags(request) || looks_like_wardrobe_token(request)),
        "body" => prompt_looks_adult(request) || scene_drops_outfit_tags(request),
        "identity" => covering_pin,
        _ => true,
    }
}

/// Ranked tags in, possibly filtered tags out. Errors, timeout, or bad JSON
/// keep the ranked list (lift + MARK merge still run).
pub async fn filter_ranked_tags(
    or: &OpenRouterClient,
    router_model: &str,
    request: &str,
    tags: Vec<String>,
    covering_pin: bool,
    tags_url: &str,
    tags_ttl_secs: u64,
) -> Vec<String> {
    if !request_needs_slot_pass(request) || tags.is_empty() {
        crate::tag_roles::schedule_refresh(tags_url, tags_ttl_secs);
        return tags;
    }
    let matrix = crate::tag_roles::load_matrix(tags_url, tags_ttl_secs).await;
    let mut labels = matrix
        .as_ref()
        .map(|m| crate::tag_roles::labels_for_tags(m, &tags))
        .unwrap_or_default();
    let finish = |kept: Vec<String>| match matrix.as_ref() {
        Some(m) => crate::tag_roles::collapse_size_variants(request, kept, m),
        None => kept,
    };
    let unknown: Vec<String> = tags
        .iter()
        .filter(|t| !labels.contains_key(&t.trim().to_ascii_lowercase()))
        .cloned()
        .collect();
    if unknown.is_empty() {
        crate::tag_roles::schedule_refresh(tags_url, tags_ttl_secs);
        return finish(apply_slot_labels_for(request, &tags, &labels, covering_pin));
    }
    let model = crate::router::resolve_router_model(router_model);
    let user = slot_pass_user(request, &unknown);
    let fut = or.chat(slot_pass_system(), &user, Some(model.as_str()));
    let out = match tokio::time::timeout(Duration::from_secs(8), fut).await {
        Ok(Ok(text)) => {
            if let Some(extra) = parse_slot_labels(&text) {
                labels.extend(extra);
            }
            finish(apply_slot_labels_for(request, &tags, &labels, covering_pin))
        }
        _ => finish(tags),
    };
    crate::tag_roles::schedule_refresh(tags_url, tags_ttl_secs);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_ascii_lowercase(), v.to_ascii_lowercase()))
            .collect()
    }

    #[test]
    fn any_nonempty_request_needs_a_slot_pass() {
        assert!(request_needs_slot_pass(
            "another one, nude, 1girl, solo, looking at viewer"
        ));
        assert!(request_needs_slot_pass(
            "her standing on a balcony, looking at viewer, 1girl, solo, full body, smiling"
        ));
        assert!(!request_needs_slot_pass("   "));
    }

    #[test]
    fn parse_slot_labels_reads_json_inside_prose() {
        let raw = "sure\n{\"slots\": {\"lingerie\": \"outfit\", \"navel\": \"body\"}}\n";
        let got = parse_slot_labels(raw).expect("json");
        assert_eq!(got.get("lingerie").map(String::as_str), Some("outfit"));
        assert_eq!(got.get("navel").map(String::as_str), Some("body"));
        assert!(parse_slot_labels("not json").is_none());
        assert!(parse_slot_labels("{}").is_none());
    }

    #[test]
    fn apply_slot_labels_drops_outfit_keeps_body_camera_identity() {
        let tags = vec![
            "lingerie".into(),
            "see-through".into(),
            "underwear".into(),
            "navel".into(),
            "cowboy shot".into(),
            "cyclops".into(),
            "long hair".into(),
        ];
        let map = labels(&[
            ("lingerie", "outfit"),
            ("see-through", "outfit"),
            ("underwear", "outfit"),
            ("navel", "body"),
            ("cowboy shot", "camera"),
            ("cyclops", "identity"),
            ("long hair", "identity"),
        ]);
        let out = apply_slot_labels("nude, 1girl, solo, looking at viewer", &tags, &map);
        let lower = out.join(", ").to_ascii_lowercase();
        assert!(lower.contains("navel"), "{out:?}");
        assert!(lower.contains("cowboy shot"), "{out:?}");
        assert!(lower.contains("cyclops"), "{out:?}");
        assert!(lower.contains("long hair"), "{out:?}");
        assert!(!lower.contains("lingerie"), "{out:?}");
        assert!(!lower.contains("see-through"), "{out:?}");
        assert!(!lower.contains("underwear"), "{out:?}");
    }

    #[test]
    fn apply_slot_labels_keeps_a_garment_the_request_named() {
        let tags = vec!["lingerie".into(), "see-through".into(), "navel".into()];
        let map = labels(&[
            ("lingerie", "outfit"),
            ("see-through", "outfit"),
            ("navel", "body"),
        ]);
        let out = apply_slot_labels("nude, lingerie, 1girl, solo", &tags, &map);
        let lower = out.join(", ").to_ascii_lowercase();
        assert!(lower.contains("lingerie"), "{out:?}");
        assert!(lower.contains("navel"), "{out:?}");
        assert!(!lower.contains("see-through"), "{out:?}");
    }

    #[test]
    fn apply_slot_labels_keeps_unlabeled_and_fails_open_if_everything_would_drop() {
        let tags = vec!["navel".into(), "mystery".into()];
        let empty = labels(&[]);
        let kept = apply_slot_labels("nude, 1girl", &tags, &empty);
        assert_eq!(kept, tags);
        let all_outfit = labels(&[("navel", "outfit"), ("mystery", "outfit")]);
        let out = apply_slot_labels("nude, 1girl", &tags, &all_outfit);
        assert_eq!(out, tags, "empty keep fails open");
    }

    #[test]
    fn apply_slot_labels_ignores_outfit_label_on_camera() {
        let tags = vec!["cowboy shot".into(), "lingerie".into()];
        let map = labels(&[("cowboy shot", "outfit"), ("lingerie", "outfit")]);
        let out = apply_slot_labels("nude, 1girl", &tags, &map);
        let lower = out.join(", ").to_ascii_lowercase();
        assert!(lower.contains("cowboy shot"), "{out:?}");
        assert!(!lower.contains("lingerie"), "{out:?}");
    }

    #[test]
    fn apply_slot_labels_sfw_ask_drops_body_keeps_default_outfit() {
        let tags = vec![
            "navel".into(),
            "leotard".into(),
            "cowboy shot".into(),
            "cyclops".into(),
        ];
        let map = labels(&[
            ("navel", "body"),
            ("leotard", "outfit"),
            ("cowboy shot", "camera"),
            ("cyclops", "identity"),
        ]);
        let out = apply_slot_labels(
            "her standing on a balcony, looking at viewer, 1girl, solo, smiling",
            &tags,
            &map,
        );
        let lower = out.join(", ").to_ascii_lowercase();
        assert!(lower.contains("leotard"), "{out:?}");
        assert!(lower.contains("cowboy shot"), "{out:?}");
        assert!(lower.contains("cyclops"), "{out:?}");
        assert!(!lower.contains("navel"), "{out:?}");
    }

    #[test]
    fn apply_slot_labels_named_garment_drops_other_outfit() {
        let tags = vec!["dress".into(), "leotard".into(), "navel".into()];
        let map = labels(&[
            ("dress", "outfit"),
            ("leotard", "outfit"),
            ("navel", "body"),
        ]);
        let out = apply_slot_labels("examplechar in a dress, 1girl, solo", &tags, &map);
        let lower = out.join(", ").to_ascii_lowercase();
        assert!(lower.contains("dress"), "{out:?}");
        assert!(!lower.contains("leotard"), "{out:?}");
        assert!(!lower.contains("navel"), "{out:?}");
    }

    #[test]
    fn apply_slot_labels_no_character_drops_unmentioned_identity() {
        let tags = vec![
            "examplechar".into(),
            "cyclops".into(),
            "cowboy shot".into(),
            "navel".into(),
        ];
        let map = labels(&[
            ("examplechar", "identity"),
            ("cyclops", "identity"),
            ("cowboy shot", "camera"),
            ("navel", "body"),
        ]);
        let out = apply_slot_labels_for(
            "a person standing on a balcony, smiling, full body",
            &tags,
            &map,
            false,
        );
        let lower = out.join(", ").to_ascii_lowercase();
        assert!(lower.contains("cowboy shot"), "{out:?}");
        assert!(!lower.contains("examplechar"), "{out:?}");
        assert!(!lower.contains("cyclops"), "{out:?}");
        assert!(!lower.contains("navel"), "{out:?}");
        let only_id = apply_slot_labels_for(
            "a person standing on a balcony, smiling, full body",
            &["examplechar".into(), "cyclops".into()],
            &labels(&[("examplechar", "identity"), ("cyclops", "identity")]),
            false,
        );
        assert!(only_id.is_empty(), "{only_id:?}");
    }

    #[test]
    fn apply_slot_labels_sfw_keeps_kiss_drops_adult_act() {
        let tags = vec!["kissing".into(), "sex".into(), "cowboy shot".into()];
        let map = labels(&[
            ("kissing", "act"),
            ("sex", "act"),
            ("cowboy shot", "camera"),
        ]);
        let sfw = apply_slot_labels("standing, looking at viewer, 1girl, solo", &tags, &map);
        let s = sfw.join(", ").to_ascii_lowercase();
        assert!(s.contains("kissing"), "{sfw:?}");
        assert!(s.contains("cowboy shot"), "{sfw:?}");
        assert!(!s.contains("sex"), "{sfw:?}");
        let adult = apply_slot_labels("nude, 1girl, solo", &tags, &map);
        let a = adult.join(", ").to_ascii_lowercase();
        assert!(a.contains("kissing"), "{adult:?}");
        assert!(a.contains("sex"), "{adult:?}");
    }
}
