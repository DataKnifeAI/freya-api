//! Session checkpoint lock: first pin may set the worker base; later pins must not.

use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointAdviceKind {
    Keep,
    SuggestShared,
    SuggestSwitch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointAdvice {
    pub kind: CheckpointAdviceKind,
    pub set_base: bool,
    pub switch_family: Option<String>,
}

#[derive(Debug, Clone)]
pub struct PinFamily {
    pub name: String,
    pub base_model: Option<String>,
    pub kind: Option<String>,
}

pub fn pin_should_select_base(existing_pin_count: usize) -> bool {
    existing_pin_count == 0
}

pub fn asks_to_switch_base(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    m.contains("switch to")
        || m.contains("switch base")
        || m.contains("set active")
        || m.contains("use checkpoint")
        || m.contains("change checkpoint")
        || m.contains("change the base")
        || m.contains("change base")
        || m.contains("set the base")
        || m.contains("set base")
        || m.contains("load checkpoint")
        || (m.contains("checkpoint") && (m.contains("load ") || m.contains("use ")))
}

pub fn allow_set_base_model(
    existing_pin_count: usize,
    pin_lora_in_turn: bool,
    message: &str,
) -> bool {
    if asks_to_switch_base(message) {
        return true;
    }
    if pin_lora_in_turn {
        return existing_pin_count == 0;
    }
    true
}

pub fn dropped_follow_up_set_base_note() -> &'static str {
    "Kept the locked session checkpoint. Follow-up pins do not switch the worker."
}

fn pin_headline(name: &str) -> String {
    name.split(['(', '~', '|', '・'])
        .next()
        .unwrap_or(name)
        .trim()
        .trim_end_matches(['-', '–', '—', ' '])
        .to_string()
}

fn is_style_pin(pin: &PinFamily) -> bool {
    let kind = pin.kind.as_deref().unwrap_or("").to_ascii_lowercase();
    let name = pin.name.to_ascii_lowercase();
    kind.contains("style") || kind.contains("landscape") || name.contains("style")
}

fn prompt_mentions(prompt: &str, pin: &PinFamily) -> bool {
    let p = prompt.to_ascii_lowercase();
    let key = pin_headline(&pin.name).to_ascii_lowercase();
    if key.len() < 3 || !p.contains(&key) {
        return false;
    }
    let no = format!("no {key}");
    let not = format!("not {key}");
    !(p.contains(&no) || p.contains(&not))
}

pub fn checkpoint_advice(
    pins: &[PinFamily],
    active_family: &str,
    prompt: &str,
) -> CheckpointAdvice {
    let list: Vec<&PinFamily> = pins.iter().filter(|pin| !is_style_pin(pin)).collect();
    let mentioned: Vec<&PinFamily> = list
        .iter()
        .copied()
        .filter(|pin| prompt_mentions(prompt, pin))
        .collect();
    let subjects = if mentioned.is_empty() {
        list
    } else {
        mentioned
    };
    let mismatched: Vec<&PinFamily> = subjects
        .iter()
        .copied()
        .filter(|pin| {
            pin.base_model.as_deref().is_some_and(|family| {
                !active_family.trim().is_empty()
                    && !crate::base_models::bases_compatible(family, active_family)
            })
        })
        .collect();
    let matching_len = subjects.len().saturating_sub(mismatched.len());
    if !mismatched.is_empty() && matching_len > 0 {
        return CheckpointAdvice {
            kind: CheckpointAdviceKind::SuggestShared,
            set_base: false,
            switch_family: None,
        };
    }
    if !mismatched.is_empty() {
        return CheckpointAdvice {
            kind: CheckpointAdviceKind::SuggestSwitch,
            set_base: false,
            switch_family: mismatched[0].base_model.clone(),
        };
    }
    CheckpointAdvice {
        kind: CheckpointAdviceKind::Keep,
        set_base: false,
        switch_family: None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenerateFailKind {
    ClipMissing,
    InvalidLora,
    LoraArch,
    Other,
}

pub fn classify_generate_error(msg: &str) -> GenerateFailKind {
    let m = msg.to_ascii_lowercase();
    if m.contains("cliptextmodel")
        || (m.contains("text_encoder") && m.contains("from_single_file"))
        || m.contains("\"code\":\"clip_missing\"")
        || m.contains("code\": \"clip_missing\"")
    {
        return GenerateFailKind::ClipMissing;
    }
    if (m.contains("target modules") && m.contains("not found"))
        || m.contains("\"code\":\"lora_arch\"")
        || m.contains("code\": \"lora_arch\"")
    {
        return GenerateFailKind::LoraArch;
    }
    if m.contains("invalid lora checkpoint")
        || m.contains("\"code\":\"invalid_lora\"")
        || m.contains("code\": \"invalid_lora\"")
    {
        return GenerateFailKind::InvalidLora;
    }
    GenerateFailKind::Other
}

pub fn generate_fail_summary(kind: GenerateFailKind) -> &'static str {
    match kind {
        GenerateFailKind::ClipMissing => {
            "Lock held. This checkpoint is missing CLIP text-encoder weights — not a pin miss. I will not retry this file."
        }
        GenerateFailKind::InvalidLora => {
            "This LoRA does not mix on the locked checkpoint. Keep the lock, or suggest a shared base — I will not retry this mix."
        }
        GenerateFailKind::LoraArch => {
            "This LoRA's layers are not in the loaded base. Stay on the LoRA family, or keep the checkpoint and pin a matching LoRA."
        }
        GenerateFailKind::Other => "I couldn't finish that generation.",
    }
}

fn pin_family_label(pin: &PinFamily) -> Option<String> {
    pin.base_model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn choice(id: &str, label: String) -> Value {
    json!({ "id": id, "label": label, "value": label })
}

fn indefinite_article(word: &str) -> &'static str {
    match word.chars().next() {
        Some('a' | 'e' | 'i' | 'o' | 'u' | 'A' | 'E' | 'I' | 'O' | 'U') => "an",
        _ => "a",
    }
}

pub fn generate_fail_recover_question(
    kind: GenerateFailKind,
    pins: &[PinFamily],
    active_family: &str,
) -> Option<Value> {
    if kind == GenerateFailKind::Other {
        return None;
    }
    let active = active_family.trim();
    let active_label = if active.is_empty() {
        "the locked checkpoint"
    } else {
        active
    };
    let pin_family = pins.iter().find_map(pin_family_label);
    let mismatch = pins.iter().find_map(|pin| {
        let family = pin_family_label(pin)?;
        if active.is_empty() {
            return Some(family);
        }
        if crate::base_models::bases_compatible(&family, active) {
            None
        } else {
            Some(family)
        }
    });
    let (text, choices) = match kind {
        GenerateFailKind::ClipMissing => {
            let family = pin_family.as_deref().unwrap_or(active_label);
            (
                format!(
                    "Lock held on {active_label}. This checkpoint file is missing CLIP text-encoder weights — not a pin miss. Switch inside the family, or leave the family. Do not retry this file."
                ),
                vec![
                    choice(
                        "switch-family",
                        format!(
                            "Switch to {} {family} checkpoint that loads",
                            indefinite_article(family)
                        ),
                    ),
                    choice(
                        "switch-loads",
                        "Switch to a checkpoint that loads".into(),
                    ),
                    choice("keep", format!("Keep {active_label}")),
                ],
            )
        }
        GenerateFailKind::InvalidLora => {
            let other = mismatch.as_deref().unwrap_or("the other family");
            (
                format!(
                    "This LoRA does not mix on {active_label}. Keep the lock, suggest a shared checkpoint, or switch if the other subject is alone."
                ),
                vec![
                    choice("keep", format!("Keep {active_label}")),
                    choice(
                        "suggest-shared",
                        "Suggest a shared checkpoint".into(),
                    ),
                    choice(
                        "switch-alone",
                        format!("Switch to {other} (subject alone)"),
                    ),
                ],
            )
        }
        GenerateFailKind::LoraArch => {
            let family = mismatch
                .as_deref()
                .or(pin_family.as_deref())
                .unwrap_or("the LoRA family");
            (
                format!(
                    "Pinned LoRA layers are not in {active_label}. Stay on the LoRA family, or keep this checkpoint and pin a matching LoRA."
                ),
                vec![
                    choice("switch-family", format!("Switch to {family}")),
                    choice(
                        "keep-pin",
                        format!("Keep {active_label} and pin a matching LoRA"),
                    ),
                ],
            )
        }
        GenerateFailKind::Other => return None,
    };
    Some(json!({
        "id": "checkpoint",
        "topic": "checkpoint",
        "text": text,
        "allowCustom": true,
        "kind": "interview",
        "choices": choices,
    }))
}

/// Classified generate 500s beat confirm-clearing so Generate cannot retry
/// the same file. Pin-conflict stays as a second question when present.
pub fn classified_fail_questions(
    kind: Option<GenerateFailKind>,
    pins: &[PinFamily],
    active_family: &str,
    conflict: Option<Value>,
) -> Option<Vec<Value>> {
    let kind = kind?;
    let mut qs: Vec<Value> = generate_fail_recover_question(kind, pins, active_family)
        .into_iter()
        .collect();
    if qs.is_empty() {
        return None;
    }
    if let Some(question) = conflict {
        qs.push(question);
    }
    Some(qs)
}

pub fn apply_generate_fail_recover(
    draft: &mut crate::draft::GenerateDraft,
    kind: GenerateFailKind,
) {
    if kind == GenerateFailKind::Other {
        return;
    }
    if !draft
        .interview
        .pending
        .iter()
        .any(|t| t.eq_ignore_ascii_case("checkpoint"))
    {
        draft.interview.pending.push("checkpoint".into());
    }
    draft.status = "interviewing".into();
}

pub fn checkpoint_lock_note(pins: &[PinFamily], active_family: &str, prompt: &str) -> String {
    let advice = checkpoint_advice(pins, active_family, prompt);
    let mut note = String::from(
        "Session checkpoint lock: the first pin set the worker. Follow-up pins do not set_base_model unless they asked to switch.",
    );
    match advice.kind {
        CheckpointAdviceKind::SuggestShared => note.push_str(
            " Mix: suggest a shared checkpoint (questions topic checkpoint). Do not auto-flip.",
        ),
        CheckpointAdviceKind::SuggestSwitch => {
            let family = advice
                .switch_family
                .as_deref()
                .unwrap_or("the matching base");
            note.push_str(&format!(
                " Subject is alone on a mismatched pin. Suggest switch to {family}. Do not auto-flip."
            ));
        }
        CheckpointAdviceKind::Keep => {
            note.push_str(" Keep the locked base.");
        }
    }
    note
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runner() -> PinFamily {
        PinFamily {
            name: "example runner (テストランナー) ~ Example Series | Illustrious".into(),
            base_model: Some("Illustrious".into()),
            kind: Some("character".into()),
        }
    }

    fn mechanic() -> PinFamily {
        PinFamily {
            name: "example mechanic".into(),
            base_model: Some("Krea 2".into()),
            kind: Some("character".into()),
        }
    }

    #[test]
    fn first_pin_may_select_base() {
        assert!(pin_should_select_base(0));
    }

    #[test]
    fn follow_up_pin_does_not_select_base() {
        assert!(!pin_should_select_base(1));
        assert!(!pin_should_select_base(2));
    }

    #[test]
    fn switch_chip_is_an_explicit_base_change() {
        assert!(asks_to_switch_base(
            "Switch to Krea 2 for example mechanic alone"
        ));
        assert!(asks_to_switch_base("load the pony checkpoint"));
        assert!(asks_to_switch_base("change the base to Illustrious"));
        assert!(!asks_to_switch_base("pin the installed example mechanic"));
    }

    #[test]
    fn follow_up_pin_with_explicit_checkpoint_phrase_still_switches() {
        assert!(allow_set_base_model(
            1,
            true,
            "pin example mechanic and load the pony checkpoint"
        ));
        assert!(allow_set_base_model(
            1,
            true,
            "pin example mechanic, change the base to Illustrious"
        ));
    }

    #[test]
    fn follow_up_pin_drops_set_base_unless_they_asked() {
        assert!(!allow_set_base_model(
            1,
            true,
            "pin the installed example mechanic"
        ));
        assert!(allow_set_base_model(
            1,
            false,
            "Switch to Krea 2 for example mechanic alone"
        ));
        assert!(allow_set_base_model(
            0,
            true,
            "pin the installed example runner"
        ));
    }

    #[test]
    fn standalone_set_base_is_allowed_when_pins_exist() {
        assert!(allow_set_base_model(1, false, "load the pony checkpoint"));
        assert!(allow_set_base_model(
            2,
            false,
            "change the base to Illustrious"
        ));
    }

    #[test]
    fn dropped_follow_up_set_base_note_is_user_facing() {
        let note = dropped_follow_up_set_base_note();
        assert!(note.to_ascii_lowercase().contains("locked"));
        assert!(note.to_ascii_lowercase().contains("do not switch"));
    }

    #[test]
    fn mix_scene_suggests_shared_checkpoint() {
        let advice = checkpoint_advice(
            &[runner(), mechanic()],
            "Illustrious",
            "example runner and example mechanic standing together outdoors",
        );
        assert_eq!(advice.kind, CheckpointAdviceKind::SuggestShared);
        assert!(!advice.set_base);
    }

    #[test]
    fn subject_alone_on_mismatched_pin_suggests_switch() {
        let advice = checkpoint_advice(
            &[runner(), mechanic()],
            "Illustrious",
            "just example mechanic at a desk, no example runner",
        );
        assert_eq!(advice.kind, CheckpointAdviceKind::SuggestSwitch);
        assert_eq!(advice.switch_family.as_deref(), Some("Krea 2"));
        assert!(!advice.set_base);
    }

    #[test]
    fn lock_note_tells_converse_not_to_flip() {
        let note = checkpoint_lock_note(
            &[runner(), mechanic()],
            "Illustrious",
            "example runner and example mechanic standing together outdoors",
        );
        assert!(note.contains("do not set_base_model"));
        assert!(note.to_ascii_lowercase().contains("suggest"));
    }

    #[test]
    fn clip_missing_is_not_a_lora_mix_fail() {
        let kind = classify_generate_error(
            "worker 500: {\"error\":\"generate failed: Failed to load CLIPTextModel. Weights for this component appear to be missing in the checkpoint.\"}",
        );
        assert_eq!(kind, GenerateFailKind::ClipMissing);
    }

    #[test]
    fn invalid_lora_checkpoint_is_a_mix_fail() {
        let kind = classify_generate_error(
            "worker 500: {\"error\":\"generate failed: Invalid LoRA checkpoint.\"}",
        );
        assert_eq!(kind, GenerateFailKind::InvalidLora);
    }

    #[test]
    fn target_modules_not_found_is_lora_arch() {
        let kind = classify_generate_error(
            "worker 500: generate failed: Target modules {'layer2', 'output.proj', 'q.proj'} not found in the base model.",
        );
        assert_eq!(kind, GenerateFailKind::LoraArch);
    }

    #[test]
    fn clip_recover_chips_switch_not_generate() {
        let q = generate_fail_recover_question(
            GenerateFailKind::ClipMissing,
            &[mechanic()],
            "Krea 2 Turbo",
        )
        .expect("clip recover question");
        let blob = q.to_string();
        assert_eq!(q.get("topic").and_then(|t| t.as_str()), Some("checkpoint"));
        assert!(blob.to_ascii_lowercase().contains("switch"));
        assert!(!blob.to_ascii_lowercase().contains("generate"));
        let labels: Vec<String> = q
            .get("choices")
            .and_then(|c| c.as_array())
            .unwrap()
            .iter()
            .filter_map(|c| c.get("label").and_then(|l| l.as_str()).map(str::to_string))
            .collect();
        assert!(labels
            .iter()
            .any(|l| l.to_ascii_lowercase().contains("keep")));
        assert!(labels
            .iter()
            .any(|l| l.to_ascii_lowercase().contains("krea")));
        assert!(labels
            .iter()
            .any(|l| l == "Switch to a Krea 2 checkpoint that loads"));
    }

    #[test]
    fn clip_recover_chip_uses_an_before_vowel_family() {
        let q = generate_fail_recover_question(
            GenerateFailKind::ClipMissing,
            &[runner()],
            "Illustrious",
        )
        .expect("clip recover question");
        let labels: Vec<String> = q
            .get("choices")
            .and_then(|c| c.as_array())
            .unwrap()
            .iter()
            .filter_map(|c| c.get("label").and_then(|l| l.as_str()).map(str::to_string))
            .collect();
        assert!(
            labels
                .iter()
                .any(|l| l == "Switch to an Illustrious checkpoint that loads"),
            "got {labels:?}"
        );
        assert!(!labels.iter().any(|l| l.contains("Switch to a Illustrious")));
    }

    #[test]
    fn mix_recover_chips_keep_or_suggest_shared() {
        let q = generate_fail_recover_question(
            GenerateFailKind::InvalidLora,
            &[runner(), mechanic()],
            "Illustrious",
        )
        .expect("mix recover question");
        let blob = q.to_string().to_ascii_lowercase();
        assert!(blob.contains("shared") || blob.contains("suggest"));
        assert!(blob.contains("keep"));
        assert!(!blob.contains("generate"));
    }

    #[test]
    fn arch_recover_chips_stay_family_or_keep_and_pin() {
        let q = generate_fail_recover_question(
            GenerateFailKind::LoraArch,
            &[mechanic()],
            "Illustrious",
        )
        .expect("arch recover question");
        let blob = q.to_string().to_ascii_lowercase();
        assert!(blob.contains("switch") || blob.contains("matching"));
        assert!(!blob.contains("generate"));
    }

    #[test]
    fn classified_fail_beats_confirm_and_keeps_conflict() {
        let conflict = json!({
            "id": "subject",
            "topic": "subject",
            "text": "Keep the scene subject, or use the pin?",
        });
        let qs = classified_fail_questions(
            Some(GenerateFailKind::ClipMissing),
            &[mechanic()],
            "Krea 2 Turbo",
            Some(conflict),
        )
        .expect("recover questions");
        assert_eq!(
            qs[0].get("topic").and_then(|t| t.as_str()),
            Some("checkpoint")
        );
        assert_eq!(qs.len(), 2);
        assert_eq!(qs[1].get("topic").and_then(|t| t.as_str()), Some("subject"));
        assert!(classified_fail_questions(None, &[], "Illustrious", None).is_none());
    }
}
