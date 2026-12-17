//! Session checkpoint lock: first pin may set the worker base; later pins must not.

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
}
