//! Cheap topic-drift heuristics and a classifier hook for ties.
//!
//! Drift is a new subject, series, or destination while the old draft is still
//! in the session. Same-subject slot changes (lighting, pose, crop, weather,
//! seed, retry, asset install talk, complaints) are not drift.
//!
//! Fixtures and comments stay generic (`example-*`).

use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

/// Thread length after which a long chat should offer a fork on a new subject.
pub const FORK_TURN_THRESHOLD: usize = 12;

/// Adjacent-window noun-bag cosine below this counts as a topic drop.
pub const OVERLAP_DROP: f64 = 0.2;

const WINDOW_TURNS: usize = 4;

/// Optional classifier used only when cheap signals disagree.
/// Input: user turn, draft subject, last artifact ids, pin names.
/// Output: intent, competing intent, settling slot. It cannot emit a generate prompt.
#[derive(Debug, Clone)]
pub struct DriftTieInput<'a> {
    pub user_turn: &'a str,
    pub draft_subject: &'a str,
    pub last_artifact_ids: &'a [String],
    pub pin_names: &'a [String],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriftTieOutput {
    pub intent: String,
    pub competing_intent: String,
    pub settling_slot: String,
}

pub type DriftClassifier = fn(&DriftTieInput<'_>) -> DriftTieOutput;

#[derive(Debug, Clone)]
pub struct DriftInput<'a> {
    pub message: &'a str,
    pub draft_prompt: &'a str,
    pub goal: &'a str,
    pub subject: &'a str,
    pub keep_list: &'a [String],
    pub recent_user_turns: &'a [String],
    pub turn_count: usize,
    pub modality: &'a str,
    pub pin_names: &'a [String],
    pub last_artifact_ids: &'a [String],
    pub declined_for: Option<&'a str>,
    pub series_open: bool,
    /// Normalized Workspace chip topic when this turn answers one.
    pub answered_topic: Option<&'a str>,
    /// Pending interview topic for a typed answer that did not send answeredTopic.
    pub pending_topic: Option<&'a str>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ForkSuggestion {
    pub new_subject: String,
    pub current_subject: String,
    pub text: String,
    pub pin_conflict: bool,
    pub chips: Vec<Value>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum DriftVerdict {
    Stay,
    SuggestFork(ForkSuggestion),
    AskPinConflict {
        new_subject: String,
        current_subject: String,
    },
}

/// Cheap default classifier. No model call. Does not write a generate prompt.
pub fn default_drift_classifier(input: &DriftTieInput<'_>) -> DriftTieOutput {
    let lower = input.user_turn.to_ascii_lowercase();
    let new_noun = replacement_noun(input.user_turn)
        .or_else(|| subject_phrase(input.user_turn))
        .unwrap_or_default();
    let old = current_subject_label(input.draft_subject, "", "");
    if looks_like_pronoun_or_ordinal(input.user_turn) && !new_noun.is_empty() {
        return DriftTieOutput {
            intent: "iterate".into(),
            competing_intent: "new-subject".into(),
            settling_slot: "reference".into(),
        };
    }
    if lower.contains("also") && !new_noun.is_empty() {
        return DriftTieOutput {
            intent: "add-to-scene".into(),
            competing_intent: "new-subject".into(),
            settling_slot: "subject".into(),
        };
    }
    let pin_hits_old = input
        .pin_names
        .iter()
        .any(|p| pin_matches_current_subject(p, &old));
    if pin_hits_old && !new_noun.is_empty() && !subject_overlap(&new_noun, &old) {
        return DriftTieOutput {
            intent: "new-subject".into(),
            competing_intent: "keep-pin-subject".into(),
            settling_slot: "pin".into(),
        };
    }
    DriftTieOutput {
        intent: "stay".into(),
        competing_intent: "new-subject".into(),
        settling_slot: "subject".into(),
    }
}

pub fn evaluate(input: &DriftInput<'_>) -> DriftVerdict {
    evaluate_with(input, default_drift_classifier)
}

pub fn evaluate_with(input: &DriftInput<'_>, classifier: DriftClassifier) -> DriftVerdict {
    let message = input.message.trim();
    if message.is_empty() {
        return DriftVerdict::Stay;
    }
    let explicit_fork = wants_new_chat(message);
    if is_chat_or_tool_turn(message) && !explicit_fork {
        return DriftVerdict::Stay;
    }
    // "What is a teapot?" is guidance. A paint request stays eligible.
    if !explicit_fork
        && (crate::router::message_is_chat_not_media(message) || guidance_question(message))
    {
        return DriftVerdict::Stay;
    }

    let current = current_subject_label(input.draft_prompt, input.goal, input.subject);
    if current.is_empty() {
        return DriftVerdict::Stay;
    }

    // A chip answer for setting, mood, framing, and the other non-subject
    // topics is not a new scene. An explicit new chat still forks.
    if !explicit_fork
        && input
            .answered_topic
            .map(str::trim)
            .filter(|topic| !topic.is_empty())
            .is_some_and(is_non_subject_interview_topic)
    {
        return DriftVerdict::Stay;
    }
    let answered_topic = input
        .answered_topic
        .map(str::trim)
        .filter(|topic| !topic.is_empty());
    // "Do not change the subject to a teapot" is a refusal, not a new scene.
    // A second sentence can still name one.
    if !explicit_fork && only_negated_subject_change(message) {
        return DriftVerdict::Stay;
    }
    if !explicit_fork
        && answered_topic.is_none()
        && input
            .pending_topic
            .map(str::trim)
            .filter(|topic| !topic.is_empty())
            .is_some_and(is_non_subject_interview_topic)
        && typed_interview_answer(message)
    {
        return DriftVerdict::Stay;
    }

    let new_noun = replacement_noun(message).or_else(|| subject_noun_for_turn(message));
    let noun_is_new = new_noun
        .as_deref()
        .map(|n| subject_phrase_is_new(n, &current, input))
        .unwrap_or(false);
    // A lighting phrase with no subject noun is a slot change, even when a
    // modifier such as "cinematic" is left after the slot word is removed.
    if !explicit_fork && lighting_only_turn(message) {
        return DriftVerdict::Stay;
    }
    // Slot deltas stay when they do not introduce a new subject.
    if !explicit_fork && crate::draft::looks_like_delta(message) && !noun_is_new {
        return DriftVerdict::Stay;
    }
    if !explicit_fork && is_slot_only_turn(message) && !noun_is_new {
        return DriftVerdict::Stay;
    }
    if !explicit_fork && crop_only_turn(message) {
        return DriftVerdict::Stay;
    }
    if !explicit_fork
        && is_scene_edit(message)
        && !correction_replaces_subject(message, &current)
        && !replaces_subject(message)
    {
        return DriftVerdict::Stay;
    }
    let destination_change = destination_changed(message, input.modality);
    let correction_replace = correction_replaces_subject(message, &current);
    let instead_or_new = said_instead_or_new_image(message);
    let keep_this_chat = said_keep_this_chat(message);
    let overlap = noun_overlap(message, input.recent_user_turns);
    let overlap_drop = overlap < OVERLAP_DROP
        && !looks_like_pronoun_or_ordinal(message)
        && !crate::draft::looks_like_delta(message);
    let signals_disagree = signals_disagree(message, input, noun_is_new, &current);

    if let Some(declined) = input.declined_for.map(str::trim).filter(|s| !s.is_empty()) {
        let same_declined = new_noun
            .as_deref()
            .map(|n| subject_overlap(n, declined))
            .unwrap_or(false)
            || subject_overlap(message, declined);
        if same_declined
            && !explicit_fork
            && !second_new_subject_after_decline(input, declined, new_noun.as_deref())
        {
            return DriftVerdict::Stay;
        }
    }

    if !noun_is_new && !explicit_fork && !destination_change && !correction_replace {
        return DriftVerdict::Stay;
    }

    let mut additive_stay = false;
    let mut tie_once = None;
    if signals_disagree {
        let tie = classifier(&DriftTieInput {
            user_turn: message,
            draft_subject: &current,
            last_artifact_ids: input.last_artifact_ids,
            pin_names: input.pin_names,
        });
        additive_stay = !explicit_fork
            && (tie.intent == "iterate"
                || tie.intent == "stay"
                || tie.intent == "add-to-scene"
                || tie.settling_slot == "reference");
        tie_once = Some(tie);
    }
    if additive_stay {
        return DriftVerdict::Stay;
    }

    if pin_conflicts(input.pin_names, &current, new_noun.as_deref())
        && noun_is_new
        && !explicit_fork
    {
        return DriftVerdict::AskPinConflict {
            new_subject: new_noun.clone().unwrap_or_else(|| message.to_string()),
            current_subject: current,
        };
    }

    // "Same chat" and "do not start a new chat" suppress an ordinary fork.
    // Pin conflicts already returned above.
    if keep_this_chat && !explicit_fork {
        return DriftVerdict::Stay;
    }

    if instead_or_new && !keep_this_chat && !explicit_fork {
        // New subject with "instead" / "new image": stay, reset draft subject later in UI.
        if input.turn_count <= FORK_TURN_THRESHOLD && !input.series_open {
            return DriftVerdict::Stay;
        }
    }

    let long_or_series = input.turn_count > FORK_TURN_THRESHOLD || input.series_open;
    let should_fork = explicit_fork
        || (noun_is_new && long_or_series)
        || (destination_change && noun_is_new && input.turn_count > FORK_TURN_THRESHOLD)
        || (correction_replace && input.turn_count > FORK_TURN_THRESHOLD)
        || (overlap_drop && noun_is_new && input.turn_count > FORK_TURN_THRESHOLD);
    let mut should_fork = should_fork;

    if let Some(tie) = tie_once.as_ref() {
        // Classifier cannot emit a generate prompt. Ties that settle on
        // reference or stay keep the current chat. One result settles the tie.
        if tie.intent == "iterate"
            || tie.intent == "stay"
            || tie.intent == "add-to-scene"
            || tie.settling_slot == "reference"
        {
            if !explicit_fork {
                should_fork = false;
            }
        } else if tie.intent == "new-subject"
            && (input.turn_count > FORK_TURN_THRESHOLD || input.series_open)
        {
            should_fork = true;
        }
        let _ = &tie.competing_intent;
    }

    if !should_fork {
        return DriftVerdict::Stay;
    }

    let new_subject = new_noun.unwrap_or_else(|| short_label(message));
    DriftVerdict::SuggestFork(build_suggestion(&new_subject, &current, false))
}

pub fn pin_conflict_suggestion(new_subject: &str, current: &str) -> ForkSuggestion {
    let mut suggestion = build_suggestion(new_subject, current, true);
    suggestion.text = format!(
        "A pinned resource still matches {current}, and this turn looks like {new_subject}. Keep the pin, switch subject, or unpin before generating?"
    );
    suggestion
}

pub fn suggestion_json(suggestion: &ForkSuggestion) -> Value {
    json!({
        "kind": "fork",
        "newSubject": suggestion.new_subject,
        "currentSubject": suggestion.current_subject,
        "text": suggestion.text,
        "pinConflict": suggestion.pin_conflict,
        "chips": suggestion.chips,
    })
}

pub fn keep_list_from_session(session: Option<&Value>) -> Vec<String> {
    let Some(sess) = session else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let push_list = |raw: Option<&Value>, out: &mut Vec<String>| {
        if let Some(arr) = raw.and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    out.push(s.to_string());
                }
            }
        }
    };
    push_list(sess.get("keepList"), &mut out);
    if let Some(draft) = sess.get("draft") {
        push_list(draft.get("keepList"), &mut out);
    }
    out
}

pub fn declined_for_from_session(session: Option<&Value>) -> Option<String> {
    session
        .and_then(|s| s.get("fork"))
        .and_then(|f| f.get("declinedFor"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

pub fn last_artifact_ids_from_session(session: Option<&Value>) -> Vec<String> {
    let mut ids = Vec::new();
    if let Some(id) = session
        .and_then(|s| s.get("draft"))
        .and_then(|d| d.get("lastArtifactId"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        ids.push(id.to_string());
    }
    ids
}

pub fn recent_user_turns(messages: &[(String, String)], current: &str) -> Vec<String> {
    let mut turns: Vec<String> = messages
        .iter()
        .filter(|(role, _)| role.eq_ignore_ascii_case("user"))
        .map(|(_, content)| content.clone())
        .collect();
    if turns.last().map(|t| t.as_str()) != Some(current) {
        turns.push(current.to_string());
    }
    let start = turns.len().saturating_sub(WINDOW_TURNS + 1);
    turns[start..].to_vec()
}

pub fn user_turn_count(messages: &[(String, String)], current: &str) -> usize {
    let mut n = messages
        .iter()
        .filter(|(role, _)| role.eq_ignore_ascii_case("user"))
        .count();
    let last_user = messages
        .iter()
        .rev()
        .find(|(role, _)| role.eq_ignore_ascii_case("user"))
        .map(|(_, content)| content.trim());
    if last_user != Some(current.trim()) {
        n += 1;
    }
    n
}

fn build_suggestion(new_subject: &str, current: &str, pin_conflict: bool) -> ForkSuggestion {
    let text = format!(
        "This looks like a new subject, {new_subject}. The current chat is still on {current}. Start a new chat with your pins and settings, or keep going here and replace the draft?"
    );
    ForkSuggestion {
        new_subject: new_subject.to_string(),
        current_subject: current.to_string(),
        text,
        pin_conflict,
        chips: vec![
            json!({"id": "new-chat", "label": "New chat", "value": "new-chat"}),
            json!({"id": "keep-here", "label": "Keep going here", "value": "keep-here"}),
            json!({"id": "keep-unpin", "label": "Keep going and unpin", "value": "keep-unpin"}),
            json!({"id": "dismiss", "label": "Dismiss", "value": "dismiss"}),
        ],
    }
}

fn current_subject_label(draft_prompt: &str, goal: &str, subject: &str) -> String {
    for raw in [subject, draft_prompt, goal] {
        let t = raw.trim();
        if !t.is_empty() {
            if let Some(n) = subject_phrase(t) {
                return n;
            }
            return short_label(t);
        }
    }
    String::new()
}

fn short_label(text: &str) -> String {
    let t = text.trim().replace('\n', " ");
    t.chars().take(40).collect()
}

fn subject_blob_contains(current: &str, input: &DriftInput<'_>, noun: &str) -> bool {
    if subject_overlap(noun, current) {
        return true;
    }
    if subject_overlap(noun, input.draft_prompt)
        || subject_overlap(noun, input.goal)
        || subject_overlap(noun, input.subject)
    {
        return true;
    }
    input.keep_list.iter().any(|k| subject_overlap(noun, k))
}

fn subject_tokens(raw: &str) -> Vec<String> {
    raw.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'')
        .map(str::trim)
        .filter(|w| token_kept(w))
        .map(|w| w.to_lowercase())
        .collect()
}

fn subject_overlap(a: &str, b: &str) -> bool {
    let aa = normalize_token(a);
    let bb = normalize_token(b);
    if aa.is_empty() || bb.is_empty() {
        return false;
    }
    if aa == bb {
        return true;
    }
    let a_tokens = subject_tokens(a);
    let b_tokens = subject_tokens(b);
    a_tokens.iter().any(|t| t == &bb) || b_tokens.iter().any(|t| t == &aa)
}

fn replacement_noun(message: &str) -> Option<String> {
    // ASCII lowercasing keeps these indexes on the same bytes as `message`.
    // Unicode `to_lowercase` expands letters such as İ and the later slice panics.
    let lower = message.to_ascii_lowercase();
    // "with" is an attachment boundary in subject phrases. Read the replacement
    // target before that cut, and skip a negated command.
    const MARKERS: &[&str] = &[
        "replace the subject with ",
        "change the subject with ",
        "subject to ",
    ];
    for marker in MARKERS {
        if let Some(noun) = noun_after_affirmative_marker(message, &lower, marker) {
            return Some(noun);
        }
    }
    let idx = lower
        .find(", no,")
        .map(|i| i + ", no,".len())
        .or_else(|| lower.find(" no, a ").map(|i| i + " no, a ".len()))
        .or_else(|| lower.find(" no, an ").map(|i| i + " no, an ".len()))?;
    subject_phrase(slice_from(message, idx)?)
}

fn noun_after_affirmative_marker(message: &str, lower: &str, marker: &str) -> Option<String> {
    let mut from = 0;
    while let Some(at) = lower[from..].find(marker) {
        let idx = from + at;
        if replacement_marker_affirmative(message, lower, idx, marker) {
            let rest = slice_from(message, idx + marker.len())?;
            let end = rest
                .to_ascii_lowercase()
                .find(" instead")
                .unwrap_or(rest.len());
            if let Some(piece) = slice_until(rest, end) {
                if let Some(noun) = subject_phrase(piece) {
                    return Some(noun);
                }
            }
        }
        from = idx + marker.len();
    }
    None
}

fn quoted_at(text: &str, index: usize) -> bool {
    let mut quote = None;
    for (i, ch) in text.char_indices() {
        if i >= index {
            break;
        }
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => {}
            None if ch == '"' || ch == '\u{201c}' || ch == '\u{201d}' => {
                quote = Some(if ch == '\u{201c}' { '\u{201d}' } else { ch });
            }
            None if ch == '\'' => {
                let prev = text[..i].chars().next_back().unwrap_or('\0');
                if !prev.is_ascii_alphabetic() {
                    quote = Some(ch);
                }
            }
            None => {}
        }
    }
    quote.is_some()
}

fn replacement_command_prefix(prefix: &str) -> bool {
    prefix.ends_with("change the ")
        || prefix.ends_with("replace the ")
        || prefix.ends_with("switch the ")
        || prefix.ends_with("set the ")
        || prefix.ends_with("change ")
        || prefix.ends_with("replace ")
        || prefix.ends_with("switch ")
        || prefix.ends_with("set ")
}

/// The verb sits just before "subject to" / "subject with", or the marker
/// already includes it. Negation has to govern that verb.
fn replacement_marker_affirmative(
    message: &str,
    lower: &str,
    marker_at: usize,
    marker: &str,
) -> bool {
    if quoted_at(message, marker_at) {
        return false;
    }
    let prefix = &lower[..marker_at];
    let clause = prefix.rsplit(['.', ';', '!', '?']).next().unwrap_or(prefix);
    if marker == "subject to " && !replacement_command_prefix(clause) {
        return false;
    }
    let clause = clause
        .strip_suffix("change the ")
        .or_else(|| clause.strip_suffix("replace the "))
        .or_else(|| clause.strip_suffix("switch the "))
        .or_else(|| clause.strip_suffix("set the "))
        .or_else(|| clause.strip_suffix("change "))
        .or_else(|| clause.strip_suffix("replace "))
        .or_else(|| clause.strip_suffix("switch "))
        .or_else(|| clause.strip_suffix("set "))
        .unwrap_or(clause);
    !chat_phrase_negated(clause)
}

fn slice_from(text: &str, start: usize) -> Option<&str> {
    (start <= text.len() && text.is_char_boundary(start)).then(|| &text[start..])
}

fn slice_until(text: &str, end: usize) -> Option<&str> {
    let end = end.min(text.len());
    text.is_char_boundary(end).then(|| &text[..end])
}

fn normalize_token(raw: &str) -> String {
    raw.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || *c == '-')
        .collect()
}

fn head_noun(message: &str) -> Option<String> {
    let tokens = content_nouns(strip_leading_polite(message));
    tokens
        .iter()
        .find(|w| !ADJECTIVES.contains(&w.as_str()))
        .cloned()
        .or_else(|| tokens.into_iter().next())
}

/// Subject noun for a user turn. A weather-only phrase such as "Rainy weather"
/// has no subject; "Draw a teapot in rainy weather" still yields teapot.
fn subject_noun_for_turn(message: &str) -> Option<String> {
    // Weather words are filtered inside the phrase parser, so
    // "Draw a mountain gorilla in rainy weather" keeps the full subject.
    subject_phrase(message)
}

fn subject_phrase(message: &str) -> Option<String> {
    let lower = strip_leading_polite(message).to_lowercase();
    // "with" ends the subject the same way "in" does. "mountain cabin with a
    // chimney" stays "mountain cabin"; "mountain gorilla" stays whole.
    let cut = [" on ", " in ", " at ", " under ", " beside ", " with "]
        .iter()
        .filter_map(|prep| lower.find(prep))
        .min()
        .unwrap_or(lower.len());
    let tokens = content_nouns(&lower[..cut.min(lower.len())]);
    let nouns: Vec<String> = tokens
        .into_iter()
        .filter(|word| {
            !ADJECTIVES.contains(&word.as_str())
                && !is_weather_value(word)
                && !is_pose_or_action(word)
        })
        .collect();
    if nouns.is_empty() {
        None
    } else {
        Some(nouns.join(" "))
    }
}

fn subject_phrase_is_new(phrase: &str, current: &str, input: &DriftInput<'_>) -> bool {
    let tokens = subject_tokens(phrase);
    if tokens.is_empty() {
        return false;
    }
    // Scene words in the goal are not the subject. "fox on a stone bridge"
    // still leaves "stone bridge" as a new subject.
    let goal_subject = subject_phrase(input.goal).unwrap_or_default();
    let blob = format!("{} {} {}", current, goal_subject, input.subject);
    let known = subject_tokens(&blob);
    tokens
        .iter()
        .any(|token| !is_non_subject_token(token) && !known.iter().any(|known| known == token))
}

/// Drop a leading courtesy phrase so "could you paint the teapot" is still a command.
/// "A paint factory" does not start with a render verb, so it stays a setting answer.
fn strip_leading_polite(message: &str) -> &str {
    const PREFIXES: &[&str] = &[
        "could you please ",
        "can you please ",
        "would you please ",
        "will you please ",
        "please ",
        "could you ",
        "can you ",
        "would you ",
        "will you ",
    ];
    let mut rest = message.trim_start();
    loop {
        let lower = rest.to_lowercase();
        let matched = PREFIXES
            .iter()
            .copied()
            .find(|prefix| lower.starts_with(prefix));
        let Some(prefix) = matched else {
            return rest;
        };
        rest = rest[prefix.len()..].trim_start();
    }
}

fn render_command(message: &str) -> bool {
    let text = strip_leading_polite(message).to_lowercase();
    if [
        "draw ",
        "generate ",
        "paint ",
        "render ",
        "sketch ",
        "illustrate ",
    ]
    .iter()
    .any(|verb| text.starts_with(verb))
    {
        return true;
    }
    // "Make me an illustration" is a render request. "Outdoor daylight" is not.
    [
        "make me an illustration",
        "make an illustration",
        "create an illustration",
        "create me an illustration",
    ]
    .iter()
    .any(|phrase| text.starts_with(phrase))
}

fn typed_interview_answer(message: &str) -> bool {
    // "Render a teapot" is an explicit render, same as draw/generate/paint.
    // "Change the subject to a teapot" is a replacement, not a setting answer.
    // "Do not change the subject to a teapot" stays an answer.
    // "Outdoor daylight" and a long setting description still answer the topic.
    let lower = message.to_ascii_lowercase();
    !(wants_new_chat(message)
        || crate::router::direct_media_ask(message) != crate::router::DirectMedia::None
        || render_command(&lower)
        || replaces_subject(message))
}

fn is_weather_value(word: &str) -> bool {
    matches!(
        word,
        "rainy"
            | "raining"
            | "rain"
            | "sunny"
            | "cloudy"
            | "foggy"
            | "fog"
            | "snowy"
            | "snow"
            | "snowing"
            | "stormy"
            | "storm"
            | "windy"
            | "overcast"
            | "misty"
            | "mist"
            | "drizzle"
            | "drizzly"
    )
}

fn token_kept(word: &str) -> bool {
    word.chars().count() >= 3 || !word.is_ascii()
}

fn content_nouns(message: &str) -> Vec<String> {
    message
        .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'')
        .map(str::trim)
        .filter(|w| token_kept(w))
        .map(|w| w.to_lowercase())
        .filter(|w| !STOP.contains(&w.as_str()) && !SLOT_WORDS.contains(&w.as_str()))
        .collect()
}

fn noun_overlap(message: &str, recent: &[String]) -> f64 {
    let current = bag(&content_nouns(message));
    if current.is_empty() {
        return 1.0;
    }
    let mut window = HashMap::new();
    let start = recent.len().saturating_sub(WINDOW_TURNS);
    for turn in &recent[start..] {
        if turn.trim().eq_ignore_ascii_case(message.trim()) {
            continue;
        }
        for (k, v) in bag(&content_nouns(turn)) {
            *window.entry(k).or_insert(0.0) += v;
        }
    }
    if window.is_empty() {
        return 1.0;
    }
    cosine(&current, &window)
}

fn bag(tokens: &[String]) -> HashMap<String, f64> {
    let mut map = HashMap::new();
    for t in tokens {
        *map.entry(t.clone()).or_insert(0.0) += 1.0;
    }
    map
}

fn cosine(a: &HashMap<String, f64>, b: &HashMap<String, f64>) -> f64 {
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for v in a.values() {
        na += v * v;
    }
    for v in b.values() {
        nb += v * v;
    }
    let keys: HashSet<&String> = a.keys().chain(b.keys()).collect();
    for k in keys {
        let av = a.get(k).copied().unwrap_or(0.0);
        let bv = b.get(k).copied().unwrap_or(0.0);
        dot += av * bv;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn guidance_question(message: &str) -> bool {
    let lower = message.trim().to_lowercase();
    let first = lower.split_whitespace().next().unwrap_or("");
    matches!(
        first,
        "what" | "why" | "how" | "who" | "when" | "where" | "which"
    ) && !render_command(&lower)
        && crate::router::direct_media_ask(message) == crate::router::DirectMedia::None
}

fn is_chat_or_tool_turn(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    if crate::draft::looks_like_asset_tool_intent(message) {
        return true;
    }
    if crate::draft::wants_generate_anyway(message) || crate::draft::is_ready_confirm(message) {
        return true;
    }
    const KEYS: &[&str] = &[
        "try again",
        "that's wrong",
        "thats wrong",
        "make it better",
        "fix it",
        "try harder",
    ];
    KEYS.iter().any(|k| m.contains(k))
}

fn lighting_only_turn(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    if !(lower.contains("lighting") || lower.contains(" light")) {
        return false;
    }
    let residue = content_nouns(message);
    residue.iter().all(|word| {
        ADJECTIVES.contains(&word.as_str())
            || matches!(
                word.as_str(),
                "cinematic" | "dramatic" | "soft" | "hard" | "warm" | "cool" | "natural"
            )
    })
}

fn is_slot_only_turn(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    const NOT: &[&str] = &[
        "lighting",
        "light warmer",
        "warmer",
        "cooler",
        "pose",
        "crop",
        "weather",
        "seed",
        "wrong",
        "complaint",
    ];
    NOT.iter().any(|k| m.contains(k))
}

const NEW_CHAT_KEYS: &[&str] = &[
    "new chat",
    "start over",
    "different project",
    "ignore the last images",
    "ignore the last image",
    "fresh chat",
    "new session",
];

fn wants_new_chat(message: &str) -> bool {
    let m = chat_intent_text(message);
    NEW_CHAT_KEYS.iter().any(|key| phrase_match(&m, key, false))
}

fn without_quoted(message: &str) -> String {
    let mut out = String::new();
    let mut quote: Option<char> = None;
    let chars: Vec<char> = message.chars().collect();
    for (i, ch) in chars.iter().copied().enumerate() {
        if let Some(open) = quote {
            let close = match open {
                '“' => '”',
                '‘' => '’',
                other => other,
            };
            if ch == close || ch == open {
                quote = None;
            }
            out.push(' ');
            continue;
        }
        let starts_quote = matches!(ch, '"' | '“' | '”')
            || (matches!(ch, '\'' | '‘' | '’')
                && !chars
                    .get(i.wrapping_sub(1))
                    .is_some_and(|prev| prev.is_alphabetic()));
        if starts_quote && ch != '’' {
            quote = Some(ch);
            out.push(' ');
            continue;
        }
        out.push(ch);
    }
    out
}

fn chat_intent_text(message: &str) -> String {
    without_quoted(message)
        .to_lowercase()
        .replace(['’', '‘'], "'")
}

/// True when `needle` occurs in a clause that is negated (`want_negated`)
/// or affirmative (`!want_negated`).
fn phrase_match(haystack: &str, needle: &str, want_negated: bool) -> bool {
    let mut from = 0;
    while let Some(at) = haystack[from..].find(needle) {
        let idx = from + at;
        let before_ok = idx == 0 || !haystack.as_bytes()[idx - 1].is_ascii_alphanumeric();
        let after = idx + needle.len();
        let after_ok =
            after >= haystack.len() || !haystack.as_bytes()[after].is_ascii_alphanumeric();
        if !before_ok || !after_ok {
            from = idx + needle.len();
            continue;
        }
        let prefix = &haystack[..idx];
        let clause = prefix.rsplit(['.', ';', '!', '?']).next().unwrap_or(prefix);
        if chat_phrase_negated(clause) == want_negated {
            return true;
        }
        from = idx + needle.len();
    }
    false
}

fn chat_phrase_negated(clause: &str) -> bool {
    // Negation has to govern the chat request. "without a lid in a" is a scene
    // exclusion, not a refusal to start a new chat.
    const MARKERS: &[&str] = &[
        "no need for a",
        "do not want to start a",
        "don't want to start a",
        "dont want to start a",
        "do not want a",
        "don't want a",
        "dont want a",
        "do not start a",
        "don't start a",
        "dont start a",
        "never start a",
        "do not start",
        "don't start",
        "dont start",
        "never start",
        "without starting a",
        "without a",
        "do not",
        "don't",
        "dont",
        "never",
        "not a",
        "not",
        "no",
    ];
    let tail = clause.trim_end();
    if MARKERS.iter().any(|marker| {
        tail == *marker
            || tail.ends_with(marker)
                && tail
                    .as_bytes()
                    .get(tail.len().saturating_sub(marker.len() + 1))
                    .is_none_or(|b| !b.is_ascii_alphanumeric())
    }) {
        return true;
    }
    // "don't open a new chat" puts command filler between the negation and the key.
    // "without a lid in a new chat" keeps a scene word, so it stays a request.
    const NEG: &[&str] = &["do not", "don't", "dont", "never", "not"];
    const FILLER: &[&str] = &[
        "please", "open", "start", "a", "an", "the", "to", "want", "need", "for", "in",
    ];
    NEG.iter().any(|neg| {
        let Some(at) = tail.rfind(neg) else {
            return false;
        };
        let before_ok = at == 0 || !tail.as_bytes()[at - 1].is_ascii_alphanumeric();
        let after = at + neg.len();
        let after_ok = after >= tail.len() || !tail.as_bytes()[after].is_ascii_alphanumeric();
        if !before_ok || !after_ok {
            return false;
        }
        let rest = tail[after..].trim();
        !rest.is_empty() && rest.split_whitespace().all(|word| FILLER.contains(&word))
    })
}

fn said_instead_or_new_image(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    m.contains("instead") || m.contains("new image") || m.contains("from scratch")
}

fn said_keep_this_chat(message: &str) -> bool {
    let m = chat_intent_text(message);
    m.contains("keep this chat")
        || m.contains("same chat")
        || NEW_CHAT_KEYS.iter().any(|key| phrase_match(&m, key, true))
}

fn destination_of(message: &str) -> Option<&'static str> {
    let m = format!(" {} ", message.to_ascii_lowercase());
    if m.contains(" storyboard ") || m.contains(" panels ") {
        Some("series")
    } else if m.contains(" logo ") || m.contains(" wordmark ") {
        Some("logo")
    } else if m.contains(" gif ") {
        Some("gif")
    } else if m.contains(" video ") || m.contains(" clip ") {
        Some("video")
    } else if m.contains(" icon ") {
        Some("icon")
    } else {
        None
    }
}

fn destination_changed(message: &str, modality: &str) -> bool {
    let Some(dest) = destination_of(message) else {
        return false;
    };
    let current = modality.trim().to_ascii_lowercase();
    match dest {
        "series" => current != "series",
        "gif" => current != "gif",
        "video" => current != "video",
        "logo" | "icon" => current == "video" || current == "gif",
        _ => false,
    }
}

fn correction_replaces_subject(message: &str, current: &str) -> bool {
    let m = message.to_ascii_lowercase();
    let marker = m.contains(", no,")
        || m.contains(" no, a ")
        || m.contains(" no, an ")
        || m.contains("instead");
    if !marker {
        return false;
    }
    replacement_noun(message)
        .or_else(|| head_noun(message))
        .map(|n| !subject_overlap(&n, current))
        .unwrap_or(false)
}

fn looks_like_pronoun_or_ordinal(message: &str) -> bool {
    // "this time" is timing, not a reference to the last image.
    let cleaned = message
        .to_ascii_lowercase()
        .replace("this time", " ")
        .replace("that time", " ")
        .replace("this turn", " ")
        .replace("that turn", " ");
    let m = format!(" {} ", cleaned);
    const KEYS: &[&str] = &[
        " it ",
        " that ",
        " this ",
        " that one ",
        " this one ",
        " the second ",
        " the first ",
        " image 1 ",
        " image 2 ",
        " image 3 ",
        " image 4 ",
    ];
    KEYS.iter().any(|k| m.contains(k))
}

fn signals_disagree(
    message: &str,
    input: &DriftInput<'_>,
    noun_is_new: bool,
    current: &str,
) -> bool {
    let lower = message.to_ascii_lowercase();
    let also_new = lower.contains("also") && noun_is_new;
    let pronoun_and_noun = looks_like_pronoun_or_ordinal(message) && noun_is_new;
    let pin_old_new_noun = input
        .pin_names
        .iter()
        .any(|p| pin_matches_current_subject(p, current))
        && noun_is_new;
    also_new || pronoun_and_noun || pin_old_new_noun
}

fn pin_conflicts(pin_names: &[String], current: &str, new_noun: Option<&str>) -> bool {
    let Some(new_noun) = new_noun else {
        return false;
    };
    pin_names
        .iter()
        .any(|p| pin_matches_current_subject(p, current) && !pin_matches_subject(p, new_noun))
}

/// The displayed subject can be two words (`fox cub`). Pins still match the
/// head noun they matched before that expansion (`fox-pin`).
fn pin_matches_current_subject(pin: &str, label: &str) -> bool {
    if pin_matches_subject(pin, label) {
        return true;
    }
    let Some(key) = head_noun(label) else {
        return false;
    };
    if key.as_str() == label.trim() || !pin_matches_subject(pin, &key) {
        return false;
    }
    let label_tokens = pin_parts(label);
    pin_parts(pin).iter().all(|token| {
        label_tokens.iter().any(|known| known == token)
            || matches!(
                token.as_str(),
                "pin" | "style" | "lora" | "character" | "the"
            )
    })
}

fn pin_parts(raw: &str) -> Vec<String> {
    raw.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .map(str::trim)
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn pin_matches_subject(pin: &str, subject: &str) -> bool {
    let pin_tokens = pin_parts(pin);
    let subject_tokens = pin_parts(subject);
    if pin_tokens.is_empty() || subject_tokens.is_empty() {
        return false;
    }
    if pin_tokens
        .windows(subject_tokens.len())
        .any(|window| window == subject_tokens.as_slice())
    {
        return true;
    }
    // "fox cub" still matches a fox pin when the pin does not name a different subject.
    let Some(head) = subject_tokens.first() else {
        return false;
    };
    if !pin_tokens.iter().any(|token| token == head) {
        return false;
    }
    pin_tokens.iter().all(|token| {
        subject_tokens.iter().any(|subject| subject == token)
            || matches!(
                token.as_str(),
                "pin" | "style" | "lora" | "character" | "the"
            )
    })
}

fn is_non_subject_token(noun: &str) -> bool {
    noun.chars().all(|c| c.is_ascii_digit())
        || ADJECTIVES.contains(&noun)
        || is_pose_or_action(noun)
}

fn is_pose_or_action(word: &str) -> bool {
    matches!(
        word,
        "running"
            | "sitting"
            | "standing"
            | "walking"
            | "jumping"
            | "flying"
            | "crouching"
            | "kneeling"
            | "leaping"
            | "dancing"
            | "sleeping"
            | "lying"
            | "swimming"
            | "climbing"
            | "rearing"
            | "sprinting"
            | "jogging"
            | "perched"
            | "seated"
            | "crawling"
            | "smiling"
            | "laughing"
            | "waving"
            | "posing"
    )
}

fn is_non_subject_interview_topic(topic: &str) -> bool {
    let key = topic.trim().to_ascii_lowercase();
    if key.is_empty() {
        return false;
    }
    // Invented ids (outfit, race-moment) are still interview slots, not a new subject.
    !matches!(
        key.as_str(),
        "subject" | "who" | "character" | "pin-conflict" | "subject-choice"
    )
}

fn replaces_subject(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    phrase_match(&m, "change the subject", false) || phrase_match(&m, "replace the subject", false)
}

/// A single clause that only refuses a subject change. "Change the subject to
/// a teapot" is affirmative and is not this case.
fn only_negated_subject_change(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    let mentions = lower.contains("change the subject") || lower.contains("replace the subject");
    if !mentions || replaces_subject(message) || render_command(message) {
        return false;
    }
    lower
        .split(['.', ';', '!', '?'])
        .filter(|clause| !clause.trim().is_empty())
        .count()
        <= 1
}

fn crop_only_turn(message: &str) -> bool {
    let lower = message.to_lowercase();
    if !lower.contains("crop") {
        return false;
    }
    content_nouns(message).iter().all(|word| {
        matches!(
            word.as_str(),
            "left" | "right" | "top" | "bottom" | "center" | "edge" | "side" | "frame"
        )
    })
}

fn is_scene_edit(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    const KEYS: &[&str] = &[
        "make the ",
        "add a ",
        "add the ",
        "change the ",
        "remove the ",
        "swap the ",
    ];
    KEYS.iter().any(|k| m.contains(k))
}

fn second_new_subject_after_decline(
    input: &DriftInput<'_>,
    declined: &str,
    new_noun: Option<&str>,
) -> bool {
    let Some(n) = new_noun else {
        return false;
    };
    !subject_overlap(n, declined) && !subject_blob_contains(declined, input, n)
}

const STOP: &[&str] = &[
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "then",
    "than",
    "into",
    "onto",
    "just",
    "don't",
    "dont",
    "could",
    "would",
    "please",
    "make",
    "draw",
    "show",
    "image",
    "picture",
    "still",
    "photo",
    "generate",
    "create",
    "render",
    "paint",
    "sketch",
    "illustrate",
    "illustration",
    "video",
    "clip",
    "gif",
    "want",
    "need",
    "help",
    "some",
    "more",
    "same",
    "like",
    "keep",
    "only",
    "change",
    "new",
    "now",
    "also",
    "instead",
    "chat",
    "session",
    "start",
    "over",
    "here",
    "going",
    "about",
    "after",
    "before",
    "while",
    "anyway",
];

const ADJECTIVES: &[&str] = &[
    "red", "blue", "green", "black", "white", "gold", "silver", "small", "large", "old", "young",
    "soft", "hard", "warm", "cool", "dark", "pale", "bright",
];

const SLOT_WORDS: &[&str] = &[
    "lighting",
    "light",
    "pose",
    "crop",
    "weather",
    "seed",
    "style",
    "framing",
    "aspect",
    "mood",
    "setting",
    "background",
    "warmer",
    "cooler",
    "closer",
    "softer",
    "harsher",
    "darker",
    "brighter",
    "closeup",
    "close-up",
    "wide",
    "portrait",
    "night",
    "morning",
    "evening",
    "install",
    "download",
    "trigger",
    "weight",
    "scale",
    "complaint",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn pins() -> Vec<String> {
        vec!["example-character-pin".into()]
    }

    fn arts() -> Vec<String> {
        vec!["example-artifact-1".into()]
    }

    fn input<'a>(
        message: &'a str,
        recent: &'a [String],
        turns: usize,
        declined: Option<&'a str>,
        pin_names: &'a [String],
        arts: &'a [String],
        keep: &'a [String],
    ) -> DriftInput<'a> {
        DriftInput {
            message,
            draft_prompt: "example-red-fox on a mossy log",
            goal: "example-red-fox still",
            subject: "example-red-fox",
            keep_list: keep,
            recent_user_turns: recent,
            turn_count: turns,
            modality: "picture",
            pin_names,
            last_artifact_ids: arts,
            declined_for: declined,
            series_open: false,
            answered_topic: None,
            pending_topic: None,
        }
    }

    fn recent_same_subject() -> Vec<String> {
        (0..6)
            .map(|i| format!("example-red-fox, closer crop {i}"))
            .collect()
    }

    #[test]
    fn lighting_change_is_not_drift() {
        let recent = recent_same_subject();
        let pins = pins();
        let arts = arts();
        let keep = vec!["example-red-fox".into()];
        let v = evaluate(&input(
            "make the light warmer",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        ));
        assert_eq!(v, DriftVerdict::Stay);
        assert_eq!(
            evaluate(&input(
                "make the light softer",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
    }

    #[test]
    fn shared_adjective_does_not_hide_a_new_subject() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut draft = input(
            "red teapot on a shelf",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        draft.draft_prompt = "red fox on a mossy log";
        draft.goal = "red fox still";
        draft.subject = "red fox";
        match evaluate(&draft) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"));
            }
            other => panic!("expected fork, got {other:?}"),
        }
        draft.message = "red fox closer crop";
        assert_eq!(evaluate(&draft), DriftVerdict::Stay);
    }

    #[test]
    fn also_plus_new_noun_stays_when_classifier_adds_to_scene() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let v = evaluate(&input(
            "also example-blue-teapot on the table",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        ));
        assert_eq!(v, DriftVerdict::Stay);
    }

    #[test]
    fn correction_uses_the_replacement_noun() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        match evaluate(&input(
            "example-red-fox, no, example-blue-teapot instead",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("example-blue-teapot"));
            }
            other => panic!("expected correction fork, got {other:?}"),
        }
    }

    #[test]
    fn substring_subject_is_not_the_same_subject() {
        let recent = vec!["draw a cat".into(); 6];
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut draft = input("draw a cathedral", &recent, 14, None, &pins, &arts, &keep);
        draft.draft_prompt = "a cat on a step";
        draft.goal = "cat still";
        draft.subject = "cat";
        match evaluate(&draft) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("cathedral"));
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn explicit_new_chat_is_not_blocked_by_a_slot_change() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        match evaluate(&input(
            "new chat with warmer lighting",
            &recent,
            4,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn seed_change_is_not_drift() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "change seed to 12345",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
    }

    #[test]
    fn scene_edits_are_not_drift() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        for message in ["make the background blue", "add a hat"] {
            assert_eq!(
                evaluate(&input(message, &recent, 14, None, &pins, &arts, &keep)),
                DriftVerdict::Stay,
                "{message}"
            );
        }
    }

    #[test]
    fn explicit_new_chat_bypasses_retry_exclusion() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        match evaluate(&input(
            "new chat for example-blue-teapot; try again",
            &recent,
            4,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn pin_match_requires_a_subject_token() {
        assert!(pin_matches_subject("cat-pin", "cat"));
        assert!(pin_matches_subject("fox-pin", "fox cub"));
        assert!(!pin_matches_subject("Snow Fox Style", "snow leopard"));
        assert!(!pin_matches_current_subject(
            "Mountain Gorilla Style",
            "mountain cabin"
        ));
        assert!(pin_matches_current_subject("fox-pin", "fox cub"));
        assert!(!pin_matches_subject("cathedral-pin", "cat"));
    }

    #[test]
    fn closer_crop_is_not_drift() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "closer crop",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep
            )),
            DriftVerdict::Stay
        );
    }

    #[test]
    fn explicit_new_chat_overrides_an_earlier_decline() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        match evaluate(&input(
            "new chat for example-blue-teapot",
            &recent,
            14,
            Some("example-blue-teapot"),
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn long_thread_new_subject_suggests_fork() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec!["example-red-fox".into()];
        match evaluate(&input(
            "example-blue-teapot, studio light",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("example-blue-teapot"));
                assert!(s.current_subject.contains("example-red-fox"));
                assert!(s
                    .text
                    .contains("Start a new chat with your pins and settings"));
                assert!(s.chips.iter().any(|c| c["id"] == "dismiss"));
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn short_thread_new_subject_stays() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let v = evaluate(&input(
            "example-blue-teapot, studio light",
            &recent,
            4,
            None,
            &pins,
            &arts,
            &keep,
        ));
        assert_eq!(v, DriftVerdict::Stay);
    }

    #[test]
    fn explicit_new_chat_suggests_fork() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        match evaluate(&input(
            "new chat for example-blue-teapot",
            &recent,
            3,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn declined_subject_stays_until_a_second_new_subject() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let stay = evaluate(&input(
            "example-blue-teapot, studio light",
            &recent,
            14,
            Some("example-blue-teapot"),
            &pins,
            &arts,
            &keep,
        ));
        assert_eq!(stay, DriftVerdict::Stay);
        match evaluate(&input(
            "example-stone-bridge in fog",
            &recent,
            14,
            Some("example-blue-teapot"),
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("example-stone-bridge"));
            }
            other => panic!("expected second-subject fork, got {other:?}"),
        }
    }

    #[test]
    fn pin_conflict_asks_before_fork() {
        let recent = recent_same_subject();
        let pins = pins();
        let arts = arts();
        let keep = vec![];
        // Pin name overlaps the old subject token.
        let mut named = pins.clone();
        named[0] = "example-red-fox-pin".into();
        match evaluate(&input(
            "example-blue-teapot, studio light",
            &recent,
            14,
            None,
            &named,
            &arts,
            &keep,
        )) {
            DriftVerdict::AskPinConflict { new_subject, .. } => {
                assert!(new_subject.contains("example-blue-teapot"));
            }
            other => panic!("expected pin conflict, got {other:?}"),
        }
    }

    #[test]
    fn classifier_hook_runs_on_also_plus_new_noun() {
        fn force_fork(_input: &DriftTieInput<'_>) -> DriftTieOutput {
            DriftTieOutput {
                intent: "new-subject".into(),
                competing_intent: "stay".into(),
                settling_slot: "subject".into(),
            }
        }
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let v = evaluate_with(
            &input(
                "also example-blue-teapot on the table",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep,
            ),
            force_fork,
        );
        match v {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("callback was ignored: {other:?}"),
        }
    }

    #[test]
    fn same_subject_destination_change_stays() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let v = evaluate(&input(
            "example-red-fox video",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        ));
        assert_eq!(v, DriftVerdict::Stay);
    }

    #[test]
    fn cooler_light_is_not_drift() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "make the light cooler",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
    }

    #[test]
    fn explicit_new_chat_with_reference_still_forks() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        match evaluate(&input(
            "new chat for this example-blue-teapot",
            &recent,
            3,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn repeated_turn_still_counts_toward_fork_threshold() {
        let current = "example-blue-teapot, studio light";
        let mut messages: Vec<(String, String)> = (0..12)
            .map(|i| ("user".into(), format!("example-red-fox closer crop {i}")))
            .collect();
        messages.push(("user".into(), current.into()));
        // History already has an earlier copy; the current turn is not the last user message.
        let mut history = messages.clone();
        history.insert(1, ("user".into(), current.into()));
        assert_eq!(user_turn_count(&history, current), 14);
        assert_eq!(user_turn_count(&messages, current), 13);
    }

    #[test]
    fn complaint_and_retry_are_not_drift() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "that's wrong, try again",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
    }

    #[test]
    fn format_word_is_not_the_subject() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut stay = input(
            "Generate a video of the example-fox",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        stay.draft_prompt = "example-fox on a mossy log";
        stay.goal = "example-fox still";
        stay.subject = "example-fox";
        assert_eq!(evaluate(&stay), DriftVerdict::Stay);
        let mut fork = input(
            "Generate a video of a example-teapot",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        fork.draft_prompt = "example-fox on a mossy log";
        fork.goal = "example-fox still";
        fork.subject = "example-fox";
        match evaluate(&fork) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("example-teapot"));
                assert!(!s.new_subject.contains("video"));
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn weather_only_turn_stays_and_a_new_subject_in_weather_forks() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "Rainy weather",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
        match evaluate(&input(
            "Draw a teapot in rainy weather",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"));
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn same_chat_suppresses_an_ordinary_fork_and_keeps_pin_conflict() {
        let recent = recent_same_subject();
        let arts = arts();
        let keep = vec![];
        let pins = vec![];
        assert_eq!(
            evaluate(&input(
                "Draw a teapot instead, in the same chat",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
        let named = vec!["example-red-fox-pin".to_string()];
        match evaluate(&input(
            "Draw a teapot instead, in the same chat",
            &recent,
            14,
            None,
            &named,
            &arts,
            &keep,
        )) {
            DriftVerdict::AskPinConflict { new_subject, .. } => {
                assert!(new_subject.contains("teapot"));
            }
            other => panic!("expected pin conflict, got {other:?}"),
        }
    }

    #[test]
    fn negated_new_chat_does_not_fork() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "Draw a teapot; do not start a new chat",
                &recent,
                4,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
        assert_eq!(
            evaluate(&input(
                "Draw a teapot; do not start a new chat",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
        match evaluate(&input(
            "new chat for a teapot",
            &recent,
            3,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
        match evaluate(&input(
            "Draw a teapot without a lid in a new chat",
            &recent,
            4,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork for a scene exclusion, got {other:?}"),
        }
    }

    #[test]
    fn non_subject_chip_answer_stays_unless_the_user_asks_for_a_new_chat() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut setting = input("Outdoor daylight", &recent, 14, None, &pins, &arts, &keep);
        setting.answered_topic = Some("setting");
        assert_eq!(evaluate(&setting), DriftVerdict::Stay);
        setting.message = "new chat for a teapot";
        match evaluate(&setting) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
        let mut subject = input(
            "example-blue-teapot",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        subject.answered_topic = Some("subject");
        match evaluate(&subject) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("example-blue-teapot"));
            }
            other => panic!("expected subject-topic fork, got {other:?}"),
        }
    }

    #[test]
    fn overlap_drop_on_unrelated_nouns() {
        let recent = vec![
            "example-red-fox moss log morning".into(),
            "example-red-fox closer crop".into(),
            "example-red-fox warmer light".into(),
            "example-red-fox keep pose".into(),
        ];
        let score = noun_overlap("example-blue-teapot studio shelf", &recent);
        assert!(score < OVERLAP_DROP, "overlap {score}");
    }

    #[test]
    fn piano_new_chat_is_not_negated_by_the_word_piano() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        match evaluate(&input(
            "Draw a piano in a new chat",
            &recent,
            4,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn shared_head_word_does_not_hide_a_new_subject() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input(
            "Draw a mountain gorilla",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        req.draft_prompt = "mountain cabin in snow";
        req.goal = "mountain cabin";
        req.subject = "mountain cabin";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("gorilla"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
        let mut light = req;
        light.message = "make the mountain cabin light warmer";
        assert_eq!(evaluate(&light), DriftVerdict::Stay);
    }

    #[test]
    fn a_paint_factory_can_answer_a_pending_setting() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input("A paint factory", &recent, 14, None, &pins, &arts, &keep);
        req.pending_topic = Some("setting");
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
        req.message = "Paint the teapot";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
        req.message = "Could you paint the teapot";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject)
            }
            other => panic!("expected fork, got {other:?}"),
        }
        req.message = "Make me an illustration of a teapot";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn polite_render_request_is_not_a_typed_setting_answer() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input(
            "Could you paint the teapot",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        req.pending_topic = Some("setting");
        req.draft_prompt = "fox on a mossy log";
        req.goal = "fox";
        req.subject = "fox";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject);
                assert!(!s.new_subject.contains("could"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
        req.message = "Could you please paint the teapot";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
        req.message = "A paint factory";
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
        req.message = "Could you paint the fox";
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
    }

    #[test]
    fn typed_setting_answer_stays_while_setting_is_pending() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input("Outdoor daylight", &recent, 14, None, &pins, &arts, &keep);
        req.pending_topic = Some("setting");
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
        req.message = "Draw a teapot";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
        req.answered_topic = Some("subject");
        req.message = "Teapot";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected subject answer to fork, got {other:?}"),
        }
    }

    #[test]
    fn typed_invented_topic_answer_stays_while_that_topic_is_pending() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input(
            "Charging down the backstretch",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        req.pending_topic = Some("race-moment");
        req.draft_prompt = "example runner running in a race";
        req.goal = "example runner";
        req.subject = "example runner";
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
        req.answered_topic = Some("race-moment");
        req.pending_topic = Some("outfit");
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
        req.answered_topic = None;
        req.pending_topic = Some("outfit");
        req.message = "Racing Outfit 1";
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
        req.message = "Draw a teapot";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn setting_change_on_the_same_subject_stays() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input(
            "Draw the teapot on a shelf",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        req.draft_prompt = "teapot on a table";
        req.goal = "teapot";
        req.subject = "teapot";
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
        req.message = "Draw a kettle on a shelf";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn correction_keeps_the_full_replacement_subject() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input(
            "Mountain cabin, no, a mountain gorilla",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        req.draft_prompt = "mountain cabin in snow";
        req.goal = "mountain cabin";
        req.subject = "mountain cabin";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("gorilla"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn chatroom_is_not_a_new_chat_command() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "Draw a new chatroom sign",
                &recent,
                4,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
    }

    #[test]
    fn cinematic_lighting_stays() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "Cinematic lighting",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
    }

    #[test]
    fn a_setting_noun_is_not_the_current_subject() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input(
            "Draw a stone bridge",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        req.draft_prompt = "fox on a stone bridge";
        req.goal = "fox";
        req.subject = "fox";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn refusing_a_new_chat_does_not_fork() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "Draw a teapot; no need for a new chat",
                &recent,
                4,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
    }

    #[test]
    fn expanded_subject_still_matches_the_head_pin() {
        let recent = recent_same_subject();
        let arts = arts();
        let keep = vec![];
        let pins = vec!["fox-pin".to_string()];
        let mut req = input("Draw a teapot", &recent, 4, None, &pins, &arts, &keep);
        req.draft_prompt = "fox cub in the woods";
        req.goal = "fox cub";
        req.subject = "fox cub";
        match evaluate(&req) {
            DriftVerdict::AskPinConflict {
                new_subject,
                current_subject,
            } => {
                assert!(new_subject.contains("teapot"), "{new_subject}");
                assert!(current_subject.contains("cub"), "{current_subject}");
            }
            other => panic!("expected pin conflict, got {other:?}"),
        }
    }

    #[test]
    fn pose_word_does_not_fork_the_same_subject() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut stay = input(
            "Draw the fox running",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        stay.draft_prompt = "fox on a mossy log";
        stay.goal = "fox";
        stay.subject = "fox";
        assert_eq!(evaluate(&stay), DriftVerdict::Stay);
        let mut fork = stay;
        fork.message = "Draw a mountain gorilla";
        fork.draft_prompt = "mountain cabin in snow";
        fork.goal = "mountain cabin";
        fork.subject = "mountain cabin";
        match evaluate(&fork) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("gorilla"), "{}", s.new_subject);
                assert!(s.new_subject.contains("mountain"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn explicit_render_is_not_a_typed_setting_answer() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input("Render a teapot", &recent, 14, None, &pins, &arts, &keep);
        req.pending_topic = Some("setting");
        match evaluate(&req) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject);
                assert!(!s.new_subject.contains("render"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
        req.message = "Outdoor daylight";
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
        req.message = "Render the fox";
        req.draft_prompt = "fox on a mossy log";
        req.goal = "fox";
        req.subject = "fox";
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
    }

    #[test]
    fn this_time_still_asks_before_dropping_a_pin() {
        let recent = recent_same_subject();
        let pins = vec!["fox-pin".into()];
        let arts = arts();
        let keep = vec![];
        let mut req = input(
            "Draw a teapot instead this time",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        req.draft_prompt = "fox cub";
        req.goal = "fox cub";
        req.subject = "fox cub";
        match evaluate(&req) {
            DriftVerdict::AskPinConflict { new_subject, .. } => {
                assert!(new_subject.contains("teapot"), "{new_subject}");
            }
            other => panic!("expected pin conflict, got {other:?}"),
        }
    }

    #[test]
    fn a_scene_word_in_the_goal_is_not_the_subject() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input(
            "Draw a stone bridge",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        req.draft_prompt = "fox";
        req.goal = "fox on a stone bridge";
        req.subject = "fox";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("bridge"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn polite_paint_keeps_the_named_subject() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut req = input(
            "Could you paint the fox",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        req.draft_prompt = "fox";
        req.goal = "fox";
        req.subject = "fox";
        assert_eq!(evaluate(&req), DriftVerdict::Stay);
        req.message = "Could you paint the teapot";
        match evaluate(&req) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn refusing_to_open_a_new_chat_does_not_fork() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "Draw a teapot; please don't open a new chat",
                &recent,
                3,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
        match evaluate(&input(
            "Draw a teapot without a lid in a new chat",
            &recent,
            3,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn a_non_ascii_subject_can_fork() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        match evaluate(&input("Draw a 龍", &recent, 14, None, &pins, &arts, &keep)) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains('龍'), "{}", s.new_subject)
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn review_regressions_stay_or_fork_as_named() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        assert_eq!(
            evaluate(&input(
                "Draw a button labeled \"new chat\"",
                &recent,
                3,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
        match evaluate(&input(
            "Change the subject to a teapot",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        )) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject)
            }
            other => panic!("expected fork, got {other:?}"),
        }
        let mut setting = input(
            "A quiet garden behind the house with a low stone wall",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        setting.pending_topic = Some("setting");
        assert_eq!(evaluate(&setting), DriftVerdict::Stay);
        let upins = vec!["龍-pin".into()];
        let mut uni = input("Draw a teapot", &recent, 14, None, &upins, &arts, &keep);
        uni.draft_prompt = "龍";
        uni.goal = "龍";
        uni.subject = "龍";
        match evaluate(&uni) {
            DriftVerdict::AskPinConflict { .. } => {}
            other => panic!("expected pin conflict, got {other:?}"),
        }
        assert_eq!(
            evaluate(&input(
                "Draw a teapot, not in a new chat",
                &recent,
                3,
                None,
                &pins,
                &arts,
                &keep,
            )),
            DriftVerdict::Stay
        );
        let mut statue = input(
            "Draw a giant stone bridge",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        statue.draft_prompt = "giant stone statue";
        statue.goal = "giant stone statue";
        statue.subject = "giant stone statue";
        match evaluate(&statue) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("bridge"), "{}", s.new_subject)
            }
            other => panic!("expected fork, got {other:?}"),
        }
        let mut weather = input(
            "Draw a mountain gorilla in rainy weather",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        weather.draft_prompt = "mountain cabin";
        weather.goal = "mountain cabin";
        weather.subject = "mountain cabin";
        match evaluate(&weather) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("gorilla"), "{}", s.new_subject)
            }
            other => panic!("expected fork, got {other:?}"),
        }
        let mut sketch = input(
            "Please sketch a teapot",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        sketch.pending_topic = Some("setting");
        match evaluate(&sketch) {
            DriftVerdict::SuggestFork(_) => {}
            other => panic!("expected fork, got {other:?}"),
        }
        assert_eq!(
            evaluate(&input(
                "crop to the left edge",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep
            )),
            DriftVerdict::Stay
        );
        assert_eq!(
            evaluate(&input(
                "What is a teapot?",
                &recent,
                14,
                None,
                &pins,
                &arts,
                &keep
            )),
            DriftVerdict::Stay
        );
        let mut cabin = input(
            "Draw a mountain cabin with a chimney",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        cabin.draft_prompt = "mountain cabin";
        cabin.goal = "mountain cabin";
        cabin.subject = "mountain cabin";
        assert_eq!(evaluate(&cabin), DriftVerdict::Stay);
        let mut sketch_same = input(
            "Please sketch the fox",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        sketch_same.pending_topic = Some("setting");
        sketch_same.draft_prompt = "fox";
        sketch_same.goal = "fox";
        sketch_same.subject = "fox";
        assert_eq!(evaluate(&sketch_same), DriftVerdict::Stay);
        sketch_same.message = "Please sketch the teapot";
        match evaluate(&sketch_same) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject);
                assert!(!s.new_subject.contains("sketch"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
        let mut change = input(
            "Change the subject to a teapot instead of the fox",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        change.pending_topic = Some("setting");
        change.draft_prompt = "fox";
        change.goal = "fox";
        change.subject = "fox";
        match evaluate(&change) {
            DriftVerdict::SuggestFork(s) => assert_eq!(s.new_subject, "teapot"),
            other => panic!("expected fork, got {other:?}"),
        }
    }

    #[test]
    fn attachments_render_verbs_and_replacements_keep_their_roles() {
        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut cabin = input(
            "Draw a mountain cabin with a chimney",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        cabin.draft_prompt = "mountain cabin";
        cabin.goal = "mountain cabin";
        cabin.subject = "mountain cabin";
        assert_eq!(evaluate(&cabin), DriftVerdict::Stay);
        cabin.message = "Draw a mountain gorilla";
        match evaluate(&cabin) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("gorilla"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }

        let mut fox = input(
            "Please sketch the fox",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        fox.draft_prompt = "fox";
        fox.goal = "fox";
        fox.subject = "fox";
        fox.pending_topic = Some("setting");
        assert_eq!(evaluate(&fox), DriftVerdict::Stay);
        fox.message = "Please illustrate the fox";
        assert_eq!(evaluate(&fox), DriftVerdict::Stay);
        fox.message = "Please sketch the teapot";
        match evaluate(&fox) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject);
                assert!(!s.new_subject.contains("sketch"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
        fox.message = "Please illustrate the teapot";
        match evaluate(&fox) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject);
                assert!(!s.new_subject.contains("illustrate"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
        fox.message = "Change the subject to a teapot instead of the fox";
        match evaluate(&fox) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains("teapot"), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
        fox.message = "A quiet garden behind the house with a low stone wall";
        assert_eq!(evaluate(&fox), DriftVerdict::Stay);
    }

    #[test]
    fn replacement_offsets_negation_and_with_targets_keep_their_roles() {
        assert_eq!(
            replacement_noun("Draw İstanbul; change the subject to 龍"),
            Some("龍".into())
        );
        assert_eq!(
            replacement_noun("İstanbul, no, a 龍 instead"),
            Some("龍".into())
        );
        assert_eq!(
            replacement_noun("Do not change the subject to a teapot"),
            None
        );
        assert_eq!(
            replacement_noun("Draw a fox with a label \"subject to approval\""),
            None
        );

        let recent = recent_same_subject();
        let pins = vec![];
        let arts = arts();
        let keep = vec![];
        let mut held = input(
            "Do not change the subject to a teapot",
            &recent,
            14,
            None,
            &pins,
            &arts,
            &keep,
        );
        held.pending_topic = Some("setting");
        held.draft_prompt = "fox";
        held.goal = "fox";
        held.subject = "fox";
        assert_eq!(evaluate(&held), DriftVerdict::Stay);
        held.pending_topic = None;
        held.message = "Do not replace the subject with a teapot";
        assert_eq!(evaluate(&held), DriftVerdict::Stay);

        held.pending_topic = Some("setting");
        held.message = "Change the subject to a teapot";
        match evaluate(&held) {
            DriftVerdict::SuggestFork(s) => assert_eq!(s.new_subject, "teapot"),
            other => panic!("expected fork, got {other:?}"),
        }
        held.message = "Replace the subject with the fox";
        assert_eq!(evaluate(&held), DriftVerdict::Stay);
        held.message = "Replace the subject with the teapot";
        match evaluate(&held) {
            DriftVerdict::SuggestFork(s) => assert_eq!(s.new_subject, "teapot"),
            other => panic!("expected fork, got {other:?}"),
        }

        held.message = "Draw a mountain cabin with a chimney";
        held.draft_prompt = "mountain cabin";
        held.goal = "mountain cabin";
        held.subject = "mountain cabin";
        held.pending_topic = None;
        assert_eq!(evaluate(&held), DriftVerdict::Stay);

        held.message = "Draw İstanbul; change the subject to 龍";
        held.pending_topic = Some("setting");
        match evaluate(&held) {
            DriftVerdict::SuggestFork(s) => {
                assert!(s.new_subject.contains('龍'), "{}", s.new_subject);
            }
            other => panic!("expected fork, got {other:?}"),
        }
    }
}
