//! Session Generate Draft — interview / direct generate / iterate readiness.
//!
//! See Project plan `docs/freya-agent-flow.md` (Agent Store). Product rule: draft
//! prompt stays everyday NL; Freya does not teach SD tag recipes in interview.

use crate::genmeta::{self, GenPatch};
use crate::router::{self, DirectMedia};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Agent flow for one user turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Flow {
    Interview,
    Generate,
    Iterate,
}

impl Flow {
    pub fn as_str(self) -> &'static str {
        match self {
            Flow::Interview => "interview",
            Flow::Generate => "generate",
            Flow::Iterate => "iterate",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "interview" => Some(Flow::Interview),
            "generate" | "direct" | "ready" => Some(Flow::Generate),
            "iterate" | "refine" => Some(Flow::Iterate),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct DraftMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_skip: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantity: Option<u32>,
    /// Images in a held counted series. Distinct from per-prompt `quantity`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series_count: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DraftLora {
    #[serde(default)]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default = "one")]
    pub scale: f64,
}

fn one() -> f64 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct DraftInterview {
    #[serde(default)]
    pub answered: Vec<String>,
    #[serde(default)]
    pub pending: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// Session-scoped generate draft (the Freya “generate syntax”).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GenerateDraft {
    #[serde(default = "idle_status")]
    pub status: String,
    #[serde(default = "picture_modality")]
    pub modality: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enhance: Option<String>,
    #[serde(default)]
    pub meta: DraftMeta,
    #[serde(default)]
    pub loras: Vec<DraftLora>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style_ref: Option<String>,
    #[serde(default = "auto_backend")]
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_artifact_id: Option<String>,
    #[serde(default)]
    pub interview: DraftInterview,
}

fn idle_status() -> String {
    "idle".into()
}
fn picture_modality() -> String {
    "picture".into()
}
fn auto_backend() -> String {
    "auto".into()
}

impl Default for GenerateDraft {
    fn default() -> Self {
        Self {
            status: idle_status(),
            modality: picture_modality(),
            prompt: String::new(),
            enhance: None,
            meta: DraftMeta::default(),
            loras: Vec::new(),
            base_model: None,
            style_ref: None,
            backend: auto_backend(),
            last_artifact_id: None,
            interview: DraftInterview::default(),
        }
    }
}

impl GenerateDraft {
    pub fn from_value(v: Option<&Value>) -> Self {
        v.and_then(|x| serde_json::from_value::<GenerateDraft>(x.clone()).ok())
            .unwrap_or_default()
    }

    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(json!({}))
    }

    pub fn has_scene(&self) -> bool {
        let p = self.prompt.trim();
        !p.is_empty()
            && (looks_like_scene_brief(p) || ready_syntax(p) || p.split_whitespace().count() >= 8)
    }

    pub fn has_prior_generate(&self) -> bool {
        self.last_artifact_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_some()
            || (self.has_scene() && matches!(self.status.as_str(), "ready" | "generating" | "idle"))
    }

    /// Explicit ready from interview / assemble — not post-generate `idle`.
    pub fn is_ready_status(&self) -> bool {
        self.status == "ready" && self.interview.pending.is_empty()
    }

    /// Scene assembled enough for Auto/YOLO continue even when the model left
    /// `status: "interviewing"` with an empty pending list (common dead-stop).
    /// Post-generate `idle` stays false so we do not re-fire on chatter.
    pub fn is_auto_continue_ready(&self) -> bool {
        if !self.has_scene() || !self.interview.pending.is_empty() {
            return false;
        }
        self.status == "ready" || self.status == "interviewing"
    }

    /// Prior image exists; a bare ack must not re-render.
    pub fn has_last_artifact(&self) -> bool {
        self.last_artifact_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_some()
    }
}

/// Parsed converse JSON extras.
#[derive(Debug, Clone, Default)]
pub struct ConversePlan {
    pub reply: String,
    pub flow: Option<Flow>,
    pub draft_patch: Option<Value>,
    pub actions: Vec<(String, Value)>,
}

/// Max interview chip groups per turn (matches interview question cap).
pub const MAX_INTERVIEW_QUESTIONS: usize = 3;

/// Normalize converse / chat `questions[]` into Workspace answer-chip objects.
///
/// Shape: `{ id, topic?, text, allowCustom, kind?, choices:[{id,label,value}] }`.
/// Empty / invalid entries are dropped. Caps at [`MAX_INTERVIEW_QUESTIONS`].
pub fn normalize_interview_questions(raw: Option<&Value>) -> Vec<Value> {
    let Some(arr) = raw.and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (i, q) in arr.iter().enumerate() {
        if out.len() >= MAX_INTERVIEW_QUESTIONS {
            break;
        }
        let Some(obj) = q.as_object() else {
            continue;
        };
        let choices_raw = obj.get("choices").and_then(|c| c.as_array());
        let mut choices = Vec::new();
        if let Some(arr) = choices_raw {
            for (j, c) in arr.iter().enumerate() {
                let Some(cobj) = c.as_object() else {
                    continue;
                };
                let label = cobj
                    .get("label")
                    .or_else(|| cobj.get("value"))
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("")
                    .to_string();
                if label.is_empty() {
                    continue;
                }
                let value = cobj
                    .get("value")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(label.as_str())
                    .to_string();
                let id = cobj
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("c{j}"));
                choices.push(json!({
                    "id": id,
                    "label": label,
                    "value": value,
                }));
            }
        }
        let text = obj
            .get("text")
            .or_else(|| obj.get("prompt"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_default();
        if text.is_empty() && choices.is_empty() {
            continue;
        }
        let topic = obj
            .get("topic")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let id = obj
            .get("id")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| topic.clone())
            .unwrap_or_else(|| format!("q{i}"));
        let allow_custom = obj
            .get("allowCustom")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let kind = obj
            .get("kind")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("interview");
        let mut item = json!({
            "id": id,
            "text": if text.is_empty() { "Pick an option".to_string() } else { text },
            "allowCustom": allow_custom,
            "kind": kind,
            "choices": choices,
        });
        if let Some(t) = topic {
            item["topic"] = json!(t);
        }
        out.push(item);
    }
    out
}

/// Generic Workspace chips when the model interviews without emitting `questions[]`.
///
/// `choices[].value` is the real answer text sent on click (same wording as the label).
/// Prefer model-authored choices when present.
pub fn fallback_interview_questions(draft: &GenerateDraft, flow: Flow) -> Vec<Value> {
    if flow != Flow::Interview {
        return Vec::new();
    }
    if draft.is_ready_status() || draft.status == "ready" {
        return Vec::new();
    }
    if !matches!(draft.status.as_str(), "interviewing" | "idle" | "")
        && draft.interview.pending.is_empty()
    {
        return Vec::new();
    }
    let topics: Vec<String> = if !draft.interview.pending.is_empty() {
        draft
            .interview
            .pending
            .iter()
            .filter(|t| !t.trim().is_empty())
            .filter(|t| !topic_already_answered(draft, t))
            .take(MAX_INTERVIEW_QUESTIONS)
            .cloned()
            .collect()
    } else if draft.status == "interviewing" {
        // Only invent a default topic when nothing has been answered yet.
        if draft.interview.answered.is_empty() {
            vec!["setting".into()]
        } else {
            return Vec::new();
        }
    } else {
        return Vec::new();
    };
    if topics.is_empty() {
        return Vec::new();
    }
    topics
        .into_iter()
        .filter_map(|topic| topic_question_chip(&topic))
        .collect()
}

fn topic_question_chip(topic: &str) -> Option<Value> {
    let key = topic.trim().to_ascii_lowercase();
    if key.is_empty() {
        return None;
    }
    // (id, label); value equals label so a chip click sends the real answer text.
    let (text, choices): (&str, &[(&str, &str)]) = match key.as_str() {
        "setting" | "scene" | "location" => (
            "What setting should we use?",
            &[
                ("outdoor", "Outdoor daylight"),
                ("indoor", "Indoor studio"),
                ("moody", "Moody night"),
            ],
        ),
        "mood" | "atmosphere" | "vibe" => (
            "What mood should we aim for?",
            &[
                ("bright", "Bright and cheerful"),
                ("calm", "Calm and soft"),
                ("dramatic", "Dramatic contrast"),
            ],
        ),
        "framing" | "shot" | "composition" => (
            "What framing should we use?",
            &[
                ("close", "Close-up"),
                ("medium", "Medium shot"),
                ("wide", "Wide shot"),
            ],
        ),
        "pose" | "stance" => (
            "What pose should we use?",
            &[
                ("standing", "Standing"),
                ("seated", "Seated"),
                ("action", "Action pose"),
            ],
        ),
        "expression" | "face" => (
            "What expression should we use?",
            &[
                ("neutral", "Neutral"),
                ("smile", "Soft smile"),
                ("intense", "Intense"),
            ],
        ),
        "palette" | "color" | "colours" | "colors" => (
            "What color palette should we use?",
            &[
                ("warm", "Warm tones"),
                ("cool", "Cool tones"),
                ("mono", "Muted mono"),
            ],
        ),
        "size" | "format" | "aspect" => (
            "What size or format should we use?",
            &[
                // value sent on click is WxH so draft.meta.size / generate args stick.
                ("phone", "Phone 9:16 (768×1344)"),
                ("portrait", "Portrait (832×1216)"),
                ("square", "Square (1024×1024)"),
                ("landscape", "Landscape (1216×832)"),
            ],
        ),
        "subject" | "who" | "character" => (
            "Who or what is the main subject?",
            &[
                ("solo", "Single subject"),
                ("pair", "Two subjects"),
                ("group", "Small group"),
            ],
        ),
        _ => (
            "What should we lock in next?",
            &[("a", "Option A"), ("b", "Option B"), ("c", "Option C")],
        ),
    };
    let size_topic = matches!(key.as_str(), "size" | "format" | "aspect");
    let choices_json: Vec<Value> = choices
        .iter()
        .map(|(id, label)| {
            // Size chips send concrete WxH so generate meta sticks (label stays human).
            let value = if size_topic {
                genmeta::size_alias(id).unwrap_or(*label)
            } else {
                *label
            };
            json!({
                "id": id,
                "label": label,
                "value": value,
            })
        })
        .collect();
    Some(json!({
        "id": key,
        "topic": key,
        "text": text,
        "allowCustom": true,
        "kind": "interview",
        "choices": choices_json,
    }))
}

/// Canonical topic id for interview answered/pending comparisons.
pub fn normalize_topic_key(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

pub fn topic_already_answered(draft: &GenerateDraft, topic: &str) -> bool {
    let key = normalize_topic_key(topic);
    if key.is_empty() {
        return false;
    }
    draft
        .interview
        .answered
        .iter()
        .any(|t| normalize_topic_key(t) == key)
}

/// If a size patch is present and pending includes size/aspect/format, mark it answered.
/// Returns true when a size topic was completed this call.
fn complete_pending_size_topic(draft: &mut GenerateDraft, has_size: bool) -> bool {
    if !has_size {
        return false;
    }
    let size_topic = draft.interview.pending.iter().find_map(|t| {
        let key = normalize_topic_key(t);
        matches!(key.as_str(), "size" | "aspect" | "format").then_some(key)
    });
    if let Some(topic) = size_topic {
        mark_topic_answered(draft, &topic);
        true
    } else {
        false
    }
}

/// Mark a topic answered and remove it from pending.
pub fn mark_topic_answered(draft: &mut GenerateDraft, topic: &str) {
    let key = normalize_topic_key(topic);
    if key.is_empty() {
        return;
    }
    draft
        .interview
        .pending
        .retain(|t| normalize_topic_key(t) != key);
    if !topic_already_answered(draft, &key) {
        draft.interview.answered.push(key);
    }
    if draft.interview.pending.is_empty() && draft.has_scene() {
        draft.status = "ready".into();
    } else if !draft.interview.pending.is_empty() {
        draft.status = "interviewing".into();
    }
}

/// Drop any pending topics that were already answered (model churn / stale patches).
pub fn scrub_answered_from_pending(draft: &mut GenerateDraft) {
    let answered: Vec<String> = draft
        .interview
        .answered
        .iter()
        .map(|t| normalize_topic_key(t))
        .filter(|t| !t.is_empty())
        .collect();
    draft
        .interview
        .pending
        .retain(|t| !answered.iter().any(|a| a == &normalize_topic_key(t)));
}

/// Drop question chips whose topic/id was already answered.
pub fn filter_questions_excluding_answered(
    questions: Vec<Value>,
    draft: &GenerateDraft,
) -> Vec<Value> {
    questions
        .into_iter()
        .filter(|q| {
            let topic = q
                .get("topic")
                .or_else(|| q.get("id"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            !topic_already_answered(draft, topic)
        })
        .take(MAX_INTERVIEW_QUESTIONS)
        .collect()
}

/// Prefer model `questions`; otherwise synthesize chips for open interview topics.
/// Already-answered topics are never re-emitted.
pub fn resolve_interview_questions(
    parsed: Option<&Value>,
    draft: &GenerateDraft,
    flow: Flow,
    has_generate_action: bool,
) -> Vec<Value> {
    if has_generate_action || flow != Flow::Interview || draft.is_ready_status() {
        return Vec::new();
    }
    let from_model =
        filter_questions_excluding_answered(normalize_interview_questions(parsed), draft);
    if !from_model.is_empty() {
        return from_model;
    }
    filter_questions_excluding_answered(fallback_interview_questions(draft, flow), draft)
}

pub fn wants_generate_anyway(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    const KEYS: &[&str] = &[
        "generate anyway",
        "just generate",
        "generate now",
        "go ahead and generate",
        "that's enough",
        "thats enough",
        "enough — generate",
        "enough, generate",
        "skip the questions",
        "no more questions",
        "render it now",
        "make it now",
    ];
    KEYS.iter().any(|k| m.contains(k))
}

/// Ready-syntax: SD tags, fenced/quoted prompt, or long ready scene with render intent.
pub fn ready_syntax(message: &str) -> bool {
    let t = message.trim();
    if t.is_empty() {
        return false;
    }
    let lower = t.to_ascii_lowercase();
    if router::message_is_chat_not_media(t) && !wants_generate_anyway(t) {
        return false;
    }
    if router::looks_like_tag_prompt(&lower) {
        return true;
    }
    if lower.starts_with("prompt:") || lower.contains("```") {
        return true;
    }
    // Quoted multi-line or long quoted brief.
    if (t.starts_with('"') && t.ends_with('"') && t.len() > 40)
        || (t.starts_with('\'') && t.ends_with('\'') && t.len() > 40)
    {
        return true;
    }
    matches!(
        router::direct_media_ask(t),
        DirectMedia::Picture | DirectMedia::Series | DirectMedia::Gif | DirectMedia::Video
    )
}

pub fn looks_like_scene_brief(message: &str) -> bool {
    let t = message.trim();
    if t.is_empty() || router::message_is_chat_not_media(t) {
        return false;
    }
    let lower = t.to_ascii_lowercase();
    // "help me make a …" is still incomplete intent, not a renderable brief.
    if lower.starts_with("help me ")
        || lower.starts_with("help us ")
        || lower.starts_with("i want help")
        || lower.starts_with("can you help")
    {
        return false;
    }
    // Collaborative open requests stay interviews even when a location cue appears.
    if looks_like_open_media_request(t) {
        return false;
    }
    if router::looks_like_tag_prompt(&lower) {
        return true;
    }
    let words = lower.split_whitespace().count();
    if words < 8 {
        return false;
    }
    // Visual / scene cues without requiring "generate".
    let padded = format!(" {lower} ");
    scene_cue_count(&padded) >= 1 || words >= 16
}

fn scene_cue_count(padded_lower: &str) -> usize {
    const CUES: &[&str] = &[
        " standing ",
        " sitting ",
        " wearing ",
        " in a ",
        " in the ",
        " at the ",
        " under ",
        " beside ",
        " on a ",
        " on the ",
        " photo",
        " portrait",
        " landscape",
        " sunset",
        " moonlight",
        " cyberpunk",
        " pixel",
        " sprite",
        " illustration",
        " anime",
        " painted",
        " detailed",
        " lighting",
        " background",
        " forest",
        " city",
        " room",
        " armor",
        " dress",
        " hair",
        " eyes",
        " looking",
        " holding",
        " game asset",
        " game sprite",
        " character sheet",
    ];
    CUES.iter().filter(|c| padded_lower.contains(*c)).count()
}

fn looks_like_finished_scene(lower: &str) -> bool {
    let words = lower.split_whitespace().count();
    let padded = format!(" {lower} ");
    let cues = scene_cue_count(&padded);
    (words >= 12 && cues >= 2) || words >= 16
}

/// True for collaborative asks such as "let's make some images of …".
/// These name a subject without assembling a finished scene.
pub fn looks_like_open_media_request(message: &str) -> bool {
    let lower = message.trim().to_ascii_lowercase();
    let collaborative = lower.starts_with("let's make ")
        || lower.starts_with("lets make ")
        || lower.starts_with("let us make ")
        || lower.starts_with("can we make ")
        || lower.starts_with("could we make ")
        || lower.contains("make some images")
        || lower.contains("make some pictures")
        || lower.contains("make some stills");
    collaborative && !looks_like_scene_refinement(&lower) && !looks_like_finished_scene(&lower)
}

fn looks_like_scene_refinement(lower: &str) -> bool {
    lower.starts_with("let's make it ")
        || lower.starts_with("lets make it ")
        || lower.starts_with("let us make it ")
        || lower.starts_with("can we make it ")
        || lower.starts_with("could we make it ")
        || lower.starts_with("let's make them ")
        || lower.starts_with("lets make them ")
        || lower.starts_with("let us make them ")
        || lower.starts_with("can we make them ")
        || lower.starts_with("could we make them ")
}

fn is_short_subject(message: &str) -> bool {
    let t = message.trim();
    if t.is_empty() || ready_syntax(t) || looks_like_scene_brief(t) {
        return false;
    }
    let words = t.split_whitespace().count();
    words <= 6 && matches!(router::direct_media_ask(t), DirectMedia::None)
}

/// True when an Interview turn after a finished image should replace the draft
/// (new short subject or incomplete “help me make …” ask) — not guidance or acks.
fn looks_like_fresh_subject(message: &str) -> bool {
    let msg = message.trim();
    if msg.is_empty() || is_ready_confirm(msg) {
        return false;
    }
    if router::message_is_chat_not_media(msg) {
        return false;
    }
    let lower = msg.to_ascii_lowercase();
    if lower.starts_with("help me ")
        || lower.starts_with("help us ")
        || lower.starts_with("i want help")
        || lower.starts_with("can you help")
        || looks_like_open_media_request(msg)
    {
        return true;
    }
    if looks_like_delta(msg) {
        return false;
    }
    is_short_subject(msg)
}

fn media_ask_is_render(ask: DirectMedia) -> bool {
    !matches!(ask, DirectMedia::None)
}

/// Ack / confirm words that should only fire when draft.status is explicitly `ready`.
pub fn is_ready_confirm(message: &str) -> bool {
    matches!(
        message.trim().to_ascii_lowercase().as_str(),
        "go" | "yes" | "y" | "ok" | "okay" | "do it" | "generate" | "run it" | "confirm"
    )
}

/// Same-subject follow-up after an image: "another one, sitting on the railing".
/// "another one of a dragon …" is a new subject, not a pose delta.
pub fn same_subject_follow_up_cue(message: &str) -> bool {
    follow_up_pose_clause(message).is_some()
}

/// Pose/scene remainder after stripping "another one" / "another image" cues.
/// `None` when this is not a same-subject follow-up.
fn follow_up_pose_clause(message: &str) -> Option<&str> {
    let raw = message.trim();
    let lower = raw.to_ascii_lowercase();
    const CUES: &[&str] = &[
        "another one",
        "another image",
        "another picture",
        "one more",
    ];
    for cue in CUES {
        if !lower.starts_with(cue) {
            continue;
        }
        let rest = raw[cue.len()..].trim_start();
        let rest = rest.trim_start_matches(',').trim_start();
        let rest_l = rest.to_ascii_lowercase();
        let next = lower[cue.len()..].chars().next();
        if next.is_some_and(|c| c.is_ascii_alphanumeric()) {
            continue;
        }
        if rest_l.starts_with("of her")
            || rest_l.starts_with("of him")
            || rest_l.starts_with("of them")
            || rest_l.starts_with("of that")
            || rest_l.starts_with("of this")
            || rest_l.starts_with("of it")
        {
            return Some(rest);
        }
        if rest_l.starts_with("of ") {
            return None;
        }
        return Some(rest);
    }
    None
}

pub fn looks_like_delta(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    // Pin / install / unpin are tool turns, not scene deltas — even when they
    // say "add the LoRA". Keep them out of iterate prompt-append paths.
    if looks_like_asset_tool_intent(message) {
        return false;
    }
    if same_subject_follow_up_cue(message) {
        return true;
    }
    let trimmed = m.trim();
    if trimmed == "make it" || trimmed == "make the" {
        return true;
    }
    if genmeta::wants_reuse(&m) || genmeta::settings_command_only(message) {
        return true;
    }
    const DELTAS: &[&str] = &[
        "make it ",
        "make them ",
        "change the ",
        "change it ",
        "more like ",
        "less like ",
        "same but ",
        "same, but",
        "but with ",
        "add a ",
        "add the ",
        "add more ",
        "remove the ",
        "swap the ",
        "try a ",
        "try the ",
        "darker",
        "brighter",
        "at night",
        "at dusk",
        "closer",
        "wider shot",
        "variations",
        "variation",
        "another angle",
        "tweak",
        "refine",
        "iterate",
        "cfg ",
        "steps ",
        "seed ",
    ];
    DELTAS.iter().any(|d| m.contains(d))
}

/// True when the message is about pinning / unpinning / installing a LoRA (or
/// similar adapter) rather than describing the scene. These must not merge into
/// `draft.prompt` — they are tool turns (`pin_lora` / `install_asset`).
pub fn looks_like_asset_tool_intent(message: &str) -> bool {
    let m = message.trim().to_ascii_lowercase();
    if m.is_empty() {
        return false;
    }
    let installed_phrase = m.contains("have it installed")
        || m.contains("have them installed")
        || m.contains("have that installed");
    if installed_phrase
        && !m.contains("don't have")
        && !m.contains("dont have")
        && !m.contains("do not have")
        && !m.contains("haven't")
        && !m.contains("have not")
    {
        return true;
    }
    // Explicit pin / unpin phrasing (session LoRA pins).
    if m.contains("unpin") {
        return true;
    }
    if m.contains("pin the")
        || m.contains("pin this")
        || m.contains("pin that")
        || m.contains("pin it")
        || m.contains("pin my")
        || m.contains("pin an ")
        || m.contains("pin a ")
        || m.contains("pin installed")
        || m.contains("pin the installed")
        || m.starts_with("pin ")
        || m.contains(" please pin")
        || m.contains(" and pin ")
        || m.contains("then pin")
        || m.contains("session pin")
        || m.contains("pinned lora")
        || m.contains("pin lora")
        || m.contains("pin the lora")
        || m.contains("pin this lora")
        || m.contains("pin that lora")
    {
        // Avoid "pin" as in bowling / lapel pin scene briefs without adapter cues.
        if m.contains("lora")
            || m.contains("locon")
            || m.contains("lycoris")
            || m.contains("embedding")
            || m.contains("adapter")
            || m.contains("safetensors")
            || m.contains("civitai")
            || m.contains("model id")
            || m.contains("model ")
            || m.contains("weight")
            || m.contains("session")
            || m.contains("installed")
            || m.contains("for this")
            || m.contains("for the session")
        {
            return true;
        }
        if m.starts_with("pin ") && m.split_whitespace().count() <= 12 {
            return true;
        }
    }
    // Install / download adapter (not a scene).
    let installish = m.contains("install ")
        || m.contains("download ")
        || m.contains("install the")
        || m.contains("download the")
        || m.contains("install it")
        || m.contains("download it");
    installish
        && (m.contains("lora")
            || m.contains("locon")
            || m.contains("lycoris")
            || m.contains("embedding")
            || m.contains("safetensors")
            || m.contains("civitai")
            || m.contains("adapter")
            || m.contains("model"))
}

/// Classify readiness for this turn.
pub fn classify(message: &str, draft: &GenerateDraft) -> Flow {
    let msg = message.trim();
    if msg.is_empty() {
        return if draft.has_prior_generate() {
            Flow::Iterate
        } else {
            Flow::Interview
        };
    }
    if wants_generate_anyway(msg) {
        return Flow::Generate;
    }
    // Bare ack only generates when the draft is explicitly ready (interview finished).
    // Post-generate `idle` + lastArtifact must not re-render on "ok" / "yes".
    if is_ready_confirm(msg) {
        return if draft.is_ready_status() {
            Flow::Generate
        } else if draft.has_last_artifact() {
            Flow::Iterate
        } else {
            Flow::Interview
        };
    }
    if router::message_is_chat_not_media(msg) || looks_like_asset_tool_intent(msg) {
        return Flow::Interview;
    }
    // A counted variation, a logo with its text and aspect, or an icon with a
    // named subject is already specific enough to render.
    if looks_like_open_media_request(msg) {
        return Flow::Interview;
    }
    if counted_variation(msg).is_some() || locked_logo_ask(msg) || icon_ask_with_subject(msg) {
        return Flow::Generate;
    }
    if ready_subject_ask(msg) && draft.interview.pending.is_empty() {
        return Flow::Generate;
    }
    // A new open request is a fresh subject even when it also contains a delta cue
    // such as "at night". Refinements like "Let's make it night" are excluded above.
    if looks_like_open_media_request(msg) {
        return Flow::Interview;
    }
    let explicit_render = matches!(
        router::direct_media_ask(msg),
        DirectMedia::Picture | DirectMedia::Series | DirectMedia::Gif | DirectMedia::Video
    );
    // Explicit draw/generate requests can also contain a delta cue such as "at night".
    // Those are renders, not interview answers and not iterations of the current scene.
    if !explicit_render
        && (draft.has_prior_generate() || draft.has_scene())
        && looks_like_delta(msg)
    {
        // Interview answers such as "make it night" stay in the interview while
        // topics are still pending. After a finished image, the same phrasing iterates.
        if draft.status == "interviewing"
            && !draft.interview.pending.is_empty()
            && !draft.has_last_artifact()
        {
            return Flow::Interview;
        }
        return Flow::Iterate;
    }
    // Incomplete “help me make …” / subject-only stays in interview even when
    // visual nouns like "pixel" appear.
    let lower = msg.to_ascii_lowercase();
    if lower.starts_with("help me ")
        || lower.starts_with("help us ")
        || lower.contains("what should i")
        || lower.contains("what should we")
    {
        return Flow::Interview;
    }
    if ready_syntax(msg) || looks_like_scene_brief(msg) {
        return Flow::Generate;
    }
    // New short subject after a finished image starts a fresh interview.
    if is_short_subject(msg) {
        return Flow::Interview;
    }
    if draft.status == "interviewing" {
        return Flow::Interview;
    }
    // Ambiguous mid-length: prefer interview so we build a draft rather than surprise-generate.
    if draft.has_prior_generate() && looks_like_delta(msg) {
        Flow::Iterate
    } else {
        Flow::Interview
    }
}

pub fn merge_patch(base: &GenerateDraft, patch: &Value) -> GenerateDraft {
    let mut out = base.clone();
    if !patch.is_object() {
        return out;
    }
    if let Some(s) = patch.get("status").and_then(|v| v.as_str()) {
        if !s.trim().is_empty() {
            out.status = s.trim().to_string();
        }
    }
    if let Some(s) = patch.get("modality").and_then(|v| v.as_str()) {
        if !s.trim().is_empty() {
            out.modality = s.trim().to_string();
        }
    }
    if let Some(s) = patch.get("prompt").and_then(|v| v.as_str()) {
        let t = s.trim();
        // Models sometimes paste pin/install instructions into draftPatch.prompt —
        // never treat those as a scene, even on an empty draft.
        if !t.is_empty() && !looks_like_asset_tool_intent(t) {
            out.prompt = t.to_string();
        }
    }
    if let Some(s) = patch.get("enhance").and_then(|v| v.as_str()) {
        let t = s.trim();
        out.enhance = if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        };
    }
    if let Some(s) = patch.get("backend").and_then(|v| v.as_str()) {
        if !s.trim().is_empty() {
            out.backend = s.trim().to_string();
        }
    }
    if let Some(s) = patch.get("baseModel").and_then(|v| v.as_str()) {
        let t = s.trim();
        out.base_model = if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        };
    }
    if let Some(s) = patch.get("styleRef").and_then(|v| v.as_str()) {
        let t = s.trim();
        out.style_ref = if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        };
    }
    if let Some(s) = patch.get("lastArtifactId").and_then(|v| v.as_str()) {
        let t = s.trim();
        out.last_artifact_id = if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        };
    }
    if let Some(meta) = patch.get("meta").and_then(|v| v.as_object()) {
        if let Some(s) = meta.get("sampler").and_then(|v| v.as_str()) {
            out.meta.sampler = Some(s.to_string());
        }
        if let Some(n) = meta.get("cfg").and_then(|v| v.as_f64()) {
            out.meta.cfg = Some(n);
        }
        if let Some(n) = meta.get("steps").and_then(|v| v.as_u64()) {
            out.meta.steps = Some(n as u32);
        }
        if let Some(n) = meta.get("clipSkip").and_then(|v| v.as_u64()) {
            out.meta.clip_skip = Some(n as u32);
        }
        if let Some(s) = meta.get("negativePrompt").and_then(|v| v.as_str()) {
            out.meta.negative_prompt = Some(s.to_string());
        }
        if let Some(n) = meta.get("seed").and_then(|v| v.as_i64()) {
            out.meta.seed = Some(n);
        }
        if let Some(s) = meta.get("size").and_then(|v| v.as_str()) {
            out.meta.size = Some(s.to_string());
        }
        if let Some(n) = meta.get("quantity").and_then(|v| v.as_u64()) {
            out.meta.quantity = Some(n as u32);
        }
        if let Some(n) = meta.get("seriesCount").and_then(|v| v.as_u64()) {
            out.meta.series_count = Some(n as u32);
        }
    }
    if let Some(arr) = patch.get("loras").and_then(|v| v.as_array()) {
        let mut loras = Vec::new();
        for item in arr {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if name.is_empty() {
                continue;
            }
            loras.push(DraftLora {
                name,
                path: item
                    .get("path")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                scale: item.get("scale").and_then(|v| v.as_f64()).unwrap_or(1.0),
            });
        }
        if !loras.is_empty() {
            out.loras = loras;
        }
    }
    if let Some(iv) = patch.get("interview") {
        if let Ok(parsed) = serde_json::from_value::<DraftInterview>(iv.clone()) {
            if !parsed.answered.is_empty() {
                for a in parsed.answered {
                    let key = normalize_topic_key(&a);
                    if key.is_empty() {
                        continue;
                    }
                    if !topic_already_answered(&out, &key) {
                        out.interview.answered.push(key);
                    }
                }
            }
            // pending replaces when provided (including empty = ready)
            if iv.get("pending").is_some() {
                out.interview.pending = parsed
                    .pending
                    .into_iter()
                    .map(|t| normalize_topic_key(&t))
                    .filter(|t| !t.is_empty())
                    .collect();
            }
            if parsed.notes.is_some() {
                out.interview.notes = parsed.notes;
            }
        }
    }
    scrub_answered_from_pending(&mut out);
    out
}

/// Apply message heuristics into the draft (prompt / enhance / meta / modality).
/// Idempotent for deltas: will not append the same message twice.
pub fn apply_message(draft: &GenerateDraft, message: &str, flow: Flow) -> GenerateDraft {
    apply_message_with(draft, message, flow, true)
}

/// Like [`apply_message`], but `advance_pending` controls whether a short interview
/// answer pops `pending[0]`. Pass `false` when a Workspace chip or model `draftPatch`
/// already recorded the answered topic this turn.
pub fn apply_message_with(
    draft: &GenerateDraft,
    message: &str,
    flow: Flow,
    advance_pending: bool,
) -> GenerateDraft {
    apply_message_with_prior(draft, draft, message, flow, advance_pending)
}

/// Like [`apply_message_with`], but `prior` is the draft from before a model
/// `draftPatch` was merged into `draft`. Fresh-image resets use `prior`.
/// Interview answers still use the merged `draft`.
pub fn apply_message_with_prior(
    draft: &GenerateDraft,
    prior: &GenerateDraft,
    message: &str,
    flow: Flow,
    advance_pending: bool,
) -> GenerateDraft {
    let mut out = draft.clone();
    let msg = message.trim();
    if msg.is_empty() {
        return out;
    }
    let lower = msg.to_ascii_lowercase();
    let ask = router::direct_media_ask(msg);

    // Only change modality on an explicit media ask. Preserve gif/video/series
    // across interview answers and generate-anyway unless the user asks for a still.
    match ask {
        DirectMedia::Gif => out.modality = "gif".into(),
        DirectMedia::Video => out.modality = "video".into(),
        DirectMedia::Series => out.modality = "series".into(),
        DirectMedia::Picture => out.modality = "picture".into(),
        DirectMedia::None => {}
    }

    if router::looks_like_tag_prompt(&lower) || lower.starts_with("prompt:") {
        out.enhance = Some("off".into());
    }

    let patch = genmeta::patch_from_message(msg);
    apply_gen_patch(&mut out.meta, &patch);
    if let Some(n) = counted_variation(msg).filter(|n| *n > 1) {
        out.meta.series_count = Some(n);
    } else if matches!(flow, Flow::Generate) || lower.contains("run session") {
        out.meta.series_count = None;
    }
    let has_size_patch = patch.size.is_some();
    // Typed size answers (including settings-only "768 × 1344") should complete a
    // pending size/aspect/format interview topic even when the client omits
    // answeredTopic and looks_like_delta skips the append-and-advance branch.
    // Re-run after pending is initialized for empty/fresh drafts so an opening
    // line that already names WxH does not leave size unanswered.
    let size_completed = complete_pending_size_topic(&mut out, has_size_patch);

    match flow {
        Flow::Interview => {
            // After a finished image, only a genuine new subject / “help me make …”
            // ask replaces the assembled scene. Guidance, pin/install tool turns,
            // and bare acks leave it alone.
            // Use the pre-patch draft: a model patch that sets status to
            // "interviewing" must not hide a finished image.
            let after_finished_image = prior.has_last_artifact()
                && prior.status != "interviewing"
                && prior.status != "ready";
            let tool_or_guidance =
                router::message_is_chat_not_media(msg) || looks_like_asset_tool_intent(msg);
            if after_finished_image && (is_ready_confirm(msg) || tool_or_guidance) {
                return out;
            }
            // Pin / install while interviewing: keep the scene; do not append tool text.
            if looks_like_asset_tool_intent(msg) && out.has_scene() {
                out.status = "interviewing".into();
                return out;
            }
            // A readiness patch can drop topics the user never answered.
            restore_wiped_pending(&mut out, prior);
            // Size completion above runs before this restore, so a restored
            // size topic still has to be completed from the typed answer.
            let size_completed =
                size_completed || complete_pending_size_topic(&mut out, has_size_patch);
            let fresh_after_image = after_finished_image && looks_like_fresh_subject(msg);
            // An empty draft has not started an interview. A patch that fills the
            // prompt and clears pending must not skip topic initialization.
            let prior_unstarted = prior.prompt.trim().is_empty()
                && prior.interview.pending.is_empty()
                && prior.interview.answered.is_empty();
            let start_fresh_interview = prior_unstarted
                && !tool_or_guidance
                && !is_ready_confirm(msg)
                && !wants_generate_anyway(msg);
            if fresh_after_image || out.prompt.trim().is_empty() || start_fresh_interview {
                // Empty draft + pin intent: leave prompt empty (tool turn, not a subject).
                if looks_like_asset_tool_intent(msg) && !fresh_after_image {
                    out.status = "interviewing".into();
                    return out;
                }
                if fresh_after_image || out.prompt.trim().is_empty() {
                    out.prompt = msg.to_string();
                }
                out.interview.pending = default_pending_topics(msg);
                out.interview.answered.clear();
                out.last_artifact_id = None;
                out.status = "interviewing".into();
                let _ = complete_pending_size_topic(&mut out, has_size_patch);
            } else if (msg.split_whitespace().count() >= 2 || looks_like_delta(msg))
                && msg.split_whitespace().count() <= 24
                && !tool_or_guidance
                && !is_ready_confirm(msg)
                && !genmeta::settings_command_only(msg)
                && (!prompt_already_contains(&out.prompt, msg)
                    || !prompt_already_contains(&prior.prompt, msg)
                    || !out.prompt.eq_ignore_ascii_case(msg))
            {
                // A model patch can copy the answer into the prompt before this pass,
                // including when the patched prompt is exactly the answer.
                // Skip the duplicate append, but still complete the topic this turn introduced.
                // Topic completion follows the prior prompt, so a replay cannot advance the
                // next sibling even when the patch rephrased the earlier answer.
                let introduced = !prompt_already_contains(&prior.prompt, msg);
                if !out.prompt.eq_ignore_ascii_case(msg)
                    && !prompt_already_contains(&out.prompt, msg)
                {
                    out.prompt = format!("{}, {}", out.prompt.trim_end_matches('.'), msg);
                }
                // Short freeform answers advance the first open topic — unless the caller
                // already recorded the answered topic (chip / draftPatch) this turn,
                // or a typed size answer already completed size/aspect/format.
                // A new open request is a subject, even when the model copies it into the prompt.
                // Completing the next pending topic would mark the interview answered and let Auto generate.
                if introduced
                    && advance_pending
                    && !size_completed
                    && !looks_like_open_media_request(msg)
                    && !out.interview.pending.is_empty()
                {
                    let topic = out.interview.pending[0].clone();
                    mark_topic_answered(&mut out, &topic);
                } else if out.interview.pending.is_empty() && !out.has_scene() {
                    out.interview.pending = default_pending_topics(msg);
                    let _ = complete_pending_size_topic(&mut out, has_size_patch);
                }
                scrub_answered_from_pending(&mut out);
                if out.has_scene() && out.interview.pending.is_empty() {
                    out.status = "ready".into();
                } else {
                    out.status = "interviewing".into();
                }
            } else {
                if out.interview.pending.is_empty() && !out.has_scene() {
                    out.interview.pending = default_pending_topics(msg)
                        .into_iter()
                        .filter(|t| !topic_already_answered(&out, t))
                        .collect();
                    let _ = complete_pending_size_topic(&mut out, has_size_patch);
                }
                scrub_answered_from_pending(&mut out);
                if out.has_scene() && out.interview.pending.is_empty() {
                    out.status = "ready".into();
                } else {
                    out.status = "interviewing".into();
                }
            }
        }
        Flow::Generate => {
            if looks_like_asset_tool_intent(msg) {
                // Confirm of pin/install must not append tool prose into the scene.
            } else if !genmeta::reuse_command_only(msg)
                && !wants_generate_anyway(msg)
                && !is_ready_confirm(msg)
            {
                let incoming = strip_prompt_label(msg);
                let interviewing = draft.status == "interviewing" || draft.status == "ready";
                // "generate it" is a picture ask with no new subject. Keep the scene.
                let scene_confirm = router::whole_message_render_confirm(msg);
                let explicit_new_render = interviewing
                    && media_ask_is_render(ask)
                    && !looks_like_open_media_request(msg)
                    && !scene_confirm;
                if out.prompt.trim().is_empty() {
                    out.prompt = incoming;
                } else if explicit_new_render {
                    // An explicit new render replaces the interview scene instead of appending to it.
                    out.prompt = incoming;
                } else if interviewing {
                    // Preserve interview / draftPatch assembly; merge short answers.
                    // A confirmation such as "generate it" is not part of the scene.
                    if !scene_confirm
                        && !prompt_already_contains(&out.prompt, &incoming)
                        && incoming.split_whitespace().count() <= 24
                        && !out.prompt.eq_ignore_ascii_case(&incoming)
                    {
                        out.prompt = format!("{}, {}", out.prompt.trim_end_matches('.'), incoming);
                    }
                    // else keep assembled prompt (draftPatch or prior interview)
                } else if looks_like_scene_brief(msg)
                    || ready_syntax(msg)
                    || media_ask_is_render(ask)
                {
                    // Fresh full scene / render ask replaces prior finished draft.
                    out.prompt = incoming;
                } else if !prompt_already_contains(&out.prompt, &incoming)
                    && incoming.split_whitespace().count() <= 24
                {
                    out.prompt = format!("{}, {}", out.prompt.trim_end_matches('.'), incoming);
                }
            }
            // Default still only when modality unset; never clobber gif/video/series
            // unless the user explicitly asked for a still (handled above).
            if out.modality.trim().is_empty() {
                out.modality = "picture".into();
            }
            out.status = "ready".into();
            out.interview.pending.clear();
        }
        Flow::Iterate => {
            // Bare ack after an image: leave draft untouched (do not mark ready).
            if is_ready_confirm(msg) && !wants_generate_anyway(msg) {
                return out;
            }
            if looks_like_asset_tool_intent(msg) {
                return out;
            }
            if looks_like_delta(msg)
                && !genmeta::settings_command_only(msg)
                && !genmeta::reuse_command_only(msg)
            {
                if out.prompt.trim().is_empty() {
                    out.prompt = msg.to_string();
                } else if !genmeta::wants_reuse(msg) && !prompt_already_contains(&out.prompt, msg) {
                    let base = out.prompt.trim_end_matches('.').to_string();
                    match follow_up_pose_clause(msg).map(str::trim) {
                        Some("") => {}
                        Some(clause) if !prompt_already_contains(&out.prompt, clause) => {
                            if scene_drops_outfit_tags(clause) {
                                let kept = drop_wardrobe_tokens(&base);
                                out.prompt = if kept.is_empty() {
                                    clause.to_string()
                                } else {
                                    pull_identity_forward(clause, &kept)
                                };
                            } else {
                                out.prompt = format!("{base}; {clause}");
                            }
                        }
                        Some(_) => {}
                        None => {
                            out.prompt = format!("{base}; {msg}");
                        }
                    }
                }
            } else if looks_like_scene_brief(msg) || ready_syntax(msg) {
                out.prompt = strip_prompt_label(msg);
            }
            out.status = "ready".into();
        }
    }
    out
}

/// True when an open or help-me request still has a default topic the user has
/// not answered. Auto/YOLO must not generate over that gap.
pub fn open_request_awaiting_answers(draft: &GenerateDraft, message: &str) -> bool {
    if wants_generate_anyway(message) || is_ready_confirm(message) {
        return false;
    }
    let lower = message.trim().to_ascii_lowercase();
    let starts_open = looks_like_open_media_request(message)
        || lower.starts_with("help me ")
        || lower.starts_with("help us ")
        || lower.starts_with("i want help")
        || lower.starts_with("can you help");
    if !starts_open {
        return false;
    }
    default_pending_topics(message)
        .iter()
        .any(|topic| !topic_already_answered(draft, topic))
}

/// Re-open default topics when a patch left an open request with nothing pending.
pub fn ensure_open_interview_topics(draft: &mut GenerateDraft, message: &str) {
    if !open_request_awaiting_answers(draft, message) {
        return;
    }
    if draft.interview.pending.is_empty() {
        draft.interview.pending = default_pending_topics(message)
            .into_iter()
            .filter(|topic| !topic_already_answered(draft, topic))
            .collect();
    }
    if !draft.interview.pending.is_empty() && draft.status == "ready" {
        draft.status = "interviewing".into();
    }
}

/// Put pending topics back when a patch removed them without recording an answer.
fn restore_wiped_pending(out: &mut GenerateDraft, prior: &GenerateDraft) {
    let missing: Vec<String> = prior
        .interview
        .pending
        .iter()
        .filter_map(|topic| {
            let key = normalize_topic_key(topic);
            if key.is_empty() {
                return None;
            }
            let still_pending = out
                .interview
                .pending
                .iter()
                .any(|pending| normalize_topic_key(pending) == key);
            if still_pending || topic_already_answered(out, &key) {
                None
            } else {
                Some(key)
            }
        })
        .collect();
    if missing.is_empty() {
        return;
    }
    // A missing sibling is appended so the current first pending topic stays the
    // answer target. If the patch dropped that target, restore it to the front.
    let prior_target = prior.interview.pending.iter().find_map(|topic| {
        let key = normalize_topic_key(topic);
        if key.is_empty() {
            None
        } else {
            Some(key)
        }
    });
    for key in missing {
        let target_was_dropped = prior_target.as_deref() == Some(key.as_str())
            && !out
                .interview
                .pending
                .iter()
                .any(|pending| normalize_topic_key(pending) == key);
        if target_was_dropped {
            out.interview.pending.insert(0, key);
        } else {
            out.interview.pending.push(key);
        }
    }
    if out.status == "ready" {
        out.status = "interviewing".into();
    }
}

/// Gate used by `/v1/chat`: bare ack after a finished image must not re-render.
/// Evaluated against the **incoming** session draft (before `apply_message`).
pub fn bare_ack_suppresses_generate(incoming: &GenerateDraft, message: &str) -> bool {
    is_ready_confirm(message)
        && incoming.has_last_artifact()
        && !incoming.is_ready_status()
        && !wants_generate_anyway(message)
}

fn prompt_already_contains(prompt: &str, fragment: &str) -> bool {
    let p = prompt.to_ascii_lowercase();
    let f = fragment.trim().to_ascii_lowercase();
    if f.is_empty() {
        return true;
    }
    p.contains(&f) || p.ends_with(&format!("; {f}")) || p.ends_with(&format!(", {f}"))
}

fn default_pending_topics(message: &str) -> Vec<String> {
    let lower = message.to_ascii_lowercase();
    let mut pending = Vec::new();
    // Subject-ish short asks still need setting + mood.
    if is_short_subject(message) || lower.contains("help me") || lower.contains("what should") {
        pending.push("subject".into());
        pending.push("setting".into());
        pending.push("mood".into());
    } else {
        pending.push("setting".into());
        pending.push("mood".into());
    }
    // Size / aspect asks should surface a size chip instead of being ignored.
    // Word boundaries only — "headphones" / "aspects" must not open a size interview.
    if genmeta::contains_word(&lower, "phone")
        || genmeta::contains_word(&lower, "iphone")
        || lower.contains("9:16")
        || lower.contains("16:9")
        || genmeta::contains_word(&lower, "aspect")
        || genmeta::contains_word(&lower, "wallpaper")
        || (genmeta::contains_word(&lower, "size")
            && (genmeta::contains_word(&lower, "portrait")
                || genmeta::contains_word(&lower, "landscape")
                || genmeta::contains_word(&lower, "square")
                || genmeta::contains_word(&lower, "format")
                || genmeta::contains_word(&lower, "resolution")))
    {
        pending.push("size".into());
    }
    pending
}

fn strip_prompt_label(message: &str) -> String {
    let mut t = message.trim().to_string();
    let lower = t.to_ascii_lowercase();
    for prefix in ["prompt:", "positive prompt:", "sd prompt:"] {
        if lower.starts_with(prefix) {
            t = t[prefix.len()..].trim().to_string();
            break;
        }
    }
    t
}

fn apply_gen_patch(meta: &mut DraftMeta, patch: &GenPatch) {
    if let Some(s) = &patch.sampler {
        meta.sampler = Some(s.clone());
    }
    if let Some(n) = patch.cfg {
        meta.cfg = Some(n);
    }
    if let Some(n) = patch.steps {
        meta.steps = Some(n);
    }
    if let Some(n) = patch.clip_skip {
        meta.clip_skip = Some(n);
    }
    if let Some(n) = patch.seed {
        meta.seed = Some(n);
    }
    if let Some(n) = patch.quantity {
        meta.quantity = Some(n);
    }
    if let Some(s) = &patch.size {
        if let Some(sz) = genmeta::clean_size(s) {
            meta.size = Some(sz);
        }
    }
    if let Some(s) = &patch.negative_prompt {
        meta.negative_prompt = Some(s.clone());
    }
}

/// Snapshot draft after a successful generate.
pub fn mark_generated(
    draft: &GenerateDraft,
    prompt: &str,
    artifact_id: Option<&str>,
) -> GenerateDraft {
    let mut out = draft.clone();
    if !prompt.trim().is_empty() {
        out.prompt = prompt.trim().to_string();
    }
    if let Some(id) = artifact_id.map(str::trim).filter(|s| !s.is_empty()) {
        out.last_artifact_id = Some(id.to_string());
    }
    out.status = "idle".into();
    out.interview.pending.clear();
    out.meta.series_count = None;
    out
}

/// Choose the diffusion prompt for a generate action.
/// Prefer the assembled draft scene. Only fall back to the user message when it
/// looks like a scene — never use pin/install/meta/complaint chatter as the prompt.
pub fn prompt_for_generate(draft: &GenerateDraft, message: &str) -> String {
    let draft_prompt = draft.prompt.trim();
    if !draft_prompt.is_empty() {
        return strip_agent_wrappers(draft_prompt);
    }
    let msg = message.trim();
    if msg.is_empty() {
        return String::new();
    }
    if looks_like_asset_tool_intent(msg) || router::message_is_chat_not_media(msg) {
        return String::new();
    }
    if wants_generate_anyway(msg) {
        return strip_generate_anyway(msg);
    }
    if counted_variation(msg).is_some()
        || locked_logo_ask(msg)
        || icon_ask_with_subject(msg)
        || (user_subject_token(msg).is_some()
            && (msg.to_ascii_lowercase().contains("portrait")
                || msg.to_ascii_lowercase().contains("exact words")))
    {
        return strip_agent_wrappers(msg);
    }
    if ready_syntax(msg) || looks_like_scene_brief(msg) || msg.split_whitespace().count() >= 8 {
        return strip_agent_wrappers(msg);
    }
    String::new()
}

fn strip_generate_anyway(message: &str) -> String {
    let mut text = message.trim().to_string();
    const KEYS: &[&str] = &[
        "go ahead and generate",
        "enough — generate",
        "enough, generate",
        "skip the questions",
        "no more questions",
        "just generate",
        "generate anyway",
        "generate now",
        "that's enough",
        "thats enough",
        "render it now",
        "make it now",
    ];
    loop {
        let lower = text.to_ascii_lowercase();
        let Some(key) = KEYS.iter().find(|k| lower.contains(*k)) else {
            break;
        };
        let idx = lower.find(key).unwrap_or(0);
        text = format!("{}{}", &text[..idx], &text[idx + key.len()..]);
    }
    text.trim()
        .trim_matches(|c: char| c == ',' || c == ':' || c == '.')
        .trim()
        .to_string()
}

/// Pin fields the generate path needs. Trigger words are resources, not the subject.
#[derive(Debug, Clone, Default)]
pub struct PinHint {
    pub name: String,
    pub scale: f64,
    pub path: Option<String>,
    pub trigger_word: Option<String>,
    pub subject: Option<String>,
    pub kind: Option<String>,
}

/// Whether converse should fan out Civitai lookup this turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LookupIntent {
    Skip,
    Search,
}

/// One chat line split for the agent vs the prompt generator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnParse {
    pub lookup: LookupIntent,
    pub scene: String,
    pub quantity: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinConflict {
    pub pin_subject: String,
    pub user_subject: String,
    pub pin_name: String,
    pub pin_path: Option<String>,
}

fn example_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .map(|w| w.trim_matches('-').to_ascii_lowercase())
        .filter(|w| w.starts_with("example-") && w.len() > "example-".len())
        .collect()
}

fn pin_role_token(token: &str) -> bool {
    const ROLES: &[&str] = &[
        "example-lora",
        "example-style",
        "example-character",
        "example-landscape",
        "example-pin",
    ];
    ROLES
        .iter()
        .any(|role| token == *role || token.starts_with(&format!("{role}-")))
        || token.contains("lora")
        || token.contains("style")
        || token.contains("landscape")
}

/// Character subject declared by a pin. Style and landscape pins do not declare one.
pub fn pin_character_subject(pin: &PinHint) -> Option<String> {
    let kind = pin.kind.as_deref().unwrap_or("").to_ascii_lowercase();
    let name = pin.name.to_ascii_lowercase();
    let generic = kind.is_empty() || kind == "lora" || kind == "lycoris";
    if kind.contains("style") || kind.contains("landscape") {
        return None;
    }
    if generic && (name.contains("style") || name.contains("landscape")) {
        return None;
    }
    if kind.is_empty() && (name.contains("style") || name.contains("landscape")) {
        return None;
    }
    if let Some(subject) = pin
        .subject
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(subject.to_ascii_lowercase());
    }
    let character =
        kind.contains("character") || name.contains("character") || name.contains("char");
    if !character {
        return None;
    }
    example_tokens(&pin.name)
        .into_iter()
        .find(|token| !pin_role_token(token))
}

fn declared_user_subject(text: &str, pins: &[PinHint]) -> Option<String> {
    let declared = pins.iter().any(|pin| {
        pin.subject
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty())
    });
    if !declared {
        return None;
    }
    let cleaned = text
        .trim()
        .trim_start_matches(|c: char| !c.is_ascii_alphanumeric())
        .to_ascii_lowercase();
    let stripped = cleaned
        .strip_prefix("draw a ")
        .or_else(|| cleaned.strip_prefix("draw "))
        .or_else(|| cleaned.strip_prefix("make a "))
        .unwrap_or(cleaned.as_str())
        .trim();
    if stripped.is_empty() || stripped.split_whitespace().count() > 8 {
        return None;
    }
    if pose_or_setting_cue(&stripped.to_ascii_lowercase()) {
        return None;
    }
    if !cleaned.contains("draw ")
        && example_tokens(&cleaned).is_empty()
        && stripped.contains(" and ")
    {
        return None;
    }
    if is_ready_confirm(text)
        || crate::router::message_is_chat_not_media(text)
        || matches!(
            stripped,
            "ok" | "okay" | "yes" | "yep" | "sure" | "thanks" | "thank you" | "no" | "nope"
        )
    {
        return None;
    }
    Some(stripped.to_string())
}

pub fn user_subject_for_ready(text: &str) -> Option<String> {
    user_subject_token(text)
}

pub fn ready_subject_ask(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    user_subject_token(message).is_some()
        && (lower.contains("portrait") || lower.contains("exact words"))
        && !looks_like_open_media_request(message)
}

fn user_subject_token(text: &str) -> Option<String> {
    example_tokens(text)
        .into_iter()
        .find(|token| !pin_role_token(token))
        .or_else(|| plain_subject_phrase(text))
}

fn plain_subject_phrase(text: &str) -> Option<String> {
    let lower = text.trim().to_ascii_lowercase();
    let markers = [" of a ", " of an ", " of the ", " of "];
    for marker in markers {
        if let Some(idx) = lower.find(marker) {
            let rest = lower[idx + marker.len()..]
                .split([',', '.', '?', '!'])
                .next()
                .unwrap_or("")
                .trim();
            let words: Vec<&str> = rest.split_whitespace().take(4).collect();
            if words.is_empty()
                || words
                    .iter()
                    .any(|w| pin_role_token(w) || w.contains("lora"))
            {
                continue;
            }
            // "feet out of frame" is a camera tag, not "a picture of frame".
            if lower[..idx].trim_end().ends_with("out") {
                continue;
            }
            let phrase = words.join(" ");
            if phrase.starts_with("example-") {
                continue;
            }
            return Some(phrase);
        }
    }
    None
}

/// One conflict when a character pin names a subject the user did not ask for.
pub fn pin_subject_conflict(
    message: &str,
    draft_prompt: &str,
    pins: &[PinHint],
) -> Option<PinConflict> {
    if pinned_character_pose_turn(message, pins) {
        if draft_prompt.trim().is_empty() || pinned_character_pose_turn(draft_prompt, pins) {
            return None;
        }
        let draft_user =
            user_subject_token(draft_prompt).or_else(|| declared_user_subject(draft_prompt, pins));
        let draft_matches_pin = draft_user.as_ref().is_some_and(|user| {
            pins.iter().any(|p| {
                pin_character_subject(p).is_some_and(|s| user == &s || phrase_present(user, &s))
            })
        });
        if draft_user.is_none() || draft_matches_pin {
            return None;
        }
    }
    let from_message = user_subject_token(message).or_else(|| {
        let draft_subject =
            user_subject_token(draft_prompt).or_else(|| declared_user_subject(draft_prompt, pins));
        // A setting answer such as "Outdoor daylight" is not a new subject.
        // "draw a dog" / "make a dog" still overrides the draft subject.
        let lower = message.to_ascii_lowercase();
        let names_subject =
            lower.contains("draw ") || lower.contains("make a ") || lower.contains("make an ");
        if draft_subject.is_some() && !names_subject {
            None
        } else {
            declared_user_subject(message, pins)
        }
    });
    let user = from_message
        .clone()
        .or_else(|| user_subject_token(draft_prompt))
        .or_else(|| declared_user_subject(draft_prompt, pins))?;
    for pin in pins {
        let Some(pin_subject) = pin_character_subject(pin) else {
            continue;
        };
        let matches_pin = user == pin_subject
            || phrase_present(&user, &pin_subject)
            || user
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
                .any(|word| word == pin_subject);
        if matches_pin {
            continue;
        }
        return Some(PinConflict {
            pin_subject,
            user_subject: user,
            pin_name: pin.name.clone(),
            pin_path: pin.path.clone(),
        });
    }
    None
}

pub fn pin_conflict_question(conflict: &PinConflict) -> Value {
    let keep = format!("{} in that style", conflict.user_subject);
    let swap = format!("{} instead", conflict.pin_subject);
    json!({
        "id": "pin-conflict",
        "topic": "pin-conflict",
        "text": format!(
            "The pinned character is {}, and the subject is {}. Which should we draw?",
            conflict.pin_subject, conflict.user_subject
        ),
        "allowCustom": true,
        "kind": "interview",
        "choices": [
            { "id": "keep", "label": keep, "value": keep },
            { "id": "pin", "label": swap, "value": swap },
            { "id": "unpin", "label": "Unpin", "value": "unpin" }
        ]
    })
}

pub fn pin_conflict_open(draft: &GenerateDraft) -> bool {
    draft
        .interview
        .pending
        .iter()
        .any(|t| t.eq_ignore_ascii_case("pin-conflict"))
        && !topic_already_answered(draft, "pin-conflict")
}

/// ASCII-case-insensitive, word-boundary match (used for pin triggers and lookup skip).
pub(crate) fn phrase_present(hay: &str, phrase: &str) -> bool {
    let hay = hay.to_ascii_lowercase();
    let phrase = phrase.to_ascii_lowercase();
    if phrase.is_empty() {
        return false;
    }
    let bytes = hay.as_bytes();
    let needle = phrase.as_bytes();
    let mut start = 0;
    while let Some(rel) = hay[start..].find(&phrase) {
        let idx = start + rel;
        let before_ok = idx == 0 || !boundary_char(bytes[idx - 1]);
        let end = idx + needle.len();
        let after_ok = end == bytes.len() || !boundary_char(bytes[end]);
        if before_ok && after_ok {
            return true;
        }
        start = idx + hay[idx..].chars().next().map(char::len_utf8).unwrap_or(1);
        if start >= hay.len() {
            break;
        }
    }
    false
}

fn boundary_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_role_token(hay: &str, needle: &str) -> bool {
    hay.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|t| t.eq_ignore_ascii_case(needle))
}

pub fn pin_is_style_or_landscape(pin: &PinHint) -> bool {
    let kind = pin.kind.as_deref().unwrap_or("");
    let name = pin.name.as_str();
    [
        "style",
        "landscape",
        "slider",
        "detailer",
        "lightning",
        "steps",
    ]
    .into_iter()
    .any(|role| has_role_token(kind, role) || has_role_token(name, role))
}

/// Catalog title before `(`, `~`, or `|`.
pub fn pin_headline(name: &str) -> Option<String> {
    let cut = name
        .split(['(', '~', '|', '・'])
        .next()
        .unwrap_or(name)
        .trim()
        .trim_end_matches(['-', '–', '—', ' ']);
    let count = cut.chars().count();
    if !(2..=80).contains(&count) {
        None
    } else {
        Some(cut.to_string())
    }
}

fn pin_paren_trigger(name: &str) -> Option<String> {
    let start = name.find('(')?;
    let rest = &name[start + 1..];
    let end = rest.find(')')?;
    let inner = rest[..end].trim();
    if inner.is_empty() || inner.chars().count() > 40 {
        return None;
    }
    if inner.chars().any(|c| c.is_ascii_digit()) {
        return None;
    }
    let lower = inner.to_ascii_lowercase();
    if lower.contains("outfit") || lower.contains("version") || lower.contains("style") {
        return None;
    }
    Some(inner.to_string())
}

pub fn pin_trigger_tokens(pin: &PinHint) -> Vec<String> {
    let mut listed = Vec::new();
    if let Some(raw) = pin.trigger_word.as_deref() {
        for trigger in raw.replace("||", ",").split(',') {
            let trigger = trigger.trim();
            if !trigger.is_empty() {
                listed.push(trigger.to_string());
            }
        }
    }
    if !listed.is_empty() {
        return listed;
    }
    if pin_is_style_or_landscape(pin) {
        return listed;
    }
    if let Some(headline) = pin_headline(&pin.name) {
        listed.push(headline);
    }
    if let Some(paren) = pin_paren_trigger(&pin.name) {
        if !listed.iter().any(|word| word.eq_ignore_ascii_case(&paren)) {
            listed.push(paren);
        }
    }
    listed
}

/// Skip first-turn Civitai lookup when a non-style pin already names the subject.
pub fn pin_covers_lookup(pins: &[PinHint], query: &str, message: &str) -> bool {
    let hay = format!("{query} {message}");
    pins.iter().any(|pin| {
        if pin_is_style_or_landscape(pin) {
            return false;
        }
        if let Some(headline) = pin_headline(&pin.name) {
            if headline.chars().count() >= 3 && phrase_present(&hay, &headline) {
                return true;
            }
        }
        pin.subject
            .as_deref()
            .map(str::trim)
            .filter(|s| s.chars().count() >= 3)
            .is_some_and(|s| phrase_present(&hay, s))
    })
}

pub fn scene_drops_outfit_tags(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    cue_word(&lower, "nude") || cue_word(&lower, "naked")
}

/// Follow-up iterates get a new seed. Keep the lock only when the user asked
/// to reuse settings or sent an explicit seed.
pub fn should_refresh_seed_for_follow_up(prompt: &str, reuse_meta: bool) -> bool {
    if reuse_meta || crate::genmeta::wants_reuse(prompt) {
        return false;
    }
    looks_like_delta(prompt) || scene_drops_outfit_tags(prompt)
}

fn anatomy_tag_duplicate(existing: &str, tag: &str) -> bool {
    existing.eq_ignore_ascii_case(tag)
        || phrase_present(existing, tag)
        || phrase_present(tag, existing)
}

fn insert_tags_after_nude(prompt: &str, tags: &[String]) -> String {
    if tags.is_empty() {
        return prompt.to_string();
    }
    let joined = tags.join(", ");
    // Split on ';' first so the anchor splice can never cross into the
    // scene clause (CLIP truncates the head, so anatomy tags must stay
    // there).
    let (head, tail) = match prompt.split_once(';') {
        Some((h, t)) => (h, Some(t)),
        None => (prompt, None),
    };
    let mut parts: Vec<String> = head
        .split(',')
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();
    let anchor = parts.iter().position(|p| {
        let t = p.to_ascii_lowercase();
        cue_word(&t, "nude") || cue_word(&t, "naked")
    });
    let head_out = match anchor {
        Some(i) => {
            parts.splice(i + 1..i + 1, tags.iter().cloned());
            parts.join(", ")
        }
        // No anchor in the head clause: keep the tags inside the head
        // rather than appending past the ';'.
        None if tail.is_none() => {
            let prompt = prompt.trim();
            if prompt.is_empty() {
                joined
            } else {
                format!("{joined}, {prompt}")
            }
        }
        None => {
            if head.trim().is_empty() {
                joined
            } else {
                format!("{}, {}", head.trim(), joined)
            }
        }
    };
    match tail {
        Some(t) if !t.trim().is_empty() => format!("{head_out}; {}", t.trim_start()),
        _ => head_out,
    }
}

fn cancel_prefix_token(part: &str) -> Option<String> {
    let lower = part.trim().to_ascii_lowercase();
    for prefix in ["no ", "not ", "false ", "remove ", "without "] {
        let Some(rest) = lower.strip_prefix(prefix) else {
            continue;
        };
        let rest = rest
            .trim_start_matches("a ")
            .trim_start_matches("an ")
            .trim_start_matches("the ")
            .trim();
        if rest.is_empty() || rest.split_whitespace().count() > 4 {
            continue;
        }
        return Some(rest.to_string());
    }
    None
}

/// Chat `no nipples` / `remove navel` / `false pussy` → bare tokens to drop.
pub fn prompt_cancel_tokens(ask: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in ask.split([',', ';']) {
        if let Some(tag) = cancel_prefix_token(part) {
            if !out.iter().any(|t: &String| t.eq_ignore_ascii_case(&tag)) {
                out.push(tag);
            }
        }
    }
    out
}

fn assumption_cancelled(ask: &str, negative: &str, tag: &str) -> bool {
    phrase_present(negative, tag)
        || prompt_cancel_tokens(ask)
            .iter()
            .any(|t| t.eq_ignore_ascii_case(tag) || phrase_present(t, tag))
}

/// Drop cancelled tokens (and `no X` clauses) from the built positive stamp.
pub fn drop_cancelled_tags(prompt: &str, cancels: &[String]) -> String {
    if cancels.is_empty() {
        return prompt.to_string();
    }
    prompt
        .split(',')
        .map(str::trim)
        .filter(|part| {
            if part.is_empty() {
                return false;
            }
            if cancel_prefix_token(part).is_some() {
                return false;
            }
            !cancels
                .iter()
                .any(|c| anatomy_tag_duplicate(part, c) || phrase_present(part, c))
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Generic nude: stamp common anatomy after `nude`. Cancelled tokens go to
/// negativePrompt instead of the positive stamp.
pub fn apply_adult_assumptions(
    prompt: &str,
    ask: &str,
    negative: &str,
    assumptions: &crate::tag_roles::AdultAssumptions,
) -> (String, Vec<String>) {
    if !scene_drops_outfit_tags(prompt) {
        return (prompt.to_string(), Vec::new());
    }
    let (girl, boy) = prompt_wants_girl_boy(prompt);
    let mut want: Vec<String> = assumptions.always.clone();
    if girl {
        want.extend(assumptions.girl.iter().cloned());
    }
    if boy {
        want.extend(assumptions.boy.iter().cloned());
    }
    let mut keep = Vec::new();
    let mut cancel = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for tag in want {
        let key = tag.to_ascii_lowercase();
        if seen.iter().any(|s| s == &key) {
            continue;
        }
        seen.push(key);
        if assumption_cancelled(ask, negative, &tag) {
            cancel.push(tag);
            continue;
        }
        if !phrase_present(prompt, &tag) {
            keep.push(tag);
        }
    }
    (insert_tags_after_nude(prompt, &keep), cancel)
}

pub(crate) fn looks_like_wardrobe_token(token: &str) -> bool {
    const MARK: &[&str] = &[
        "leotard",
        "cape",
        "hood",
        "dress",
        "uniform",
        "boots",
        "shirt",
        "skirt",
        "jacket",
        "coat",
        "sleeveless",
        "belt",
        "bodysuit",
        "tank top",
        "crop top",
        "pants",
        "shorts",
        "gloves",
        "shoes",
        "socks",
        "bra",
        "panties",
        "swimsuit",
        "bikini",
        "necktie",
        "scarf",
        "armor",
        "tights",
        "stockings",
        "hoodie",
        "sweater",
        "clothes",
        "clothing",
        "outfit",
    ];
    let t = token.trim().to_ascii_lowercase();
    MARK.iter().any(|m| {
        if m.contains(' ') {
            t.contains(m)
        } else {
            cue_word(&t, m)
        }
    })
}

fn drop_wardrobe_tokens(prompt: &str) -> String {
    prompt
        .split([',', ';'])
        .map(str::trim)
        .filter(|part| !part.is_empty() && !looks_like_wardrobe_token(part))
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) fn extra_is_appearance(token: &str) -> bool {
    let t = token.to_ascii_lowercase();
    t.contains("skin") || t.contains("hair") || t.contains("eye") || t.contains("jewel")
}

pub(crate) fn extra_is_identity(token: &str) -> bool {
    if extra_is_appearance(token) {
        return true;
    }
    const MARK: &[&str] = &[
        "cyclops", "lipstick", "makeup", "scar", "tattoo", "horns", "eyepatch", "freckles", "mole",
        "one-eye", "one eyed", "one eye",
    ];
    let t = token.trim().to_ascii_lowercase();
    MARK.iter().any(|m| {
        if m.contains(' ') {
            t.contains(m)
        } else {
            cue_word(&t, m)
        }
    })
}

fn pull_identity_forward(clause: &str, kept: &str) -> String {
    let mut id = Vec::new();
    let mut rest = Vec::new();
    for part in kept
        .split([',', ';'])
        .map(str::trim)
        .filter(|p| !p.is_empty())
    {
        if extra_is_identity(part) {
            id.push(part);
        } else {
            rest.push(part);
        }
    }
    let mut out = clause.trim().to_string();
    if !id.is_empty() {
        out = format!("{out}, {}", id.join(", "));
    }
    if !rest.is_empty() {
        out = format!("{out}; {}", rest.join(", "));
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CountGender {
    Girl,
    Boy,
    Other,
}

/// Danbooru `1girl` / `2boys` / `6+girls` / `girl` / `boy` (`^(?:\d+\+?)?(girl|boy|other)s?$`).
fn gender_count_kind(tag: &str) -> Option<CountGender> {
    let t = tag.trim().to_ascii_lowercase();
    if t.is_empty() {
        return None;
    }
    let rest = t.trim_start_matches(|c: char| c.is_ascii_digit() || c == '+');
    match rest {
        "girl" | "girls" => Some(CountGender::Girl),
        "boy" | "boys" => Some(CountGender::Boy),
        "other" | "others" => Some(CountGender::Other),
        _ => None,
    }
}

pub(crate) fn extra_is_composition(token: &str) -> bool {
    const CAMERA: &[&str] = &[
        "solo",
        "looking at viewer",
        "cowboy shot",
        "dutch angle",
        "upper body",
        "full body",
        "simple background",
        "white background",
        "dynamic pose",
        "head tilt",
        "from side",
        "from behind",
        "portrait",
        "standing",
        "sitting",
        "smile",
        "blush",
        "open mouth",
        "indoors",
        "outdoors",
    ];
    let t = token.trim().to_ascii_lowercase();
    t == "solo" || gender_count_kind(&t).is_some() || CAMERA.contains(&t.as_str())
}

fn prompt_wants_girl_boy(prompt: &str) -> (bool, bool) {
    let p = prompt.to_ascii_lowercase();
    let mut girl = cue_word(&p, "herself");
    let mut boy = cue_word(&p, "himself");
    for part in p.split(',') {
        for tok in part.split(|c: char| !(c.is_ascii_alphanumeric() || c == '+')) {
            match gender_count_kind(tok) {
                Some(CountGender::Girl) => girl = true,
                Some(CountGender::Boy) => boy = true,
                _ => {}
            }
        }
    }
    (girl, boy)
}

fn composition_conflicts(prompt: &str, tag: &str) -> bool {
    let (wants_girl, wants_boy) = prompt_wants_girl_boy(prompt);
    match gender_count_kind(tag) {
        Some(CountGender::Boy) => wants_girl && !wants_boy,
        Some(CountGender::Girl) => wants_boy && !wants_girl,
        _ => false,
    }
}

fn pin_trigger_slots(pin: &PinHint) -> Vec<Vec<String>> {
    let Some(raw) = pin.trigger_word.as_deref() else {
        return Vec::new();
    };
    raw.split("||")
        .map(|slot| {
            slot.split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .filter(|slot| !slot.is_empty())
        .collect()
}

fn stamp_slot_tokens(tokens: &[String], prompt: &str) -> Vec<String> {
    if tokens.is_empty() {
        return Vec::new();
    }
    let extras = &tokens[1..];
    let mentioned = extras.iter().any(|token| phrase_present(prompt, token));
    let restrict = mentioned || scene_drops_outfit_tags(prompt);
    let mut out = vec![tokens[0].clone()];
    for extra in extras {
        if phrase_present(prompt, extra) || extra_is_appearance(extra) || !restrict {
            out.push(extra.clone());
        }
    }
    out
}

/// Slot 0 is identity/activation (and a single-slot dump). Later trainedWords
/// slots are outfit/pose packs: keep a slot only when the request named it.
pub fn pin_stamp_tokens(pin: &PinHint, prompt: &str) -> Vec<String> {
    let slots = pin_trigger_slots(pin);
    if slots.is_empty() {
        return stamp_slot_tokens(&pin_trigger_tokens(pin), prompt);
    }
    let mut out = stamp_slot_tokens(&slots[0], prompt);
    for slot in slots.iter().skip(1) {
        if slot.iter().any(|token| phrase_present(prompt, token)) {
            for token in slot {
                if !out.iter().any(|have| have.eq_ignore_ascii_case(token)) {
                    out.push(token.clone());
                }
            }
        }
    }
    out
}

pub fn prompt_with_pin_triggers(prompt: &str, pins: &[PinHint]) -> String {
    let mut out = fill_pin_subject(prompt, pins);
    if out.is_empty() {
        return out;
    }
    for pin in pins {
        for trigger in pin_stamp_tokens(pin, &out) {
            if phrase_present(&out, &trigger) {
                continue;
            }
            out = format!("{out}, {trigger}");
        }
    }
    out
}

pub fn pin_list_value(pins: &[PinHint]) -> Value {
    json!(pins
        .iter()
        .map(|pin| {
            let trigger = pin
                .trigger_word
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| pin_trigger_tokens(pin).into_iter().next());
            json!({
                "name": pin.name,
                "scale": pin.scale,
                "path": pin.path,
                "triggerWord": trigger,
                "subject": pin.subject,
                "kind": pin.kind,
            })
        })
        .collect::<Vec<_>>())
}

/// Put the session pins on generate args and merge their triggers into the prompt.
pub fn should_merge_community_shared_tags(prompt: &str) -> bool {
    scene_drops_outfit_tags(prompt)
        || !crate::router::looks_like_tag_prompt(&prompt.to_ascii_lowercase())
}

pub fn merge_prompt_with_shared_tags(prompt: &str, tags: &[String]) -> String {
    let mut out = prompt.to_string();
    if tags.is_empty() {
        return out;
    }
    let restrict = scene_drops_outfit_tags(prompt);
    let mut anatomy: Vec<String> = Vec::new();
    for tag in tags {
        let tag = tag.trim();
        if tag.is_empty() || phrase_present(&out, tag) {
            continue;
        }
        if crate::civitai::is_boilerplate_quality_tag(&tag.to_ascii_lowercase()) {
            continue;
        }
        if composition_conflicts(&out, tag) {
            continue;
        }
        if restrict && looks_like_wardrobe_token(tag) {
            continue;
        }
        if out.is_empty() {
            out = tag.to_string();
        } else if restrict {
            // Defer so the whole anatomy block lands after the nude anchor
            // in input order (one splice keeps it ahead of CLIP truncation).
            if !anatomy.iter().any(|t| anatomy_tag_duplicate(t, tag)) {
                anatomy.push(tag.to_string());
            }
        } else {
            out = format!("{out}, {tag}");
        }
    }
    if restrict && !anatomy.is_empty() {
        let mut body = Vec::new();
        let mut camera = Vec::new();
        for tag in anatomy {
            if extra_is_composition(&tag) {
                camera.push(tag);
            } else {
                body.push(tag);
            }
        }
        body.extend(camera);
        out = insert_tags_after_nude(&out, &body);
    }
    out
}

fn drop_solo_when_mixed_counts(prompt: &str) -> String {
    let (wants_girl, wants_boy) = prompt_wants_girl_boy(prompt);
    if !(wants_girl && wants_boy) {
        return prompt.to_string();
    }
    prompt
        .split(',')
        .map(str::trim)
        .filter(|part| {
            let t = part.to_ascii_lowercase();
            t != "solo" && t != "solo focus"
        })
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn stamp_generate_pins(args: &mut Value, pins: &[PinHint]) {
    let Some(obj) = args.as_object_mut() else {
        return;
    };
    obj.insert("loras".into(), pin_list_value(pins));
    if let Some(prompt) = obj
        .get("prompt")
        .and_then(|v| v.as_str())
        .map(str::to_string)
    {
        let prompt = crate::genmeta::strip_a1111_resource_tags(&prompt);
        let prompt = prompt_with_pin_triggers(&prompt, pins);
        obj.insert("prompt".into(), json!(drop_solo_when_mixed_counts(&prompt)));
    }
    if let Some(goal) = obj.get("goal").and_then(|v| v.as_str()).map(str::to_string) {
        obj.insert("goal".into(), json!(prompt_with_pin_triggers(&goal, pins)));
    }
}

fn strip_ascii_prefix<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let n = prefix.len();
    let tb = text.as_bytes();
    let pb = prefix.as_bytes();
    if tb.len() < n || !tb[..n].eq_ignore_ascii_case(pb) || !text.is_char_boundary(n) {
        return None;
    }
    Some(text[n..].trim())
}

fn strip_generate_count(text: &str) -> Option<String> {
    let rest = strip_ascii_prefix(text, "generate ")?;
    strip_count_images(rest)
}

fn strip_count_images(text: &str) -> Option<String> {
    let mut parts = text.splitn(2, char::is_whitespace);
    let num = parts.next()?;
    let after_num = parts.next().unwrap_or("").trim();
    let num_ok = num.parse::<u32>().is_ok() || is_count_word(&num.to_ascii_lowercase());
    if !num_ok {
        return None;
    }
    if after_num.is_empty()
        || after_num.eq_ignore_ascii_case("images")
        || after_num.eq_ignore_ascii_case("image")
    {
        return Some(String::new());
    }
    for prefix in ["images of ", "image of ", "images ", "image "] {
        if let Some(scene) = strip_ascii_prefix(after_num, prefix) {
            return Some(scene.to_string());
        }
    }
    None
}

fn quantity_from_message(message: &str) -> Option<u32> {
    let lower = message.to_ascii_lowercase();
    for key in ["images", "quantity"] {
        if let Some(idx) = lower.find(key) {
            if let Some(tok) = lower[..idx].split_whitespace().last() {
                if let Ok(n) = tok.parse::<u32>() {
                    return Some(genmeta::clamp_quantity(n));
                }
            }
            if key == "quantity" {
                if let Some(tok) = lower[idx + key.len()..].split_whitespace().next() {
                    let tok = tok.trim_matches(|c: char| !c.is_ascii_digit());
                    if let Ok(n) = tok.parse::<u32>() {
                        return Some(genmeta::clamp_quantity(n));
                    }
                }
            }
        }
    }
    None
}

/// Drop converse/chat verbs so the prompt generator sees a scene.
pub fn strip_agent_wrappers(message: &str) -> String {
    let mut text = message.trim().to_string();
    const PREFIXES: &[&str] = &[
        "let's make some images of ",
        "lets make some images of ",
        "let's make some image of ",
        "lets make some image of ",
        "let's make an image of ",
        "lets make an image of ",
        "let's make a picture of ",
        "lets make a picture of ",
        "let's make ",
        "lets make ",
        "now generate a ",
        "now generate ",
        "generate another image of ",
        "generate an image of ",
        "another one of ",
        "another image of ",
    ];
    loop {
        let next = if let Some(rest) = strip_generate_count(&text) {
            rest
        } else if let Some(rest) = strip_count_images(&text) {
            rest
        } else {
            let lower = text.to_ascii_lowercase();
            PREFIXES
                .iter()
                .find_map(|prefix| {
                    lower
                        .starts_with(prefix)
                        .then(|| text[prefix.len()..].trim().to_string())
                })
                .unwrap_or_else(|| text.clone())
        };
        if next == text {
            break;
        }
        text = next.trim().to_string();
    }
    text
}

pub fn fill_pin_subject(scene: &str, pins: &[PinHint]) -> String {
    let trimmed = scene.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let Some(pin) = pins.iter().find(|p| !pin_is_style_or_landscape(p)) else {
        return trimmed.to_string();
    };
    let headline = pin_headline(&pin.name).unwrap_or_default();
    let subject = pin
        .subject
        .as_deref()
        .map(str::trim)
        .filter(|s| s.chars().count() >= 2)
        .unwrap_or(headline.as_str());
    let token = subject.split(',').next().unwrap_or(subject).trim();
    if subject.is_empty()
        || phrase_present(trimmed, subject)
        || (!token.is_empty() && phrase_present(trimmed, token))
    {
        return trimmed.to_string();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("her ") && her_pose_follow_up(trimmed) {
        let rest = trimmed.trim()[4..].trim();
        return format!("{token} {rest}");
    }
    if pin_reflexive_activity(&lower) || scene_only_for_pin(trimmed) {
        if token.is_empty() {
            return trimmed.to_string();
        }
        return format!("{token}, {trimmed}");
    }
    trimmed.to_string()
}

fn cue_word(lower: &str, needle: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == needle)
}

fn pin_reflexive_activity(lower: &str) -> bool {
    let reflexive = cue_word(lower, "herself") || cue_word(lower, "himself");
    if !reflexive {
        return false;
    }
    pose_or_setting_cue(lower) || cue_word(lower, "naked") || lower.contains("fingering")
}

fn her_pose_follow_up(message: &str) -> bool {
    if chat_or_tool_or_iterate(message) {
        return false;
    }
    let lower = message.trim().to_ascii_lowercase();
    if pin_reflexive_activity(&lower) {
        return true;
    }
    let rest = lower.strip_prefix("her ").map(str::trim).unwrap_or("");
    if rest.is_empty() {
        return false;
    }
    const POSE: &[&str] = &[
        "sitting", "standing", "smiling", "walking", "running", "lying", "kneeling", "posing",
        "leaning", "on ",
    ];
    POSE.iter().any(|p| rest.starts_with(p))
}

fn scene_only_for_pin(message: &str) -> bool {
    if chat_or_tool_or_iterate(message) {
        return false;
    }
    let n = message.split_whitespace().count();
    if !(3..=24).contains(&n) {
        return false;
    }
    let lower = message.to_ascii_lowercase();
    if lower.contains("draw ")
        || lower.contains("make a ")
        || lower.contains("make an ")
        || lower.contains("make the ")
        || lower.contains("make it ")
    {
        return false;
    }
    if lower.trim().starts_with("her ") && !her_pose_follow_up(message) {
        return false;
    }
    if !pose_or_setting_cue(lower.as_str()) {
        return false;
    }
    user_subject_token(message).is_none()
}

pub fn pinned_character_pose_turn(message: &str, pins: &[PinHint]) -> bool {
    let scene = strip_agent_wrappers(message);
    pins.iter().any(|p| pin_character_subject(p).is_some())
        && (scene_only_for_pin(&scene)
            || her_pose_follow_up(&scene)
            || follow_up_pose_clause(&scene).is_some_and(|rest| user_subject_token(rest).is_none()))
}

fn chat_or_tool_or_iterate(message: &str) -> bool {
    looks_like_open_media_request(message)
        || looks_like_asset_tool_intent(message)
        || crate::router::message_is_chat_not_media(message)
        || iterate_instruction(message)
}

fn iterate_instruction(message: &str) -> bool {
    let lower = message.trim().to_ascii_lowercase();
    lower.contains("make the ")
        || lower.contains("make it ")
        || lower.contains("warmer")
        || lower.contains("cooler")
}

fn pose_or_setting_cue(lower: &str) -> bool {
    const CUES: &[&str] = &[
        "standing",
        "sitting",
        "smiling",
        "balcony",
        "full body",
        "outdoor",
        "daylight",
        "portrait",
        "posing",
        "walking",
        "railing",
        "leaning",
        "rooftop",
        "night",
        "city light",
    ];
    CUES.iter().any(|c| {
        if c.chars().all(|ch| ch.is_ascii_alphabetic()) && c.len() <= 6 {
            cue_word(lower, c)
        } else {
            lower.contains(c)
        }
    })
}

fn pin_activation_in_text(pins: &[PinHint], text: &str) -> bool {
    pins.iter().any(|pin| {
        pin_trigger_tokens(pin)
            .first()
            .is_some_and(|token| phrase_present(text, token))
    })
}

/// Split one chat line: lookup/flow facts for the agent, scene for enhance/worker.
pub fn parse_turn(message: &str, pins: &[PinHint], prior: Option<&GenerateDraft>) -> TurnParse {
    let stripped = crate::genmeta::strip_a1111_resource_tags(message);
    let scene = fill_pin_subject(&strip_agent_wrappers(&stripped), pins);
    let covering_pin = pins.iter().any(|p| !pin_is_style_or_landscape(p));
    let tag_prompt = crate::router::looks_like_tag_prompt(&message.to_ascii_lowercase());
    let skip_lookup = pin_covers_lookup(pins, message, message)
        || (covering_pin
            && tag_prompt
            && pin_activation_in_text(pins, &stripped)
            && user_subject_token(&stripped).is_none())
        || (covering_pin
            && pinned_character_pose_turn(message, pins)
            && user_subject_token(message).is_none())
        || (prior.and_then(|d| d.last_artifact_id.as_ref()).is_some()
            && covering_pin
            && same_subject_follow_up(message));
    TurnParse {
        lookup: if skip_lookup {
            LookupIntent::Skip
        } else {
            LookupIntent::Search
        },
        scene,
        quantity: quantity_from_message(message),
    }
}

fn same_subject_follow_up(message: &str) -> bool {
    let lower = message.trim().to_ascii_lowercase();
    if lower.contains("another one") || lower.contains("another image") {
        return true;
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| matches!(w, "her" | "him" | "she" | "he" | "they" | "them"))
}

pub fn generator_prompt(parsed: &TurnParse, pins: &[PinHint]) -> String {
    prompt_with_pin_triggers(&parsed.scene, pins)
}

fn is_count_word(word: &str) -> bool {
    matches!(
        word,
        "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight"
    ) || (!word.is_empty() && word.chars().all(|c| c.is_ascii_digit()))
}

fn variation_token_index(lower: &str) -> Option<usize> {
    let mut quote = None;
    let mut last_word_start = 0;
    let mut last_word_end = 0;
    let mut in_word = false;
    let mut i = 0;
    while i < lower.len() {
        let ch = lower[i..].chars().next().unwrap_or('\0');
        let len = ch.len_utf8();
        if quote.is_none() && is_quote_mark(lower, i, ch) {
            quote = Some(ch);
            in_word = false;
            i += len;
            continue;
        }
        if quote == Some(ch) && is_quote_mark(lower, i, ch) {
            quote = None;
            in_word = false;
            i += len;
            continue;
        }
        if quote.is_some() || ch.is_whitespace() {
            in_word = false;
            i += len;
            continue;
        }
        if !in_word {
            in_word = true;
            if lower[i..].starts_with("variation")
                && is_count_word(&lower[last_word_start..last_word_end])
            {
                return Some(i);
            }
            last_word_start = i;
        }
        last_word_end = i + len;
        i += len;
    }
    None
}

pub fn counted_variation_number(message: &str) -> Option<u32> {
    let lower = message.to_ascii_lowercase();
    let idx = variation_token_index(&lower)?;
    let before = lower[..idx].trim();
    let word = before.split_whitespace().last()?;
    match word {
        "one" | "1" => Some(1),
        "two" | "2" => Some(2),
        "three" | "3" => Some(3),
        "four" | "4" => Some(4),
        "five" | "5" => Some(5),
        "six" | "6" => Some(6),
        "seven" | "7" => Some(7),
        "eight" | "8" => Some(8),
        other => other.parse().ok(),
    }
}

pub fn counted_variation(message: &str) -> Option<u32> {
    let lower = message.to_ascii_lowercase();
    let idx = variation_token_index(&lower)?;
    let before = lower[..idx].trim();
    let word = before.split_whitespace().last()?;
    let n = match word {
        "one" | "1" => 1,
        "two" | "2" => 2,
        "three" | "3" => 3,
        "four" | "4" => 4,
        "five" | "5" => 5,
        "six" | "6" => 6,
        "seven" | "7" => 7,
        "eight" | "8" => 8,
        other => other.parse().ok()?,
    };
    let scene = lower
        .split_once("variations of")
        .or_else(|| lower.split_once("variation of"))
        .map(|(_, rest)| rest.trim())
        .unwrap_or("");
    if user_subject_token(message).is_some() || !scene.is_empty() {
        Some(n)
    } else {
        None
    }
}

pub fn locked_logo_ask(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("logo")
        && (lower.contains("says") || lower.contains('"') || lower.contains("example"))
        && (lower.contains("square") || lower.contains("wide") || lower.contains("16:9"))
}

pub fn icon_ask_with_subject(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    (lower.contains("icon") || lower.contains("game icon")) && user_subject_token(message).is_some()
}

pub fn start_frame_id(session: Option<&Value>) -> Option<String> {
    let session = session?;
    let primary = session.get("startFrame").and_then(|v| {
        v.as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                v.get("id")
                    .and_then(|id| id.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
            })
    });
    primary.or_else(|| {
        session
            .get("startFrameId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    })
}

pub fn start_frame_subject(session: Option<&Value>) -> Option<String> {
    session
        .and_then(|s| s.get("startFrame"))
        .and_then(|v| v.get("subject"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn distinct_user_subjects(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for token in example_tokens(text) {
        if pin_role_token(&token) || out.iter().any(|seen| seen == &token) {
            continue;
        }
        out.push(token);
    }
    if out.len() >= 2 {
        let lower = text.to_ascii_lowercase();
        if let Some((left, right)) = split_outside_quotes(&lower, " or ") {
            let left_subject = example_tokens(left)
                .into_iter()
                .find(|token| !pin_role_token(token));
            let right_subject = example_tokens(right)
                .into_iter()
                .find(|token| !pin_role_token(token));
            if let (Some(first), Some(second)) = (left_subject, right_subject) {
                if first != second {
                    return vec![first, second];
                }
            }
            return Vec::new();
        }
        return out;
    }
    let lower = text.to_ascii_lowercase();
    let split = split_outside_quotes(&lower, " or ")
        .or_else(|| split_outside_quotes(&lower, ", no "))
        .or_else(|| split_outside_quotes(&lower, " no, "));
    if let Some((left, right)) = split {
        let right_subject = right.trim_start().starts_with("a ")
            || right.trim_start().starts_with("an ")
            || right.trim_start().starts_with("the ");
        let attribute = left.contains(" with ")
            || ((left.contains(" on ") || left.contains(" in ")) && !right_subject);
        if !attribute {
            let instruction = |side: &str| {
                !side.contains("portrait of")
                    && (side.contains("crop") || side.contains("use ") || side.contains("wider"))
            };
            if !instruction(left) && !instruction(right) {
                let first = plain_side(left);
                let second = plain_side(right);
                if let (Some(a), Some(b)) = (first, second) {
                    if a != b {
                        return vec![a, b];
                    }
                }
            }
        }
    }
    out
}

fn subject_name_char(c: char) -> bool {
    c.is_alphanumeric() || c == '-' || is_combining_mark(c)
}

fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

fn plain_side(text: &str) -> Option<String> {
    let words: Vec<&str> = text
        .split(|c: char| !subject_name_char(c))
        .filter(|w| !w.is_empty())
        .filter(|w| {
            !matches!(
                *w,
                "draw" | "make" | "a" | "an" | "the" | "or" | "you" | "pick" | "please" | "instead"
            )
        })
        .take(6)
        .collect();
    if words.is_empty() {
        return None;
    }
    if let Some(at) = words.iter().position(|word| *word == "of") {
        let rest: Vec<&str> = words.iter().skip(at + 1).copied().take(4).collect();
        if rest.is_empty() {
            return None;
        }
        return Some(rest.join(" "));
    }
    Some(words.join(" "))
}

/// `"` is always a quote. An apostrophe inside a word (`cat's`, `café's`) is text.
fn is_quote_mark(text: &str, index: usize, ch: char) -> bool {
    match ch {
        '"' => true,
        '\'' => {
            let before = text[..index]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_alphabetic());
            let after = text[index + ch.len_utf8()..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphabetic());
            !(before && after)
        }
        _ => false,
    }
}

fn quoted_at(text: &str, index: usize) -> bool {
    let mut quote = None;
    let mut at = 0;
    while at < text.len() && at < index {
        let ch = text[at..].chars().next().unwrap_or('\0');
        if quote.is_none() && is_quote_mark(text, at, ch) {
            quote = Some(ch);
        } else if quote == Some(ch) && is_quote_mark(text, at, ch) {
            quote = None;
        }
        at += ch.len_utf8();
    }
    quote.is_some()
}

/// Drop quoted spans so logo text such as `"WIDE"` is not an aspect cue.
pub(crate) fn without_quoted_spans(text: &str) -> String {
    let mut out = String::new();
    let mut quote = None;
    let mut index = 0;
    while index < text.len() {
        let ch = text[index..].chars().next().unwrap_or('\0');
        let len = ch.len_utf8();
        if quote.is_none() && is_quote_mark(text, index, ch) {
            quote = Some(ch);
            out.push(' ');
        } else if quote == Some(ch) && is_quote_mark(text, index, ch) {
            quote = None;
            out.push(' ');
        } else if quote.is_none() {
            out.push(ch);
        }
        index += len;
    }
    out
}

fn split_outside_quotes<'a>(text: &'a str, sep: &str) -> Option<(&'a str, &'a str)> {
    let mut quote = None;
    let mut index = 0;
    while index < text.len() {
        let ch = text[index..].chars().next()?;
        if quote.is_none() && is_quote_mark(text, index, ch) {
            quote = Some(ch);
        } else if quote == Some(ch) && is_quote_mark(text, index, ch) {
            quote = None;
        } else if quote.is_none() && text[index..].starts_with(sep) {
            return Some((&text[..index], &text[index + sep.len()..]));
        }
        index += ch.len_utf8();
    }
    None
}

/// Two named subjects joined by "or". One question picks which to draw.
pub fn either_subject_pair(message: &str) -> Option<(String, String)> {
    let lower = message.to_ascii_lowercase();
    split_outside_quotes(&lower, " or ")?;
    let subjects = distinct_user_subjects(message);
    if subjects.len() < 2 {
        return None;
    }
    Some((subjects[0].clone(), subjects[1].clone()))
}

/// A correction names a second subject. Ask which one to keep.
pub fn correction_subject_pair(message: &str) -> Option<(String, String)> {
    let lower = message.to_ascii_lowercase();
    if !(lower.contains(", no,") || lower.contains(" no,") || lower.contains("instead")) {
        return None;
    }
    let subjects = distinct_user_subjects(message);
    if subjects.len() < 2 {
        return None;
    }
    Some((subjects[0].clone(), subjects[1].clone()))
}

pub fn subject_choice_question(topic: &str, first: &str, second: &str, text: &str) -> Value {
    json!({
        "id": topic,
        "topic": topic,
        "text": text,
        "allowCustom": true,
        "kind": "interview",
        "choices": [
            { "id": "first", "label": first, "value": first },
            { "id": "second", "label": second, "value": second }
        ]
    })
}

pub fn looks_like_start_frame_motion(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    [
        "push in",
        "push-in",
        "pan ",
        "camera",
        "looks up",
        "looks left",
        "steam",
        "motion",
        "slow ",
    ]
    .iter()
    .any(|cue| lower.contains(cue))
}

/// Build generate_image / generate_video / run_session args from draft + message.
pub fn draft_to_generate_args(draft: &GenerateDraft, message: &str) -> (String, Value) {
    let prompt = prompt_for_generate(draft, message);
    let modality = draft.modality.as_str();
    let mut args = json!({
        "prompt": prompt,
        "batch": false,
    });
    if let Some(obj) = args.as_object_mut() {
        if let Some(e) = draft.enhance.as_deref().filter(|s| !s.is_empty()) {
            obj.insert("enhance".into(), json!(e));
        }
        if let Some(s) = draft.style_ref.as_deref().filter(|s| !s.is_empty()) {
            obj.insert("styleRef".into(), json!(s));
        }
        if let Some(s) = draft.meta.sampler.as_deref() {
            obj.insert("sampler".into(), json!(s));
        }
        if let Some(n) = draft.meta.cfg {
            obj.insert("cfg".into(), json!(n));
        }
        if let Some(n) = draft.meta.steps {
            obj.insert("steps".into(), json!(n));
        }
        if let Some(n) = draft.meta.clip_skip {
            obj.insert("clipSkip".into(), json!(n));
        }
        if let Some(s) = draft.meta.negative_prompt.as_deref() {
            obj.insert("negativePrompt".into(), json!(s));
        }
        if let Some(n) = draft.meta.seed {
            obj.insert("seed".into(), json!(n));
        }
        if let Some(s) = draft.meta.size.as_deref() {
            obj.insert("size".into(), json!(s));
        }
        if let Some(n) = draft
            .meta
            .quantity
            .or_else(|| quantity_from_message(message))
        {
            obj.insert("quantity".into(), json!(n));
        }
        if genmeta::wants_reuse(message) {
            obj.insert("reuse".into(), json!(true));
        }
        if draft.meta.sampler.is_some()
            || draft.meta.cfg.is_some()
            || draft.meta.steps.is_some()
            || draft.meta.clip_skip.is_some()
            || draft.meta.seed.is_some()
            || draft.meta.quantity.is_some()
        {
            obj.insert("persistMeta".into(), json!(true));
        }
    }

    if modality == "gif" || modality == "video" {
        if let Some(obj) = args.as_object_mut() {
            obj.insert("modality".into(), json!(modality));
        }
        ("generate_video".into(), args)
    } else if modality == "series"
        || message.to_ascii_lowercase().contains("variations")
        || counted_variation(message).is_some_and(|n| n > 1)
        || message.to_ascii_lowercase().contains("run session")
    {
        let mut series = json!({ "goal": prompt });
        if let (Some(src), Some(dst)) = (args.as_object(), series.as_object_mut()) {
            for (k, v) in src {
                if k != "prompt" && k != "batch" {
                    dst.insert(k.clone(), v.clone());
                }
            }
            if let Some(n) = draft.meta.series_count.filter(|n| *n > 1) {
                let n = genmeta::clamp_quantity(n);
                dst.insert("seriesCount".into(), json!(n));
                dst.insert("quantity".into(), json!(1));
            }
        }
        ("run_session".into(), series)
    } else {
        ("generate_image".into(), args)
    }
}

pub fn enhance_for_ready_message(message: &str) -> Option<&'static str> {
    let lower = message.trim().to_ascii_lowercase();
    if router::looks_like_tag_prompt(&lower)
        || lower.starts_with("prompt:")
        || lower.contains("exact words")
    {
        Some("off")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example_pin(name: &str, trigger: &str, subject: Option<&str>, kind: &str) -> PinHint {
        PinHint {
            name: name.into(),
            scale: 1.0,
            path: Some(format!("loras/{name}.safetensors")),
            trigger_word: Some(trigger.into()),
            subject: subject.map(str::to_string),
            kind: Some(kind.into()),
        }
    }

    fn nameless_pin(name: &str, kind: &str) -> PinHint {
        PinHint {
            name: name.into(),
            scale: 1.0,
            path: Some(format!("loras/{name}.safetensors")),
            trigger_word: None,
            subject: None,
            kind: Some(kind.into()),
        }
    }

    #[test]
    fn empty_character_pin_stamps_the_name_headline() {
        let pins = [nameless_pin(
            "example runner (テストランナー) ~ Example Series",
            "LORA",
        )];
        let prompt = prompt_with_pin_triggers(
            "Let's make some images of the example runner running in a race, Outdoor daylight",
            &pins,
        );
        assert!(
            prompt.to_ascii_lowercase().contains("example runner"),
            "{prompt}"
        );
        assert!(prompt.contains("テストランナー"), "{prompt}");
    }

    #[test]
    fn empty_style_pin_does_not_stamp_the_filename() {
        let pins = [nameless_pin("example-style-lora", "style")];
        let prompt = prompt_with_pin_triggers("example-blue-teapot", &pins);
        assert_eq!(prompt, "example-blue-teapot");
    }

    #[test]
    fn phrase_present_is_ascii_case_insensitive() {
        assert!(phrase_present(
            "Let's make some images of the example runner running in a race",
            "Example Runner",
        ));
        assert!(!phrase_present("category theory", "cat"));
    }

    #[test]
    fn pin_covers_lookup_when_the_headline_is_in_the_prompt() {
        let pins = [nameless_pin(
            "example runner (テストランナー) ~ Example Series",
            "LORA",
        )];
        assert!(pin_covers_lookup(
            &pins,
            "lets",
            "Let's make some images of the example runner running in a race",
        ));
        assert!(!pin_covers_lookup(
            &pins,
            "lets",
            "Let's make some images of a cat",
        ));
        let style = [nameless_pin("example-style-lora", "style")];
        assert!(!pin_covers_lookup(
            &style,
            "example runner",
            "Let's make some images of the example runner running in a race",
        ));
        let stylish = [nameless_pin("stylish girl example", "LORA")];
        assert!(!pin_is_style_or_landscape(&stylish[0]));
        let tool = [nameless_pin("example 8 steps", "LORA")];
        assert!(pin_is_style_or_landscape(&tool[0]));
        assert!(!pin_covers_lookup(
            &tool,
            "example runner",
            "Let's make some images of the example runner running in a race",
        ));
        assert!(pin_covers_lookup(
            &stylish,
            "stylish girl example",
            "Let's make some images of stylish girl example running",
        ));
        let titled = [nameless_pin(
            "Example Runner (テストランナー) ~ Example Series",
            "LORA",
        )];
        assert!(pin_covers_lookup(
            &titled,
            "lets",
            "Let's make some images of the example runner running in a race",
        ));
        let short_subject = PinHint {
            name: "example feline".into(),
            scale: 1.0,
            path: None,
            trigger_word: None,
            subject: Some("cat".into()),
            kind: Some("LORA".into()),
        };
        assert!(!pin_covers_lookup(
            &[short_subject],
            "category",
            "Let's look at category theory",
        ));
    }

    #[test]
    fn pin_triggers_stay_behind_the_user_subject() {
        let pins = [example_pin(
            "example-style-lora",
            "example_style",
            None,
            "style",
        )];
        let prompt = prompt_with_pin_triggers("example-blue-teapot", &pins);
        assert!(prompt.starts_with("example-blue-teapot"));
        assert!(prompt.contains("example_style"));
        assert!(!prompt.to_ascii_lowercase().contains("example-style-lora"));
        let again = prompt_with_pin_triggers(&prompt, &pins);
        assert_eq!(again.matches("example_style").count(), 1);
    }

    #[test]
    fn character_pin_conflicts_only_with_a_different_subject() {
        let pins = [example_pin(
            "example-character-lora",
            "example_trigger",
            Some("example-knight"),
            "character",
        )];
        assert!(pin_subject_conflict("example-knight, portrait", "", &pins).is_none());
        let conflict = pin_subject_conflict("example-red-fox", "", &pins).expect("conflict");
        assert_eq!(conflict.user_subject, "example-red-fox");
        let camera = "examplechar, 1girl, solo, grey skin, feet out of frame, standing";
        assert!(
            pin_subject_conflict(camera, "", &pins).is_none(),
            "out of frame should not be a subject"
        );
        assert_eq!(conflict.pin_subject, "example-knight");
        let question = pin_conflict_question(&conflict);
        assert_eq!(question["allowCustom"], true);
        assert_eq!(question["choices"].as_array().unwrap().len(), 3);
        assert_eq!(
            question["choices"][0]["value"],
            "example-red-fox in that style"
        );
        let style = [example_pin(
            "example-style-lora",
            "example_style",
            None,
            "style",
        )];
        assert!(pin_subject_conflict("example-red-fox", "", &style).is_none());
    }

    #[test]
    fn scene_only_after_character_pin_is_not_conflict() {
        let pins = [example_pin(
            "example-character-lora",
            "example_trigger",
            Some("example-knight"),
            "character",
        )];
        let pose = "standing on a balcony, smiling, full body";
        assert!(pin_subject_conflict(pose, "", &pins).is_none());
        assert!(pin_subject_conflict("her sitting on the railing", "", &pins).is_none());
        assert!(pin_subject_conflict("naked fingering herself", "", &pins).is_none());
        assert!(pin_subject_conflict(
            "another one, nude, 1girl, solo, looking at viewer",
            "example-knight standing on a balcony, smiling, full body",
            &pins,
        )
        .is_none());
        let competing = pin_subject_conflict(
            "another one, example-red-fox on the balcony",
            "example-knight standing on a balcony, smiling, full body",
            &pins,
        )
        .expect("named subject after another one still conflicts");
        assert_eq!(competing.user_subject, "example-red-fox");
        assert!(pin_subject_conflict(
            "the rooftop at night with city lights",
            "example-knight standing on a rooftop",
            &pins,
        )
        .is_none());
        let filled = fill_pin_subject(pose, &pins);
        assert!(
            filled.to_ascii_lowercase().contains("example-knight"),
            "{filled}"
        );
        assert!(filled.contains("standing on a balcony"), "{filled}");
        assert_eq!(classify(&filled, &GenerateDraft::default()), Flow::Generate);
        let her = fill_pin_subject("her sitting on the railing", &pins);
        assert!(
            her.to_ascii_lowercase().starts_with("example-knight"),
            "{her}"
        );
        assert!(!her.to_ascii_lowercase().starts_with("her "), "{her}");
        let once = fill_pin_subject(pose, &pins);
        assert_eq!(fill_pin_subject(&once, &pins), once);
        assert!(pin_subject_conflict("her sister in a dress", "", &pins).is_some());
        assert!(!fill_pin_subject("make it night", &pins)
            .to_ascii_lowercase()
            .contains("example-knight"));
        assert!(pin_subject_conflict(pose, "draw a dog", &pins).is_some());
        assert!(!fill_pin_subject("her looking at the docs", &pins)
            .to_ascii_lowercase()
            .contains("example-knight"));
        assert!(!fill_pin_subject("make the portrait warmer", &pins)
            .to_ascii_lowercase()
            .contains("example-knight"));
        let wrapped = "generate an image of standing on a balcony, smiling, full body";
        assert!(fill_pin_subject(&strip_agent_wrappers(wrapped), &pins)
            .to_ascii_lowercase()
            .contains("example-knight"));
        assert!(pinned_character_pose_turn(
            &strip_agent_wrappers(wrapped),
            &pins
        ));
        assert!(!pinned_character_pose_turn(
            "her sitting, make it warmer",
            &pins
        ));
        let filled = fill_pin_subject(pose, &pins);
        assert!(pin_subject_conflict(pose, pose, &pins).is_none());
        assert!(pin_subject_conflict(pose, &filled, &pins).is_none());
    }

    #[test]
    fn counted_variations_and_locked_logo_are_ready_asks() {
        let d = GenerateDraft::default();
        assert_eq!(
            counted_variation("four variations of example-red-fox"),
            Some(4)
        );
        assert_eq!(
            classify("four variations of example-red-fox", &d),
            Flow::Generate
        );
        assert_eq!(
            classify("logo that says EXAMPLE, flat vector, square", &d),
            Flow::Generate
        );
        assert_eq!(
            classify("game icon of example-blue-teapot", &d),
            Flow::Generate
        );
    }

    #[test]
    fn setting_answer_does_not_replace_the_draft_subject() {
        let pins = [example_pin(
            "cat-lora",
            "cat_trigger",
            Some("cat"),
            "character",
        )];
        assert!(pin_subject_conflict("Outdoor daylight", "Draw a cat", &pins).is_none());
        let conflict = pin_subject_conflict("draw a dog", "Draw a cat", &pins).expect("conflict");
        assert_eq!(conflict.user_subject, "dog");
        assert_eq!(conflict.pin_subject, "cat");
    }

    #[test]
    fn apostrophe_does_not_hide_a_later_variation_count() {
        assert_eq!(
            counted_variation("Draw a cat's portrait, four variations of the same scene"),
            Some(4)
        );
        assert_eq!(
            counted_variation("Draw example-cat, \"set 3 variations\", 2 variations of the scene"),
            Some(2)
        );
    }

    #[test]
    fn accented_subject_choices_keep_letters() {
        let pair = either_subject_pair("Draw a café or a crêpe").expect("pair");
        assert_eq!(pair.0, "café");
        assert_eq!(pair.1, "crêpe");
        let marked = either_subject_pair("Draw a cafe\u{0301} or a cre\u{0302}pe").expect("marks");
        assert_eq!(marked.0, "cafe\u{0301}");
        assert_eq!(marked.1, "cre\u{0302}pe");
    }

    #[test]
    fn held_series_count_rebuilds_the_session() {
        let draft = GenerateDraft {
            modality: "series".into(),
            prompt: "portrait of example-dog".into(),
            meta: DraftMeta {
                series_count: Some(4),
                ..Default::default()
            },
            ..Default::default()
        };
        let (ty, args) = draft_to_generate_args(&draft, "example-dog instead");
        assert_eq!(ty, "run_session");
        assert_eq!(args["seriesCount"], 4);
        assert_eq!(args["quantity"], 1);
        assert_eq!(args["goal"], "portrait of example-dog");
    }

    #[test]
    fn mark_generated_clears_held_series_count() {
        let draft = GenerateDraft {
            prompt: "portrait of example-dog".into(),
            meta: DraftMeta {
                series_count: Some(4),
                ..Default::default()
            },
            ..Default::default()
        };
        let out = mark_generated(&draft, "portrait of example-dog", Some("art-1"));
        assert_eq!(out.meta.series_count, None);
    }

    #[test]
    fn a_new_uncounted_run_session_clears_held_series_count() {
        let draft = GenerateDraft {
            prompt: "portrait of example-dog".into(),
            meta: DraftMeta {
                series_count: Some(4),
                ..Default::default()
            },
            ..Default::default()
        };
        let out = apply_message(
            &draft,
            "Run session: draw a cat in a forest",
            Flow::Generate,
        );
        assert_eq!(out.meta.series_count, None);
        let kept = apply_message(&draft, "example-dog instead", Flow::Interview);
        assert_eq!(kept.meta.series_count, Some(4));
    }

    #[test]
    fn short_subject_interviews() {
        let d = GenerateDraft::default();
        assert_eq!(classify("pixel hero", &d), Flow::Interview);
        assert_eq!(classify("Frankie Foster", &d), Flow::Interview);
        assert_eq!(
            classify("help me make a pixel game asset slime character", &d),
            Flow::Interview
        );
    }

    #[test]
    fn open_media_request_stays_interview() {
        let d = GenerateDraft::default();
        let msg = "Let's make some images of example-subject running in a race";
        assert!(!looks_like_scene_brief(msg));
        assert_eq!(classify(msg, &d), Flow::Interview);
        assert_eq!(
            classify(
                "lets make some pictures of example-hero in a quiet room",
                &d
            ),
            Flow::Interview
        );
        // A finished scene brief still generates. A direct draw request still generates.
        let scene =
            "example-subject running in a sunny race, motion blur, side view, track background";
        assert!(looks_like_scene_brief(scene));
        assert_eq!(classify(scene, &d), Flow::Generate);
        assert_eq!(
            classify("draw me a winged warrior by a canyon waterfall", &d),
            Flow::Generate
        );
        assert_eq!(
            classify(
                "Let's make some images of example-subject running in a race. generate anyway",
                &d
            ),
            Flow::Generate
        );
        let finished = "Let's make a small pixel-art slime monster standing in a mossy forest clearing, game asset style, front view, bright lighting";
        assert!(!looks_like_open_media_request(finished));
        assert_eq!(classify(finished, &d), Flow::Generate);
    }

    #[test]
    fn open_request_after_image_starts_fresh() {
        let d = GenerateDraft {
            prompt: "a pixel slime in a forest".into(),
            last_artifact_id: Some("example-artifact".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let msg = "Let's make some images of example-subject running in a race";
        assert_eq!(classify(msg, &d), Flow::Interview);
        let next = apply_message(&d, msg, Flow::Interview);
        assert_eq!(next.prompt, msg);
        assert_eq!(next.status, "interviewing");
        assert!(next.last_artifact_id.is_none());
        let night = "Let's make some images of example-castle at night";
        assert_eq!(classify(night, &d), Flow::Interview);
        assert_eq!(classify("Let's make it night", &d), Flow::Iterate);
        assert_eq!(classify("Let's make them brighter", &d), Flow::Iterate);
    }

    #[test]
    fn interview_delta_answer_is_saved() {
        let d = GenerateDraft {
            prompt: "Let's make some images of example-subject running in a race".into(),
            status: "interviewing".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let next = apply_message(&d, "make it night", Flow::Interview);
        assert!(next.prompt.to_ascii_lowercase().contains("make it night"));
        assert!(!next.interview.pending.iter().any(|t| t == "setting"));
    }

    #[test]
    fn interview_delta_answer_stays_interview_while_pending() {
        let d = GenerateDraft {
            prompt: "Let's make some images of example-subject running in a race".into(),
            status: "interviewing".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        assert_eq!(classify("make it night", &d), Flow::Interview);
    }

    #[test]
    fn interview_answer_merges_into_prompt() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "pixel slime".into(),
            ..Default::default()
        };
        let next = apply_message(
            &d,
            "forest clearing, cute front-view game sprite, bright colors",
            Flow::Generate,
        );
        assert!(next.prompt.to_ascii_lowercase().contains("pixel slime"));
        assert!(next.prompt.to_ascii_lowercase().contains("forest clearing"));
    }

    #[test]
    fn clear_render_generates() {
        let d = GenerateDraft::default();
        assert_eq!(
            classify("draw me a winged warrior by a canyon waterfall", &d),
            Flow::Generate
        );
    }

    #[test]
    fn scene_brief_generates() {
        let d = GenerateDraft::default();
        let scene = "a small pixel-art slime monster standing in a mossy forest clearing, game asset style, front view, bright lighting";
        assert!(looks_like_scene_brief(scene));
        assert_eq!(classify(scene, &d), Flow::Generate);
    }

    #[test]
    fn guidance_stays_interview() {
        let d = GenerateDraft::default();
        assert_eq!(
            classify("what LoRA would fit a Nordic look?", &d),
            Flow::Interview
        );
        assert_eq!(
            classify("help me decide on a pixel game asset", &d),
            Flow::Interview
        );
    }

    #[test]
    fn pin_lora_intent_does_not_pollute_prompt() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "cute slime enemy sprite for a 2D RPG".into(),
            ..Default::default()
        };
        let pin = "Pin the installed Illustrious LoRA \"pixel_character_sprite_illustrious.safetensors\" (CivitAI model 1936887) for this session at weight 0.7. Trigger words if useful: pixel_character_sprite, pixel art.";
        assert!(looks_like_asset_tool_intent(pin));
        assert_eq!(classify(pin, &d), Flow::Interview);
        let next = apply_message(&d, pin, Flow::Interview);
        assert_eq!(next.prompt, d.prompt);
        assert!(!next
            .prompt
            .to_ascii_lowercase()
            .contains("pin the installed"));
        // Confirm path (Generate flow) must not append either.
        let after_confirm = apply_message(&d, pin, Flow::Generate);
        assert_eq!(after_confirm.prompt, d.prompt);
        // Model draftPatch with pin prose must not overwrite a scene.
        let patched = merge_patch(
            &d,
            &serde_json::json!({ "prompt": pin, "status": "interviewing" }),
        );
        assert_eq!(patched.prompt, d.prompt);
        // Empty draft: pin prose must not become the scene either.
        let empty = GenerateDraft::default();
        let patched_empty = merge_patch(
            &empty,
            &serde_json::json!({ "prompt": pin, "status": "interviewing" }),
        );
        assert!(patched_empty.prompt.trim().is_empty());
        let applied_empty = apply_message(&empty, pin, Flow::Interview);
        assert!(applied_empty.prompt.trim().is_empty());
    }

    #[test]
    fn installed_phrase_is_pin_intent() {
        let msg = "I have it installed example-knight";
        assert!(looks_like_asset_tool_intent(msg));
        let empty = GenerateDraft::default();
        let next = apply_message(&empty, msg, Flow::Interview);
        assert!(
            !next.prompt.to_ascii_lowercase().contains("installed"),
            "{}",
            next.prompt
        );
        assert!(!looks_like_asset_tool_intent(
            "I have a balcony installed in the scene"
        ));
        assert!(!looks_like_asset_tool_intent(
            "I don't have it installed yet"
        ));
    }

    #[test]
    fn add_the_lora_pin_is_not_iterate_delta() {
        let d = GenerateDraft {
            prompt: "a pixel slime".into(),
            last_artifact_id: Some("abc".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let msg = "add the LoRA pixel_character_sprite and pin it for this session";
        assert!(looks_like_asset_tool_intent(msg));
        assert!(!looks_like_delta(msg));
        assert_eq!(classify(msg, &d), Flow::Interview);
    }

    #[test]
    fn generate_anyway_overrides() {
        let d = GenerateDraft::default();
        assert_eq!(classify("just generate", &d), Flow::Generate);
        assert_eq!(classify("generate anyway", &d), Flow::Generate);
    }

    #[test]
    fn iterate_when_prior_and_delta() {
        let d = GenerateDraft {
            prompt: "a pixel slime in a forest".into(),
            last_artifact_id: Some("abc".into()),
            status: "idle".into(),
            ..Default::default()
        };
        assert_eq!(classify("make it night", &d), Flow::Iterate);
        assert_eq!(classify("same settings", &d), Flow::Iterate);
        assert!(looks_like_delta("make it"));
        // Bare "make it" is also an obvious still (direct_media_ask) → Generate.
        // Refine last image sends "another one" (Iterate). This keeps "make it night".
    }

    #[test]
    fn another_one_pose_after_image_iterates() {
        let d = GenerateDraft {
            prompt: "a person standing on a balcony, smiling, full body".into(),
            last_artifact_id: Some("example-art".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let msg = "another one, sitting on the railing";
        assert!(looks_like_delta(msg));
        assert_eq!(classify(msg, &d), Flow::Iterate);
        let next = apply_message(&d, msg, Flow::Iterate);
        let p = next.prompt.to_ascii_lowercase();
        assert!(p.contains("sitting on the railing"), "{p}");
        assert!(!p.contains("another one"), "{p}");
        assert_eq!(next.status, "ready");
    }

    #[test]
    fn iterate_nude_puts_nude_ahead_of_the_prior_scene() {
        let d = GenerateDraft {
            prompt: "examplechar standing on a balcony, smiling, leotard, cape, hood, full body"
                .into(),
            last_artifact_id: Some("example-art".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let next = apply_message(&d, "another one, nude, 1girl, solo", Flow::Iterate);
        let p = next.prompt.to_ascii_lowercase();
        assert!(p.contains("nude"), "{p}");
        let nude_at = p.find("nude").unwrap();
        assert!(
            nude_at < 8,
            "nude must lead so CLIP does not truncate it: {p}"
        );
        assert!(!p.contains("leotard"), "{p}");
        assert!(!p.contains("cape"), "{p}");
        assert!(!p.contains("hood"), "{p}");
        assert!(
            p.contains("examplechar") || p.contains("balcony") || p.contains("smiling"),
            "{p}"
        );
        assert!(!looks_like_wardrobe_token("library"));
        assert!(!looks_like_wardrobe_token("escape"));
        assert!(looks_like_wardrobe_token("red dress"));
        let semi = drop_wardrobe_tokens("examplechar; leotard; balcony");
        assert!(!semi.to_ascii_lowercase().contains("leotard"), "{semi}");
        assert!(semi.to_ascii_lowercase().contains("examplechar"), "{semi}");
        let only_kit = GenerateDraft {
            prompt: "leotard, cape, hood".into(),
            last_artifact_id: Some("example-art".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let stripped = apply_message(&only_kit, "another one, nude, 1girl, solo", Flow::Iterate);
        let sl = stripped.prompt.to_ascii_lowercase();
        assert!(sl.contains("nude"), "{sl}");
        assert!(!sl.contains("leotard"), "{sl}");
        let ident = GenerateDraft {
            prompt:
                "examplechar standing on a balcony, smiling, leotard, cyclops, lipstick, one-eye"
                    .into(),
            last_artifact_id: Some("example-art".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let next = apply_message(&ident, "another one, nude, 1girl, solo", Flow::Iterate);
        let p = next.prompt.to_ascii_lowercase();
        let cyclops = p.find("cyclops").expect(&p);
        let lipstick = p.find("lipstick").expect(&p);
        let balcony = p.find("balcony").expect(&p);
        assert!(cyclops < balcony, "{p}");
        assert!(lipstick < balcony, "{p}");
    }

    #[test]
    fn follow_up_refreshes_locked_seed_unless_reuse_asked() {
        assert!(should_refresh_seed_for_follow_up(
            "another one, sitting on the railing",
            false
        ));
        assert!(should_refresh_seed_for_follow_up(
            "another one, nude, 1girl, solo, looking at viewer",
            false
        ));
        assert!(should_refresh_seed_for_follow_up("make it night", false));
        assert!(should_refresh_seed_for_follow_up("another one", false));
        assert!(!should_refresh_seed_for_follow_up(
            "examplechar standing on a balcony, smiling",
            false
        ));
        assert!(!should_refresh_seed_for_follow_up(
            "another one, sitting on the railing",
            true
        ));
        assert!(!should_refresh_seed_for_follow_up(
            "same seed, nude, 1girl, solo",
            false
        ));
    }

    #[test]
    fn bare_another_one_does_not_append_the_cue() {
        let d = GenerateDraft {
            prompt: "a person standing on a balcony".into(),
            last_artifact_id: Some("example-art".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let next = apply_message(&d, "another one", Flow::Iterate);
        assert_eq!(next.prompt, d.prompt);
        assert!(!next.prompt.to_ascii_lowercase().contains("another one"));
        assert_eq!(next.status, "ready");
        assert!(looks_like_delta("another one"));
        assert!(!looks_like_delta("another onesie on a bench"));
    }

    #[test]
    fn another_one_of_new_subject_is_not_a_delta() {
        assert!(!looks_like_delta("another one of a dragon in a cave"));
        let d = GenerateDraft {
            prompt: "a person standing on a balcony".into(),
            last_artifact_id: Some("example-art".into()),
            status: "idle".into(),
            ..Default::default()
        };
        assert_ne!(
            classify("another one of a dragon in a cave", &d),
            Flow::Iterate
        );
    }

    #[test]
    fn ok_after_generate_does_not_retrigger() {
        let d = GenerateDraft {
            prompt: "a pixel slime in a forest".into(),
            last_artifact_id: Some("abc".into()),
            status: "idle".into(),
            ..Default::default()
        };
        assert!(!d.is_ready_status());
        assert_ne!(classify("ok", &d), Flow::Generate);
        assert_ne!(classify("yes", &d), Flow::Generate);
        // Routes path: gate uses incoming draft; apply must not flip idle→ready on ack.
        assert!(bare_ack_suppresses_generate(&d, "ok"));
        assert!(bare_ack_suppresses_generate(&d, "yes"));
        let flow = classify("ok", &d);
        let after = apply_message(&d, "ok", flow);
        assert!(!after.is_ready_status(), "ack must not mark draft ready");
        // Simulate emit-generate condition from chat_run (gate from *incoming* draft).
        let would_emit = matches!(flow, Flow::Iterate | Flow::Generate)
            && !bare_ack_suppresses_generate(&d, "ok")
            && (after.has_scene() || (after.is_ready_status() && is_ready_confirm("ok")));
        assert!(!would_emit, "chat_run must not emit generate for bare ack");
    }

    #[test]
    fn help_me_after_image_replaces_prompt() {
        let d = GenerateDraft {
            prompt: "a pixel slime in a forest".into(),
            last_artifact_id: Some("abc".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let msg = "help me make a pixel game asset slime character";
        let next = apply_message(&d, msg, Flow::Interview);
        assert_eq!(next.prompt, msg);
        assert_eq!(next.status, "interviewing");
        assert!(!next.prompt.contains("forest"));
    }

    #[test]
    fn guidance_after_image_preserves_prompt() {
        let d = GenerateDraft {
            prompt: "a pixel slime in a forest".into(),
            last_artifact_id: Some("abc".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let next = apply_message(&d, "how should I improve this?", Flow::Interview);
        assert_eq!(next.prompt, "a pixel slime in a forest");
        assert_eq!(next.status, "idle");
    }

    #[test]
    fn interview_ack_after_image_preserves_prompt() {
        let d = GenerateDraft {
            prompt: "a pixel slime in a forest".into(),
            last_artifact_id: Some("abc".into()),
            status: "idle".into(),
            ..Default::default()
        };
        // Even if routed as Interview (e.g. mock), bare ack must not wipe the scene.
        let next = apply_message(&d, "ok", Flow::Interview);
        assert_eq!(next.prompt, "a pixel slime in a forest");
        assert_eq!(next.status, "idle");
    }

    #[test]
    fn motion_modality_preserved_on_generate_anyway() {
        let d = GenerateDraft {
            modality: "gif".into(),
            prompt: "a cat waving".into(),
            status: "ready".into(),
            ..Default::default()
        };
        let next = apply_message(&d, "just generate", Flow::Generate);
        assert_eq!(next.modality, "gif");
    }

    #[test]
    fn still_ask_overrides_gif_modality() {
        let d = GenerateDraft {
            modality: "gif".into(),
            prompt: "a cat waving".into(),
            status: "idle".into(),
            ..Default::default()
        };
        let next = apply_message(
            &d,
            "draw me a winged warrior by a canyon waterfall",
            Flow::Generate,
        );
        assert_eq!(next.modality, "picture");
    }

    #[test]
    fn ready_confirm_generates_when_explicitly_ready() {
        let d = GenerateDraft {
            prompt: "a pixel slime in a forest clearing, bright lighting".into(),
            status: "ready".into(),
            ..Default::default()
        };
        assert!(d.is_ready_status());
        assert_eq!(classify("go", &d), Flow::Generate);
    }

    #[test]
    fn iterate_delta_not_appended_twice() {
        let d = GenerateDraft {
            prompt: "a pixel slime".into(),
            last_artifact_id: Some("abc".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let once = apply_message(&d, "make it night", Flow::Iterate);
        assert_eq!(once.prompt.matches("make it night").count(), 1);
        let twice = apply_message(&once, "make it night", Flow::Iterate);
        assert_eq!(twice.prompt.matches("make it night").count(), 1);
    }

    #[test]
    fn new_subject_after_image_starts_fresh() {
        let d = GenerateDraft {
            prompt: "a pixel slime in a forest".into(),
            last_artifact_id: Some("abc".into()),
            status: "idle".into(),
            ..Default::default()
        };
        let next = apply_message(&d, "Frankie Foster", Flow::Interview);
        assert_eq!(next.prompt, "Frankie Foster");
        assert_eq!(next.status, "interviewing");
        assert!(!next.interview.pending.is_empty());
    }

    #[test]
    fn tag_prompt_is_ready() {
        let tags = "1girl, solo, blue hair, school uniform, looking at viewer, detailed background, masterpiece";
        assert!(ready_syntax(tags));
        assert_eq!(enhance_for_ready_message(tags), Some("off"));
    }

    #[test]
    fn merge_patch_and_mark_generated() {
        let base = GenerateDraft::default();
        let patched = merge_patch(
            &base,
            &json!({
                "prompt": "pixel slime",
                "interview": { "answered": ["subject"], "pending": ["mood"] },
                "status": "interviewing"
            }),
        );
        assert_eq!(patched.prompt, "pixel slime");
        assert_eq!(patched.interview.pending, vec!["mood".to_string()]);
        let done = mark_generated(&patched, "pixel slime at night", Some("art-1"));
        assert_eq!(done.last_artifact_id.as_deref(), Some("art-1"));
        assert!(done.interview.pending.is_empty());
        assert_eq!(done.status, "idle");
    }

    #[test]
    fn draft_to_args_image() {
        let d = GenerateDraft {
            prompt: "pixel hero idle".into(),
            meta: DraftMeta {
                steps: Some(28),
                ..Default::default()
            },
            ..Default::default()
        };
        let (ty, args) = draft_to_generate_args(&d, "go");
        assert_eq!(ty, "generate_image");
        assert_eq!(args["prompt"], "pixel hero idle");
        assert_eq!(args["steps"], 28);
    }

    #[test]
    fn normalize_interview_questions_caps_and_defaults() {
        let raw = json!([
            {
                "id": "setting",
                "topic": "setting",
                "text": "What setting?",
                "choices": [
                    { "id": "a", "label": "Outdoor", "value": "example-setting-outdoor" },
                    { "label": "Indoor" }
                ]
            },
            {
                "text": "Mood?",
                "allowCustom": false,
                "choices": [{ "id": "calm", "label": "Calm", "value": "example-mood-calm" }]
            },
            {
                "id": "extra1",
                "text": "Third?",
                "choices": [{ "id": "x", "label": "X", "value": "example-option-a" }]
            },
            {
                "id": "extra2",
                "text": "Dropped by cap",
                "choices": [{ "id": "y", "label": "Y", "value": "example-option-b" }]
            }
        ]);
        let qs = normalize_interview_questions(Some(&raw));
        assert_eq!(qs.len(), 3);
        assert_eq!(qs[0]["allowCustom"], true);
        assert_eq!(qs[0]["choices"][1]["value"], "Indoor");
        assert_eq!(qs[1]["allowCustom"], false);
        assert_eq!(qs[1]["id"], "q1");
    }

    #[test]
    fn fallback_interview_questions_uses_generic_chips() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let qs = fallback_interview_questions(&d, Flow::Interview);
        assert_eq!(qs.len(), 2);
        assert_eq!(qs[0]["topic"], "setting");
        assert_eq!(qs[0]["choices"][0]["value"], "Outdoor daylight");
        assert_eq!(qs[0]["choices"][0]["label"], "Outdoor daylight");
        assert!(qs[0]["allowCustom"].as_bool().unwrap());
        assert!(resolve_interview_questions(None, &d, Flow::Generate, false).is_empty());
        assert!(resolve_interview_questions(None, &d, Flow::Interview, true).is_empty());
    }

    #[test]
    fn size_interview_chips_send_wh_values() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            interview: DraftInterview {
                pending: vec!["size".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let qs = fallback_interview_questions(&d, Flow::Interview);
        assert_eq!(qs.len(), 1);
        assert_eq!(qs[0]["topic"], "size");
        let phone = &qs[0]["choices"][0];
        assert_eq!(phone["id"], "phone");
        assert_eq!(phone["value"], "768x1344");
        assert!(phone["label"].as_str().unwrap().contains("Phone"));
    }

    #[test]
    fn size_pending_uses_word_boundaries() {
        let phone = default_pending_topics("use phone size");
        assert!(phone.iter().any(|t| t == "size"));
        let headphones = default_pending_topics("draw cute headphones on a shelf");
        assert!(!headphones.iter().any(|t| t == "size"));
        let aspects = default_pending_topics("cover several aspects of the scene");
        assert!(!aspects.iter().any(|t| t == "size"));
    }

    #[test]
    fn typed_size_answer_clears_pending_size_topic() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject in a quiet room".into(),
            interview: DraftInterview {
                pending: vec!["size".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let out = apply_message(&d, "768 × 1344", Flow::Interview);
        assert_eq!(out.meta.size.as_deref(), Some("768x1344"));
        assert!(!out.interview.pending.iter().any(|t| t == "size"));
        assert!(out.interview.answered.iter().any(|t| t == "size"));
        assert!(out.interview.pending.iter().any(|t| t == "mood"));
    }

    #[test]
    fn typed_size_answer_clears_aspect_topic_without_eating_mood() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject in a quiet room".into(),
            interview: DraftInterview {
                pending: vec!["aspect".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let out = apply_message(&d, "768 × 1344 pixels", Flow::Interview);
        assert_eq!(out.meta.size.as_deref(), Some("768x1344"));
        assert!(!out.interview.pending.iter().any(|t| t == "aspect"));
        assert!(out.interview.answered.iter().any(|t| t == "aspect"));
        // Size answer must not also consume the next interview topic.
        assert!(out.interview.pending.iter().any(|t| t == "mood"));
        assert!(!out.interview.answered.iter().any(|t| t == "mood"));
    }

    #[test]
    fn opening_message_with_size_completes_new_size_topic() {
        let d = GenerateDraft::default();
        let out = apply_message(
            &d,
            "help me make a phone wallpaper at 768x1344",
            Flow::Interview,
        );
        assert_eq!(out.meta.size.as_deref(), Some("768x1344"));
        assert!(out.interview.answered.iter().any(|t| t == "size"));
        assert!(!out.interview.pending.iter().any(|t| t == "size"));
        // Other interview topics from the fresh ask remain open.
        assert!(out
            .interview
            .pending
            .iter()
            .any(|t| t == "subject" || t == "setting"));
    }

    #[test]
    fn auto_continue_ready_accepts_interviewing_with_empty_pending() {
        let mut d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example character standing in a quiet kitchen at dusk".into(),
            interview: DraftInterview {
                pending: vec![],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(d.is_auto_continue_ready());
        assert!(!d.is_ready_status());
        d.status = "idle".into();
        d.last_artifact_id = Some("example-artifact".into());
        assert!(
            !d.is_auto_continue_ready(),
            "post-generate idle must not auto-continue"
        );
        d.status = "ready".into();
        d.last_artifact_id = None;
        assert!(d.is_auto_continue_ready());
    }

    #[test]
    fn answered_topics_are_not_reasked() {
        let mut d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject in a quiet room".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        mark_topic_answered(&mut d, "setting");
        assert!(!d.interview.pending.iter().any(|t| t == "setting"));
        assert!(d.interview.answered.iter().any(|t| t == "setting"));
        // Stale pending that repeats an answered topic is scrubbed.
        d.interview.pending.push("subject".into());
        scrub_answered_from_pending(&mut d);
        assert!(!d.interview.pending.iter().any(|t| t == "subject"));

        let raw = json!([
            {
                "id": "setting",
                "topic": "setting",
                "text": "What setting?",
                "choices": [{ "id": "a", "label": "Outdoor daylight", "value": "Outdoor daylight" }]
            },
            {
                "id": "mood",
                "topic": "mood",
                "text": "What mood?",
                "choices": [{ "id": "b", "label": "Calm and soft", "value": "Calm and soft" }]
            }
        ]);
        let qs = resolve_interview_questions(Some(&raw), &d, Flow::Interview, false);
        assert_eq!(qs.len(), 1);
        assert_eq!(qs[0]["topic"], "mood");
    }

    #[test]
    fn short_interview_answer_advances_pending_topic() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject standing outdoors".into(),
            interview: DraftInterview {
                pending: vec!["mood".into(), "framing".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let next = apply_message(&d, "Calm and soft", Flow::Interview);
        assert!(next.interview.answered.iter().any(|t| t == "mood"));
        assert!(!next.interview.pending.iter().any(|t| t == "mood"));
        assert!(next.interview.pending.iter().any(|t| t == "framing"));
        assert!(next.prompt.to_ascii_lowercase().contains("calm"));
    }

    #[test]
    fn invented_race_moment_answer_advances_without_treating_it_as_open_media() {
        let msg = "Charging down the backstretch";
        assert!(!looks_like_open_media_request(msg));
        let d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "Let's make some images of the example runner running in a race".into(),
            interview: DraftInterview {
                pending: vec!["race-moment".into(), "outfit".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let next = apply_message(&d, msg, Flow::Interview);
        assert!(next.interview.answered.iter().any(|t| t == "race-moment"));
        assert!(!next.interview.pending.iter().any(|t| t == "race-moment"));
        assert!(next.interview.pending.iter().any(|t| t == "outfit"));
        assert!(next.prompt.to_ascii_lowercase().contains("backstretch"));
    }

    #[test]
    fn fallback_interview_questions_cover_invented_topics() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            interview: DraftInterview {
                pending: vec!["outfit".into(), "race-moment".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let qs = fallback_interview_questions(&d, Flow::Interview);
        assert!(
            qs.iter().any(|q| q["topic"] == "outfit"),
            "outfit chips missing: {qs:?}"
        );
        assert!(
            qs.iter().any(|q| q["topic"] == "race-moment"),
            "race-moment chips missing: {qs:?}"
        );
        for q in &qs {
            assert_eq!(q["allowCustom"], true);
        }
    }

    #[test]
    fn prompt_for_generate_skips_meta_and_tool_chatter() {
        let mut d = GenerateDraft::default();
        assert!(prompt_for_generate(&d, "I don't see the LoRA being used").is_empty());
        assert!(
            prompt_for_generate(&d, "pin the installed example-lora for this session").is_empty()
        );
        assert!(prompt_for_generate(
            &d,
            "example character sitting by a window with soft morning light"
        )
        .contains("example character"));
        d.prompt = "assembled example scene with warm lamp light".into();
        assert_eq!(
            prompt_for_generate(&d, "I don't see the LoRA being used"),
            "assembled example scene with warm lamp light"
        );
    }

    #[test]
    fn fresh_request_uses_pre_patch_finished_image() {
        let prior = GenerateDraft {
            prompt: "a pixel slime in a forest".into(),
            last_artifact_id: Some("example-artifact".into()),
            status: "idle".into(),
            interview: DraftInterview {
                answered: vec!["subject".into(), "setting".into()],
                pending: vec![],
                ..Default::default()
            },
            ..Default::default()
        };
        let msg = "Let's make some images of example-subject running in a race";
        let patched = merge_patch(
            &prior,
            &json!({
                "status": "interviewing",
                "prompt": format!("{}, {msg}", prior.prompt),
                "interview": { "pending": [], "answered": ["subject", "setting"] }
            }),
        );
        assert!(patched.last_artifact_id.is_some());
        let next = apply_message_with_prior(&patched, &prior, msg, Flow::Interview, true);
        assert_eq!(next.prompt, msg);
        assert_eq!(next.status, "interviewing");
        assert!(next.last_artifact_id.is_none());
        assert!(next.interview.answered.is_empty());
        assert!(!next.interview.pending.is_empty());
        assert!(!next.is_auto_continue_ready());
    }

    #[test]
    fn ordinary_answer_keeps_patched_interview() {
        let prior = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example subject standing outdoors".into(),
            interview: DraftInterview {
                pending: vec!["mood".into(), "framing".into()],
                answered: vec!["subject".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let patched = merge_patch(
            &prior,
            &json!({
                "status": "interviewing",
                "interview": {
                    "answered": ["subject", "mood"],
                    "pending": ["framing"]
                }
            }),
        );
        let next =
            apply_message_with_prior(&patched, &prior, "Calm and soft", Flow::Interview, false);
        assert!(next.interview.answered.iter().any(|t| t == "mood"));
        assert!(next.interview.pending.iter().any(|t| t == "framing"));
        assert!(next.prompt.to_ascii_lowercase().contains("calm"));
        assert_ne!(next.prompt, "Calm and soft");
        assert!(!next.is_auto_continue_ready());
    }

    #[test]
    fn open_request_patch_cannot_skip_topics() {
        let prior = GenerateDraft::default();
        let msg = "Let's make some images of a cat in a room";
        let patched = merge_patch(
            &prior,
            &json!({
                "prompt": "a cat in a room, soft window light, detailed fur",
                "status": "ready",
                "interview": { "pending": [], "answered": [] }
            }),
        );
        assert!(patched.is_auto_continue_ready());
        let next = apply_message_with_prior(&patched, &prior, msg, Flow::Interview, true);
        assert!(!next.interview.pending.is_empty());
        assert_eq!(next.status, "interviewing");
        assert!(next.last_artifact_id.is_none());
        assert!(open_request_awaiting_answers(&next, msg));
        assert!(!next.is_auto_continue_ready());
        assert!(next.prompt.to_ascii_lowercase().contains("cat"));
    }

    #[test]
    fn patched_prompt_that_already_holds_the_answer_still_completes_one_topic() {
        let prior = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example-subject running in a race".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let patched = merge_patch(
            &prior,
            &json!({
                "prompt": "example-subject running in a race, make it night",
                "status": "interviewing",
                "interview": { "pending": ["setting", "mood"], "answered": [] }
            }),
        );
        let next =
            apply_message_with_prior(&patched, &prior, "make it night", Flow::Interview, true);
        assert_eq!(
            next.prompt
                .to_ascii_lowercase()
                .matches("make it night")
                .count(),
            1
        );
        assert!(!next.interview.pending.iter().any(|t| t == "setting"));
        assert!(next.interview.answered.iter().any(|t| t == "setting"));
        assert!(next.interview.pending.iter().any(|t| t == "mood"));
        assert_eq!(next.status, "interviewing");

        let again = apply_message_with_prior(&next, &next, "make it night", Flow::Interview, true);
        assert!(again.interview.pending.iter().any(|t| t == "mood"));
        assert!(!again.interview.answered.iter().any(|t| t == "mood"));

        let rephrased_prior = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example-subject running in a race, make it night".into(),
            interview: DraftInterview {
                pending: vec!["mood".into()],
                answered: vec!["setting".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let rephrased = merge_patch(
            &rephrased_prior,
            &json!({
                "prompt": "example-subject running in a race, at night",
                "status": "interviewing",
                "interview": { "pending": ["mood"], "answered": ["setting"] }
            }),
        );
        let replay = apply_message_with_prior(
            &rephrased,
            &rephrased_prior,
            "make it night",
            Flow::Interview,
            true,
        );
        assert!(replay.interview.pending.iter().any(|t| t == "mood"));
        assert!(!replay.interview.answered.iter().any(|t| t == "mood"));
        assert!(replay.prompt.to_ascii_lowercase().contains("make it night"));
        assert_eq!(replay.status, "interviewing");

        let short_prior = GenerateDraft {
            status: "interviewing".into(),
            prompt: "pixel slime".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let copied = merge_patch(
            &short_prior,
            &json!({
                "prompt": "pixel slime in a forest",
                "status": "interviewing",
                "interview": { "pending": ["setting", "mood"], "answered": [] }
            }),
        );
        let completed = apply_message_with_prior(
            &copied,
            &short_prior,
            "pixel slime in a forest",
            Flow::Interview,
            true,
        );
        assert_eq!(completed.prompt, "pixel slime in a forest");
        assert!(!completed.interview.pending.iter().any(|t| t == "setting"));
        assert!(completed.interview.answered.iter().any(|t| t == "setting"));
        assert!(completed.interview.pending.iter().any(|t| t == "mood"));

        let mid_interview = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example-subject running in a race, night track".into(),
            interview: DraftInterview {
                pending: vec!["mood".into()],
                answered: vec!["setting".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let open = "Let's make a picture of a cat in a room";
        assert!(looks_like_open_media_request(open));
        let copied_open = merge_patch(
            &mid_interview,
            &json!({
                "prompt": open,
                "status": "interviewing",
                "interview": { "pending": ["mood"], "answered": ["setting"] }
            }),
        );
        let still_open =
            apply_message_with_prior(&copied_open, &mid_interview, open, Flow::Interview, true);
        assert!(still_open.interview.pending.iter().any(|t| t == "mood"));
        assert!(!still_open.interview.answered.iter().any(|t| t == "mood"));
        assert_eq!(still_open.status, "interviewing");
        assert!(!still_open.is_auto_continue_ready());
    }

    #[test]
    fn readiness_patch_cannot_drop_unanswered_topics() {
        let prior = GenerateDraft {
            status: "interviewing".into(),
            prompt: "Let's make some images of example-subject running in a race".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let patched = merge_patch(
            &prior,
            &json!({
                "status": "ready",
                "prompt": "example-subject running in a race, night track, dramatic lighting",
                "interview": { "pending": [], "answered": [] }
            }),
        );
        let next =
            apply_message_with_prior(&patched, &prior, "make it night", Flow::Interview, true);
        assert!(
            next.interview.pending.iter().any(|t| t == "mood")
                || next.interview.answered.iter().any(|t| t == "mood")
        );
        assert!(
            next.interview.pending.iter().any(|t| t == "setting")
                || next.interview.answered.iter().any(|t| t == "setting")
        );
        assert!(
            !next.interview.pending.is_empty(),
            "one answer must not finish both topics"
        );
        assert!(!next.is_auto_continue_ready());
        assert_eq!(next.status, "interviewing");
    }

    #[test]
    fn open_request_awaiting_answers_blocks_empty_ready_draft() {
        let msg = "Let's make some images of a cat in a room";
        let mut ready = GenerateDraft {
            status: "ready".into(),
            prompt: "a cat in a room, soft window light, detailed fur".into(),
            ..Default::default()
        };
        assert!(ready.is_auto_continue_ready());
        assert!(open_request_awaiting_answers(&ready, msg));
        ensure_open_interview_topics(&mut ready, msg);
        assert!(!ready.interview.pending.is_empty());
        assert_eq!(ready.status, "interviewing");
        assert!(!ready.is_auto_continue_ready());
        assert!(!open_request_awaiting_answers(
            &ready,
            "just generate the cat"
        ));
    }

    #[test]
    fn explicit_render_with_delta_word_is_not_an_interview_answer() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example-subject standing in a quiet room with window light".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(d.has_scene());
        assert!(looks_like_delta("draw a cat at night"));
        assert_eq!(classify("draw a cat at night", &d), Flow::Generate);
        assert_eq!(classify("draw a cat", &d), Flow::Generate);
        assert_eq!(classify("make it night", &d), Flow::Interview);
        assert_eq!(
            classify("Let's make some images of a cat at night", &d),
            Flow::Interview
        );
        let rendered = apply_message(&d, "draw a cat at night", Flow::Generate);
        let rendered_prompt = rendered.prompt.to_ascii_lowercase();
        assert!(rendered_prompt.contains("cat"));
        assert!(!rendered_prompt.contains("example-subject"));
        assert!(rendered.interview.pending.is_empty());
        assert_eq!(rendered.status, "ready");
    }

    #[test]
    fn whole_message_render_confirm_keeps_the_interview_scene() {
        let d = GenerateDraft {
            status: "interviewing".into(),
            prompt: "a blue dragon standing in a forest".into(),
            interview: DraftInterview {
                pending: vec!["mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        for msg in ["generate it", "draw it", "render it", "Generate it!"] {
            assert_eq!(classify(msg, &d), Flow::Generate, "{msg}");
            let next = apply_message(&d, msg, Flow::Generate);
            assert_eq!(next.prompt, d.prompt, "{msg}");
            assert_eq!(next.status, "ready", "{msg}");
            assert!(next.interview.pending.is_empty(), "{msg}");
            assert_eq!(prompt_for_generate(&next, msg), d.prompt, "{msg}");
        }
        let replaced = apply_message(&d, "draw a cat at night", Flow::Generate);
        let replaced_prompt = replaced.prompt.to_ascii_lowercase();
        assert!(replaced_prompt.contains("cat"));
        assert!(!replaced_prompt.contains("dragon"));
    }

    #[test]
    fn restored_size_topic_completes_from_typed_answer() {
        let prior = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example-subject standing in a room".into(),
            interview: DraftInterview {
                pending: vec!["mood".into(), "size".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let patched = GenerateDraft {
            status: "interviewing".into(),
            prompt: prior.prompt.clone(),
            interview: DraftInterview {
                pending: vec!["mood".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let next = apply_message_with_prior(&patched, &prior, "768 × 1344", Flow::Interview, true);
        assert_eq!(next.meta.size.as_deref(), Some("768x1344"));
        assert!(next.interview.answered.iter().any(|topic| topic == "size"));
        assert!(!next.interview.pending.iter().any(|topic| topic == "size"));
        assert!(next.interview.pending.iter().any(|topic| topic == "mood"));
    }

    #[test]
    fn restored_sibling_does_not_replace_the_current_answer_topic() {
        let prior = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example-subject standing outdoors".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into(), "framing".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let patched = GenerateDraft {
            status: "interviewing".into(),
            prompt: prior.prompt.clone(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "framing".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let next =
            apply_message_with_prior(&patched, &prior, "Outdoor daylight", Flow::Interview, true);
        assert!(next
            .interview
            .answered
            .iter()
            .any(|topic| topic == "setting"));
        assert!(!next
            .interview
            .pending
            .iter()
            .any(|topic| topic == "setting"));
        assert!(next.interview.pending.iter().any(|topic| topic == "mood"));
    }

    #[test]
    fn dropped_answer_target_is_restored_before_its_siblings() {
        let prior = GenerateDraft {
            status: "interviewing".into(),
            prompt: "example-subject standing outdoors".into(),
            interview: DraftInterview {
                pending: vec!["setting".into(), "mood".into(), "framing".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let patched = GenerateDraft {
            status: "interviewing".into(),
            prompt: prior.prompt.clone(),
            interview: DraftInterview {
                pending: vec!["mood".into(), "framing".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let next =
            apply_message_with_prior(&patched, &prior, "Outdoor daylight", Flow::Interview, true);
        assert!(next
            .interview
            .answered
            .iter()
            .any(|topic| topic == "setting"));
        assert!(!next
            .interview
            .pending
            .iter()
            .any(|topic| topic == "setting"));
        assert!(next.interview.pending.iter().any(|topic| topic == "mood"));
        assert!(!next.interview.answered.iter().any(|topic| topic == "mood"));
    }

    fn example_character_pin() -> PinHint {
        PinHint {
            name: "example runner (テストランナー) ~ Example Series | Illustrious".into(),
            scale: 1.0,
            path: Some("loras/example-runner.safetensors".into()),
            trigger_word: Some("examplechar".into()),
            subject: Some("example runner".into()),
            kind: Some("LORA".into()),
        }
    }

    #[test]
    fn parse_turn_opening_skips_lookup_and_strips_agent_verbs() {
        let pins = vec![example_character_pin()];
        let parsed = parse_turn(
            "Let's make some images of example runner running in a race",
            &pins,
            None,
        );
        assert_eq!(parsed.lookup, LookupIntent::Skip);
        let scene = parsed.scene.to_ascii_lowercase();
        assert!(scene.contains("running in a race"), "{scene}");
        assert!(!scene.contains("let's make"), "{scene}");
        assert!(!scene.contains("lets make"), "{scene}");
        assert!(!scene.contains("some images of"), "{scene}");
        let stamped = generator_prompt(&parsed, &pins);
        assert!(stamped.contains("examplechar"), "{stamped}");
        assert!(stamped.to_ascii_lowercase().contains("running in a race"));
    }

    #[test]
    fn parse_turn_follow_up_skips_lookup_and_keeps_pin_trigger() {
        let pins = vec![example_character_pin()];
        let prior = GenerateDraft {
            last_artifact_id: Some("example-artifact".into()),
            prompt: "example runner running in a race".into(),
            ..Default::default()
        };
        let parsed = parse_turn(
            "another one of her on the winner podium waving to the crowd",
            &pins,
            Some(&prior),
        );
        assert_eq!(parsed.lookup, LookupIntent::Skip);
        let scene = parsed.scene.to_ascii_lowercase();
        assert!(scene.contains("winner podium"), "{scene}");
        assert!(!scene.contains("another one of"), "{scene}");
        let stamped = generator_prompt(&parsed, &pins);
        assert!(stamped.contains("examplechar"), "{stamped}");
        assert!(stamped.to_ascii_lowercase().contains("podium"), "{stamped}");
        assert!(
            stamped.to_ascii_lowercase().contains("example runner"),
            "{stamped}"
        );
    }

    #[test]
    fn parse_turn_quantity_is_meta_not_scene_prose() {
        let pins = vec![example_character_pin()];
        let parsed = parse_turn(
            "generate 5 images of her on the track in different poses",
            &pins,
            Some(&GenerateDraft {
                last_artifact_id: Some("example-artifact".into()),
                ..Default::default()
            }),
        );
        assert_eq!(parsed.lookup, LookupIntent::Skip);
        assert_eq!(parsed.quantity, Some(4));
        let scene = parsed.scene.to_ascii_lowercase();
        assert!(scene.contains("track"), "{scene}");
        assert!(scene.contains("different poses"), "{scene}");
        assert!(!scene.contains("generate"), "{scene}");
        assert!(!scene.contains("5 images"), "{scene}");
        let stamped = generator_prompt(&parsed, &pins);
        assert!(stamped.contains("examplechar"), "{stamped}");
    }

    #[test]
    fn parse_turn_covering_pin_pose_skips_lookup() {
        let pins = vec![example_character_pin()];
        let parsed = parse_turn(
            "full body standing on a rooftop at night, smiling",
            &pins,
            None,
        );
        assert_eq!(parsed.lookup, LookupIntent::Skip);
    }

    #[test]
    fn parse_turn_named_new_subject_with_pose_still_looks_up() {
        let pins = vec![example_character_pin()];
        let parsed = parse_turn(
            "example-red-fox standing on a rooftop at night, smiling",
            &pins,
            None,
        );
        assert_eq!(parsed.lookup, LookupIntent::Search);
    }

    #[test]
    fn prompt_with_pin_triggers_skips_outfit_tags_on_a_nude_scene() {
        let pin = PinHint {
            name: "example runner (テストランナー) ~ Example Series | Illustrious".into(),
            scale: 1.0,
            path: Some("loras/example-runner.safetensors".into()),
            trigger_word: Some("examplechar, grey skin, leotard, boots,".into()),
            subject: Some("example runner".into()),
            kind: Some("LORA".into()),
        };
        let out = prompt_with_pin_triggers("nude, 1girl, on a rooftop", &[pin]);
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("examplechar"), "{out}");
        assert!(lower.contains("grey skin"), "{out}");
        assert!(!lower.contains("leotard"), "{out}");
        assert!(!lower.contains("boots"), "{out}");
    }

    #[test]
    fn prompt_with_pin_triggers_keeps_only_extras_named_in_the_request() {
        let pin = PinHint {
            name: "example runner (テストランナー) ~ Example Series | Illustrious".into(),
            scale: 1.0,
            path: Some("loras/example-runner.safetensors".into()),
            trigger_word: Some("examplechar, grey skin, leotard, boots,".into()),
            subject: Some("example runner".into()),
            kind: Some("LORA".into()),
        };
        let out = prompt_with_pin_triggers("leotard on a rooftop", &[pin]);
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("examplechar"), "{out}");
        assert!(lower.contains("grey skin"), "{out}");
        assert!(lower.contains("leotard"), "{out}");
        assert!(!lower.contains("boots"), "{out}");
    }

    #[test]
    fn prompt_with_pin_triggers_keeps_dump_when_request_has_no_wardrobe() {
        let pin = PinHint {
            name: "example runner (テストランナー) ~ Example Series | Illustrious".into(),
            scale: 1.0,
            path: Some("loras/example-runner.safetensors".into()),
            trigger_word: Some("examplechar, grey skin, leotard, boots,".into()),
            subject: Some("example runner".into()),
            kind: Some("LORA".into()),
        };
        let out = prompt_with_pin_triggers("standing on a rooftop, smiling", &[pin]);
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("examplechar"), "{out}");
        assert!(lower.contains("leotard"), "{out}");
        assert!(lower.contains("boots"), "{out}");
    }

    #[test]
    fn prompt_with_pin_triggers_keeps_named_trained_word_slots() {
        let pin = PinHint {
            name: "example runner (テストランナー) ~ Example Series | Illustrious".into(),
            scale: 1.0,
            path: Some("loras/example-runner.safetensors".into()),
            trigger_word: Some(
                "examplechar, grey skin || examplecasual, leotard, boots || holding staff".into(),
            ),
            subject: Some("example runner".into()),
            kind: Some("LORA".into()),
        };
        let nude = prompt_with_pin_triggers("nude on a rooftop", std::slice::from_ref(&pin));
        let nude_l = nude.to_ascii_lowercase();
        assert!(nude_l.contains("examplechar"), "{nude}");
        assert!(nude_l.contains("grey skin"), "{nude}");
        assert!(!nude_l.contains("leotard"), "{nude}");
        assert!(!nude_l.contains("examplecasual"), "{nude}");
        assert!(!nude_l.contains("holding staff"), "{nude}");
        let pack =
            prompt_with_pin_triggers("examplecasual on a rooftop", std::slice::from_ref(&pin));
        let pack_l = pack.to_ascii_lowercase();
        assert!(pack_l.contains("examplecasual"), "{pack}");
        assert!(pack_l.contains("leotard"), "{pack}");
        assert!(!pack_l.contains("holding staff"), "{pack}");
        let pose =
            prompt_with_pin_triggers("holding staff on a rooftop", std::slice::from_ref(&pin));
        let pose_l = pose.to_ascii_lowercase();
        assert!(pose_l.contains("holding staff"), "{pose}");
        assert!(!pose_l.contains("leotard"), "{pose}");
    }

    #[test]
    fn apply_adult_assumptions_stamps_girl_anatomy_and_cancels_to_negative() {
        let a = crate::tag_roles::AdultAssumptions::default().or_default();
        let (out, cancel) = apply_adult_assumptions(
            "nude, 1girl, solo",
            "another one, nude, 1girl, solo",
            "",
            &a,
        );
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("navel"), "{out}");
        assert!(lower.contains("nipples"), "{out}");
        assert!(lower.contains("pussy"), "{out}");
        assert!(!lower.contains("penis"), "{out}");
        assert!(cancel.is_empty(), "{cancel:?}");
        let (out, cancel) = apply_adult_assumptions(
            "nude, 1girl, solo",
            "another one, nude, 1girl, solo",
            "nipples",
            &a,
        );
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("navel"), "{out}");
        assert!(!lower.contains("nipples"), "{out}");
        assert_eq!(cancel, vec!["nipples".to_string()]);
        let (out, cancel) =
            apply_adult_assumptions("nude, 1boy, solo", "nude, 1boy", "pussy, nipples", &a);
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("penis"), "{out}");
        assert!(!lower.contains("nipples"), "{out}");
        assert!(!lower.contains("pussy"), "{out}");
        assert!(cancel.iter().any(|t| t == "nipples"), "{cancel:?}");
        let (sfw, cancel) =
            apply_adult_assumptions("1girl, solo, smile", "1girl, solo, smile", "", &a);
        assert!(!sfw.to_ascii_lowercase().contains("nipples"), "{sfw}");
        assert!(cancel.is_empty());
        let (skip, cancel) =
            apply_adult_assumptions("1girl, solo, smile", "another one, nude, 1girl", "", &a);
        assert_eq!(skip, "1girl, solo, smile");
        assert!(cancel.is_empty());
        let (out, cancel) = apply_adult_assumptions(
            "nude, 1girl, solo, nipples, navel",
            "another one, nude, 1girl, solo, no nipples",
            "",
            &a,
        );
        let stripped = drop_cancelled_tags(&out, &cancel);
        let lower = stripped.to_ascii_lowercase();
        assert!(lower.contains("navel"), "{stripped}");
        assert!(!lower.contains("nipples"), "{stripped}");
        assert!(!lower.contains("no nipples"), "{stripped}");
        assert!(cancel.iter().any(|t| t == "nipples"), "{cancel:?}");
    }

    #[test]
    fn correction_subject_pair_ignores_no_anatomy_tags() {
        assert!(correction_subject_pair("another one, nude, 1girl, solo, no nipples").is_none());
        assert!(
            correction_subject_pair("another one, nude, 1girl, solo, nipples, navel").is_none()
        );
        assert!(correction_subject_pair("Draw a cat, no, the dog").is_some());
    }

    #[test]
    fn merge_prompt_with_shared_tags_keeps_identity_drops_outfit_on_nude() {
        let out = merge_prompt_with_shared_tags(
            "nude on a rooftop, examplechar",
            &["grey skin".into(), "leotard".into(), "1girl".into()],
        );
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("grey skin"), "{out}");
        assert!(lower.contains("1girl"), "{out}");
        assert!(!lower.contains("leotard"), "{out}");
        let body = merge_prompt_with_shared_tags(
            "nude on a rooftop, examplechar",
            &["nipples".into(), "navel".into(), "leotard".into()],
        );
        let body_l = body.to_ascii_lowercase();
        assert!(body_l.contains("nipples"), "{body}");
        assert!(body_l.contains("navel"), "{body}");
        assert!(!body_l.contains("leotard"), "{body}");
        let iterate = merge_prompt_with_shared_tags(
            "nude, 1girl, solo, looking at viewer, cyclops; examplechar standing on a balcony, smiling",
            &["nipples".into(), "navel".into()],
        );
        let iterate_l = iterate.to_ascii_lowercase();
        let nipples_at = iterate_l.find("nipples").expect(&iterate);
        let balcony_at = iterate_l.find("balcony").expect(&iterate);
        assert!(nipples_at < balcony_at, "{iterate}");
    }

    #[test]
    fn merge_prompt_with_shared_tags_preserves_anatomy_order_on_nude() {
        let out =
            merge_prompt_with_shared_tags("nude, 1girl, solo", &["navel".into(), "nipples".into()]);
        let lower = out.to_ascii_lowercase();
        let navel_at = lower.find("navel").expect(&out);
        let nipples_at = lower.find("nipples").expect(&out);
        assert!(navel_at < nipples_at, "{out}");
        assert!(lower.starts_with("nude, navel, nipples"), "{out}");
    }

    #[test]
    fn merge_prompt_with_shared_tags_puts_anatomy_before_camera_on_nude() {
        let out = merge_prompt_with_shared_tags(
            "nude, 1girl, solo, looking at viewer, cyclops; examplechar standing on a balcony",
            &[
                "cowboy shot".into(),
                "smile".into(),
                "simple background".into(),
                "indoors".into(),
                "nipples".into(),
                "navel".into(),
                "long hair".into(),
            ],
        );
        let lower = out.to_ascii_lowercase();
        let nipples_at = lower.find("nipples").expect(&out);
        let navel_at = lower.find("navel").expect(&out);
        let cowboy_at = lower.find("cowboy shot").expect(&out);
        let semi = lower.find(';').expect(&out);
        assert!(nipples_at < cowboy_at, "{out}");
        assert!(navel_at < cowboy_at, "{out}");
        assert!(nipples_at < semi, "{out}");
        assert!(lower.contains("cowboy shot"), "{out}");
        assert!(lower.contains("long hair"), "{out}");
    }

    #[test]
    fn insert_tags_after_nude_falls_back_inside_head_clause() {
        let tags = vec!["nipples".to_string()];
        let out = insert_tags_after_nude("1girl, balcony; smiling, outdoors", &tags);
        assert_eq!(out, "1girl, balcony, nipples; smiling, outdoors");
        let out = insert_tags_after_nude("1girl, balcony", &tags);
        assert_eq!(out, "nipples, 1girl, balcony");
        let out = insert_tags_after_nude("1girl, balcony", &[]);
        assert_eq!(out, "1girl, balcony");
    }

    #[test]
    fn insert_tags_after_nude_never_splices_past_the_semicolon() {
        let tags = vec!["nipples".to_string()];
        // Anchor shares its comma part with the scene clause.
        let out = insert_tags_after_nude("nude examplechar; smiling, outdoors", &tags);
        assert_eq!(out, "nude examplechar, nipples; smiling, outdoors");
        // Anchor only exists in the scene clause: tags still stay in head.
        let out = insert_tags_after_nude("1girl, balcony; nude examplechar", &tags);
        assert_eq!(out, "1girl, balcony, nipples; nude examplechar");
    }

    #[test]
    fn merge_prompt_with_shared_tags_keeps_fallback_anatomy_in_head_clause() {
        let out = merge_prompt_with_shared_tags(
            "1girl, balcony; nude examplechar smiling",
            &["nipples".into(), "navel".into()],
        );
        let semi = out.find(';').expect(&out);
        let lower = out.to_ascii_lowercase();
        let nipples_at = lower.find("nipples").expect(&out);
        let navel_at = lower.find("navel").expect(&out);
        assert!(nipples_at < semi, "{out}");
        assert!(navel_at < semi, "{out}");
        assert!(nipples_at < navel_at, "{out}");
    }

    #[test]
    fn merge_prompt_with_shared_tags_keeps_community_camera_tags_on_nude() {
        let out = merge_prompt_with_shared_tags(
            "nude on a rooftop, examplechar",
            &[
                "looking at viewer".into(),
                "cowboy shot".into(),
                "dress".into(),
            ],
        );
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("looking at viewer"), "{out}");
        assert!(lower.contains("cowboy shot"), "{out}");
        assert!(!lower.contains("dress"), "{out}");
    }

    #[test]
    fn should_merge_community_shared_tags_skips_copied_tag_soup() {
        assert!(!should_merge_community_shared_tags(
            "masterpiece, best quality, 1girl, solo, examplechar, grey skin, looking at viewer",
        ));
        assert!(should_merge_community_shared_tags(
            "nude on a rooftop, fingering herself",
        ));
        assert!(should_merge_community_shared_tags(
            "nude, 1girl, solo, looking at viewer",
        ));
    }

    #[test]
    fn merge_prompt_with_shared_tags_drops_quality_fluff() {
        let out = merge_prompt_with_shared_tags(
            "nude on a rooftop, examplechar",
            &[
                "masterpiece".into(),
                "best quality".into(),
                "high quality".into(),
                "looking at viewer".into(),
            ],
        );
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("looking at viewer"), "{out}");
        assert!(!lower.contains("masterpiece"), "{out}");
        assert!(!lower.contains("best quality"), "{out}");
        assert!(!lower.contains("high quality"), "{out}");
    }

    #[test]
    fn merge_prompt_with_shared_tags_drops_conflicting_boy_on_herself() {
        let out = merge_prompt_with_shared_tags(
            "nude on a rooftop, fingering herself, examplechar",
            &[
                "grey skin".into(),
                "1girl".into(),
                "1boy".into(),
                "leotard".into(),
            ],
        );
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("1girl"), "{out}");
        assert!(lower.contains("grey skin"), "{out}");
        assert!(!lower.contains("1boy"), "{out}");
        assert!(!lower.contains("leotard"), "{out}");
    }

    #[test]
    fn merge_prompt_with_shared_tags_drops_conflicting_girl_on_himself() {
        let out = merge_prompt_with_shared_tags(
            "nude on a rooftop, himself, examplechar",
            &["1boy".into(), "1girl".into(), "grey skin".into()],
        );
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("1boy"), "{out}");
        assert!(lower.contains("grey skin"), "{out}");
        assert!(!lower.contains("1girl"), "{out}");
    }

    #[test]
    fn merge_prompt_with_shared_tags_drops_count_variants_and_bare_words() {
        let girl_scene = merge_prompt_with_shared_tags(
            "nude, herself, examplechar",
            &["2boys".into(), "3girls".into(), "boy".into()],
        );
        let g = girl_scene.to_ascii_lowercase();
        assert!(!g.contains("2boys"), "{girl_scene}");
        assert!(!g.split(',').any(|t| t.trim() == "boy"), "{girl_scene}");
        assert!(g.contains("3girls"), "{girl_scene}");
        let boy_scene = merge_prompt_with_shared_tags(
            "nude, himself, examplechar",
            &[
                "2girls".into(),
                "6+girls".into(),
                "girl".into(),
                "1boy".into(),
            ],
        );
        let b = boy_scene.to_ascii_lowercase();
        assert!(!b.contains("2girls"), "{boy_scene}");
        assert!(!b.contains("6+girls"), "{boy_scene}");
        assert!(!b.split(',').any(|t| t.trim() == "girl"), "{boy_scene}");
        assert!(b.contains("1boy"), "{boy_scene}");
    }

    #[test]
    fn fill_pin_subject_keeps_full_body_on_reflexive_pose() {
        let pins = vec![example_character_pin()];
        let out = fill_pin_subject(
            "full body, nude, rooftop at night, fingering herself",
            &pins,
        );
        let lower = out.to_ascii_lowercase();
        assert!(lower.contains("full body"), "{out}");
        assert!(!lower.starts_with("examplechar body"), "{out}");
        assert!(!lower.starts_with("example runner body"), "{out}");
    }

    #[test]
    fn parse_turn_out_of_frame_on_covering_pin_skips_lookup() {
        let pins = vec![example_character_pin()];
        let parsed = parse_turn(
            "masterpiece, examplechar, 1girl, solo, grey skin, feet out of frame, standing",
            &pins,
            None,
        );
        assert_eq!(parsed.lookup, LookupIntent::Skip);
        assert!(
            parsed
                .scene
                .to_ascii_lowercase()
                .contains("feet out of frame"),
            "{}",
            parsed.scene
        );
    }

    #[test]
    fn parse_turn_community_tag_prompt_on_covering_pin_skips_lookup() {
        let pins = vec![example_character_pin()];
        let parsed = parse_turn(
            "masterpiece, best quality, <lora:example-runner:0.8>, examplechar, 1girl, solo, 1boy, grey skin",
            &pins,
            None,
        );
        assert_eq!(parsed.lookup, LookupIntent::Skip);
        assert!(
            !parsed.scene.to_ascii_lowercase().contains("<lora:"),
            "{}",
            parsed.scene
        );
    }

    #[test]
    fn parse_turn_tag_prompt_new_example_subject_still_looks_up() {
        let pins = vec![example_character_pin()];
        let parsed = parse_turn(
            "masterpiece, best quality, example-red-fox, 1girl, grey skin",
            &pins,
            None,
        );
        assert_eq!(parsed.lookup, LookupIntent::Search);
    }

    #[test]
    fn parse_turn_tag_prompt_without_pin_activation_still_looks_up() {
        let pins = vec![example_character_pin()];
        let parsed = parse_turn(
            "masterpiece, best quality, 1girl, solo, grey skin, indoor, bedroom",
            &pins,
            None,
        );
        assert_eq!(parsed.lookup, LookupIntent::Search);
    }

    #[test]
    fn stamp_generate_pins_keeps_loras_after_stripping_a1111_tags() {
        let pins = vec![example_character_pin()];
        let mut args = serde_json::json!({
            "prompt": "masterpiece, <lora:example-runner:0.8>, examplechar, 1girl"
        });
        stamp_generate_pins(&mut args, &pins);
        let prompt = args["prompt"].as_str().unwrap_or("");
        assert!(!prompt.to_ascii_lowercase().contains("<lora:"), "{prompt}");
        assert!(args["loras"].as_array().is_some_and(|a| !a.is_empty()));
    }

    #[test]
    fn stamp_generate_pins_drops_solo_when_girl_and_boy_counts() {
        let pins = vec![example_character_pin()];
        let mut args = serde_json::json!({
            "prompt": "examplechar, 1girl, solo, grey skin, 1boy, indoors"
        });
        stamp_generate_pins(&mut args, &pins);
        let prompt = args["prompt"].as_str().unwrap_or("").to_ascii_lowercase();
        assert!(!prompt.split(',').any(|p| p.trim() == "solo"), "{prompt}");
        assert!(prompt.contains("1girl"), "{prompt}");
        assert!(prompt.contains("1boy"), "{prompt}");
    }

    #[test]
    fn parse_turn_new_subject_still_looks_up_after_a_prior_image() {
        let pins = vec![example_character_pin()];
        let prior = GenerateDraft {
            last_artifact_id: Some("example-artifact".into()),
            prompt: "example runner running in a race".into(),
            ..Default::default()
        };
        let parsed = parse_turn(
            "Let's make some images of a different runner in a forest",
            &pins,
            Some(&prior),
        );
        assert_eq!(parsed.lookup, LookupIntent::Search);
    }

    #[test]
    fn parse_turn_count_only_drops_agent_verbs() {
        let parsed = parse_turn("generate 5 images", &[], None);
        assert_eq!(parsed.quantity, Some(4));
        let scene = parsed.scene.to_ascii_lowercase();
        assert!(!scene.contains("generate"), "{scene}");
        assert!(!scene.contains("5 images"), "{scene}");
    }

    #[test]
    fn parse_turn_lets_make_count_drops_from_scene() {
        let parsed = parse_turn("Let's make 5 images of a runner on the track", &[], None);
        assert_eq!(parsed.quantity, Some(4));
        let scene = parsed.scene.to_ascii_lowercase();
        assert!(scene.contains("runner"), "{scene}");
        assert!(scene.contains("track"), "{scene}");
        assert!(!scene.contains("5 images"), "{scene}");
        assert!(!scene.contains("let's make"), "{scene}");
    }

    #[test]
    fn strip_ascii_prefix_does_not_panic_on_multibyte() {
        assert_eq!(strip_ascii_prefix("テスト runner", "generate "), None);
        assert_eq!(
            strip_ascii_prefix("generate テスト", "generate "),
            Some("テスト")
        );
    }
}
