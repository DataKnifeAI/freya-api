//! Job pack: size/camera/dest contract for agent stills.
//!
//! Style packs (`styles.rs`) are prompt/LoRA recipes. A job pack is the
//! output slot (tile vs bust) plus a dest prefix. The agent owns the prompt.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct JobLora {
    #[serde(default)]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default = "one")]
    pub scale: f32,
}

fn one() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "camelCase")]
pub struct JobPack {
    #[serde(default)]
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub still_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub palette: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dest_prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<JobLora>,
}

/// Pixel size for a still kind when the request omitted `size`.
pub fn still_kind_size(kind: &str) -> Option<&'static str> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "concept" => Some("1024x1024"),
        "bust" => Some("832x1216"),
        "sprite" => Some("512x512"),
        "tile" => Some("512x512"),
        "icon" => Some("512x512"),
        "albedo" => Some("1024x1024"),
        _ => None,
    }
}

pub fn parse_still_kind(raw: &str) -> Result<String, String> {
    let k = raw.trim().to_ascii_lowercase();
    if still_kind_size(&k).is_some() {
        Ok(k)
    } else {
        Err(format!(
            "kind must be concept, bust, sprite, tile, icon, or albedo (got {raw})"
        ))
    }
}

/// Relative dest only: `tiles/dungeon`, no `..`, no absolute path.
pub fn sanitize_dest_prefix(raw: &str) -> Result<Option<String>, String> {
    let original = raw.trim();
    if original.is_empty() {
        return Ok(None);
    }
    if original.starts_with('/') || original.contains(':') {
        return Err("destPrefix must be a relative path".into());
    }
    let t = original.trim_matches('/');
    if t.is_empty() {
        return Ok(None);
    }
    for part in t.split('/') {
        if part.is_empty() || part == "." || part == ".." {
            return Err("destPrefix cannot contain .. or empty segments".into());
        }
        if !part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err("destPrefix segments must be alphanumeric, hyphen, or underscore".into());
        }
    }
    Ok(Some(t.to_string()))
}

/// Request size, then this request's still kind, then pack size, then pack kind.
pub fn resolve_size(
    req_size: Option<&str>,
    req_kind: Option<&str>,
    pack: Option<&JobPack>,
) -> Option<String> {
    if let Some(s) = req_size.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(s.to_string());
    }
    if let Some(s) = req_kind
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(still_kind_size)
    {
        return Some(s.to_string());
    }
    if let Some(s) = pack
        .and_then(|p| p.size.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Some(s.to_string());
    }
    pack.and_then(|p| p.still_kind.as_deref())
        .and_then(still_kind_size)
        .map(str::to_string)
}

/// Job-pack size/kind presets are stills only. GIF/video omit size on purpose.
pub fn applies_still_pack(kind: Option<&str>, modality: Option<&str>) -> bool {
    if kind.map(str::trim).is_some_and(|s| !s.is_empty()) {
        return true;
    }
    !matches!(
        modality
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "gif" | "video" | "i2v"
    )
}

pub fn normalize_pack(mut pack: JobPack) -> Result<JobPack, String> {
    pack.id = pack.id.trim().to_string();
    if pack.id.len() > 64 {
        return Err("pack id is too long".into());
    }
    if let Some(k) = pack.still_kind.take() {
        let t = k.trim();
        if t.is_empty() {
            pack.still_kind = None;
        } else {
            pack.still_kind = Some(parse_still_kind(t)?);
        }
    }
    if let Some(d) = pack.dest_prefix.take() {
        pack.dest_prefix = sanitize_dest_prefix(&d)?;
    }
    if let Some(s) = pack.size.as_mut() {
        let t = s.trim();
        if t.is_empty() {
            pack.size = None;
        } else {
            *s = t.to_string();
        }
    }
    Ok(pack)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_preset_is_square_512() {
        assert_eq!(still_kind_size("tile"), Some("512x512"));
        assert_eq!(still_kind_size("BUST"), Some("832x1216"));
        assert_eq!(still_kind_size("wallpaper"), None);
        assert!(parse_still_kind("nope").is_err());
        assert_eq!(parse_still_kind(" Icon ").unwrap(), "icon");
    }

    #[test]
    fn request_size_beats_kind_and_pack() {
        let pack = JobPack {
            size: Some("1024x1024".into()),
            still_kind: Some("tile".into()),
            ..JobPack::default()
        };
        assert_eq!(
            resolve_size(Some("768x768"), Some("bust"), Some(&pack)).as_deref(),
            Some("768x768")
        );
        assert_eq!(
            resolve_size(None, Some("bust"), Some(&pack)).as_deref(),
            Some("832x1216")
        );
        assert_eq!(
            resolve_size(None, Some("bust"), None).as_deref(),
            Some("832x1216")
        );
        assert_eq!(
            resolve_size(None, None, Some(&pack)).as_deref(),
            Some("1024x1024")
        );
        let kind_only = JobPack {
            still_kind: Some("tile".into()),
            ..JobPack::default()
        };
        assert_eq!(
            resolve_size(None, None, Some(&kind_only)).as_deref(),
            Some("512x512")
        );
    }

    #[test]
    fn still_pack_does_not_apply_to_gif_or_video() {
        assert!(applies_still_pack(None, None));
        assert!(applies_still_pack(Some("tile"), Some("gif")));
        assert!(!applies_still_pack(None, Some("gif")));
        assert!(!applies_still_pack(None, Some("VIDEO")));
        assert!(!applies_still_pack(None, Some("i2v")));
        assert!(applies_still_pack(Some("bust"), None));
    }

    #[test]
    fn dest_prefix_rejects_parent_and_absolute() {
        assert_eq!(
            sanitize_dest_prefix("tiles/dungeon").unwrap().as_deref(),
            Some("tiles/dungeon")
        );
        assert!(sanitize_dest_prefix("../secret").is_err());
        assert!(sanitize_dest_prefix("/abs").is_err());
        assert!(sanitize_dest_prefix("tiles/../x").is_err());
        assert_eq!(sanitize_dest_prefix("  ").unwrap(), None);
    }

    #[test]
    fn normalize_lowercases_kind() {
        let p = normalize_pack(JobPack {
            id: "example-dungeon".into(),
            still_kind: Some("Tile".into()),
            dest_prefix: Some("tiles/dungeon".into()),
            ..JobPack::default()
        })
        .unwrap();
        assert_eq!(p.still_kind.as_deref(), Some("tile"));
        assert_eq!(p.dest_prefix.as_deref(), Some("tiles/dungeon"));
    }
}
