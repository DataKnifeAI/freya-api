//! Agent discovery: which generate kinds run local vs cloud.
//!
//! Studio chat is not this surface. MCP and `/v1/generate` read the same flags.

use serde::Serialize;
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy)]
pub struct HealthFlags {
    pub worker: bool,
    pub worker_configured: bool,
    pub cloud: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KindCap {
    pub id: &'static str,
    pub local: bool,
    pub cloud: bool,
    pub status: &'static str,
}

pub const STILL_KINDS: &[&str] = &["concept", "bust", "sprite", "tile", "icon", "albedo"];

pub fn kind_caps(health: HealthFlags) -> Vec<KindCap> {
    let still_local = health.worker;
    let still_cloud = health.cloud;
    let gif_local = health.worker;
    vec![
        KindCap {
            id: "still",
            local: still_local,
            cloud: still_cloud,
            status: if still_local || still_cloud {
                "ready"
            } else {
                "unavailable"
            },
        },
        KindCap {
            id: "gif",
            local: gif_local,
            cloud: still_cloud,
            status: if gif_local || still_cloud {
                "ready"
            } else {
                "unavailable"
            },
        },
        KindCap {
            id: "video",
            local: false,
            cloud: still_cloud,
            status: if still_cloud { "ready" } else { "cloud-only" },
        },
        KindCap {
            id: "edit",
            local: false,
            cloud: false,
            status: "planned",
        },
        KindCap {
            id: "upscale",
            local: false,
            cloud: false,
            status: "planned",
        },
        KindCap {
            id: "i2v",
            local: false,
            cloud: false,
            status: "planned",
        },
        KindCap {
            id: "mesh",
            local: false,
            cloud: false,
            status: "planned",
        },
        KindCap {
            id: "sfx",
            local: false,
            cloud: false,
            status: "planned",
        },
        KindCap {
            id: "music",
            local: false,
            cloud: false,
            status: "planned",
        },
        KindCap {
            id: "tts",
            local: false,
            cloud: false,
            status: "planned",
        },
    ]
}

/// Prefer local when the worker is up; otherwise cloud if configured.
pub fn default_backend(health: HealthFlags) -> &'static str {
    if health.worker {
        "local"
    } else if health.cloud {
        "cloud"
    } else {
        "local"
    }
}

pub fn capabilities_json(health: HealthFlags) -> Value {
    json!({
        "prefer": "local",
        "defaultBackend": default_backend(health),
        "backends": {
            "local": {
                "available": health.worker,
                "configured": health.worker_configured,
            },
            "cloud": { "available": health.cloud },
            "auto": { "available": health.worker || health.cloud },
        },
        "kinds": kind_caps(health),
        "stillKinds": STILL_KINDS,
        "agent": {
            "interview": false,
            "explicitLoras": "required",
            "enhanceDefault": "off",
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready() -> HealthFlags {
        HealthFlags {
            worker: true,
            worker_configured: true,
            cloud: true,
        }
    }

    #[test]
    fn prefers_local_when_worker_is_up() {
        let v = capabilities_json(ready());
        assert_eq!(v["prefer"], "local");
        assert_eq!(v["defaultBackend"], "local");
        assert_eq!(v["backends"]["local"]["available"], true);
        assert_eq!(v["backends"]["cloud"]["available"], true);
        assert_eq!(v["agent"]["interview"], false);
        assert_eq!(v["agent"]["explicitLoras"], "required");
        assert_eq!(v["agent"]["enhanceDefault"], "off");
    }

    #[test]
    fn still_and_gif_are_local_when_worker_ready() {
        let kinds = kind_caps(ready());
        let still = kinds.iter().find(|k| k.id == "still").unwrap();
        assert!(still.local);
        assert!(still.cloud);
        assert_eq!(still.status, "ready");
        let gif = kinds.iter().find(|k| k.id == "gif").unwrap();
        assert!(gif.local);
        let video = kinds.iter().find(|k| k.id == "video").unwrap();
        assert!(!video.local);
        assert!(video.cloud);
        assert_eq!(video.status, "ready");
    }

    #[test]
    fn planned_kinds_are_not_local_or_cloud() {
        let kinds = kind_caps(ready());
        for id in ["edit", "upscale", "i2v", "mesh", "sfx", "music", "tts"] {
            let k = kinds.iter().find(|k| k.id == id).unwrap();
            assert!(!k.local, "{id}");
            assert!(!k.cloud, "{id}");
            assert_eq!(k.status, "planned");
        }
    }

    #[test]
    fn video_is_unavailable_without_cloud() {
        let h = HealthFlags {
            worker: true,
            worker_configured: true,
            cloud: false,
        };
        let video = kind_caps(h).into_iter().find(|k| k.id == "video").unwrap();
        assert!(!video.local);
        assert!(!video.cloud);
        assert_eq!(video.status, "cloud-only");
    }

    #[test]
    fn falls_back_to_cloud_default_when_worker_down() {
        let h = HealthFlags {
            worker: false,
            worker_configured: true,
            cloud: true,
        };
        assert_eq!(default_backend(h), "cloud");
        let still = kind_caps(h).into_iter().find(|k| k.id == "still").unwrap();
        assert!(!still.local);
        assert!(still.cloud);
    }

    #[test]
    fn still_kinds_are_presets_not_engines() {
        assert_eq!(
            STILL_KINDS,
            &["concept", "bust", "sprite", "tile", "icon", "albedo"]
        );
        let v = capabilities_json(ready());
        assert_eq!(v["stillKinds"][3], "tile");
    }
}
