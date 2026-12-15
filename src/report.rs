//! JSON shapes shared by the CLI and the C ABI (same shapes as the reference Python service).

use serde_json::{Value, json};

use crate::config::{DETECTOR_NAME, DETECTOR_VERSION, EMBEDDING_DIM, MODEL_NAME, MODEL_VERSION};
use crate::{FaceError, FaceResult, Settings};

/// Image size, the chosen face, how many faces were seen, and quality measures.
pub fn face_payload(cfg: &Settings, res: &FaceResult) -> Value {
    json!({
        "image": {"width": res.image_width, "height": res.image_height},
        "face": res.face.to_json(),
        "faces_detected": res.all_faces.len(),
        "quality": {
            "face_width_px": (res.face.row[2] as f64 * 10.0).round() / 10.0,
            "face_height_px": (res.face.row[3] as f64 * 10.0).round() / 10.0,
            "blur_score": (res.blur_score * 100.0).round() / 100.0,
            "blur_threshold": cfg.blur_threshold,
            "is_blurry": res.blur_score < cfg.blur_threshold,
        },
    })
}

pub fn models_info() -> Value {
    json!({
        "detector": {"name": DETECTOR_NAME, "version": DETECTOR_VERSION},
        "recognizer": {"name": MODEL_NAME, "version": MODEL_VERSION},
        "dimensions": EMBEDDING_DIM,
        "runtime": "face-core (tract)",
    })
}

/// `INVALID_THRESHOLD` unless `-1 <= t <= 1`.
pub fn check_threshold(t: f64) -> Result<f64, FaceError> {
    if (-1.0..=1.0).contains(&t) {
        Ok(t)
    } else {
        Err(FaceError::new("INVALID_THRESHOLD", "Threshold harus di antara -1 dan 1.", 400))
    }
}

/// Prefix an error with the image it belongs to ("Gambar A: ...", details.image = "a").
pub fn tag_image(mut e: FaceError, key: &str) -> FaceError {
    e.message = format!("Gambar {}: {}", key.to_uppercase(), e.message);
    let mut d = e.details.take().unwrap_or(json!({}));
    d["image"] = json!(key);
    e.with_details(d)
}

/// Comparison body; `score` is the cosine similarity of the two embeddings.
pub fn compare_payload(cfg: &Settings, a: &FaceResult, b: &FaceResult, score: f64, threshold: f64) -> Value {
    json!({
        "similarity": (score * 1e6).round() / 1e6,
        "metric": "cosine",
        "threshold": threshold,
        "match": score >= threshold,
        "status": if score >= threshold { "MATCH" } else { "NO_MATCH" },
        "image_a": face_payload(cfg, a),
        "image_b": face_payload(cfg, b),
        "models": models_info(),
    })
}
