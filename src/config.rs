//! Runtime configuration. Read from environment variables (see README for the list and defaults).

use std::env;

pub const DETECTOR_FILE: &str = "face_detection_yunet_2023mar.onnx";
pub const RECOGNIZER_FILE: &str = "face_recognition_sface_2021dec.onnx";
pub const DETECTOR_NAME: &str = "yunet";
pub const DETECTOR_VERSION: &str = "2023mar";
pub const MODEL_NAME: &str = "sface";
pub const MODEL_VERSION: &str = "2021dec";
pub const EMBEDDING_DIM: usize = 128;

#[derive(Debug, Clone)]
pub struct Settings {
    pub model_dir: String,
    pub max_upload_bytes: usize,
    pub min_image_side: u32,
    pub max_image_side: u32,
    pub max_image_pixels: u64,
    pub det_score_threshold: f32,
    pub det_nms_threshold: f32,
    pub min_face_px: f32,
    /// Laplacian variance on the aligned 112x112 crop; below this the face is flagged as blurry.
    pub blur_threshold: f64,
    pub reject_blurry: bool,
    /// 0.363 is the cosine baseline from the OpenCV SFace tutorial, NOT a calibrated threshold.
    pub match_threshold: f64,
    pub expose_embeddings: bool,
    /// Threads used inside ONE request (model matmuls, resize). 1 = single-threaded, which is
    /// best for a busy server that already runs requests in parallel.
    pub threads: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_dir: "/models".into(),
            max_upload_bytes: 5 * 1024 * 1024,
            min_image_side: 64,
            max_image_side: 4096,
            max_image_pixels: 16_000_000,
            det_score_threshold: 0.9,
            det_nms_threshold: 0.3,
            min_face_px: 40.0,
            blur_threshold: 25.0,
            reject_blurry: false,
            match_threshold: 0.363,
            expose_embeddings: true,
            threads: 1,
        }
    }
}

fn var<T: std::str::FromStr>(name: &str, default: T) -> T {
    env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn var_bool(name: &str, default: bool) -> bool {
    match env::var(name) {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"),
        Err(_) => default,
    }
}

impl Settings {
    pub fn from_env() -> Self {
        let d = Self::default();
        Self {
            model_dir: env::var("MODEL_DIR").unwrap_or(d.model_dir),
            max_upload_bytes: var("MAX_UPLOAD_BYTES", d.max_upload_bytes),
            min_image_side: var("MIN_IMAGE_SIDE", d.min_image_side),
            max_image_side: var("MAX_IMAGE_SIDE", d.max_image_side),
            max_image_pixels: var("MAX_IMAGE_PIXELS", d.max_image_pixels),
            det_score_threshold: var("DET_SCORE_THRESHOLD", d.det_score_threshold),
            det_nms_threshold: var("DET_NMS_THRESHOLD", d.det_nms_threshold),
            min_face_px: var("MIN_FACE_PX", d.min_face_px),
            blur_threshold: var("BLUR_THRESHOLD", d.blur_threshold),
            reject_blurry: var_bool("REJECT_BLURRY", d.reject_blurry),
            match_threshold: var("FACE_MATCH_THRESHOLD", d.match_threshold),
            expose_embeddings: var_bool("EXPOSE_EMBEDDINGS", d.expose_embeddings),
            threads: var("FACE_THREADS", d.threads).max(1),
        }
    }
}
