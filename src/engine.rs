//! Detection -> quality checks -> alignment -> embedding. Same order of checks as the reference Python/OpenCV service.

use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::json;

use crate::align::{WarpMode, align_crop};
use crate::config::{DETECTOR_FILE, EMBEDDING_DIM, RECOGNIZER_FILE};
use crate::detector::{Detector, FaceRow};
use crate::recognizer::Recognizer;
use crate::resize::resize_area_par;
use std::sync::Arc;
use tract_onnx::prelude::tract_linalg::multithread::{Executor, multithread_tract_scope};
use crate::{BgrImage, FaceError, Settings};

pub const LANDMARK_NAMES: [&str; 5] = ["right_eye", "left_eye", "nose_tip", "mouth_right", "mouth_left"];
/// Max-side sizes tried in order. YuNet works best for faces ~10-300 px.
pub const DETECTION_SIDES: [usize; 3] = [640, 320, 1280];

#[derive(Clone, Debug)]
pub struct DetectedFace {
    /// 15 floats in original-image coordinates (OpenCV layout).
    pub row: FaceRow,
}

#[derive(Serialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

fn r1(v: f32) -> f64 {
    (v as f64 * 10.0).round() / 10.0
}

impl DetectedFace {
    pub fn score(&self) -> f32 {
        self.row[14]
    }

    pub fn landmarks(&self) -> [[f32; 2]; 5] {
        std::array::from_fn(|i| [self.row[4 + 2 * i], self.row[5 + 2 * i]])
    }

    /// Same JSON shape as the Python service.
    pub fn to_json(&self) -> serde_json::Value {
        let r = &self.row;
        let lm: serde_json::Map<String, serde_json::Value> = LANDMARK_NAMES
            .iter()
            .enumerate()
            .map(|(i, n)| (n.to_string(), json!(Point { x: r1(r[4 + 2 * i]), y: r1(r[5 + 2 * i]) })))
            .collect();
        json!({
            "box": {"x": r1(r[0]), "y": r1(r[1]), "width": r1(r[2]), "height": r1(r[3])},
            "landmarks": lm,
            "score": (self.score() as f64 * 1e4).round() / 1e4,
        })
    }
}

pub struct FaceResult {
    pub image_width: usize,
    pub image_height: usize,
    pub face: DetectedFace,
    pub all_faces: Vec<DetectedFace>,
    /// 112x112 BGR.
    pub aligned: BgrImage,
    pub blur_score: f64,
    pub detection_scale: f64,
}

pub struct FaceEngine {
    pub cfg: Settings,
    detector: Detector,
    recognizer: Recognizer,
    pub warp_mode: WarpMode,
    /// Intra-request worker pool (tract matmuls + resize rows); `None` when `cfg.threads <= 1`.
    pool: Option<Arc<rayon::ThreadPool>>,
}

impl FaceEngine {
    /// Load models from `cfg.model_dir`.
    pub fn new(cfg: Settings) -> Result<Self> {
        let dir = Path::new(&cfg.model_dir);
        let det = std::fs::read(dir.join(DETECTOR_FILE)).with_context(|| format!("read {DETECTOR_FILE} in {dir:?}"))?;
        let rec = std::fs::read(dir.join(RECOGNIZER_FILE)).with_context(|| format!("read {RECOGNIZER_FILE} in {dir:?}"))?;
        Self::from_bytes(cfg, &det, &rec)
    }

    /// Models compiled into the binary (`bundled-models` feature).
    #[cfg(feature = "bundled-models")]
    pub fn bundled(cfg: Settings) -> Result<Self> {
        Self::from_bytes(cfg, crate::BUNDLED_DETECTOR, crate::BUNDLED_RECOGNIZER)
    }

    pub fn from_bytes(cfg: Settings, detector_onnx: &[u8], recognizer_onnx: &[u8]) -> Result<Self> {
        let pool = if cfg.threads > 1 {
            Some(Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(cfg.threads)
                    .thread_name(|i| format!("face-core-{i}"))
                    .build()
                    .context("build thread pool")?,
            ))
        } else {
            None
        };
        Ok(Self {
            pool,
            detector: Detector::from_bytes(detector_onnx)?,
            recognizer: Recognizer::from_bytes(recognizer_onnx)?,
            cfg,
            warp_mode: WarpMode::FixedPoint,
        })
    }

    pub fn decode(&self, data: &[u8]) -> Result<BgrImage, FaceError> {
        crate::imaging::decode_image(data, &self.cfg)
    }

    fn model_error(e: anyhow::Error) -> FaceError {
        FaceError::new("MODEL_ERROR", format!("Inferensi gagal: {e}"), 500)
    }

    /// Run `f` with tract's matrix kernels on this engine's pool (or single-threaded).
    fn with_executor<R>(&self, f: impl FnOnce() -> R) -> R {
        match &self.pool {
            Some(p) => multithread_tract_scope(Executor::MultiThread(p.clone()), f),
            None => multithread_tract_scope(Executor::SingleThread, f),
        }
    }

    /// Run YuNet directly on `img` (no rescaling). Rows in `img` coordinates.
    pub fn detect_raw(&self, img: &BgrImage) -> Result<Vec<FaceRow>, FaceError> {
        self.with_executor(|| self.detector.detect(img, self.cfg.det_score_threshold, self.cfg.det_nms_threshold))
            .map_err(Self::model_error)
    }

    fn detect_at(&self, img: &BgrImage, side: usize) -> Result<(Vec<DetectedFace>, f64), FaceError> {
        let (w, h) = (img.width, img.height);
        let scale = (side as f64 / w.max(h) as f64).min(1.0); // only ever downscale
        let rows = if scale == 1.0 {
            self.detect_raw(img)?
        } else {
            let rw = ((w as f64 * scale).round_ties_even() as usize).max(1);
            let rh = ((h as f64 * scale).round_ties_even() as usize).max(1);
            self.detect_raw(&resize_area_par(img, rw, rh, self.pool.as_deref()))?
        };
        let s = scale as f32;
        Ok((
            rows.into_iter()
                .map(|mut r| {
                    r[..14].iter_mut().for_each(|v| *v /= s);
                    DetectedFace { row: r }
                })
                .collect(),
            scale,
        ))
    }

    /// Multi-scale detection; faces sorted by score (descending).
    pub fn detect_all(&self, img: &BgrImage) -> Result<(Vec<DetectedFace>, f64), FaceError> {
        let max_side = img.width.max(img.height);
        let mut tried: Vec<f64> = Vec::new();
        let mut last = 1.0;
        for side in DETECTION_SIDES {
            if side > 640 && max_side <= 640 {
                continue;
            }
            let scale = (side as f64 / max_side as f64).min(1.0);
            if tried.contains(&scale) {
                continue;
            }
            tried.push(scale);
            let (mut faces, s) = self.detect_at(img, side)?;
            last = s;
            if !faces.is_empty() {
                faces.sort_by(|a, b| b.score().partial_cmp(&a.score()).unwrap_or(std::cmp::Ordering::Equal));
                return Ok((faces, last));
            }
        }
        Ok((Vec::new(), last))
    }

    /// Detect exactly one face, check quality and align it.
    pub fn analyze(&self, img: &BgrImage) -> Result<FaceResult, FaceError> {
        let (w, h) = (img.width, img.height);
        let (faces, scale) = self.detect_all(img)?;
        let image = json!({"width": w, "height": h});
        if faces.is_empty() {
            return Err(FaceError::new("NO_FACE", "Tidak ada wajah terdeteksi pada gambar.", 422));
        }
        if faces.len() > 1 {
            return Err(FaceError::new(
                "MULTIPLE_FACES",
                format!("Terdeteksi {} wajah. Gambar harus berisi tepat satu wajah.", faces.len()),
                422,
            )
            .with_details(json!({"faces": faces.iter().map(|f| f.to_json()).collect::<Vec<_>>(), "image": image})));
        }
        let face = faces[0].clone();
        let (fw, fh) = (face.row[2], face.row[3]);
        if fw.min(fh) < self.cfg.min_face_px {
            return Err(FaceError::new(
                "FACE_TOO_SMALL",
                format!(
                    "Wajah terlalu kecil ({fw:.0}x{fh:.0}px, minimal {}px). Gunakan foto beresolusi lebih tinggi.",
                    self.cfg.min_face_px
                ),
                422,
            )
            .with_details(json!({"faces": [face.to_json()], "image": image})));
        }
        let aligned = align_crop(img, &face.landmarks(), self.warp_mode);
        let blur = laplacian_variance(&aligned.to_gray(), aligned.width, aligned.height);
        if self.cfg.reject_blurry && blur < self.cfg.blur_threshold {
            return Err(FaceError::new(
                "FACE_BLURRY",
                format!("Wajah terlalu buram (skor ketajaman {blur:.1} < {}).", self.cfg.blur_threshold),
                422,
            ));
        }
        Ok(FaceResult { image_width: w, image_height: h, face, all_faces: faces, aligned, blur_score: blur, detection_scale: scale })
    }

    /// L2-normalised 128-d embedding of an aligned crop.
    pub fn embed_aligned(&self, aligned: &BgrImage) -> Result<Vec<f32>, FaceError> {
        let v = self.with_executor(|| self.recognizer.feature(aligned)).map_err(Self::model_error)?;
        if v.len() != EMBEDDING_DIM {
            return Err(FaceError::new("MODEL_ERROR", format!("Dimensi embedding tidak terduga: {}", v.len()), 500));
        }
        let norm = v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return Err(FaceError::new("MODEL_ERROR", "Embedding tidak valid.", 500));
        }
        Ok(v.iter().map(|x| (*x as f64 / norm) as f32).collect())
    }

    pub fn embed(&self, res: &FaceResult) -> Result<Vec<f32>, FaceError> {
        self.embed_aligned(&res.aligned)
    }

    /// Convenience: bytes -> embedding (decode, analyze, embed).
    pub fn embedding_from_bytes(&self, data: &[u8]) -> Result<(FaceResult, Vec<f32>), FaceError> {
        let img = self.decode(data)?;
        let res = self.analyze(&img)?;
        let emb = self.embed(&res)?;
        Ok((res, emb))
    }
}

/// `cv2.Laplacian(gray, CV_64F).var()` (ksize=1, BORDER_REFLECT_101, population variance).
pub fn laplacian_variance(gray: &[u8], w: usize, h: usize) -> f64 {
    let at = |x: isize, y: isize| -> f64 {
        let rx = if x < 0 { -x } else if x >= w as isize { 2 * w as isize - x - 2 } else { x };
        let ry = if y < 0 { -y } else if y >= h as isize { 2 * h as isize - y - 2 } else { y };
        gray[ry as usize * w + rx as usize] as f64
    };
    let mut vals = Vec::with_capacity(w * h);
    for y in 0..h as isize {
        for x in 0..w as isize {
            vals.push(at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4.0 * at(x, y));
        }
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() {
        return None;
    }
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    (denom != 0.0).then(|| dot / denom)
}
