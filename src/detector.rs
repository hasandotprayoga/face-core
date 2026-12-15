//! YuNet face detector (2023mar ONNX). Re-implements OpenCV `FaceDetectorYN`:
//! bottom/right zero padding to a multiple of 32, BGR float blob (no scaling/mean),
//! anchor-free decoding at strides 8/16/32 and `dnn::NMSBoxes` on integer boxes.

use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow};
use tract_onnx::prelude::*;

use crate::BgrImage;

const STRIDES: [usize; 3] = [8, 16, 32];
const DIVISOR: usize = 32;
pub const TOP_K: usize = 5000;

/// One detection in OpenCV's 15-float layout:
/// x, y, w, h, 5 landmarks (re, le, nose, mouth_r, mouth_l) as x,y pairs, score.
pub type FaceRow = [f32; 15];

/// Compiled plans kept per padded input size. A plan for a concrete shape runs ~3x faster
/// than a plan with symbolic H/W, and compiling one costs ~25 ms, so plans are built lazily.
const PLAN_CACHE_SIZE: usize = 64;

type Plan = Arc<TypedRunnableModel>;
type PlanCache = (HashMap<(usize, usize), Plan>, VecDeque<(usize, usize)>);

pub struct Detector {
    model: InferenceModel,
    /// Output index per [cls, obj, bbox, kps][stride].
    outputs: [[usize; 3]; 4],
    plans: Mutex<PlanCache>,
}

impl Detector {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let model = tract_onnx::onnx()
            // The ONNX file bakes 640x640 into value_info; drop it so any input size works.
            .with_ignore_output_shapes(true)
            .with_ignore_value_info(true)
            .model_for_read(&mut Cursor::new(bytes))
            .context("load YuNet ONNX")?;
        let labels: Vec<String> = model
            .output_outlets()?
            .iter()
            .map(|o| model.outlet_label(*o).unwrap_or_default().to_string())
            .collect();
        let mut outputs = [[usize::MAX; 3]; 4];
        for (k, prefix) in ["cls", "obj", "bbox", "kps"].iter().enumerate() {
            for (si, stride) in STRIDES.iter().enumerate() {
                let name = format!("{prefix}_{stride}");
                outputs[k][si] = labels
                    .iter()
                    .position(|l| *l == name)
                    .ok_or_else(|| anyhow!("YuNet output {name} not found (have {labels:?})"))?;
            }
        }
        let det = Self { model, outputs, plans: Mutex::new((HashMap::new(), VecDeque::new())) };
        det.plan(640, 640)?; // validate the model and warm the most common shape
        Ok(det)
    }

    /// Plan for a padded input of `ph` x `pw`, compiled on first use (FIFO-bounded cache).
    fn plan(&self, ph: usize, pw: usize) -> Result<Plan> {
        if let Some(p) = self.plans.lock().unwrap().0.get(&(ph, pw)) {
            return Ok(p.clone());
        }
        let plan = self
            .model
            .clone()
            .with_input_fact(0, f32::fact([1, 3, ph, pw]).into())?
            .into_optimized()?
            .into_runnable()?;
        let mut guard = self.plans.lock().unwrap();
        let (map, order) = &mut *guard;
        if map.insert((ph, pw), plan.clone()).is_none() {
            order.push_back((ph, pw));
            if order.len() > PLAN_CACHE_SIZE
                && let Some(old) = order.pop_front()
            {
                map.remove(&old);
            }
        }
        Ok(plan)
    }

    /// Detect faces on `img` as-is (no resizing). Rows are in `img` pixel coordinates,
    /// sorted by score (descending), after NMS.
    pub fn detect(&self, img: &BgrImage, score_threshold: f32, nms_threshold: f32) -> Result<Vec<FaceRow>> {
        let (w, h) = (img.width, img.height);
        let pw = ((w - 1) / DIVISOR + 1) * DIVISOR;
        let ph = ((h - 1) / DIVISOR + 1) * DIVISOR;
        let plane = pw * ph;
        let mut blob = vec![0f32; 3 * plane];
        for y in 0..h {
            let row = &img.data[y * w * 3..(y + 1) * w * 3];
            for x in 0..w {
                for c in 0..3 {
                    blob[c * plane + y * pw + x] = row[x * 3 + c] as f32;
                }
            }
        }
        let input = Tensor::from_shape(&[1, 3, ph, pw], &blob)?;
        let out = self.plan(ph, pw)?.run(tvec!(input.into()))?;
        let view = |k: usize, si: usize| -> Result<&[f32]> {
            out[self.outputs[k][si]].try_as_plain_ram().and_then(|v| v.as_slice::<f32>()).map_err(|e| anyhow!(e))
        };

        let mut faces: Vec<FaceRow> = Vec::new();
        for (si, &stride) in STRIDES.iter().enumerate() {
            let cols = pw / stride;
            let rows = ph / stride;
            let (cls, obj, bbox, kps) = (view(0, si)?, view(1, si)?, view(2, si)?, view(3, si)?);
            let sf = stride as f32;
            for r in 0..rows {
                for c in 0..cols {
                    let idx = r * cols + c;
                    let score = (cls[idx].clamp(0.0, 1.0) * obj[idx].clamp(0.0, 1.0)).sqrt();
                    if score < score_threshold {
                        continue;
                    }
                    let cx = (c as f32 + bbox[idx * 4]) * sf;
                    let cy = (r as f32 + bbox[idx * 4 + 1]) * sf;
                    let bw = bbox[idx * 4 + 2].exp() * sf;
                    let bh = bbox[idx * 4 + 3].exp() * sf;
                    let mut f = [0f32; 15];
                    f[0] = cx - bw / 2.0;
                    f[1] = cy - bh / 2.0;
                    f[2] = bw;
                    f[3] = bh;
                    for n in 0..5 {
                        f[4 + 2 * n] = (kps[idx * 10 + 2 * n] + c as f32) * sf;
                        f[5 + 2 * n] = (kps[idx * 10 + 2 * n + 1] + r as f32) * sf;
                    }
                    f[14] = score;
                    faces.push(f);
                }
            }
        }
        if faces.len() > 1 {
            let keep = nms_boxes(&faces, score_threshold, nms_threshold, TOP_K);
            faces = keep.into_iter().map(|i| faces[i]).collect();
        }
        Ok(faces)
    }
}

/// OpenCV `dnn::NMSBoxes` with `Rect2i` boxes (coordinates truncated toward zero), eta = 1.
fn nms_boxes(faces: &[FaceRow], score_threshold: f32, nms_threshold: f32, top_k: usize) -> Vec<usize> {
    let boxes: Vec<[i64; 4]> = faces.iter().map(|f| [f[0] as i64, f[1] as i64, f[2] as i64, f[3] as i64]).collect();
    let mut order: Vec<usize> = (0..faces.len()).filter(|&i| faces[i][14] > score_threshold).collect();
    order.sort_by(|&a, &b| faces[b][14].partial_cmp(&faces[a][14]).unwrap_or(std::cmp::Ordering::Equal));
    order.truncate(top_k);
    let mut keep: Vec<usize> = Vec::new();
    for i in order {
        if keep.iter().all(|&k| iou(&boxes[i], &boxes[k]) <= nms_threshold) {
            keep.push(i);
        }
    }
    keep
}

fn iou(a: &[i64; 4], b: &[i64; 4]) -> f32 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = (a[0] + a[2]).min(b[0] + b[2]);
    let y2 = (a[1] + a[3]).min(b[1] + b[3]);
    let inter = if x2 > x1 && y2 > y1 { ((x2 - x1) * (y2 - y1)) as f64 } else { 0.0 };
    let (aa, ab) = ((a[2] * a[3]) as f64, (b[2] * b[3]) as f64);
    if aa + ab <= 0.0 {
        return 1.0;
    }
    (inter / (aa + ab - inter)) as f32
}
