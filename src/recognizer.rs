//! SFace recognizer (2021dec ONNX): 112x112 aligned crop -> 128-d feature.
//! Input blob as in OpenCV `FaceRecognizerSF::feature`: RGB (swapRB), float 0-255, no mean.

use std::io::Cursor;

use anyhow::{Context, Result, anyhow, ensure};
use tract_onnx::prelude::*;

use crate::align::ALIGNED_SIZE;
use crate::BgrImage;

pub struct Recognizer {
    plan: std::sync::Arc<TypedRunnableModel>,
}

impl Recognizer {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let model = crate::prelu::onnx()
            .model_for_read(&mut Cursor::new(bytes))
            .context("load SFace ONNX")?
            .with_input_fact(0, f32::fact([1, 3, ALIGNED_SIZE, ALIGNED_SIZE]).into())?;
        Ok(Self { plan: model.into_optimized()?.into_runnable()? })
    }

    /// Raw (not normalised) feature vector.
    pub fn feature(&self, aligned: &BgrImage) -> Result<Vec<f32>> {
        ensure!(aligned.width == ALIGNED_SIZE && aligned.height == ALIGNED_SIZE, "aligned crop must be 112x112");
        let plane = ALIGNED_SIZE * ALIGNED_SIZE;
        let mut blob = vec![0f32; 3 * plane];
        for (i, p) in aligned.data.chunks_exact(3).enumerate() {
            blob[i] = p[2] as f32; // R
            blob[plane + i] = p[1] as f32; // G
            blob[2 * plane + i] = p[0] as f32; // B
        }
        let input = Tensor::from_shape(&[1, 3, ALIGNED_SIZE, ALIGNED_SIZE], &blob)?;
        let out = self.plan.run(tvec!(input.into()))?;
        Ok(out[0].try_as_plain_ram().and_then(|v| v.as_slice::<f32>()).map_err(|e| anyhow!(e))?.to_vec())
    }
}
