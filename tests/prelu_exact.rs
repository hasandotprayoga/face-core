//! The fused PReLU must give bit-identical SFace outputs to tract's own expansion.
use tract_onnx::prelude::*;

fn run(onnx: tract_onnx::Onnx, path: &str, x: &Tensor) -> Vec<u32> {
    let m = onnx.model_for_path(path).unwrap()
        .with_input_fact(0, f32::fact([1, 3, 112, 112]).into()).unwrap()
        .into_optimized().unwrap().into_runnable().unwrap();
    let out = m.run(tvec!(x.clone().into())).unwrap();
    out[0].try_as_plain_ram().unwrap().as_slice::<f32>().unwrap().iter().map(|v| v.to_bits()).collect()
}

/// Model directory for tests: `FACE_CORE_MODEL_DIR`, else `./models` (see scripts/download_models.sh).
fn model_dir() -> String {
    std::env::var("FACE_CORE_MODEL_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/models").into())
}

#[test]
fn fused_prelu_is_bit_identical() {
    let path = &format!("{}/face_recognition_sface_2021dec.onnx", model_dir());
    if !std::path::Path::new(path).exists() {
        return eprintln!("model missing, skipped");
    }
    let mut inputs = vec![Tensor::zero::<f32>(&[1, 3, 112, 112]).unwrap()];
    // pseudo-random images in 0..255, including exact zeros
    let mut seed = 12345u64;
    for _ in 0..4 {
        let v: Vec<f32> = (0..3 * 112 * 112).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % 256) as f32
        }).collect();
        inputs.push(Tensor::from_shape(&[1, 3, 112, 112], &v).unwrap());
    }
    for x in &inputs {
        assert_eq!(run(tract_onnx::onnx(), path, x), run(face_core::prelu::onnx(), path, x));
    }
}
