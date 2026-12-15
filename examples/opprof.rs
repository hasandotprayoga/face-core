//! Per-op-type time profile of YuNet (640x512) and SFace on this machine.
//!   cargo run --release --features mimalloc --example opprof
use std::collections::HashMap;
use std::time::Instant;
use tract_onnx::prelude::*;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn profile(name: &str, path: &str, shape: [usize; 4], ignore_shapes: bool) -> TractResult<()> {
    let m = if std::env::var("NO_FUSE").is_ok() { tract_onnx::onnx() } else { face_core::prelu::onnx() }.with_ignore_output_shapes(ignore_shapes).with_ignore_value_info(ignore_shapes)
        .model_for_path(path)?.with_input_fact(0, f32::fact(shape).into())?.into_optimized()?;
    let plan = m.into_runnable()?;
    let x = Tensor::zero::<f32>(&shape)?;
    let iters = 30;
    let mut per: HashMap<String, (f64, usize)> = HashMap::new();
    let mut total = 0.0;
    for i in 0..iters + 3 {
        let mut state = plan.spawn()?;
        let t0 = Instant::now();
        state.run_plan_with_eval(tvec!(x.clone().into()), |ctx, st, node, inputs| {
            let t = Instant::now();
            let r = tract_core::plan::eval(ctx, st, node, inputs);
            if i >= 3 {
                let key = if std::env::var("BY_NODE").is_ok() && node.op.name() == "OptMatMul" { format!("{} {:?}", node.name, node.outputs[0].fact.shape) } else { node.op.name().to_string() };
                let e = per.entry(key).or_default();
                e.0 += t.elapsed().as_secs_f64() * 1000.0;
                e.1 += 1;
            }
            r
        })?;
        if i >= 3 { total += t0.elapsed().as_secs_f64() * 1000.0; }
    }
    let mut v: Vec<_> = per.into_iter().collect();
    v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
    println!("{name}: {:.2} ms/run", total / iters as f64);
    for (op, (t, n)) in v.iter().take(if std::env::var("BY_NODE").is_ok() { 18 } else { 10 }) {
        println!("  {op:28} {:6.2} ms  ({} nodes)", t / iters as f64, n / iters);
    }
    Ok(())
}

fn main() -> TractResult<()> {
    let dir = std::env::var("MODEL_DIR").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/models").into());
    profile("YuNet 640x512", &format!("{dir}/face_detection_yunet_2023mar.onnx"), [1, 3, 640, 512], true)?;
    profile("SFace 112x112", &format!("{dir}/face_recognition_sface_2021dec.onnx"), [1, 3, 112, 112], false)
}
