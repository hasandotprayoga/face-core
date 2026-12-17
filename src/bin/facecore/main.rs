//! facecore CLI.
//!
//!   facecore detect  <image>
//!   facecore embed   <image>
//!   facecore compare <image_a> <image_b> [--threshold 0.363]
//!   facecore bench   <image> [iterations]
//!   facecore serve   [--addr 127.0.0.1:8000] [--concurrency N]   (feature "server")
//!
//! Output is JSON on stdout. Errors use the Python service's `{"error": {...}}` shape and exit 2.
//! Models come from $MODEL_DIR (default /models), or from the binary itself when built with
//! `--features bundled-models`.

#[cfg(feature = "server")]
mod serve;

use std::process::ExitCode;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use facecore::{FaceEngine, FaceError, FaceResult, Settings, cosine_similarity, report};
use serde_json::{Value, json};

/// Face, embedding and elapsed milliseconds; or the domain error for this image.
type Analyzed = std::result::Result<(FaceResult, Vec<f32>, f64), FaceError>;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn load_engine() -> Result<FaceEngine> {
    let cfg = Settings::from_env();
    #[cfg(feature = "bundled-models")]
    if std::env::var_os("MODEL_DIR").is_none() {
        return FaceEngine::bundled(cfg);
    }
    FaceEngine::new(cfg)
}

fn ms(t: Instant) -> f64 {
    (t.elapsed().as_secs_f64() * 1e5).round() / 100.0
}

fn payload(eng: &FaceEngine, res: &FaceResult) -> Value {
    report::face_payload(&eng.cfg, res)
}

fn models() -> Value {
    report::models_info()
}

fn analyze_file(eng: &FaceEngine, path: &str) -> Result<Analyzed> {
    let data = std::fs::read(path).with_context(|| format!("read {path}"))?;
    let t = Instant::now();
    Ok(eng.embedding_from_bytes(&data).map(|(r, e)| (r, e, ms(t))))
}

fn run(args: &[String]) -> Result<std::result::Result<Value, FaceError>> {
    let cmd = args.first().map(String::as_str).unwrap_or("");
    match cmd {
        "detect" | "embed" => {
            let path = args.get(1).context("missing <image>")?;
            let eng = load_engine()?;
            let data = std::fs::read(path).with_context(|| format!("read {path}"))?;
            let t0 = Instant::now();
            let img = match eng.decode(&data) {
                Ok(i) => i,
                Err(e) => return Ok(Err(e)),
            };
            let t_dec = ms(t0);
            let t1 = Instant::now();
            let res = match eng.analyze(&img) {
                Ok(r) => r,
                Err(e) => return Ok(Err(e)),
            };
            let t_det = ms(t1);
            let mut body = payload(&eng, &res);
            body["models"] = models();
            if cmd == "embed" {
                let t2 = Instant::now();
                let v = match eng.embed(&res) {
                    Ok(v) => v,
                    Err(e) => return Ok(Err(e)),
                };
                body["dimensions"] = json!(v.len());
                body["embedding"] = json!(v.iter().map(|x| (*x as f64 * 1e7).round() / 1e7).collect::<Vec<_>>());
                body["latency_ms"] = json!({"decode": t_dec, "detect_align": t_det, "embed": ms(t2), "total": ms(t0)});
            } else {
                body["latency_ms"] = json!({"decode": t_dec, "detect_align": t_det, "total": ms(t0)});
            }
            Ok(Ok(body))
        }
        "compare" => {
            let (a, b) = (args.get(1).context("missing <image_a>")?, args.get(2).context("missing <image_b>")?);
            let eng = load_engine()?;
            let thr = match args.iter().position(|s| s == "--threshold") {
                Some(i) => args.get(i + 1).context("missing threshold value")?.parse::<f64>()?,
                None => eng.cfg.match_threshold,
            };
            let thr = match report::check_threshold(thr) {
                Ok(t) => t,
                Err(e) => return Ok(Err(e)),
            };
            let t0 = Instant::now();
            let mut out = Vec::new();
            for (key, path) in [("a", a), ("b", b)] {
                match analyze_file(&eng, path)? {
                    Ok(r) => out.push(r),
                    Err(e) => return Ok(Err(report::tag_image(e, key))),
                }
            }
            let score = cosine_similarity(&out[0].1, &out[1].1).context("dimension mismatch")?;
            let mut body = report::compare_payload(&eng.cfg, &out[0].0, &out[1].0, score, thr);
            body["latency_ms"] = json!({"image_a": out[0].2, "image_b": out[1].2, "total": ms(t0)});
            Ok(Ok(body))
        }
        "bench" => {
            let path = args.get(1).context("missing <image>")?;
            let iters: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(30);
            let t_load = Instant::now();
            let eng = load_engine()?;
            let load_ms = ms(t_load);
            let data = std::fs::read(path)?;
            let mut stages: [Vec<f64>; 4] = Default::default();
            for i in 0..iters + 3 {
                let t0 = Instant::now();
                let img = eng.decode(&data).map_err(anyhow::Error::from)?;
                let d = ms(t0);
                let t1 = Instant::now();
                let res = eng.analyze(&img).map_err(anyhow::Error::from)?;
                let a = ms(t1);
                let t2 = Instant::now();
                eng.embed(&res).map_err(anyhow::Error::from)?;
                let e = ms(t2);
                if i >= 3 {
                    for (k, v) in [d, a, e, ms(t0)].into_iter().enumerate() {
                        stages[k].push(v);
                    }
                }
            }
            let stat = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                json!({"p50": v[v.len() / 2], "p95": v[(v.len() * 95 / 100).min(v.len() - 1)], "max": v[v.len() - 1]})
            };
            let [d, a, e, t] = &mut stages;
            Ok(Ok(json!({
                "image": path, "iterations": iters, "model_load_ms": load_ms,
                "latency_ms": {"decode": stat(d), "detect_align": stat(a), "embed": stat(e), "total": stat(t)},
            })))
        }
        _ => bail!(
            "usage: facecore <detect|embed> <image> | compare <a> <b> [--threshold T] | bench <image> [iters] | serve [--addr HOST:PORT] [--concurrency N]"
        ),
    }
}

/// `--name VALUE` from the arguments, else the environment variable.
#[cfg(feature = "server")]
fn opt(args: &[String], name: &str, env: &str) -> Option<String> {
    match args.iter().position(|a| a == name) {
        Some(i) => args.get(i + 1).cloned(),
        None => std::env::var(env).ok().filter(|v| !v.is_empty()),
    }
}

#[cfg(feature = "server")]
fn serve(args: &[String]) -> ExitCode {
    let addr = opt(args, "--addr", "FACECORE_ADDR").unwrap_or_else(|| "127.0.0.1:8000".into());
    let Ok(addr) = addr.parse() else {
        eprintln!("bad address: {addr} (want HOST:PORT)");
        return ExitCode::from(2);
    };
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let concurrency = match opt(args, "--concurrency", "MAX_CONCURRENCY") {
        None => cpus,
        Some(v) => match v.parse::<usize>() {
            Ok(n) => n.max(1),
            Err(_) => {
                eprintln!("bad --concurrency: {v}");
                return ExitCode::from(2);
            }
        },
    };
    let t = Instant::now();
    let engine = match load_engine() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("failed to load models: {e:#}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("models loaded in {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
    serve::run(engine, serve::Options { addr, concurrency })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("serve") {
        #[cfg(feature = "server")]
        return serve(&args[1..]);
        #[cfg(not(feature = "server"))]
        {
            eprintln!("this build has no server: install with `cargo install facecore --features server`");
            return ExitCode::from(2);
        }
    }
    match run(&args) {
        Ok(Ok(v)) => {
            println!("{}", serde_json::to_string_pretty(&v).unwrap());
            ExitCode::SUCCESS
        }
        Ok(Err(e)) => {
            println!("{}", serde_json::to_string_pretty(&e.to_json()).unwrap());
            ExitCode::from(2)
        }
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(1)
        }
    }
}
