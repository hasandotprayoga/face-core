//! `facecore serve`: HTTP server that loads the models once. Same endpoints, multipart fields,
//! JSON shapes and error codes as the reference Python service:
//!
//!   GET  /health
//!   POST /face/detect     file, include_aligned=true
//!   POST /face/embedding  file, include_aligned=true
//!   POST /face/compare    file_a, file_b, threshold?, include_aligned=true
//!
//! Images are processed in memory only and never written to disk. The access log has method,
//! path, status and latency only: no images, no embeddings.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::multipart::MultipartRejection;
use axum::extract::{DefaultBodyLimit, Multipart, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use facecore::{FaceEngine, FaceError, FaceResult, cosine_similarity, report};
use serde_json::{Value, json};
use tokio::sync::Semaphore;

pub struct Options {
    pub addr: SocketAddr,
    /// Requests processed at once (each uses `FACE_THREADS` cores, 1 by default).
    pub concurrency: usize,
}

struct AppState {
    engine: FaceEngine,
    permits: Semaphore,
    concurrency: usize,
    /// Fixed worker threads for all CPU work: reusing them keeps allocator heaps warm.
    workers: rayon::ThreadPool,
}

type Shared = Arc<AppState>;

struct ApiError(FaceError);

impl From<FaceError> for ApiError {
    fn from(e: FaceError) -> Self {
        Self(e)
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.0.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (status, Json(self.0.to_json())).into_response()
    }
}

fn invalid_request(fields: &[&str]) -> ApiError {
    ApiError(FaceError::new("INVALID_REQUEST", format!("Field wajib tidak valid/tidak ada: {}", fields.join(", ")), 400))
}

fn ms_since(t: Instant) -> f64 {
    (t.elapsed().as_secs_f64() * 1e5).round() / 100.0
}

fn payload(eng: &FaceEngine, res: &FaceResult, include_aligned: bool) -> Value {
    let mut body = report::face_payload(&eng.cfg, res);
    if include_aligned {
        body["aligned_face_jpeg_base64"] = json!(base64::engine::general_purpose::STANDARD.encode(res.aligned.to_jpeg(90)));
    }
    body
}

struct Form {
    files: HashMap<String, Vec<u8>>,
    fields: HashMap<String, String>,
}

/// Read the whole multipart body into memory (never to disk).
async fn read_form(eng: &FaceEngine, mp: Result<Multipart, MultipartRejection>, required: &[&str]) -> Result<Form, ApiError> {
    let mut mp = mp.map_err(|_| invalid_request(required))?;
    let too_large = || ApiError(FaceError::new("FILE_TOO_LARGE", format!("Ukuran file melebihi {} byte.", eng.cfg.max_upload_bytes), 413));
    let mut form = Form { files: HashMap::new(), fields: HashMap::new() };
    loop {
        let field = match mp.next_field().await {
            Ok(Some(f)) => f,
            Ok(None) => break,
            Err(e) if e.status() == StatusCode::PAYLOAD_TOO_LARGE => return Err(too_large()),
            Err(_) => return Err(invalid_request(required)),
        };
        let name = field.name().unwrap_or_default().to_string();
        let is_file = field.file_name().is_some();
        let data = field.bytes().await.map_err(|e| if e.status() == StatusCode::PAYLOAD_TOO_LARGE { too_large() } else { invalid_request(required) })?;
        if is_file || required.contains(&name.as_str()) {
            form.files.insert(name, data.to_vec());
        } else {
            form.fields.insert(name, String::from_utf8_lossy(&data).into_owned());
        }
    }
    let missing: Vec<&str> = required.iter().copied().filter(|r| !form.files.contains_key(*r)).collect();
    if !missing.is_empty() {
        return Err(invalid_request(&missing));
    }
    Ok(form)
}

fn parse_bool(v: Option<&String>, default: bool) -> Result<bool, ApiError> {
    match v.map(|s| s.trim().to_ascii_lowercase()) {
        None => Ok(default),
        Some(s) if matches!(s.as_str(), "true" | "1" | "yes" | "on") => Ok(true),
        Some(s) if matches!(s.as_str(), "false" | "0" | "no" | "off") => Ok(false),
        Some(_) => Err(invalid_request(&["include_aligned"])),
    }
}

/// Run CPU-bound work on the worker pool, holding `n` of the concurrency permits.
async fn cpu<T: Send + 'static>(
    st: &Shared,
    n: u32,
    f: impl FnOnce(&FaceEngine) -> Result<T, FaceError> + Send + 'static,
) -> Result<T, ApiError> {
    let n = n.min(st.concurrency as u32).max(1);
    let _permit = st.permits.acquire_many(n).await.expect("semaphore closed");
    let st2 = st.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    st.workers.spawn(move || {
        let _ = tx.send(f(&st2.engine));
    });
    rx.await.map_err(|_| ApiError(FaceError::new("MODEL_ERROR", "Proses internal gagal.", 500)))?.map_err(ApiError)
}

async fn health(State(st): State<Shared>) -> Json<Value> {
    let cfg = &st.engine.cfg;
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "models": report::models_info(),
        "match_threshold": cfg.match_threshold,
        "threshold_source": "OpenCV SFace tutorial cosine baseline (0.363); not production-calibrated",
        "limits": {
            "max_upload_bytes": cfg.max_upload_bytes,
            "max_image_side": cfg.max_image_side,
            "min_image_side": cfg.min_image_side,
            "min_face_px": cfg.min_face_px,
        },
    }))
}

async fn detect(State(st): State<Shared>, mp: Result<Multipart, MultipartRejection>) -> Result<Json<Value>, ApiError> {
    let mut form = read_form(&st.engine, mp, &["file"]).await?;
    let include_aligned = parse_bool(form.fields.get("include_aligned"), true)?;
    let data = form.files.remove("file").unwrap_or_default();
    let body = cpu(&st, 1, move |eng| {
        let t0 = Instant::now();
        let img = eng.decode(&data)?;
        let t1 = Instant::now();
        let res = eng.analyze(&img)?;
        let mut body = payload(eng, &res, include_aligned);
        body["models"] = report::models_info();
        body["latency_ms"] = json!({
            "decode": ((t1 - t0).as_secs_f64() * 1e5).round() / 100.0,
            "detect_align": ms_since(t1),
            "total": ms_since(t0),
        });
        Ok(body)
    })
    .await?;
    Ok(Json(body))
}

async fn embedding(State(st): State<Shared>, mp: Result<Multipart, MultipartRejection>) -> Result<Json<Value>, ApiError> {
    let mut form = read_form(&st.engine, mp, &["file"]).await?;
    let include_aligned = parse_bool(form.fields.get("include_aligned"), true)?;
    let data = form.files.remove("file").unwrap_or_default();
    let body = cpu(&st, 1, move |eng| {
        let t0 = Instant::now();
        let img = eng.decode(&data)?;
        let t1 = Instant::now();
        let res = eng.analyze(&img)?;
        let t2 = Instant::now();
        let vec = eng.embed(&res)?;
        let mut body = payload(eng, &res, include_aligned);
        body["models"] = report::models_info();
        body["dimensions"] = json!(vec.len());
        // EXPOSE_EMBEDDINGS=false keeps the vector inside the server (e.g. when only /face/compare is used).
        if eng.cfg.expose_embeddings {
            body["embedding"] = json!(vec.iter().map(|v| (*v as f64 * 1e7).round() / 1e7).collect::<Vec<_>>());
        }
        body["latency_ms"] = json!({
            "decode": ((t1 - t0).as_secs_f64() * 1e5).round() / 100.0,
            "detect_align": ((t2 - t1).as_secs_f64() * 1e5).round() / 100.0,
            "embed": ms_since(t2),
            "total": ms_since(t0),
        });
        Ok(body)
    })
    .await?;
    Ok(Json(body))
}

async fn compare(State(st): State<Shared>, mp: Result<Multipart, MultipartRejection>) -> Result<Json<Value>, ApiError> {
    let mut form = read_form(&st.engine, mp, &["file_a", "file_b"]).await?;
    let include_aligned = parse_bool(form.fields.get("include_aligned"), true)?;
    let thr = match form.fields.get("threshold").map(|s| s.trim()).filter(|s| !s.is_empty()) {
        None => st.engine.cfg.match_threshold,
        Some(s) => s.parse::<f64>().map_err(|_| invalid_request(&["threshold"]))?,
    };
    let thr = report::check_threshold(thr)?;
    let a = form.files.remove("file_a").unwrap_or_default();
    let b = form.files.remove("file_b").unwrap_or_default();
    // The two images are independent: process them on two cores at once.
    let body = cpu(&st, 2, move |eng| {
        let t0 = Instant::now();
        let run = |data: Vec<u8>| {
            let s = Instant::now();
            eng.embedding_from_bytes(&data).map(|(res, vec)| (res, vec, ms_since(s)))
        };
        let (ra, rb) = rayon::join(|| run(a), || run(b));
        let (ra, ea, ta) = ra.map_err(|e| report::tag_image(e, "a"))?;
        let (rb, eb, tb) = rb.map_err(|e| report::tag_image(e, "b"))?;
        let score = cosine_similarity(&ea, &eb).ok_or_else(|| FaceError::new("MODEL_ERROR", "Embedding tidak valid.", 500))?;
        let mut body = report::compare_payload(&eng.cfg, &ra, &rb, score, thr);
        if include_aligned {
            body["image_a"] = payload(eng, &ra, true);
            body["image_b"] = payload(eng, &rb, true);
        }
        body["latency_ms"] = json!({"image_a": ta, "image_b": tb, "total": ms_since(t0)});
        Ok(body)
    })
    .await?;
    Ok(Json(body))
}

async fn not_found() -> Response {
    (StatusCode::NOT_FOUND, Json(json!({"error": {"code": "NOT_FOUND", "message": "Not Found"}}))).into_response()
}

/// Method, path, status and latency. Never bodies, images or embeddings.
async fn access_log(req: Request, next: Next) -> Response {
    let (method, path) = (req.method().clone(), req.uri().path().to_string());
    let t = Instant::now();
    let resp = next.run(req).await;
    eprintln!("{method} {path} {} {:.1}ms", resp.status().as_u16(), t.elapsed().as_secs_f64() * 1000.0);
    resp
}

pub fn run(engine: FaceEngine, opts: Options) -> std::process::ExitCode {
    let rt = match tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("tokio: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    rt.block_on(serve(engine, opts))
}

async fn serve(engine: FaceEngine, opts: Options) -> std::process::ExitCode {
    let max_upload = engine.cfg.max_upload_bytes;
    let workers = match rayon::ThreadPoolBuilder::new().num_threads(opts.concurrency).thread_name(|i| format!("worker-{i}")).build() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("worker pool: {e}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let state: Shared = Arc::new(AppState { engine, permits: Semaphore::new(opts.concurrency), concurrency: opts.concurrency, workers });
    let app = Router::new()
        .route("/health", get(health))
        .route("/face/detect", post(detect))
        .route("/face/embedding", post(embedding))
        .route("/face/compare", post(compare))
        .fallback(not_found)
        // Two images plus form overhead; a single oversized file still gets FILE_TOO_LARGE from decode.
        .layer(DefaultBodyLimit::max(2 * max_upload + 2 * 1024 * 1024))
        .layer(middleware::from_fn(access_log))
        .with_state(state);
    let listener = match tokio::net::TcpListener::bind(opts.addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("bind {}: {e}", opts.addr);
            return std::process::ExitCode::FAILURE;
        }
    };
    eprintln!("listening on http://{}  (concurrency {})", opts.addr, opts.concurrency);
    let shutdown = async {
        let ctrl_c = tokio::signal::ctrl_c();
        #[cfg(unix)]
        let term = async {
            if let Ok(mut s) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                s.recv().await;
            }
        };
        #[cfg(not(unix))]
        let term = std::future::pending::<()>();
        tokio::select! { _ = ctrl_c => {}, _ = term => {} }
    };
    match axum::serve(listener, app).with_graceful_shutdown(shutdown).await {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("server error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
