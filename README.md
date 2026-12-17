# face-core

Face detection and 1:1 face verification in **pure Rust**: YuNet (detector) + SFace (128-d embedding), run with the [`tract`](https://github.com/sonos/tract) ONNX runtime. No OpenCV, no Python, no C libraries. With the `bundled-models` feature, both models are embedded in the binary.

| Use it from | How |
|---|---|
| **Go** | `go get github.com/hasandotprayoga/face-core-go/facecore`: prebuilt for Linux (glibc/musl) and macOS, no Rust needed. Source in [`go/facecore`](go/facecore) |
| **Any language with a C FFI** (C/C++, Python ctypes, Node ffi, Java JNA/Panama, C#, PHP FFI, ...) | [`ffi/`](ffi): static/shared library + [`face_core.h`](ffi/include/face_core.h) |
| **Rust** | [`facecore`](https://crates.io/crates/facecore) on crates.io (`cargo add facecore`) |
| **Shell / any language via a process** | the `facecore` CLI (JSON on stdout) |

The pipeline reproduces OpenCV 4.x `FaceDetectorYN` + `FaceRecognizerSF` closely enough that verification decisions match. See [Parity with OpenCV](#parity-with-opencv). Embeddings created by an OpenCV/Python service can therefore be verified with face-core, and the other way round.

> **Status: early (0.x).** The API may still change. The models are third-party works that face-core does not distribute: read [DISCLAIMER.md](DISCLAIMER.md) ([Bahasa Indonesia](DISCLAIMER.id.md)) before using them, and before any commercial use.

## 1. Get the models

face-core needs two ONNX files (~37 MB) that it does **not** ship: they are third-party works with their own terms. Read [DISCLAIMER.md](DISCLAIMER.md) ([Bahasa Indonesia](DISCLAIMER.id.md)) first. The downloaders refuse to run until you accept those terms with `FACECORE_ACCEPT_MODEL_LICENSES=1` (or `-accept-model-licenses`). Every route below verifies the SHA-256 checksums pinned in [`scripts/models.lock`](scripts/models.lock).

```bash
# a) With Go installed (no clone needed)
go run github.com/hasandotprayoga/face-core-go/facecore/cmd/facecore-models@latest \
    -accept-model-licenses -dir ./models

# b) With curl only (no clone needed)
curl -fsSLO https://raw.githubusercontent.com/hasandotprayoga/face-core/main/scripts/download_models.sh
curl -fsSLO https://raw.githubusercontent.com/hasandotprayoga/face-core/main/scripts/models.lock
FACECORE_ACCEPT_MODEL_LICENSES=1 sh download_models.sh ./models ./models.lock

# c) From a clone of this repository (into ./models)
FACECORE_ACCEPT_MODEL_LICENSES=1 sh scripts/download_models.sh
```

You can also download the two files yourself from the URLs in `scripts/models.lock`. The Go package can download them automatically on first use instead (`Config{AcceptModelLicenses: true}`).

## 2. Use it

### Command line (`facecore`)

```bash
cargo install facecore                 # installs the `facecore` command (needs Rust: https://rustup.rs)
export MODEL_DIR=$PWD/models           # where the two .onnx files are (default: /models)

facecore compare ktp.jpg selfie.jpg    # 1:1 verification of two photos
facecore detect  photo.jpg             # the single face: box, landmarks, quality
facecore embed   photo.jpg             # the same plus the 128-d embedding
facecore bench   photo.jpg 30          # latency per stage
```

Results are JSON on stdout. Shortened output of `compare` for two different people:

```json
{
  "similarity": 0.135742,
  "metric": "cosine",
  "threshold": 0.363,
  "match": false,
  "status": "NO_MATCH",
  "image_a": {
    "image": {"width": 960, "height": 1200},
    "face": {
      "box": {"x": 510.7, "y": 224.7, "width": 160.4, "height": 208.7},
      "landmarks": {"right_eye": {"x": 545.1, "y": 307.4}, "left_eye": {"x": 619.5, "y": 305.5},
                    "nose_tip": {"x": 577.7, "y": 346.9}, "mouth_right": {"x": 555.3, "y": 375.8},
                    "mouth_left": {"x": 619.9, "y": 376.3}},
      "score": 0.9313
    },
    "faces_detected": 1,
    "quality": {"face_width_px": 160.4, "face_height_px": 208.7, "blur_score": 2130.89,
                "blur_threshold": 25.0, "is_blurry": false}
  },
  "image_b": { "...": "same fields as image_a" },
  "models": {"detector": {"name": "yunet", "version": "2023mar"},
             "recognizer": {"name": "sface", "version": "2021dec"},
             "dimensions": 128, "runtime": "face-core (tract)"},
  "latency_ms": {"image_a": 53.82, "image_b": 28.55, "total": 82.64}
}
```

`status` is `MATCH` when `similarity >= threshold` (change it with `--threshold 0.4` or `FACE_MATCH_THRESHOLD`). When an image cannot be used, the command prints an error and exits with code 2:

```json
{"error": {"code": "NO_FACE", "message": "Gambar A: Tidak ada wajah terdeteksi pada gambar.", "details": {"image": "a"}}}
```

See [Error codes](#error-codes). Error messages are in Indonesian; use `code` in programs.

### HTTP server (`facecore serve`)

For web apps in any language: the models are loaded once and every request is answered in tens of milliseconds, instead of starting a process per photo.

```bash
cargo install facecore --features server
MODEL_DIR=$PWD/models facecore serve                    # http://127.0.0.1:8000 (--addr 0.0.0.0:8000 to expose it)

curl -F file_a=@ktp.jpg -F file_b=@selfie.jpg http://127.0.0.1:8000/face/compare
```

| Endpoint | Multipart fields | Returns |
|---|---|---|
| `GET /health` | | models, threshold, limits |
| `POST /face/detect` | `file`, `include_aligned=true` | the single face, quality, aligned face as base64 JPEG |
| `POST /face/embedding` | `file`, `include_aligned=true` | the same plus the 128-d `embedding` (omitted with `EXPOSE_EMBEDDINGS=false`) |
| `POST /face/compare` | `file_a`, `file_b`, `threshold?`, `include_aligned=true` | `similarity`, `MATCH` / `NO_MATCH`; both photos are processed in parallel |

Errors are the same JSON and HTTP statuses as the CLI (`{"error": {"code": "NO_FACE", ...}}` with 422, see [Error codes](#error-codes)). Requests run in parallel on a fixed worker pool (`--concurrency`, or `MAX_CONCURRENCY`, default: number of CPUs); every [configuration](#configuration) variable applies. Photos stay in memory and are never written to disk; the log has method, path, status and latency only. On an Apple M2, a compare of two photos takes ~40-50 ms.

### Go

```bash
go get github.com/hasandotprayoga/face-core-go/facecore@latest   # prebuilt, no Rust needed
```

```go
eng, err := facecore.New(facecore.Config{ModelDir: "./models"}) // or AcceptModelLicenses: true to download
res, err := eng.Compare(idCardPhoto, selfie)                     // res.Status: MATCH / NO_MATCH
```

Full guide (platforms, errors, Docker, static builds): [face-core-go README](https://github.com/hasandotprayoga/face-core-go#readme) and [pkg.go.dev](https://pkg.go.dev/github.com/hasandotprayoga/face-core-go/facecore).

### Rust

```bash
cargo add facecore
```

```rust
use facecore::{FaceEngine, Settings, cosine_similarity};

// Load the models from a directory (Settings::from_env() reads MODEL_DIR and the variables below)...
let engine = FaceEngine::new(Settings { model_dir: "models".into(), ..Settings::default() })?;
// ...or from bytes, or from the embedded copy with the `bundled-models` feature:
// let engine = FaceEngine::from_bytes(settings, &yunet_onnx, &sface_onnx)?;
// let engine = FaceEngine::bundled(settings)?;

let (face, embedding) = engine.embedding_from_bytes(&image_bytes)?; // Vec<f32>, 128-d, L2-normalised
let score = cosine_similarity(&embedding, &stored_embedding).unwrap();
let is_match = score >= engine.cfg.match_threshold;
```

`FaceEngine` is `Send + Sync` and holds no global lock, so share one instance (for example in an `Arc`) across threads. Errors are `FaceError` values with a stable `code`, an HTTP-style `status` and `details`. See [Error codes](#error-codes). API reference: [docs.rs/facecore](https://docs.rs/facecore).

### C, Python and other languages (C API)

Build the library once (needs Rust):

```bash
git clone https://github.com/hasandotprayoga/face-core && cd face-core
cargo build --release -p face-core-ffi   # target/release/libface_core_ffi.{a,so,dylib}
```

The header [`ffi/include/face_core.h`](ffi/include/face_core.h) documents the contract. In short:

- `facecore_engine_new(config_json, &engine, &out_json)` and `facecore_engine_free(engine)`. The config is JSON, for example `{"model_dir": "./models"}`.
- `facecore_detect`, `facecore_embedding` (writes the exact float32 vector to your buffer), `facecore_compare`, `facecore_cosine`.
- Every call returns 0 (ok), 1 (face/input error such as `NO_FACE`) or 2 (internal error). Results and errors are the same JSON as the CLI (errors also carry an HTTP-style `status`), freed with `facecore_string_free`.
- Panics never cross the boundary. One engine can be used from many threads at once.

Complete, runnable examples:

- **C**: [`ffi/examples/compare.c`](ffi/examples/compare.c)
  ```bash
  cc ffi/examples/compare.c -Iffi/include -Ltarget/release -lface_core_ffi -o compare   # Linux: add -lm -ldl -lpthread
  DYLD_LIBRARY_PATH=target/release ./compare ./models a.jpg b.jpg                     # Linux: LD_LIBRARY_PATH
  ```
- **Python** (standard library `ctypes` only): [`ffi/examples/compare.py`](ffi/examples/compare.py), with a small `Engine` class you can copy
  ```bash
  python3 ffi/examples/compare.py target/release/libface_core_ffi.dylib ./models a.jpg b.jpg   # Linux: .so
  # similarity 0.1357 -> NO_MATCH
  ```

Node (`ffi-napi`/`koffi`), Java (JNA/Panama), C# (P/Invoke) and PHP FFI follow the same pattern as the Python example.

### Embedding the models (`bundled-models`)

With the `bundled-models` feature, `build.rs` embeds both files at compile time from `FACE_CORE_MODEL_DIR` (default `./models` in this crate), so no model files are needed at runtime:

```bash
FACE_CORE_MODEL_DIR=/opt/face-models cargo build --release --features bundled-models
cargo install facecore --features bundled-models   # with FACE_CORE_MODEL_DIR set to an absolute path
```

When facecore is a dependency (from crates.io or git), set `FACE_CORE_MODEL_DIR` to an **absolute** path. The same feature exists for the C library: `cargo build --release -p face-core-ffi --features bundled-models`.

### Docker

```bash
# static musl binary with embedded models, FROM scratch (accepting the model terms, see DISCLAIMER.md)
docker build --build-arg FACECORE_ACCEPT_MODEL_LICENSES=1 -t facecore .
docker run --rm -v "$PWD/photos:/data:ro" facecore compare /data/a.jpg /data/b.jpg
docker run --rm -p 8000:8000 facecore serve --addr 0.0.0.0:8000   # HTTP server
```

## Configuration

`Settings::from_env()` reads these variables. `Settings::default()` uses the same defaults.

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `/models` | directory with the two ONNX files |
| `MAX_UPLOAD_BYTES` | 5242880 | input size limit (`FILE_TOO_LARGE`) |
| `MIN_IMAGE_SIDE` / `MAX_IMAGE_SIDE` | 64 / 4096 | image dimension limits, checked from the header before decoding |
| `MAX_IMAGE_PIXELS` | 16000000 | pixel limit (decompression-bomb guard) |
| `DET_SCORE_THRESHOLD` / `DET_NMS_THRESHOLD` | 0.9 / 0.3 | YuNet thresholds |
| `MIN_FACE_PX` | 40 | smallest accepted face side (`FACE_TOO_SMALL`) |
| `BLUR_THRESHOLD` / `REJECT_BLURRY` | 25 / false | Laplacian-variance sharpness; reject blurry faces when enabled (`FACE_BLURRY`) |
| `FACE_MATCH_THRESHOLD` | 0.363 | cosine threshold (OpenCV's SFace baseline; **tune it on your own data**) |
| `EXPOSE_EMBEDDINGS` | true | whether callers may return raw embeddings |
| `FACE_THREADS` | 1 | threads used **inside one image** (matmul, resize). Results are identical for any value |

For servers, keep `FACE_THREADS=1` and run several requests in parallel instead: this gives more throughput. Raise it only when the latency of a single request matters most.

## Pipeline

1. **Decode** (`imaging.rs`): magic-byte type check (JPEG/PNG/WebP), size and dimension limits from the header, truncated-JPEG detection, EXIF orientation.
2. **Detect** (`detector.rs`): `INTER_AREA` resize (`resize.rs`), padding to a multiple of 32, YuNet anchor decoding for strides 8/16/32, then NMS. The input is tried at a long side of 640, then 320 and 1280. Exactly one face is required.
3. **Align** (`align.rs`): similarity transform (Umeyama) to the ArcFace 112×112 template, then a bit-exact emulation of OpenCV's fixed-point `warpAffine`.
4. **Embed** (`recognizer.rs`): SFace produces an L2-normalised 128-d vector. A fused PReLU op (`prelu.rs`) gives bit-identical output, about 30% faster.

### Error codes

`EMPTY_FILE`, `FILE_TOO_LARGE`, `UNSUPPORTED_TYPE`, `CORRUPT_IMAGE`, `IMAGE_TOO_SMALL`, `IMAGE_TOO_LARGE`, `NO_FACE`, `MULTIPLE_FACES`, `FACE_TOO_SMALL`, `FACE_BLURRY`, `INVALID_THRESHOLD`, `MODEL_ERROR`.

## Parity with OpenCV

Measured against a Python service built on OpenCV 4.14 (`cv2.FaceDetectorYN` / `cv2.FaceRecognizerSF`), on 82 test files (62 valid faces, 20 error cases). Each stage was compared on identical inputs.

| Stage | Result |
|---|---|
| Error codes | 82/82 identical |
| YuNet + post-processing + NMS | same face count, coordinates within 0.0001 px |
| Alignment `warpAffine` | bit-exact |
| SFace on the same crop | cosine 0.99999999999 |
| JPEG decoding, default (`jpeg-decoder` vs libjpeg-turbo) | mean difference 0.03 levels, max 3. This is the only remaining source of difference |
| JPEG decoding, `libjpeg-turbo` feature | **bit-exact** (72/72 synthetic JPEGs vs OpenCV 4.14 and 5.1: 4:4:4/4:2:2/4:2:0, progressive, grey, CMYK, restart markers, EXIF orientation) |
| End-to-end embedding from file | cosine vs OpenCV: min 0.9953, mean 0.9992 |
| Pair scores (1,891 pairs) | max score difference 0.029, **0 match/no-match decisions changed** at 0.363 |

These figures describe our own test set and are not a guarantee for your data (see [DISCLAIMER.md](DISCLAIMER.md), sections 4 and 5). For production, still use **one** implementation for both enrolment and verification.

### Bit-exact JPEG decoding (`libjpeg-turbo`)

```bash
cargo build --release --features libjpeg-turbo           # ffi: -p face-core-ffi --features libjpeg-turbo
```

Decodes JPEG with libjpeg-turbo, the library inside OpenCV, using the same settings as `cv2.imdecode(IMREAD_COLOR)`, so the remaining JPEG difference disappears. It is not pure Rust any more: by default libjpeg-turbo 3.1 is built from source and linked statically, which needs a C compiler and CMake (and `nasm` on x86_64 for SIMD; without it the build still works, just slower). Set `TURBOJPEG_SOURCE=pkg-config` to link a system libjpeg-turbo instead. Verify with `scripts/jpeg_parity.py` (CI runs it on every push).

## Performance

Linux arm64 in Docker (2 vCPU), measured through a full HTTP stack. One compare is 2 images processed in parallel:

| | OpenCV (Python) | face-core |
|---|---|---|
| Compare 2 images, p50 | 61 ms | **45 ms** |
| Compare throughput | 16.6 req/s | **22.3 req/s** |
| Detect 1 image (1280×853), p50 | **19 ms** | 26 ms |
| Container image | 152 MB | **45 MB** |
| Startup | 613 ms | **116 ms** |

- **Use the `mimalloc` allocator in your binary**, especially with musl. musl's malloc made inference about 1.4× slower.
- These are our measurements, not guarantees. **Benchmark on your target platform.** On macOS, tract uses Apple's AMX matrix units, so Mac numbers are much faster than on Linux servers.
- Model load takes about 85 ms. The YuNet plan is compiled once per input shape (about 25 ms) and then cached.
- `examples/stages.rs` and `examples/opprof.rs` profile time per pipeline stage and per model op.

## Models and licensing

The **code** in this repository is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

The **model weights are third-party works and are not distributed by face-core** (not in this repository, the crate, the Go modules or the prebuilt libraries). They have their own terms. `scripts/download_models.sh` and the Go downloader fetch them from [opencv_zoo](https://github.com/opencv/opencv_zoo), pinned to one commit with SHA-256 checksums (`scripts/models.lock`), and **refuse to download** unless you accept those terms with `FACECORE_ACCEPT_MODEL_LICENSES=1` (Go: `Config.AcceptModelLicenses` or `facecore-models -accept-model-licenses`):

| Model | File license | Open question |
|---|---|---|
| YuNet `face_detection_yunet_2023mar.onnx` | MIT | trained on WIDER FACE; commercial-use terms of the dataset not verified |
| SFace `face_recognition_sface_2021dec.onnx` | Apache-2.0 | **training data is undocumented.** The SFace paper used CASIA-WebFace, VGGFace2 and MS-Celeb-1M, which are typically research/non-commercial. Commercial use of these weights is **unconfirmed** |

This is not legal advice. Before commercial use, get legal review, or replace SFace with a model whose training data you have rights to. `FaceEngine::from_bytes` accepts any compatible ONNX files.

Face embeddings are biometric data in many jurisdictions (for example GDPR art. 9, Indonesia's UU PDP). Get consent, encrypt stored embeddings, and keep retention to a minimum.

**[DISCLAIMER.md](DISCLAIMER.md)** ([Bahasa Indonesia](DISCLAIMER.id.md)) sets out what the user of face-core (for example a company building a product with it) is responsible for: the model licenses, biometric data protection, and the accuracy of and decisions based on the results. The code is provided "AS IS", without warranty.

## Releases

Pushing a tag `vX.Y.Z` runs `.github/workflows/release.yml`. It builds the C library for 6 platforms, tests the assembled Go distribution on Linux glibc, Alpine/musl (including a fully static binary) and macOS, then publishes it to [face-core-go](https://github.com/hasandotprayoga/face-core-go) with module tags such as `facecore/vX.Y.Z` and `linux-amd64/vX.Y.Z`. Publishing uses the deploy key in the `FACE_CORE_GO_DEPLOY_KEY` secret.

## Development

```bash
FACECORE_ACCEPT_MODEL_LICENSES=1 sh scripts/download_models.sh
cargo test --release            # model-dependent tests are skipped when ./models is missing
cargo clippy --workspace --all-targets --features bundled-models,mimalloc
make go-test                    # Go package (builds the C library first)
```

Tests include bit-exactness checks for the fused PReLU (`tests/prelu_exact.rs`) and the optimised resize (`tests/resize_exact.rs`). Optimisations must not change outputs.

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). Never include photos of real people or model weights. Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md). Participation follows the [Code of Conduct](CODE_OF_CONDUCT.md).
