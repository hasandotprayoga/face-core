# face-core

Face detection and 1:1 face verification in **pure Rust**: YuNet (detector) + SFace (128-d embedding), run with the [`tract`](https://github.com/sonos/tract) ONNX runtime. No OpenCV, no Python, no C libraries. With the `bundled-models` feature, both models are embedded in the binary.

| Use it from | How |
|---|---|
| **Go** | `go get github.com/hasandotprayoga/face-core-go/facecore`: prebuilt for Linux (glibc/musl) and macOS, no Rust needed. Source in [`go/facecore`](go/facecore) |
| **Any language with a C FFI** (C/C++, Python ctypes, Node ffi, Java JNA/Panama, C#, PHP FFI, ...) | [`ffi/`](ffi): static/shared library + [`face_core.h`](ffi/include/face_core.h) |
| **Rust** | the `face_core` crate |
| **Shell / any language via a process** | the `face-core` CLI (JSON on stdout) |

The pipeline reproduces OpenCV 4.x `FaceDetectorYN` + `FaceRecognizerSF` closely enough that verification decisions match. See [Parity with OpenCV](#parity-with-opencv). Embeddings created by an OpenCV/Python service can therefore be verified with face-core, and the other way round.

> **Status: early (0.x).** The API may still change. The models are third-party works that face-core does not distribute: read [DISCLAIMER.md](DISCLAIMER.md) ([Bahasa Indonesia](DISCLAIMER.id.md)) before using them, and before any commercial use.

## Quick start

```bash
# Read DISCLAIMER.md first: the variable states that you accept the models' terms.
FACECORE_ACCEPT_MODEL_LICENSES=1 sh scripts/download_models.sh   # into ./models, SHA-256 verified
cargo run --release --bin face-core -- compare ktp.jpg selfie.jpg
```

```text
face-core detect  <image>
face-core embed   <image>
face-core compare <image_a> <image_b> [--threshold 0.363]
face-core bench   <image> [iterations]
```

Output is JSON. Errors are printed as `{"error": {"code", "message", "details"}}` and exit with code 2.

### As a library

```toml
[dependencies]
face-core = { git = "https://github.com/hasandotprayoga/face-core", tag = "v0.3.1" }
```

```rust
use face_core::{FaceEngine, Settings, cosine_similarity};

// Load models from a directory (Settings::from_env reads MODEL_DIR and the variables below)...
let engine = FaceEngine::new(Settings { model_dir: "models".into(), ..Settings::default() })?;
// ...or from bytes, or from the embedded copy with the `bundled-models` feature:
// let engine = FaceEngine::from_bytes(settings, &yunet_onnx, &sface_onnx)?;
// let engine = FaceEngine::bundled(settings)?;

let (face, embedding) = engine.embedding_from_bytes(&image_bytes)?; // Vec<f32>, 128-d, L2-normalised
let score = cosine_similarity(&embedding, &stored_embedding).unwrap();
let is_match = score >= engine.cfg.match_threshold;
```

`FaceEngine` is `Send + Sync` and holds no global lock, so share one instance (for example in an `Arc`) across threads. Errors are `FaceError` values with a stable `code`, an HTTP-style `status` and `details`. See [Error codes](#error-codes).

### Embedding the models (`bundled-models`)

The ONNX files (~37 MB) are **not** part of this repository. With `bundled-models`, `build.rs` reads them at compile time from `FACE_CORE_MODEL_DIR` (default `./models` in this crate):

```bash
FACECORE_ACCEPT_MODEL_LICENSES=1 sh scripts/download_models.sh /opt/face-models
FACE_CORE_MODEL_DIR=/opt/face-models cargo build --release --features bundled-models
```

When face-core is a git dependency, set `FACE_CORE_MODEL_DIR` to an **absolute** path.

### Docker

```bash
# static musl binary with embedded models, FROM scratch (accepting the model terms, see DISCLAIMER.md)
docker build --build-arg FACECORE_ACCEPT_MODEL_LICENSES=1 -t face-core .
docker run --rm -v "$PWD/photos:/data:ro" face-core compare /data/a.jpg /data/b.jpg
```

## C API

`ffi/` builds `libface_core_ffi.a` / `.so` / `.dylib` (`cargo build --release -p face-core-ffi`, add `--features bundled-models` to embed the models). The header [`ffi/include/face_core.h`](ffi/include/face_core.h) documents the contract. In short:

- `facecore_engine_new(config_json, &engine, &out_json)` and `facecore_engine_free(engine)`
- `facecore_detect`, `facecore_embedding` (writes the exact float32 vector to your buffer), `facecore_compare`, `facecore_cosine`
- Every call returns 0 (ok), 1 (face/input error such as `NO_FACE`) or 2 (internal error). Results and errors are JSON strings, freed with `facecore_string_free`.
- Panics never cross the boundary. One engine can be used from many threads at once.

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

## Roadmap

- Publish to crates.io (the crate contains no model weights; see [DISCLAIMER.md](DISCLAIMER.md))
