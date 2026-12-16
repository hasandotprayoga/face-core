# Contributing to face-core

Thank you for helping. Bug reports, fixes, documentation and new language bindings are welcome.

## License of contributions

face-core is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). Unless you
explicitly state otherwise, any contribution you intentionally submit for inclusion in face-core is
dual-licensed as above, without any additional terms or conditions (Apache-2.0, section 5). Only
submit work that you have the right to submit under these licenses.

## No real faces, no model weights

- **Never commit photos or embeddings of real people**, including yourself, in code, tests, issues or
  pull requests. Face images and embeddings are biometric personal data. Tests must use synthetic
  images (see `tests/` and `scripts/jpeg_parity.py`) or images whose license explicitly allows
  redistribution and that contain no identifiable person.
- **Never commit model weights** (`*.onnx`). The models are third-party works that this project does
  not distribute; see [DISCLAIMER.md](DISCLAIMER.md). To add support for another model, change
  `scripts/models.lock` (URL, SHA-256, license) and document its license and training data.
- When you report a wrong result, describe the image (size, format, lighting, pose) or share a
  synthetic reproduction, not the photo itself.

## Before you open a pull request

```bash
FACECORE_ACCEPT_MODEL_LICENSES=1 sh scripts/download_models.sh   # read DISCLAIMER.md first
cargo test --release --features bundled-models
cargo clippy --workspace --all-targets --features bundled-models,mimalloc -- -D warnings
make header-check go-test                                         # if you touched ffi/ or go/
```

- Optimisations must not change outputs: the bit-exactness tests (`tests/prelu_exact.rs`,
  `tests/resize_exact.rs`) and the JPEG parity check (`scripts/jpeg_parity.py`) must keep passing.
- Changes to the pipeline that affect parity with OpenCV need a before/after measurement in the
  pull request description.
- Keep the C header and its Go copy identical (`make header-check`).
- Commit messages follow `type: summary` in English (`feat:`, `fix:`, `docs:`, `ci:`, `chore:`).

## Reporting bugs and security issues

Open a GitHub issue for bugs. For security vulnerabilities, follow [SECURITY.md](SECURITY.md) and do
not open a public issue.

## Conduct

Everyone taking part in this project is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
