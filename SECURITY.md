# Security policy

face-core decodes untrusted images and runs neural networks on them, so input-handling bugs can be
security issues.

## Reporting a vulnerability

Please **do not open a public issue**. Report it privately through GitHub: open the repository's
**Security** tab and choose **Report a vulnerability**. Include the affected version, the platform
and a minimal reproduction. Do not include photos of real people: use a synthetic or crafted file.

You can expect an acknowledgement within 7 days. Fixes are released as a new patch version, and the
advisory is published after the release.

## Supported versions

Only the latest release receives fixes. Version v0.2.0 is retracted.

## In scope

- Crashes, panics crossing the C ABI, memory-safety issues, hangs or excessive memory use caused by
  a crafted image (for example decompression bombs that bypass `MAX_IMAGE_PIXELS`).
- Problems in the model download tools (for example bypassing the SHA-256 checks).

## Out of scope

- Spoofing with photos, screens or masks: face-core does not provide liveness detection (see
  [DISCLAIMER.md](DISCLAIMER.md), section 4).
- Accuracy or bias of the third-party models.
