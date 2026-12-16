# Disclaimer and user responsibilities

> This document is available in English (`DISCLAIMER.md`) and Indonesian
> ([`DISCLAIMER.id.md`](DISCLAIMER.id.md)). Both versions are valid. In case of any difference in
> interpretation, the Indonesian version prevails.

face-core is source code for face detection and face verification. This document explains what the
face-core project provides and what anyone who uses it (the "user", typically a company that builds a
product or service with it) is responsible for. It adds to, and does not replace, the
[MIT](LICENSE-MIT) and [Apache-2.0](LICENSE-APACHE) licenses of the code.

## 1. No warranty, no liability

The code is provided **"AS IS"**, without warranty of any kind, express or implied, including
warranties of merchantability, fitness for a particular purpose, accuracy and non-infringement. In no
event are the authors or contributors liable for any claim, damages or other liability arising from
the use of face-core, of any model used with it, or of any decision made with it. The exact terms are
in the license you choose: MIT (the "THE SOFTWARE IS PROVIDED AS IS" paragraph) or Apache-2.0
(sections 7 and 8).

## 2. Model weights are third-party and not distributed by this project

face-core needs two ONNX models: a face detector (YuNet) and a face recognizer (SFace). These are
**third-party works**. The face-core project does **not** include, host, sell or distribute them:
they are not in this repository, the Rust crate, the Go modules or the prebuilt libraries.

The helper tools (`scripts/download_models.sh`, the Go `models` package, `facecore-models` and the
automatic download in `facecore.New`) only fetch the files from their upstream source
([opencv_zoo](https://github.com/opencv/opencv_zoo)), pinned by SHA-256 checksum, **at the user's
explicit request**. They refuse to download unless the user sets `FACECORE_ACCEPT_MODEL_LICENSES=1`
(or the equivalent option). By doing so, the user confirms that they have read this document and
the terms of each model, and that **they alone** decide whether they may use the models for their
purpose. A user who does not accept these terms must not download or use the models through these
tools. Versions of face-core before v0.3.0 downloaded the models without asking; they are retracted
and should not be used.

Known open questions (as of December 2026; check the current state yourself):

| Model | Declared file license | Open question |
|---|---|---|
| YuNet `face_detection_yunet_2023mar.onnx` | MIT | trained on WIDER FACE; the commercial-use terms of that dataset are not verified |
| SFace `face_recognition_sface_2021dec.onnx` | Apache-2.0 | the training data is **undocumented**. The SFace paper used CASIA-WebFace, VGGFace2 and MS-Celeb-1M, which are typically licensed for research/non-commercial use only. Whether the weights may be used commercially is **unconfirmed** |

A model license granted by its publisher may not cover rights in the data it was trained on, and
the publishers disclaim liability as well. The user is responsible for:

- reviewing the license and training-data provenance of every model they use, with legal counsel
  where needed, before any commercial or production use;
- replacing a model with one they have the rights to, if required (`FaceEngine::from_bytes` and
  `Config.ModelDir` accept any compatible ONNX files). Embeddings from different models are not
  compatible, so a model change requires re-enrolment.

## 3. Biometric and personal data

Face images and face embeddings are personal data, and in many jurisdictions sensitive biometric
data (for example Indonesia's UU No. 27/2022 on Personal Data Protection (UU PDP), and GDPR
article 9). face-core runs entirely inside the user's own process: it does not store, log or send
images, embeddings or results anywhere. The user is therefore the party that decides why and how
the data is processed (the data controller), and is responsible for:

- a lawful basis and, where required, explicit consent of the people whose faces are processed;
- purpose limitation, data minimisation, retention limits and deletion;
- security of stored images and embeddings (for example encryption at rest and access control);
- impact assessments, records of processing and any notification or registration duties;
- the rights of the people concerned (access, correction, deletion, objection).

## 4. Accuracy and decisions

Face detection and verification make mistakes: false matches, false non-matches and missed faces.
Error rates depend on image quality, the threshold and the population, and can differ between
demographic groups. The default threshold (0.363) is a published baseline, not a guarantee. The
user is responsible for:

- testing accuracy and bias on data representative of their own users and choosing thresholds;
- liveness / anti-spoofing checks, which face-core does not provide;
- not using a face-core result as the sole basis for decisions with legal or similarly significant
  effects on a person without appropriate human review and a way to contest the decision;
- complying with any sector rules that apply to identity verification (for example financial
  services KYC regulations).

## 5. Measurements are not guarantees

Accuracy, parity and performance figures in the documentation were measured on the project's own
test data and hardware. They describe those measurements only and are not a promise of results on
the user's data or systems.

## 6. Changes and not legal advice

This document may be updated. The version included with the release of face-core that the user
uses applies to that release. This document describes how the project is provided. It is not legal
advice. Obtain your own legal advice for your use case.
