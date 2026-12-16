# facecore

Go package for face detection and 1:1 face verification (YuNet + SFace), running in-process on a prebuilt native library. Installation, Docker usage and licensing: see the [repository README](../README.md). The models are third-party works, not distributed by face-core: read [DISCLAIMER.md](../DISCLAIMER.md) before downloading them.

```go
eng, err := facecore.New(facecore.Config{AcceptModelLicenses: true}) // see DISCLAIMER.md; or Config{ModelDir: "/models", NoDownload: true}
defer eng.Close()

emb, err := eng.Embedding(photo)              // Vector []float32 (128), Face, Quality
score, _ := facecore.Cosine(stored, emb.Vector)
res, err := eng.Compare(idCardPhoto, selfie)  // res.Status: MATCH / NO_MATCH
```

| | |
|---|---|
| `New(Config) (*Engine, error)` | load models (~100 ms); downloads them once if no `ModelDir` |
| `(*Engine).Detect(img)` | exactly one face: box, 5 landmarks, score, quality (size, blur) |
| `(*Engine).Embedding(img)` | `Detection` + exact float32 embedding |
| `(*Engine).Compare(a, b)` / `CompareWithThreshold(a, b, t)` | similarity, match, both detections |
| `(*Engine).MatchThreshold()` | configured threshold (default 0.363, tune on your data) |
| `(*Engine).Close()` | free the models (waits for running calls) |
| `Cosine(a, b)` | compare stored embeddings |
| `IsCode(err, code)`, `*Error` | errors with stable codes and a suggested HTTP status |
| package `models`, `cmd/facecore-models` | download and verify the models (pure Go) |

`Engine` is safe for concurrent use. Each call holds one OS thread (Compare holds two).

## Developing inside face-core

In the source repository this package links the library built by `make go-lib`, using the build tag `facecore_local`:

```bash
make models go-test                                   # from the face-core root
FACECORE_TEST_IMAGES=/path/to/face/jpgs make go-test  # plus real faces and an 8-goroutine check
```
