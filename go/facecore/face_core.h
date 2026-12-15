/*
 * face-core C API: face detection and 1:1 verification (YuNet + SFace).
 *
 * Status codes: every call returns FACECORE_OK (0), FACECORE_FACE_ERROR (1: expected input or
 * face errors such as NO_FACE) or FACECORE_INTERNAL_ERROR (2: invalid argument, model or
 * internal error).
 *
 * Results and errors are UTF-8 JSON strings written to *out_json (may be NULL if you do not
 * need them). Free them with facecore_string_free. Error shape:
 *   {"error": {"code": "NO_FACE", "message": "...", "status": 422, "details": {...}}}
 *
 * An engine is immutable after creation and may be used from many threads at once.
 * Link: -lface_core_ffi plus, on Linux, -lm -ldl -lpthread.
 */
#ifndef FACE_CORE_H
#define FACE_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FACECORE_OK 0
#define FACECORE_FACE_ERROR 1
#define FACECORE_INTERNAL_ERROR 2
#define FACECORE_EMBEDDING_DIM 128

typedef struct FaceCoreEngine FaceCoreEngine;

/* Library version, static string (do not free). */
const char *facecore_version(void);

/* 1 if the models are embedded in this build, so "model_dir" may be omitted. */
int32_t facecore_has_bundled_models(void);

/*
 * Create an engine. config_json may be NULL or a JSON object with any of:
 *   model_dir, max_upload_bytes, min_image_side, max_image_side, max_image_pixels,
 *   det_score_threshold, det_nms_threshold, min_face_px, blur_threshold, reject_blurry,
 *   match_threshold, threads, from_env (true: start from MODEL_DIR, FACE_MATCH_THRESHOLD, ... env).
 * Unknown keys are rejected.
 */
int32_t facecore_engine_new(const char *config_json, FaceCoreEngine **out_engine, char **out_json);

/* Free an engine (NULL is ignored). No call may still be running on it. */
void facecore_engine_free(FaceCoreEngine *engine);

/* Free a string returned through out_json (NULL is ignored). */
void facecore_string_free(char *s);

/* Detect exactly one face. out_json: image, face, faces_detected, quality. */
int32_t facecore_detect(const FaceCoreEngine *engine, const uint8_t *data, size_t len, char **out_json);

/*
 * Detect one face and write its L2-normalised embedding (exact float32 values) to
 * out_embedding, which must hold out_len >= FACECORE_EMBEDDING_DIM floats.
 */
int32_t facecore_embedding(const FaceCoreEngine *engine, const uint8_t *data, size_t len,
                           float *out_embedding, size_t out_len, char **out_json);

/*
 * Compare two images (processed in parallel). threshold: NaN = engine default, else [-1, 1].
 * out_json: similarity, threshold, match, status ("MATCH"/"NO_MATCH"), image_a, image_b, models.
 */
int32_t facecore_compare(const FaceCoreEngine *engine, const uint8_t *a, size_t a_len,
                         const uint8_t *b, size_t b_len, double threshold, char **out_json);

/* Cosine similarity of two vectors of length n; NaN for a zero vector or NULL pointer. */
double facecore_cosine(const float *a, const float *b, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* FACE_CORE_H */
