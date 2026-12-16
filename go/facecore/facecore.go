// Package facecore is face detection and 1:1 face verification (YuNet + SFace) for Go,
// backed by the face-core Rust library through its C ABI. It runs in-process: no Python,
// no OpenCV, no separate AI service.
//
//	eng, err := facecore.New(facecore.Config{ModelDir: "/opt/face-models"})
//	if err != nil { ... }
//	defer eng.Close()
//	emb, err := eng.Embedding(jpegBytes)       // emb.Vector is []float32 (128, L2-normalised)
//	score, _ := facecore.Cosine(emb.Vector, stored)
//	ok := score >= eng.MatchThreshold()
//
// An Engine is safe for concurrent use by multiple goroutines. Each call uses one OS thread
// for its duration (Compare uses two), so bound concurrency to the CPUs you want to spend.
package facecore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"unsafe"

	"github.com/hasandotprayoga/face-core-go/facecore/models"
)

// #include <stdlib.h>
// #include <string.h>
// #include "face_core.h"
import "C"

// EmbeddingDim is the length of an embedding vector.
const EmbeddingDim = 128

// Config configures an Engine. Zero values mean "library default". See the face-core README
// for the meaning of each field.
type Config struct {
	// Directory with face_detection_yunet_2023mar.onnx and face_recognition_sface_2021dec.onnx.
	// Empty: $FACECORE_MODEL_DIR, else the user cache directory, where the models are downloaded
	// once (SHA-256 verified) if AcceptModelLicenses is set. For production, set it and provision
	// the files yourself (see the models package), or set NoDownload.
	ModelDir string `json:"model_dir,omitempty"`
	// Never download models; New fails if they are missing.
	NoDownload bool `json:"-"`
	// Allows the automatic download. The models are third-party works not distributed by
	// face-core; setting this (or $FACECORE_ACCEPT_MODEL_LICENSES=1) states that you have read
	// https://github.com/hasandotprayoga/face-core/blob/main/DISCLAIMER.md and accept their terms.
	// Without it, New returns MODEL_LICENSE_NOT_ACCEPTED when the models are missing.
	AcceptModelLicenses bool    `json:"-"`
	MaxUploadBytes      int     `json:"max_upload_bytes,omitempty"`
	MinImageSide        int     `json:"min_image_side,omitempty"`
	MaxImageSide        int     `json:"max_image_side,omitempty"`
	MaxImagePixels      int64   `json:"max_image_pixels,omitempty"`
	DetScoreThreshold   float64 `json:"det_score_threshold,omitempty"`
	DetNMSThreshold     float64 `json:"det_nms_threshold,omitempty"`
	MinFacePx           float64 `json:"min_face_px,omitempty"`
	BlurThreshold       float64 `json:"blur_threshold,omitempty"`
	RejectBlurry        bool    `json:"reject_blurry,omitempty"`
	// Cosine threshold for a match; nil = 0.363 (OpenCV's SFace baseline, tune on your data).
	MatchThreshold *float64 `json:"match_threshold,omitempty"`
	// Threads used inside one image. 0 or 1 = single-threaded (best for busy servers).
	Threads int `json:"threads,omitempty"`
	// Start from environment variables (MODEL_DIR, FACE_MATCH_THRESHOLD, ...) before applying
	// the fields above.
	FromEnv bool `json:"from_env,omitempty"`
}

// Error is a face or input error (code such as NO_FACE, MULTIPLE_FACES, FILE_TOO_LARGE) or,
// with Internal set, a model or internal failure.
type Error struct {
	Code     string         `json:"code"`
	Message  string         `json:"message"`
	Status   int            `json:"status"` // suggested HTTP status
	Details  map[string]any `json:"details,omitempty"`
	Internal bool           `json:"-"`
}

func (e *Error) Error() string { return e.Code + ": " + e.Message }

// IsCode reports whether err is a *Error with the given code.
func IsCode(err error, code string) bool {
	var fe *Error
	return errors.As(err, &fe) && fe.Code == code
}

type Point struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
}

type Box struct {
	X      float64 `json:"x"`
	Y      float64 `json:"y"`
	Width  float64 `json:"width"`
	Height float64 `json:"height"`
}

type Face struct {
	Box Box `json:"box"`
	// right_eye, left_eye, nose_tip, mouth_right, mouth_left
	Landmarks map[string]Point `json:"landmarks"`
	Score     float64          `json:"score"`
}

type Quality struct {
	FaceWidthPx   float64 `json:"face_width_px"`
	FaceHeightPx  float64 `json:"face_height_px"`
	BlurScore     float64 `json:"blur_score"`
	BlurThreshold float64 `json:"blur_threshold"`
	IsBlurry      bool    `json:"is_blurry"`
}

// Detection describes the single face found in an image.
type Detection struct {
	Image struct {
		Width  int `json:"width"`
		Height int `json:"height"`
	} `json:"image"`
	Face          Face    `json:"face"`
	FacesDetected int     `json:"faces_detected"`
	Quality       Quality `json:"quality"`
}

// Embedding is a Detection plus its 128-d L2-normalised embedding (exact float32 values).
type Embedding struct {
	Detection
	Vector []float32 `json:"-"`
}

// Comparison is the result of Compare.
type Comparison struct {
	Similarity float64   `json:"similarity"`
	Threshold  float64   `json:"threshold"`
	Match      bool      `json:"match"`
	Status     string    `json:"status"` // MATCH or NO_MATCH
	ImageA     Detection `json:"image_a"`
	ImageB     Detection `json:"image_b"`
}

// Engine holds the loaded models. Create it once and share it.
type Engine struct {
	mu        sync.RWMutex // Close waits for running calls
	ptr       *C.FaceCoreEngine
	threshold float64
}

// Version returns the face-core library version.
func Version() string { return C.GoString(C.facecore_version()) }

// HasBundledModels reports whether the linked library embeds the models (Config.ModelDir optional).
func HasBundledModels() bool { return C.facecore_has_bundled_models() == 1 }

// New loads the models (about 100 ms) and returns an Engine.
func New(cfg Config) (*Engine, error) {
	if cfg.Threads < 0 {
		return nil, fmt.Errorf("facecore: Threads must be >= 0")
	}
	if cfg.ModelDir == "" {
		cfg.ModelDir = os.Getenv("FACECORE_MODEL_DIR")
	}
	if cfg.ModelDir == "" && !HasBundledModels() {
		dir, err := models.CacheDir()
		if err != nil {
			return nil, fmt.Errorf("facecore: no ModelDir and no cache dir: %w", err)
		}
		if !models.Present(dir) {
			if cfg.NoDownload {
				return nil, &Error{Code: "MODEL_ERROR", Message: "models not found in " + dir + " and NoDownload is set", Status: 500, Internal: true}
			}
			err := models.EnsureAccepted(context.Background(), dir, cfg.AcceptModelLicenses || models.AcceptedByEnv())
			if errors.Is(err, models.ErrLicenseNotAccepted) {
				return nil, &Error{Code: "MODEL_LICENSE_NOT_ACCEPTED", Message: err.Error(), Status: 500, Internal: true}
			}
			if err != nil {
				return nil, &Error{Code: "MODEL_ERROR", Message: err.Error(), Status: 500, Internal: true}
			}
		}
		cfg.ModelDir = dir
	}
	raw, err := json.Marshal(cfg)
	if err != nil {
		return nil, err
	}
	ccfg := C.CString(string(raw))
	defer C.free(unsafe.Pointer(ccfg))
	var ptr *C.FaceCoreEngine
	var out *C.char
	status := C.facecore_engine_new(ccfg, &ptr, &out)
	body := take(out)
	if status != C.FACECORE_OK {
		return nil, decodeError(status, body)
	}
	var info struct {
		Config struct {
			MatchThreshold float64 `json:"match_threshold"`
		} `json:"config"`
	}
	if err := json.Unmarshal(body, &info); err != nil {
		C.facecore_engine_free(ptr)
		return nil, fmt.Errorf("facecore: %w", err)
	}
	e := &Engine{ptr: ptr, threshold: info.Config.MatchThreshold}
	runtime.SetFinalizer(e, (*Engine).Close)
	return e, nil
}

// MatchThreshold is the configured cosine threshold.
func (e *Engine) MatchThreshold() float64 { return e.threshold }

// Close frees the models. It waits for running calls; later calls return an error.
func (e *Engine) Close() error {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.ptr != nil {
		C.facecore_engine_free(e.ptr)
		e.ptr = nil
		runtime.SetFinalizer(e, nil)
	}
	return nil
}

var errClosed = &Error{Code: "ENGINE_CLOSED", Message: "engine is closed", Status: 500, Internal: true}

// Detect finds exactly one face in an image (JPEG, PNG or WebP bytes).
func (e *Engine) Detect(img []byte) (*Detection, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errClosed
	}
	var out *C.char
	status := C.facecore_detect(e.ptr, bytesPtr(img), C.size_t(len(img)), &out)
	runtime.KeepAlive(img)
	return decode[Detection](status, take(out))
}

// Embedding detects one face and returns its embedding.
func (e *Engine) Embedding(img []byte) (*Embedding, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errClosed
	}
	vec := make([]float32, EmbeddingDim)
	var out *C.char
	status := C.facecore_embedding(e.ptr, bytesPtr(img), C.size_t(len(img)),
		(*C.float)(unsafe.Pointer(&vec[0])), C.size_t(len(vec)), &out)
	runtime.KeepAlive(img)
	d, err := decode[Detection](status, take(out))
	if err != nil {
		return nil, err
	}
	return &Embedding{Detection: *d, Vector: vec}, nil
}

// Compare embeds both images (in parallel) and compares them with the engine's threshold.
func (e *Engine) Compare(a, b []byte) (*Comparison, error) {
	return e.compare(a, b, math.NaN())
}

// CompareWithThreshold is Compare with an explicit threshold in [-1, 1].
func (e *Engine) CompareWithThreshold(a, b []byte, threshold float64) (*Comparison, error) {
	if math.IsNaN(threshold) {
		return nil, &Error{Code: "INVALID_THRESHOLD", Message: "Threshold harus di antara -1 dan 1.", Status: 400}
	}
	return e.compare(a, b, threshold)
}

func (e *Engine) compare(a, b []byte, threshold float64) (*Comparison, error) {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.ptr == nil {
		return nil, errClosed
	}
	var out *C.char
	status := C.facecore_compare(e.ptr, bytesPtr(a), C.size_t(len(a)), bytesPtr(b), C.size_t(len(b)),
		C.double(threshold), &out)
	runtime.KeepAlive(a)
	runtime.KeepAlive(b)
	return decode[Comparison](status, take(out))
}

// Cosine returns the cosine similarity of two vectors of equal length.
func Cosine(a, b []float32) (float64, error) {
	if len(a) != len(b) || len(a) == 0 {
		return 0, fmt.Errorf("facecore: vectors must have the same non-zero length (got %d and %d)", len(a), len(b))
	}
	s := float64(C.facecore_cosine((*C.float)(unsafe.Pointer(&a[0])), (*C.float)(unsafe.Pointer(&b[0])), C.size_t(len(a))))
	if math.IsNaN(s) {
		return 0, fmt.Errorf("facecore: zero vector")
	}
	return s, nil
}

func bytesPtr(b []byte) *C.uint8_t {
	if len(b) == 0 {
		return nil
	}
	return (*C.uint8_t)(unsafe.Pointer(&b[0]))
}

// take copies a library-owned string into Go memory and frees it.
func take(s *C.char) []byte {
	if s == nil {
		return nil
	}
	defer C.facecore_string_free(s)
	return C.GoBytes(unsafe.Pointer(s), C.int(C.strlen(s)))
}

func decode[T any](status C.int32_t, body []byte) (*T, error) {
	if status != C.FACECORE_OK {
		return nil, decodeError(status, body)
	}
	var v T
	if err := json.Unmarshal(body, &v); err != nil {
		return nil, fmt.Errorf("facecore: %w", err)
	}
	return &v, nil
}

func decodeError(status C.int32_t, body []byte) error {
	var wrap struct {
		Error *Error `json:"error"`
	}
	if err := json.Unmarshal(body, &wrap); err != nil || wrap.Error == nil {
		return &Error{Code: "INTERNAL", Message: fmt.Sprintf("status %d: %s", int(status), body), Status: 500, Internal: true}
	}
	wrap.Error.Internal = status != C.FACECORE_FACE_ERROR
	return wrap.Error
}
