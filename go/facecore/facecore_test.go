package facecore

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"sync"
	"testing"
)

// Models: FACECORE_MODEL_DIR, else ../../models (scripts/download_models.sh), else bundled ("").
func modelDir() string {
	if dir := os.Getenv("FACECORE_MODEL_DIR"); dir != "" {
		return dir
	}
	if _, err := os.Stat("../../models/face_recognition_sface_2021dec.onnx"); err == nil {
		dir, _ := filepath.Abs("../../models")
		return dir
	}
	return ""
}

func newEngine(t testing.TB) *Engine {
	t.Helper()
	dir := modelDir()
	if dir == "" && !HasBundledModels() {
		t.Skip("no models: run scripts/download_models.sh or set FACECORE_MODEL_DIR")
	}
	eng, err := New(Config{ModelDir: dir})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { eng.Close() })
	return eng
}

func blankPNG(t *testing.T) []byte {
	img := image.NewRGBA(image.Rect(0, 0, 200, 200))
	for i := range img.Pix {
		img.Pix[i] = 200
	}
	img.Set(0, 0, color.Black)
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestInputErrors(t *testing.T) {
	eng := newEngine(t)
	cases := map[string][]byte{
		"EMPTY_FILE":       nil,
		"UNSUPPORTED_TYPE": []byte("GIF89a......"),
		"CORRUPT_IMAGE":    {0xff, 0xd8, 0xff, 0xe0, 0, 0},
		"NO_FACE":          blankPNG(t),
	}
	for code, data := range cases {
		_, err := eng.Embedding(data)
		if !IsCode(err, code) {
			t.Errorf("%s: got %v", code, err)
		}
		if fe, ok := err.(*Error); ok && (fe.Internal || fe.Status < 400) {
			t.Errorf("%s: want a face error with 4xx status, got %+v", code, fe)
		}
	}
	if _, err := eng.CompareWithThreshold(nil, nil, 2); !IsCode(err, "INVALID_THRESHOLD") {
		t.Errorf("threshold: got %v", err)
	}
	if _, err := eng.Compare(nil, blankPNG(t)); !IsCode(err, "EMPTY_FILE") || err.(*Error).Details["image"] != "a" {
		t.Errorf("compare error should name image a: %v", err)
	}
}

func TestNewRefusesDownloadWithoutAcceptance(t *testing.T) {
	if HasBundledModels() {
		t.Skip("library embeds the models; nothing is downloaded")
	}
	cache := t.TempDir() // empty user cache, so New would have to download
	t.Setenv("HOME", cache)
	t.Setenv("XDG_CACHE_HOME", cache)
	t.Setenv("LocalAppData", cache)
	t.Setenv("FACECORE_MODEL_DIR", "")
	t.Setenv("FACECORE_ACCEPT_MODEL_LICENSES", "")
	_, err := New(Config{})
	var fe *Error
	if !errors.As(err, &fe) || fe.Code != "MODEL_LICENSE_NOT_ACCEPTED" {
		t.Fatalf("got %v, want MODEL_LICENSE_NOT_ACCEPTED", err)
	}
}

func TestConfig(t *testing.T) {
	if _, err := New(Config{ModelDir: "/nonexistent"}); err == nil || !err.(*Error).Internal {
		t.Errorf("missing models: got %v", err)
	}
	thr := 0.5
	eng, err := New(Config{ModelDir: modelDir(), MatchThreshold: &thr})
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()
	if eng.MatchThreshold() != 0.5 {
		t.Errorf("threshold %v", eng.MatchThreshold())
	}
	eng.Close()
	if _, err := eng.Detect(blankPNG(t)); !IsCode(err, "ENGINE_CLOSED") {
		t.Errorf("after close: %v", err)
	}
}

func TestCosine(t *testing.T) {
	if s, _ := Cosine([]float32{1, 0}, []float32{1, 0}); s != 1 {
		t.Errorf("cosine %v", s)
	}
	if _, err := Cosine([]float32{1}, []float32{1, 2}); err == nil {
		t.Error("length mismatch should fail")
	}
	if _, err := Cosine([]float32{0}, []float32{0}); err == nil {
		t.Error("zero vector should fail")
	}
}

// Real faces: set FACECORE_TEST_IMAGES to a directory with face photos (*.jpg). Photos of
// people are not committed to this repository.
func faceImages(t *testing.T) [][]byte {
	dir := os.Getenv("FACECORE_TEST_IMAGES")
	if dir == "" {
		t.Skip("set FACECORE_TEST_IMAGES to a directory of single-face JPEGs")
	}
	paths, _ := filepath.Glob(filepath.Join(dir, "*.jpg"))
	if len(paths) < 2 {
		t.Skip("need at least 2 JPEGs in FACECORE_TEST_IMAGES")
	}
	var out [][]byte
	for _, p := range paths[:min(len(paths), 6)] {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, b)
	}
	return out
}

func TestFacesConcurrent(t *testing.T) {
	eng := newEngine(t)
	imgs := faceImages(t)
	want := make([][]float32, len(imgs))
	for i, img := range imgs {
		e, err := eng.Embedding(img)
		if err != nil {
			t.Fatalf("image %d: %v", i, err)
		}
		if len(e.Vector) != EmbeddingDim || e.FacesDetected < 1 || e.Face.Score <= 0 {
			t.Fatalf("image %d: bad result %+v", i, e.Detection)
		}
		want[i] = e.Vector
	}
	// Same results from many goroutines at once.
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i, img := range imgs {
				e, err := eng.Embedding(img)
				if err != nil {
					t.Error(err)
					return
				}
				for k := range e.Vector {
					if e.Vector[k] != want[i][k] {
						t.Errorf("image %d differs under concurrency", i)
						return
					}
				}
			}
		}()
	}
	wg.Wait()

	c, err := eng.Compare(imgs[0], imgs[0])
	if err != nil || !c.Match || c.Similarity < 0.9999 {
		t.Fatalf("self-compare: %+v %v", c, err)
	}
	s, _ := Cosine(want[0], want[1])
	c, err = eng.Compare(imgs[0], imgs[1])
	if err != nil || (c.Similarity-s) > 1e-6 || (s-c.Similarity) > 1e-6 {
		t.Fatalf("compare %v vs cosine %v (%v)", c.Similarity, s, err)
	}
}

func BenchmarkEmbedding(b *testing.B) {
	dir := os.Getenv("FACECORE_TEST_IMAGES")
	paths, _ := filepath.Glob(filepath.Join(dir, "*.jpg"))
	if len(paths) == 0 {
		b.Skip("set FACECORE_TEST_IMAGES")
	}
	img, _ := os.ReadFile(paths[0])
	eng := newEngine(b)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := eng.Embedding(img); err != nil {
			b.Fatal(err)
		}
	}
}
