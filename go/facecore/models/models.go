// Package models downloads and verifies the ONNX models used by facecore. It is pure Go (no
// cgo), so it can also run in a Docker build step:
//
//	go run github.com/hasandotprayoga/face-core-go/facecore/cmd/facecore-models -dir /models
package models

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// Pinned files: "<name> <sha256> <url> <license>" per line (copy of scripts/models.lock).
//
//go:embed models.lock
var lock []byte

// File is one pinned model.
type File struct {
	Name, SHA256, URL, License string
}

// Files lists the pinned models.
func Files() []File {
	var out []File
	sc := bufio.NewScanner(bytes.NewReader(lock))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		f := strings.Fields(line)
		if len(f) >= 4 {
			out = append(out, File{Name: f[0], SHA256: f[1], URL: f[2], License: f[3]})
		}
	}
	return out
}

// CacheDir is the default download location: <user cache dir>/face-core/models.
func CacheDir() (string, error) {
	base, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(base, "face-core", "models"), nil
}

// Present reports whether dir holds every model with the expected checksum.
func Present(dir string) bool {
	for _, f := range Files() {
		if ok, _ := verify(filepath.Join(dir, f.Name), f.SHA256); !ok {
			return false
		}
	}
	return true
}

// Ensure downloads any missing or corrupt model into dir and verifies SHA-256 checksums.
// Files are written to a temporary name and renamed, so concurrent callers are safe.
func Ensure(ctx context.Context, dir string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	client := &http.Client{Timeout: 5 * time.Minute}
	for _, f := range Files() {
		dest := filepath.Join(dir, f.Name)
		if ok, _ := verify(dest, f.SHA256); ok {
			continue
		}
		if err := download(ctx, client, f, dest); err != nil {
			return fmt.Errorf("facecore models: %s: %w", f.Name, err)
		}
	}
	return nil
}

func download(ctx context.Context, client *http.Client, f File, dest string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, f.URL, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", f.URL, resp.Status)
	}
	tmp, err := os.CreateTemp(filepath.Dir(dest), f.Name+".*.part")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	h := sha256.New()
	if _, err := io.Copy(io.MultiWriter(tmp, h), resp.Body); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tmp.Name(), 0o644); err != nil {
		return err
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != f.SHA256 {
		return fmt.Errorf("checksum mismatch: expected %s, got %s", f.SHA256, got)
	}
	return os.Rename(tmp.Name(), dest)
}

func verify(path, want string) (bool, error) {
	fh, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer fh.Close()
	h := sha256.New()
	if _, err := io.Copy(h, fh); err != nil {
		return false, err
	}
	return hex.EncodeToString(h.Sum(nil)) == want, nil
}
