// Command facecore-example compares two face photos with the facecore Go package.
//
//	facecore-example ktp.jpg selfie.jpg
//
// Models: MODEL_DIR, or none when the library was built with bundled models.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"time"

	"github.com/hasandotprayoga/face-core-go/facecore"
)

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: facecore-example <image_a> <image_b>")
		os.Exit(2)
	}
	t0 := time.Now()
	eng, err := facecore.New(facecore.Config{ModelDir: os.Getenv("MODEL_DIR")})
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	defer eng.Close()
	load := time.Since(t0)

	a, errA := os.ReadFile(os.Args[1])
	b, errB := os.ReadFile(os.Args[2])
	if errA != nil || errB != nil {
		fmt.Fprintln(os.Stderr, "read:", errA, errB)
		os.Exit(1)
	}
	t1 := time.Now()
	res, err := eng.Compare(a, b)
	if err != nil {
		json.NewEncoder(os.Stdout).Encode(map[string]any{"error": err})
		os.Exit(1)
	}
	json.NewEncoder(os.Stdout).Encode(map[string]any{
		"status":     res.Status,
		"similarity": res.Similarity,
		"threshold":  res.Threshold,
		"version":    facecore.Version(),
		"bundled":    facecore.HasBundledModels(),
		"load_ms":    load.Milliseconds(),
		"compare_ms": time.Since(t1).Milliseconds(),
	})
}
