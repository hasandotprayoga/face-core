// Command facecore-models downloads the facecore models and verifies their checksums.
// The models are third-party works: read the disclaimer, then accept their terms explicitly.
//
//	go run github.com/hasandotprayoga/face-core-go/facecore/cmd/facecore-models -accept-model-licenses -dir /models
package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"github.com/hasandotprayoga/face-core-go/facecore/models"
)

func main() {
	def, _ := models.CacheDir()
	dir := flag.String("dir", def, "target directory")
	accept := flag.Bool("accept-model-licenses", false,
		"I have read "+models.DisclaimerURL+" and accept the models' terms (or set "+models.AcceptEnv+"=1)")
	flag.Parse()
	accepted := *accept || models.AcceptedByEnv()
	if accepted && !models.Present(*dir) {
		fmt.Fprintln(os.Stderr, models.AcceptedNotice)
	}
	if err := models.EnsureAccepted(context.Background(), *dir, accepted); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	for _, f := range models.Files() {
		fmt.Printf("ok  %s  [%s]\n", f.Name, f.License)
	}
	fmt.Println(*dir)
}
