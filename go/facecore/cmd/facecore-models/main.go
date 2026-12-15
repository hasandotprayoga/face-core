// Command facecore-models downloads the facecore models and verifies their checksums.
//
//	go run github.com/hasandotprayoga/face-core-go/facecore/cmd/facecore-models -dir /models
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
	flag.Parse()
	if err := models.Ensure(context.Background(), *dir); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	for _, f := range models.Files() {
		fmt.Printf("ok  %s  [%s]\n", f.Name, f.License)
	}
	fmt.Println(*dir)
}
