package facecore_test

import (
	"fmt"
	"log"
	"os"

	"github.com/hasandotprayoga/face-core-go/facecore"
)

// Enrol a face from an ID photo, then verify a selfie against the stored embedding.
func Example() {
	eng, err := facecore.New(facecore.Config{ModelDir: "/opt/face-models"})
	if err != nil {
		log.Fatal(err)
	}
	defer eng.Close()

	idPhoto, _ := os.ReadFile("ktp.jpg")
	enrolled, err := eng.Embedding(idPhoto)
	if facecore.IsCode(err, "NO_FACE") {
		log.Fatal("no face on the ID photo")
	} else if err != nil {
		log.Fatal(err)
	}
	stored := enrolled.Vector // keep this (encrypted) instead of the photo

	selfie, _ := os.ReadFile("selfie.jpg")
	probe, err := eng.Embedding(selfie)
	if err != nil {
		log.Fatal(err)
	}
	score, _ := facecore.Cosine(stored, probe.Vector)
	fmt.Println(score >= eng.MatchThreshold())
}
