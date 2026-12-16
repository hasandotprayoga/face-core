package models

import (
	"context"
	"errors"
	"os"
	"testing"
)

func TestDownloadRefusedWithoutAcceptance(t *testing.T) {
	t.Setenv(AcceptEnv, "")
	dir := t.TempDir()
	if err := Ensure(context.Background(), dir); !errors.Is(err, ErrLicenseNotAccepted) {
		t.Fatalf("Ensure without acceptance: got %v, want ErrLicenseNotAccepted", err)
	}
	if err := EnsureAccepted(context.Background(), dir, false); !errors.Is(err, ErrLicenseNotAccepted) {
		t.Fatalf("EnsureAccepted(false): got %v, want ErrLicenseNotAccepted", err)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 0 {
		t.Fatalf("refused download wrote %d files", len(entries))
	}
}

func TestAcceptedByEnv(t *testing.T) {
	for v, want := range map[string]bool{"": false, "0": false, "true": false, "1": true} {
		t.Setenv(AcceptEnv, v)
		if got := AcceptedByEnv(); got != want {
			t.Errorf("%s=%q: got %v, want %v", AcceptEnv, v, got, want)
		}
	}
}
