# Build the static C library for the Go package on this machine.
#   make go-lib                 # models loaded at runtime (Config.ModelDir)
#   make go-lib BUNDLED=1       # models embedded (needs ./models or FACE_CORE_MODEL_DIR)
#   make go-test                # go test with race detector (-tags facecore_local)
#   make models                 # needs FACECORE_ACCEPT_MODEL_LICENSES=1, see DISCLAIMER.md
GOOS   := $(shell go env GOOS)
GOARCH := $(shell go env GOARCH)
LIBDIR := go/facecore/lib/$(GOOS)_$(GOARCH)
FEATURES := $(if $(BUNDLED),--features bundled-models,)
export FACE_CORE_MODEL_DIR ?= $(CURDIR)/models

.PHONY: models go-lib go-test header-check

models:
	sh scripts/download_models.sh

go-lib:
	cargo build --release -p face-core-ffi $(FEATURES)
	mkdir -p $(LIBDIR)
	cp target/release/libface_core_ffi.a $(LIBDIR)/
	@echo "built $(LIBDIR)/libface_core_ffi.a"

go-test: go-lib
	cd go/facecore && go test -tags facecore_local -race -count=1 ./...

# The Go package carries its own copy of the header (Go modules only see their own directory).
header-check:
	cmp ffi/include/face_core.h go/facecore/face_core.h
	cmp scripts/models.lock go/facecore/models/models.lock
