# Static Go binary (no libc at runtime) using facecore built FROM SOURCE, with the models embedded.
# Consumers of the prebuilt package do not need this: see go/DIST_README.md.
# Build from the repository root (read DISCLAIMER.md first):
#   docker build --build-arg FACECORE_ACCEPT_MODEL_LICENSES=1 -f go/example/Dockerfile -t facecore-example .
FROM rust:1-alpine AS rust
RUN apk add --no-cache musl-dev curl
WORKDIR /src
COPY scripts scripts
# Models are third-party works: build with --build-arg FACECORE_ACCEPT_MODEL_LICENSES=1 after reading DISCLAIMER.md.
ARG FACECORE_ACCEPT_MODEL_LICENSES
RUN FACECORE_ACCEPT_MODEL_LICENSES=$FACECORE_ACCEPT_MODEL_LICENSES sh scripts/download_models.sh /models scripts/models.lock
COPY Cargo.toml Cargo.lock build.rs ./
COPY src src
COPY ffi ffi
# Small Docker VMs (2-3 GB) get OOM-killed by LTO + parallel rustc jobs.
ENV CARGO_BUILD_JOBS=2 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 FACE_CORE_MODEL_DIR=/models
RUN cargo build --release --locked -p face-core-ffi --features bundled-models

FROM golang:1-alpine AS go
RUN apk add --no-cache gcc musl-dev
WORKDIR /src/go
COPY go/facecore facecore
COPY go/example example
COPY --from=rust /src/target/release/libface_core_ffi.a /tmp/lib.a
RUN mkdir -p facecore/lib/linux_$(go env GOARCH) && mv /tmp/lib.a facecore/lib/linux_$(go env GOARCH)/libface_core_ffi.a
RUN cd example && CGO_ENABLED=1 go build -tags facecore_local -trimpath -ldflags '-s -w -linkmode external -extldflags "-static"' -o /facecore-example .

FROM scratch
COPY --from=go /facecore-example /facecore-example
USER 10001
ENTRYPOINT ["/facecore-example"]
