# Static Linux CLI and HTTP server (musl) with both models embedded, shipped in an empty image.
#   docker build --build-arg FACECORE_ACCEPT_MODEL_LICENSES=1 -t facecore .   (read DISCLAIMER.md first)
FROM rust:1-alpine AS build
RUN apk add --no-cache musl-dev curl
WORKDIR /src
COPY scripts scripts
# Models are third-party works: build with --build-arg FACECORE_ACCEPT_MODEL_LICENSES=1 after reading DISCLAIMER.md.
ARG FACECORE_ACCEPT_MODEL_LICENSES
RUN FACECORE_ACCEPT_MODEL_LICENSES=$FACECORE_ACCEPT_MODEL_LICENSES sh scripts/download_models.sh /models scripts/models.lock
COPY Cargo.toml Cargo.lock build.rs ./
COPY src src
# Small Docker VMs (2-3 GB) get OOM-killed by LTO + parallel rustc jobs; trade a little speed for memory.
ENV CARGO_BUILD_JOBS=2 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 FACE_CORE_MODEL_DIR=/models
RUN cargo build --release --locked --features bundled-models,mimalloc,server --bin facecore \
 && strip target/release/facecore

FROM scratch
COPY --from=build /src/target/release/facecore /facecore
USER 10001
ENTRYPOINT ["/facecore"]
