//go:build linux && arm64 && musl && !facecore_local

package facecore

// Prebuilt static library for Linux ARM64, musl (Alpine; build with -tags musl).
import _ "github.com/hasandotprayoga/face-core-go/linux-arm64-musl"
