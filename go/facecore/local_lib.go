//go:build facecore_local

package facecore

// Development inside the face-core repository: link the library built by `make go-lib`
// (go/facecore/lib/<GOOS>_<GOARCH>/libface_core_ffi.a). Build and test with -tags facecore_local.

/*
#cgo darwin,arm64 LDFLAGS: -L${SRCDIR}/lib/darwin_arm64 -lface_core_ffi
#cgo darwin,amd64 LDFLAGS: -L${SRCDIR}/lib/darwin_amd64 -lface_core_ffi
#cgo linux,amd64 LDFLAGS: -L${SRCDIR}/lib/linux_amd64 -lface_core_ffi -lm -ldl -lpthread
#cgo linux,arm64 LDFLAGS: -L${SRCDIR}/lib/linux_arm64 -lface_core_ffi -lm -ldl -lpthread
*/
import "C"
