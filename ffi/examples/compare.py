"""Compare two face images with the face-core C API from Python (ctypes, standard library only).

    cargo build --release -p face-core-ffi
    python3 ffi/examples/compare.py target/release/libface_core_ffi.dylib /path/to/models a.jpg b.jpg
    (Linux: libface_core_ffi.so, Windows is not supported yet)
"""
import ctypes as C
import json
import sys


def load(lib_path):
    lib = C.CDLL(lib_path)
    lib.facecore_version.restype = C.c_char_p
    lib.facecore_engine_new.argtypes = [C.c_char_p, C.POINTER(C.c_void_p), C.POINTER(C.c_void_p)]
    lib.facecore_engine_new.restype = C.c_int32
    lib.facecore_engine_free.argtypes = [C.c_void_p]
    lib.facecore_string_free.argtypes = [C.c_void_p]
    lib.facecore_compare.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.c_char_p, C.c_size_t,
                                     C.c_double, C.POINTER(C.c_void_p)]
    lib.facecore_compare.restype = C.c_int32
    lib.facecore_embedding.argtypes = [C.c_void_p, C.c_char_p, C.c_size_t, C.POINTER(C.c_float),
                                       C.c_size_t, C.POINTER(C.c_void_p)]
    lib.facecore_embedding.restype = C.c_int32
    return lib


def take_json(lib, ptr):
    """Copy a JSON string returned by the library, then free it."""
    if not ptr.value:
        return None
    try:
        return json.loads(C.string_at(ptr.value).decode("utf-8"))
    finally:
        lib.facecore_string_free(ptr)


class Engine:
    def __init__(self, lib, **config):
        self.lib, self.ptr = lib, C.c_void_p()
        out = C.c_void_p()
        rc = lib.facecore_engine_new(json.dumps(config).encode(), C.byref(self.ptr), C.byref(out))
        info = take_json(lib, out)
        if rc != 0:
            raise RuntimeError(info)

    def compare(self, a: bytes, b: bytes, threshold=float("nan")):
        """Returns (rc, json). rc 0 = compared, 1 = image/face error, 2 = internal error."""
        out = C.c_void_p()
        rc = self.lib.facecore_compare(self.ptr, a, len(a), b, len(b), threshold, C.byref(out))
        return rc, take_json(self.lib, out)

    def embedding(self, image: bytes):
        """Returns (rc, vector of 128 floats or None, json)."""
        vec, out = (C.c_float * 128)(), C.c_void_p()
        rc = self.lib.facecore_embedding(self.ptr, image, len(image), vec, 128, C.byref(out))
        return rc, (list(vec) if rc == 0 else None), take_json(self.lib, out)

    def close(self):
        if self.ptr:
            self.lib.facecore_engine_free(self.ptr)
            self.ptr = C.c_void_p()


def main():
    if len(sys.argv) != 5:
        sys.exit("usage: compare.py <libface_core_ffi> <model_dir> <image_a> <image_b>")
    lib = load(sys.argv[1])
    engine = Engine(lib, model_dir=sys.argv[2])  # one engine, reuse it for every request
    try:
        a, b = (open(p, "rb").read() for p in sys.argv[3:5])
        rc, result = engine.compare(a, b)
        if rc == 0:
            print(f"similarity {result['similarity']:.4f} -> {result['status']}")
        else:
            print("error:", result["error"]["code"], "-", result["error"]["message"])
        rc, vector, _ = engine.embedding(a)
        if rc == 0:
            print("embedding of image A:", len(vector), "floats, first 3:", [round(x, 4) for x in vector[:3]])
    finally:
        engine.close()


if __name__ == "__main__":
    main()
