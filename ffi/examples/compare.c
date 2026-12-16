/*
 * Compare two face images with the face-core C API.
 *
 *   cargo build --release -p face-core-ffi
 *   cc ffi/examples/compare.c -Iffi/include -Ltarget/release -lface_core_ffi -o compare
 *       (Linux: add -lm -ldl -lpthread; run with LD_LIBRARY_PATH / DYLD_LIBRARY_PATH=target/release)
 *   ./compare /path/to/models a.jpg b.jpg
 */
#include <stdio.h>
#include <stdlib.h>

#include "face_core.h"

static unsigned char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(n > 0 ? (size_t)n : 1);
    *len = buf ? fread(buf, 1, (size_t)n, f) : 0;
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <model_dir> <image_a> <image_b>\n", argv[0]);
        return 2;
    }

    /* The config is JSON; any key left out keeps its default (see face_core.h). */
    char config[1024];
    snprintf(config, sizeof config, "{\"model_dir\": \"%s\"}", argv[1]);

    FaceCoreEngine *engine = NULL;
    char *json = NULL;
    if (facecore_engine_new(config, &engine, &json) != FACECORE_OK) {
        fprintf(stderr, "engine: %s\n", json ? json : "(no details)");
        facecore_string_free(json);
        return 2;
    }

    size_t a_len = 0, b_len = 0;
    unsigned char *a = read_file(argv[2], &a_len);
    unsigned char *b = read_file(argv[3], &b_len);
    if (!a || !b) {
        fprintf(stderr, "cannot read the images\n");
        return 2;
    }

    /* NAN would use the engine's threshold; 0.363 is the default. */
    int rc = facecore_compare(engine, a, a_len, b, b_len, 0.363, &json);
    if (rc == FACECORE_OK) {
        printf("%s\n", json); /* {"similarity": ..., "status": "MATCH" | "NO_MATCH", ...} */
    } else {
        /* rc 1: problem with an image (NO_FACE, MULTIPLE_FACES, ...); rc 2: internal error. */
        fprintf(stderr, "compare failed (%d): %s\n", rc, json);
    }

    facecore_string_free(json);
    free(a);
    free(b);
    facecore_engine_free(engine);
    return rc == FACECORE_OK ? 0 : 1;
}
