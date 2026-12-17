// Real-time streaming test of tinyasr's Session (C API): feeds raw float32 16 kHz files in chunks at wall-clock speed, then SILENCE_S seconds
// of digital silence (a speaker who stops), then finish. One output line per file:
//   id <TAB> audio_seconds <TAB> [ {"t":wall seconds since the start of the stream when the event arrived, "e":event JSON array}, ... ]
// usage: runner_stream MODEL.tzf VAD.onnx LANG BEAM LOW_CPU CHUNK_MS SILENCE_S LIST.tsv   (LIST: id<TAB>path.f32)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "tinyasr.h"
static uint8_t *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(2); }
    fseek(f, 0, SEEK_END); long l = ftell(f); fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(l); if (fread(b, 1, l, f) != (size_t)l) exit(3); fclose(f); *n = l; return b;
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(int argc, char **argv) {
    if (argc < 9) { fprintf(stderr, "usage\n"); return 1; }
    size_t an, vn; uint8_t *a = slurp(argv[1], &an), *v = slurp(argv[2], &vn);
    char err[512] = {0};
    tinyasr_models *m = tinyasr_load(a, an, v, vn, err, sizeof err);
    if (!m) { fprintf(stderr, "load failed: %s\n", err); return 4; }
    const char *lang = argv[3]; unsigned beam = atoi(argv[4]); int low = atoi(argv[5]);
    int chunk = (int)(16000.0 * atoi(argv[6]) / 1000.0); double sil = atof(argv[7]);
    FILE *L = fopen(argv[8], "r"); if (!L) { perror("list"); return 5; }
    char line[4096];
    while (fgets(line, sizeof line, L)) {
        char *tab = strchr(line, '\t'); if (!tab) continue;
        *tab = 0; char *path = tab + 1; path[strcspn(path, "\r\n")] = 0;
        size_t pn; float *raw = (float *)slurp(path, &pn);
        size_t ns = pn / 4, total = ns + (size_t)(sil * 16000);
        float *pcm = calloc(total, sizeof(float)); memcpy(pcm, raw, ns * sizeof(float)); free(raw);
        tinyasr_session *s = tinyasr_session_new(m, lang, lang, NULL, beam, low);
        printf("%s\t%.3f\t[", line, ns / 16000.0);
        double t0 = now(); int first = 1; size_t fed = 0;
        while (fed < total) {
            size_t n = (total - fed) < (size_t)chunk ? (total - fed) : (size_t)chunk;
            fed += n;
            double due = t0 + fed / 16000.0, w;
            while ((w = now()) < due) usleep(1000);
            const char *ev = tinyasr_session_push(s, pcm + fed - n, n);
            double t = now() - t0;
            if (ev && strcmp(ev, "[]") != 0) { printf("%s{\"t\":%.3f,\"e\":%s}", first ? "" : ",", t, ev); first = 0; }
        }
        const char *ev = tinyasr_session_finish(s);
        double t = now() - t0;
        if (ev && strcmp(ev, "[]") != 0) { printf("%s{\"t\":%.3f,\"e\":%s,\"finish\":true}", first ? "" : ",", t, ev); first = 0; }
        printf("]\n"); fflush(stdout);
        tinyasr_session_free(s); free(pcm);
    }
    tinyasr_free(m);
    return 0;
}
