/* W16 unit tests (model-independent): QMAPVEC1 band loader, cosine emotion
 * scoring, top-3 text, atomic state JSON, asset path resolution.
 * Run: ./build/test_emotion */
#include "emotion.h"
#include "json_util.h"
#include "util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_checks = 0;
static int g_fail = 0;

#define CHECK(cond, ...) do {                                          \
    g_checks++;                                                        \
    if (!(cond)) {                                                     \
        g_fail++;                                                      \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);           \
        fprintf(stderr, __VA_ARGS__);                                  \
        fprintf(stderr, "\n");                                         \
    }                                                                  \
} while (0)

static void write_bytes(const char * path, const void * data, size_t n) {
    FILE * f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
        exit(1);
    }
    fwrite(data, 1, n, f);
    fclose(f);
}

static void write_text(const char * path, const char * text) {
    write_bytes(path, text, strlen(text));
}

static void write_u32(FILE * f, unsigned v) {
    fwrite(&v, sizeof(unsigned), 1, f);
}

/* Synthetic QMAPVEC1: nl x ne, a=b=0, diff rows per layer from `rows`
 * (rows[k] is ne floats; repeated for every layer). */
static void write_qmap(const char * path, int nl, int ne, const float * rows) {
    FILE * f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path);
        exit(1);
    }
    fwrite("QMAPVEC1", 1, 8, f);
    write_u32(f, (unsigned) nl);
    write_u32(f, (unsigned) ne);
    const int total = nl * ne;
    float * zeros = (float *) calloc((size_t) total, sizeof(float));
    fwrite(zeros, sizeof(float), (size_t) total, f);   /* a_mean */
    fwrite(zeros, sizeof(float), (size_t) total, f);   /* b_mean */
    for (int l = 0; l < nl; ++l) {
        fwrite(rows, sizeof(float), (size_t) ne, f);   /* diff */
    }
    free(zeros);
    fclose(f);
}

int main(void) {
    const char * tmpdir = getenv("TMPDIR");
    if (!tmpdir || !*tmpdir) tmpdir = "/tmp";
    char root[512];
    snprintf(root, sizeof(root), "%s/j3emoXXXXXX", tmpdir);
    if (!mkdtemp(root)) {
        perror("mkdtemp");
        return 1;
    }

    /* ---- QMAPVEC1 loader + cosine scoring on synthetic vectors ---- */
    char emo_dir[256];
    snprintf(emo_dir, sizeof(emo_dir), "%s/emotions", root);
    mkdir(emo_dir, 0755);
    const int nl = 4, ne = 8;
    float ra[8] = {1, 0, 0, 0, 0, 0, 0, 0};
    float rb[8] = {0, 1, 0, 0, 0, 0, 0, 0};
    float rg[8] = {-1, 0, 0, 0, 0, 0, 0, 0};
    char p[512];
    snprintf(p, sizeof(p), "%s/alpha.bin", emo_dir);
    write_qmap(p, nl, ne, ra);
    snprintf(p, sizeof(p), "%s/beta.bin", emo_dir);
    write_qmap(p, nl, ne, rb);
    snprintf(p, sizeof(p), "%s/gamma.bin", emo_dir);
    write_qmap(p, nl, ne, rg);
    snprintf(p, sizeof(p), "%s/index.json", emo_dir);
    write_text(p,
        "{\"format\":\"QMAPVEC1\",\"states\":[\"alpha\",\"beta\",\"gamma\"],"
        "\"probe_band\":{\"first\":1,\"last\":2},"
        "\"files\":[{\"state\":\"alpha\",\"file\":\"alpha.bin\"},"
        "{\"state\":\"beta\",\"file\":\"beta.bin\"},"
        "{\"state\":\"gamma\",\"file\":\"gamma.bin\"}]}");

    j3_emotion_set_t set;
    char err[256];
    err[0] = '\0';
    int rc = j3_emotion_set_load(&set, emo_dir, -1, -1, nl, ne, err, sizeof(err));
    CHECK(rc == 0, "emotion set load: %s", err);
    CHECK(set.n_states == 3, "n_states=%d", set.n_states);
    CHECK(set.band_lo == 1 && set.band_hi == 2 && set.band_layers == 2,
          "band=%d:%d layers=%d", set.band_lo, set.band_hi, set.band_layers);
    CHECK(strcmp(set.names[0], "alpha") == 0 && strcmp(set.names[2], "gamma") == 0,
          "names order: %s %s %s", set.names[0], set.names[1], set.names[2]);

    /* delta proportional to alpha's direction at both band layers. */
    const int nb = set.band_layers;
    float * delta = (float *) calloc((size_t) nb * (size_t) ne, sizeof(float));
    for (int k = 0; k < nb; ++k) {
        delta[k * ne + 0] = 2.5f;
        delta[k * ne + 3] = -1.0f;
    }
    float scores[J3_EMOTION_MAX_STATES];
    CHECK(j3_emotion_score(&set, delta, scores) == 0, "score rc");
    const float expect_cos = 2.5f / sqrtf(2.5f * 2.5f + 1.0f);
    CHECK(fabsf(scores[0] - expect_cos) < 1e-5f, "alpha score=%.6f want %.6f",
          (double) scores[0], (double) expect_cos);
    CHECK(fabsf(scores[1]) < 1e-5f, "beta score=%.6f want 0", (double) scores[1]);
    CHECK(fabsf(scores[2] + expect_cos) < 1e-5f, "gamma score=%.6f want -%.6f",
          (double) scores[2], (double) expect_cos);

    char top[192];
    int top_idx[3] = {-1, -1, -1};
    CHECK(j3_emotion_top_text(&set, scores, 3, top, sizeof(top), top_idx) == 0, "top rc");
    CHECK(strcmp(top, "alpha 0.93 \xC2\xB7 beta 0.00 \xC2\xB7 gamma -0.93") == 0,
          "top text='%s'", top);
    CHECK(top_idx[0] == 0 && top_idx[1] == 1 && top_idx[2] == 2, "top idx");

    /* zero delta -> all 0.00, tie order = index order */
    memset(delta, 0, (size_t) nb * (size_t) ne * sizeof(float));
    CHECK(j3_emotion_score(&set, delta, scores) == 0, "zero score rc");
    CHECK(fabsf(scores[0]) < 1e-7f && fabsf(scores[2]) < 1e-7f, "zero scores");
    CHECK(j3_emotion_top_text(&set, scores, 3, top, sizeof(top), NULL) == 0, "zero top rc");
    CHECK(strcmp(top, "alpha 0.00 \xC2\xB7 beta 0.00 \xC2\xB7 gamma 0.00") == 0,
          "zero top text='%s'", top);

    /* shape mismatch rejected */
    j3_emotion_set_t bad;
    err[0] = '\0';
    CHECK(j3_emotion_set_load(&bad, emo_dir, -1, -1, nl, ne * 2, err, sizeof(err)) != 0,
          "shape mismatch must fail");
    CHECK(err[0] != '\0', "shape mismatch error message");
    /* bad band rejected */
    err[0] = '\0';
    CHECK(j3_emotion_set_load(&bad, emo_dir, 2, 7, nl, ne, err, sizeof(err)) != 0,
          "band out of range must fail");

    /* ---- readout + atomic state JSON ---- */
    j3_emotion_readout_t rd;
    for (int k = 0; k < nb; ++k) delta[k * ne + 0] = 1.0f;
    j3_emotion_score(&set, delta, scores);
    j3_emotion_readout_fill(&rd, &set, scores);
    CHECK(rd.n_states == 3 && strstr(rd.top_text, "alpha 1.00") != NULL,
          "readout top='%s'", rd.top_text);

    char state_path[512];
    snprintf(state_path, sizeof(state_path), "%s/out/emotion_state.json", root);
    CHECK(j3_emotion_write_state(state_path, "jerry", &rd) == 0, "state write");
    char * state_text = NULL;
    {
        FILE * f = fopen(state_path, "rb");
        CHECK(f != NULL, "state file exists");
        if (f) {
            j3_buf_t b;
            j3_buf_init(&b);
            char chunk[1024];
            size_t n;
            while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) j3_buf_append(&b, chunk, n);
            fclose(f);
            state_text = b.data ? b.data : j3_strdup("");
        }
    }
    char jerr[256];
    j3_json_val_t * doc = state_text ? j3_json_parse(state_text, jerr, sizeof(jerr)) : NULL;
    CHECK(doc != NULL, "state JSON parses: %s", state_text ? state_text : "(null)");
    if (doc) {
        CHECK(j3_json_number(j3_json_obj_get(doc, "ts"), 0.0) > 0.0, "ts present");
        CHECK(strcmp(j3_json_str(j3_json_obj_get(doc, "role")), "jerry") == 0, "label field");
        const j3_json_val_t * topv = j3_json_obj_get(doc, "top");
        CHECK(topv && topv->kind == J3_JSON_ARRAY && j3_json_len(topv) == 3, "top array len 3");
        const j3_json_val_t * t0 = topv ? j3_json_at(topv, 0) : NULL;
        CHECK(t0 && strcmp(j3_json_str(j3_json_obj_get(t0, "state")), "alpha") == 0,
              "top[0].state");
        CHECK(t0 && fabs(j3_json_number(j3_json_obj_get(t0, "score"), 0.0) - 1.0) < 1e-3,
              "top[0].score");
        const j3_json_val_t * sc = j3_json_obj_get(doc, "scores");
        CHECK(sc && sc->kind == J3_JSON_OBJECT && j3_json_len(sc) == 3, "scores object len 3");
        CHECK(fabs(j3_json_number(j3_json_obj_get(sc, "gamma"), 0.0) + 1.0) < 1e-3,
              "scores.gamma=-1");
        /* homeostat off -> block omitted (backwards compatible) */
        CHECK(j3_json_obj_get(doc, "homeostat") == NULL, "homeostat omitted when off");
        j3_json_free(doc);
    }
    free(state_text);

    /* ---- W20: homeostat block appended when rd->hs_on is true ---- */
    j3_emotion_readout_t hrd = rd;
    hrd.hs_on = true;
    hrd.hs_gain = 0.42f;
    hrd.hs_active = 2;
    snprintf(hrd.hs_active_names, sizeof(hrd.hs_active_names), "upset,tired");
    char hs_path[512];
    snprintf(hs_path, sizeof(hs_path), "%s/out/emotion_state_hs.json", root);
    CHECK(j3_emotion_write_state(hs_path, "jerry", &hrd) == 0, "hs state write");
    char * hs_text = NULL;
    {
        FILE * f = fopen(hs_path, "rb");
        CHECK(f != NULL, "hs state file exists");
        if (f) {
            j3_buf_t b;
            j3_buf_init(&b);
            char chunk[1024];
            size_t n;
            while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) j3_buf_append(&b, chunk, n);
            fclose(f);
            hs_text = b.data ? b.data : j3_strdup("");
        }
    }
    CHECK(hs_text && strstr(hs_text, "\"homeostat\"") != NULL, "hs block key present");
    CHECK(hs_text && strstr(hs_text, "upset") != NULL, "hs active name present");
    j3_json_val_t * hdoc = hs_text ? j3_json_parse(hs_text, jerr, sizeof(jerr)) : NULL;
    CHECK(hdoc != NULL, "hs state JSON parses: %s", hs_text ? hs_text : "(null)");
    if (hdoc) {
        const j3_json_val_t * hv = j3_json_obj_get(hdoc, "homeostat");
        CHECK(hv && hv->kind == J3_JSON_OBJECT, "homeostat object");
        CHECK(hv && fabs(j3_json_number(j3_json_obj_get(hv, "gain"), 0.0) - 0.42) < 1e-3,
              "homeostat.gain=0.42");
        const j3_json_val_t * av = hv ? j3_json_obj_get(hv, "active") : NULL;
        CHECK(av && av->kind == J3_JSON_ARRAY && j3_json_len(av) == 2, "active array len 2");
        CHECK(av && strcmp(j3_json_str(j3_json_at(av, 0)), "upset") == 0, "active[0]=upset");
        CHECK(av && strcmp(j3_json_str(j3_json_at(av, 1)), "tired") == 0, "active[1]=tired");
        j3_json_free(hdoc);
    }
    free(hs_text);

    /* state path resolution order: override > env > $HOME/.jerry3/emotion_state.json */
    char sp[512];
    j3_emotion_state_path("/x/y.json", sp, sizeof(sp));
    CHECK(strcmp(sp, "/x/y.json") == 0, "state path override: %s", sp);
    setenv("JERRY3_EMOTION_STATE", "/env/state.json", 1);
    j3_emotion_state_path(NULL, sp, sizeof(sp));
    CHECK(strcmp(sp, "/env/state.json") == 0, "state path env: %s", sp);
    unsetenv("JERRY3_EMOTION_STATE");
    char old_home[256];
    snprintf(old_home, sizeof(old_home), "%s", getenv("HOME") ? getenv("HOME") : "");
    setenv("HOME", root, 1);
    j3_emotion_state_path(NULL, sp, sizeof(sp));
    {
        char want[512];
        snprintf(want, sizeof(want), "%s/.jerry3/emotion_state.json", root);
        CHECK(strcmp(sp, want) == 0, "state path default: %s", sp);
    }
    if (old_home[0]) setenv("HOME", old_home, 1);

    j3_emotion_set_free(&set);


    /* cleanup */
    char cmd[600];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", root);
    if (system(cmd) != 0) {
        fprintf(stderr, "warning: cleanup failed\n");
    }

    printf("test_emotion: %d checks, %d failures\n", g_checks, g_fail);
    if (g_fail == 0) {
        printf("ALL EMOTION TESTS PASSED\n");
    }
    return g_fail == 0 ? 0 : 1;
}
