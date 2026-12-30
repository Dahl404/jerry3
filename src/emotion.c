#include "emotion.h"
#include "json_util.h"
#include "util.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

int j3_emotions_dir_resolve(const char * override, char * out, size_t out_size) {
    return j3_assets_dir_resolve(override, "JERRY3_EMOTIONS_DIR", "emotions", out, out_size);
}

void j3_emotion_set_free(j3_emotion_set_t * set) {
    if (!set) {
        return;
    }
    free(set->dirs);
    free(set->inv_dnorm);
    memset(set, 0, sizeof(*set));
}

static char * read_text_file(const char * path, size_t max_bytes) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    j3_buf_t b;
    j3_buf_init(&b);
    char chunk[4096];
    size_t n;
    while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
        if (b.len + n > max_bytes) {
            j3_buf_free(&b);
            fclose(f);
            return NULL;
        }
        if (j3_buf_append(&b, chunk, n) != 0) {
            j3_buf_free(&b);
            fclose(f);
            return NULL;
        }
    }
    fclose(f);
    if (!b.data) {
        return j3_strdup("");
    }
    return b.data;
}

static bool read_row(FILE * f, float * out, int n) {
    return fread(out, sizeof(float), (size_t) n, f) == (size_t) n;
}

/* Load one QMAPVEC1 file's diff rows for the probe band into out[band_layers][ne]. */
static int load_qmap_band(const char * path, int n_layers, int n_embd,
                          int band_lo, int band_hi, float * out) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return -1;
    }
    char magic[8];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "QMAPVEC1", 8) != 0) {
        fclose(f);
        return -1;
    }
    uint32_t nl = 0, ne = 0;
    if (fread(&nl, sizeof(uint32_t), 1, f) != 1 || fread(&ne, sizeof(uint32_t), 1, f) != 1) {
        fclose(f);
        return -1;
    }
    if ((int) nl != n_layers || (int) ne != n_embd) {
        fclose(f);
        return -1;
    }
    /* Validate the full file size: 16-byte header + 3 matrices of nl*ne f32. */
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    const long long expect = 16LL + 3LL * (long long) nl * (long long) ne * 4LL;
    if ((long long) ftell(f) != expect) {
        fclose(f);
        return -1;
    }
    const long long diff_off = 16LL + 2LL * (long long) nl * (long long) ne * 4LL +
                               (long long) band_lo * (long long) ne * 4LL;
    if (fseek(f, (long) diff_off, SEEK_SET) != 0) {
        fclose(f);
        return -1;
    }
    const int band_layers = band_hi - band_lo + 1;
    for (int k = 0; k < band_layers; ++k) {
        if (!read_row(f, out + (size_t) k * (size_t) ne, n_embd)) {
            fclose(f);
            return -1;
        }
    }
    fclose(f);
    return 0;
}

int j3_emotion_set_load(j3_emotion_set_t * set, const char * dir_override,
                        int band_lo, int band_hi, int model_n_layer, int model_n_embd,
                        char * err, size_t err_size) {
    if (!set) {
        return -1;
    }
    memset(set, 0, sizeof(*set));
    if (model_n_layer <= 0 || model_n_embd <= 0) {
        if (err && err_size) snprintf(err, err_size, "invalid model dimensions");
        return -1;
    }
    if (j3_emotions_dir_resolve(dir_override, set->dir, sizeof(set->dir)) != 0) {
        if (err && err_size) snprintf(err, err_size, "emotions directory not found: %s", set->dir);
        return -1;
    }
    char path[1200];
    snprintf(path, sizeof(path), "%s/index.json", set->dir);
    char * text = read_text_file(path, 1024u * 1024u);
    if (!text) {
        if (err && err_size) snprintf(err, err_size, "cannot read %s: %s", path, strerror(errno));
        return -1;
    }
    char perr[256];
    perr[0] = '\0';
    j3_json_val_t * doc = j3_json_parse(text, perr, sizeof(perr));
    free(text);
    if (!doc || doc->kind != J3_JSON_OBJECT) {
        if (err && err_size) {
            snprintf(err, err_size, "%s: invalid JSON%s%s", path, perr[0] ? ": " : "", perr);
        }
        j3_json_free(doc);
        return -1;
    }

    int band_first = -1, band_last = -1;
    const j3_json_val_t * pb = j3_json_obj_get(doc, "probe_band");
    if (pb && pb->kind == J3_JSON_OBJECT) {
        band_first = (int) j3_json_int(j3_json_obj_get(pb, "first"), -1);
        band_last = (int) j3_json_int(j3_json_obj_get(pb, "last"), -1);
    }
    if (band_lo < 0) band_lo = band_first >= 0 ? band_first : model_n_layer / 4;
    if (band_hi < 0) band_hi = band_last >= 0 ? band_last : (model_n_layer * 9) / 10;
    if (band_lo < 0 || band_hi < band_lo || band_hi >= model_n_layer) {
        if (err && err_size) {
            snprintf(err, err_size, "probe band %d:%d out of range (model n_layer=%d)",
                     band_lo, band_hi, model_n_layer);
        }
        j3_json_free(doc);
        return -1;
    }
    set->band_lo = band_lo;
    set->band_hi = band_hi;
    set->band_layers = band_hi - band_lo + 1;
    set->n_embd = model_n_embd;
    set->n_layers_file = model_n_layer;

    /* Map states -> files: prefer the "files" array mapping, fall back to
     * "<state>.bin"; state order comes from "states". */
    const j3_json_val_t * states = j3_json_obj_get(doc, "states");
    const j3_json_val_t * files = j3_json_obj_get(doc, "files");
    int n = 0;
    if (states && states->kind == J3_JSON_ARRAY) {
        const size_t count = j3_json_len(states);
        if (count > J3_EMOTION_MAX_STATES) {
            if (err && err_size) snprintf(err, err_size, "too many emotion states (%zu)", count);
            j3_json_free(doc);
            return -1;
        }
        for (size_t i = 0; i < count; ++i) {
            const char * name = j3_json_str(j3_json_at(states, i));
            if (!name || !*name || strlen(name) >= J3_EMOTION_NAME_MAX) {
                continue;
            }
            snprintf(set->names[n], sizeof(set->names[n]), "%s", name);
            snprintf(set->files[n], sizeof(set->files[n]), "%s.bin", name);
            if (files && files->kind == J3_JSON_ARRAY) {
                for (size_t j = 0; j < j3_json_len(files); ++j) {
                    const j3_json_val_t * fi = j3_json_at(files, j);
                    const char * fn = fi ? j3_json_str(j3_json_obj_get(fi, "state")) : NULL;
                    const char * ff = fi ? j3_json_str(j3_json_obj_get(fi, "file")) : NULL;
                    if (fn && ff && strcmp(fn, name) == 0 && strlen(ff) < sizeof(set->files[n])) {
                        snprintf(set->files[n], sizeof(set->files[n]), "%s", ff);
                        break;
                    }
                }
            }
            n++;
        }
    } else if (files && files->kind == J3_JSON_ARRAY) {
        const size_t count = j3_json_len(files);
        if (count > J3_EMOTION_MAX_STATES) {
            if (err && err_size) snprintf(err, err_size, "too many emotion files (%zu)", count);
            j3_json_free(doc);
            return -1;
        }
        for (size_t i = 0; i < count; ++i) {
            const j3_json_val_t * fi = j3_json_at(files, i);
            const char * fn = fi ? j3_json_str(j3_json_obj_get(fi, "state")) : NULL;
            const char * ff = fi ? j3_json_str(j3_json_obj_get(fi, "file")) : NULL;
            if (!fn || !*fn || strlen(fn) >= J3_EMOTION_NAME_MAX || !ff ||
                strlen(ff) >= sizeof(set->files[n])) {
                continue;
            }
            snprintf(set->names[n], sizeof(set->names[n]), "%s", fn);
            snprintf(set->files[n], sizeof(set->files[n]), "%s", ff);
            n++;
        }
    }
    j3_json_free(doc);
    if (n == 0) {
        if (err && err_size) snprintf(err, err_size, "%s: no emotion states listed", path);
        return -1;
    }
    set->n_states = n;

    const size_t band_size = (size_t) set->band_layers * (size_t) model_n_embd;
    set->dirs = (float *) malloc((size_t) n * band_size * sizeof(float));
    set->inv_dnorm = (float *) calloc((size_t) n * (size_t) set->band_layers, sizeof(float));
    if (!set->dirs || !set->inv_dnorm) {
        if (err && err_size) snprintf(err, err_size, "out of memory loading emotion vectors");
        j3_emotion_set_free(set);
        return -1;
    }
    for (int e = 0; e < n; ++e) {
        snprintf(path, sizeof(path), "%s/%s", set->dir, set->files[e]);
        float * dst = set->dirs + (size_t) e * band_size;
        if (load_qmap_band(path, model_n_layer, model_n_embd, band_lo, band_hi, dst) != 0) {
            if (err && err_size) {
                snprintf(err, err_size, "%s: bad QMAPVEC1 file or shape mismatch (want %dx%d)",
                         path, model_n_layer, model_n_embd);
            }
            j3_emotion_set_free(set);
            return -1;
        }
        for (int k = 0; k < set->band_layers; ++k) {
            const float * row = dst + (size_t) k * (size_t) model_n_embd;
            double sq = 0.0;
            for (int i = 0; i < model_n_embd; ++i) {
                sq += (double) row[i] * (double) row[i];
            }
            const double norm = sqrt(sq);
            set->inv_dnorm[(size_t) e * (size_t) set->band_layers + (size_t) k] =
                (norm > 1e-12) ? (float) (1.0 / norm) : 0.0f;
        }
    }
    return 0;
}

int j3_emotion_score(const j3_emotion_set_t * set, const float * delta, float * scores) {
    if (!set || !delta || !scores || set->n_states <= 0 || set->band_layers <= 0) {
        return -1;
    }
    const int ne = set->n_embd;
    const int nb = set->band_layers;
    const size_t band_size = (size_t) nb * (size_t) ne;
    float * dn = (float *) malloc((size_t) nb * sizeof(float));
    if (!dn) {
        return -1;
    }
    for (int k = 0; k < nb; ++k) {
        const float * drow = delta + (size_t) k * (size_t) ne;
        double sq = 0.0;
        for (int i = 0; i < ne; ++i) {
            sq += (double) drow[i] * (double) drow[i];
        }
        const double norm = sqrt(sq);
        dn[k] = (norm > 1e-12) ? (float) (1.0 / norm) : 0.0f;
    }
    for (int e = 0; e < set->n_states; ++e) {
        const float * erows = set->dirs + (size_t) e * band_size;
        double sum = 0.0;
        for (int k = 0; k < nb; ++k) {
            const float inv_dn = set->inv_dnorm[(size_t) e * (size_t) nb + (size_t) k];
            if (dn[k] == 0.0f || inv_dn == 0.0f) {
                continue;
            }
            const float * drow = delta + (size_t) k * (size_t) ne;
            const float * erow = erows + (size_t) k * (size_t) ne;
            float dot = 0.0f;
            for (int i = 0; i < ne; ++i) {
                dot += drow[i] * erow[i];
            }
            sum += (double) dot * (double) dn[k] * (double) inv_dn;
        }
        scores[e] = (float) (sum / (double) nb);
    }
    free(dn);
    return 0;
}

static int top_indices(const float * scores, int n, int top_n, int * out) {
    int used[J3_EMOTION_MAX_STATES];
    memset(used, 0, sizeof(used));
    int got = 0;
    for (int t = 0; t < top_n && t < n; ++t) {
        int best = -1;
        float best_v = -1e30f;
        for (int i = 0; i < n; ++i) {
            if (used[i]) continue;
            const float v = isfinite(scores[i]) ? scores[i] : -1e30f;
            if (best < 0 || v > best_v) {
                best = i;
                best_v = v;
            }
        }
        if (best < 0) {
            break;
        }
        used[best] = 1;
        out[got++] = best;
    }
    return got;
}

static float disp_score(float v) {
    if (!isfinite(v)) {
        return 0.0f;
    }
    return fabsf(v) < 0.005f ? 0.0f : v;
}

int j3_emotion_top_text(const j3_emotion_set_t * set, const float * scores,
                        int top_n, char * out, size_t out_size, int * top_idx) {
    if (!set || !scores || !out || out_size == 0) {
        return -1;
    }
    if (top_n <= 0 || top_n > J3_EMOTION_TOP) {
        top_n = J3_EMOTION_TOP;
    }
    int idx[J3_EMOTION_TOP];
    const int got = top_indices(scores, set->n_states, top_n, idx);
    out[0] = '\0';
    size_t pos = 0;
    for (int i = 0; i < got; ++i) {
        const int e = idx[i];
        const int wrote = snprintf(out + pos, out_size - pos, "%s%s %.2f",
                                   i ? " \xC2\xB7 " : "", set->names[e],
                                   (double) disp_score(scores[e]));
        if (wrote < 0 || (size_t) wrote >= out_size - pos) {
            break;
        }
        pos += (size_t) wrote;
        if (top_idx) {
            top_idx[i] = e;
        }
    }
    return 0;
}

void j3_emotion_readout_fill(j3_emotion_readout_t * rd, const j3_emotion_set_t * set,
                             const float * scores) {
    if (!rd) {
        return;
    }
    memset(rd, 0, sizeof(*rd));
    if (!set || !scores) {
        return;
    }
    rd->n_states = set->n_states;
    for (int i = 0; i < set->n_states && i < J3_EMOTION_MAX_STATES; ++i) {
        snprintf(rd->names[i], sizeof(rd->names[i]), "%s", set->names[i]);
        rd->scores[i] = scores[i];
    }
    j3_emotion_top_text(set, scores, J3_EMOTION_TOP, rd->top_text,
                        sizeof(rd->top_text), NULL);
}

static void expand_tilde(const char * path, char * out, size_t out_size) {
    if (path && path[0] == '~' && (path[1] == '/' || path[1] == '\0')) {
        const char * home = getenv("HOME");
        if (home && *home) {
            snprintf(out, out_size, "%s%s", home, path + 1);
            return;
        }
    }
    snprintf(out, out_size, "%s", path ? path : "");
}

int j3_emotion_state_path(const char * override, char * out, size_t out_size) {
    if (!out || out_size == 0) {
        return -1;
    }
    if (override && *override) {
        expand_tilde(override, out, out_size);
        return 0;
    }
    const char * env = getenv("JERRY3_EMOTION_STATE");
    if (env && *env) {
        expand_tilde(env, out, out_size);
        return 0;
    }
    const char * home = getenv("HOME");
    if (!home || !*home) {
        home = ".";
    }
    snprintf(out, out_size, "%s/.jerry3/emotion_state.json", home);
    return 0;
}

static int mkdir_parents(const char * path) {
    char buf[1200];
    snprintf(buf, sizeof(buf), "%s", path);
    char * slash = strrchr(buf, '/');
    if (!slash || slash == buf) {
        return 0;
    }
    *slash = '\0';
    for (char * p = buf + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(buf, 0755) != 0 && errno != EEXIST) {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(buf, 0755) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
}

int j3_emotion_write_state(const char * path, const char * role,
                           const j3_emotion_readout_t * rd) {
    if (!path || !*path || !rd || rd->n_states <= 0) {
        return -1;
    }
    if (mkdir_parents(path) != 0) {
        return -1;
    }
    char tmp[1400];
    snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long) getpid());
    FILE * f = fopen(tmp, "wb");
    if (!f) {
        return -1;
    }
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    const double ts = (double) now.tv_sec + (double) now.tv_nsec / 1e9;
    int ok = 1;
    if (fprintf(f, "{\"ts\":%.3f,\"role\":", ts) < 0) ok = 0;
    if (ok) j3_json_write_string(f, (role && *role) ? role : "assistant");
    if (ok && fputs(",\"top\":[", f) < 0) ok = 0;
    int idx[J3_EMOTION_TOP];
    const int got = top_indices((const float *) rd->scores, rd->n_states,
                                J3_EMOTION_TOP, idx);
    for (int i = 0; ok && i < got; ++i) {
        const int e = idx[i];
        if (fprintf(f, "%s{\"state\":", i ? "," : "") < 0) { ok = 0; break; }
        j3_json_write_string(f, rd->names[e]);
        if (fprintf(f, ",\"score\":%.4f}", (double) disp_score(rd->scores[e])) < 0) ok = 0;
    }
    if (ok && fputs("],\"scores\":{", f) < 0) ok = 0;
    for (int e = 0; ok && e < rd->n_states; ++e) {
        if (fprintf(f, "%s", e ? "," : "") < 0) { ok = 0; break; }
        j3_json_write_string(f, rd->names[e]);
        if (fprintf(f, ":%.4f", (double) disp_score(rd->scores[e])) < 0) ok = 0;
    }
    if (ok && fputs("}", f) < 0) ok = 0;   /* close scores */
    if (ok && rd->hs_on) {
        if (fprintf(f, ",\"homeostat\":{\"gain\":%.4f,\"active\":[",
                    (double) rd->hs_gain) < 0) {
            ok = 0;
        }
        /* rd->hs_active_names is a comma-joined CSV of state names. */
        const char * p = rd->hs_active_names;
        bool first = true;
        while (ok && p && *p) {
            const char * comma = strchr(p, ',');
            size_t len = comma ? (size_t) (comma - p) : strlen(p);
            if (len > 0) {
                char name[64];
                if (len >= sizeof(name)) len = sizeof(name) - 1;
                memcpy(name, p, len);
                name[len] = '\0';
                if (fputs(first ? "" : ",", f) < 0) { ok = 0; break; }
                j3_json_write_string(f, name);
                first = false;
            }
            if (!comma) break;
            p = comma + 1;
        }
        if (ok && fputs("]}", f) < 0) ok = 0;
    }
    if (ok && fputs("}\n", f) < 0) ok = 0;
    if (fclose(f) != 0) ok = 0;
    if (!ok) {
        unlink(tmp);
        return -1;
    }
    if (rename(tmp, path) != 0) {
        unlink(tmp);
        return -1;
    }
    return 0;
}
