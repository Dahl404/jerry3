/* Jerry-3 — live emotion probe vectors, cosine scoring and state file (W16/R8).
 *
 * Model-independent module (no llama/j3 includes): loads the 24 QMAPVEC1 emotion
 * direction files for the probe band from assets/emotions/index.json, scores the
 * residual drift delta[il] = snap[il] - snap_base[il] against every state
 * (score[e] = mean_il cos(delta[il], d_e[il])), formats the top-3 readout and
 * atomically writes the parseable state file used by external tools. */
#ifndef JERRY3_EMOTION_H
#define JERRY3_EMOTION_H

#include <stdbool.h>
#include <stddef.h>

#define J3_EMOTION_MAX_STATES 32
#define J3_EMOTION_NAME_MAX 24
#define J3_EMOTION_TOP 3

/* Loaded QMAPVEC1 emotion set for one probe band. */
typedef struct {
    char dir[1024];
    int n_states;
    char names[J3_EMOTION_MAX_STATES][J3_EMOTION_NAME_MAX];
    char files[J3_EMOTION_MAX_STATES][32];
    int n_layers_file;   /* QMAPVEC1 nl (model layers stored)                   */
    int n_embd;          /* model embedding length                              */
    int band_lo, band_hi;
    int band_layers;
    float * dirs;        /* [n_states][band_layers][n_embd] diff rows            */
    float * inv_dnorm;   /* [n_states][band_layers] 1/||d|| (0 for zero rows)    */
} j3_emotion_set_t;

/* Latest readout payload shared between the probe callback, UI and state file. */
typedef struct {
    int n_states;
    char names[J3_EMOTION_MAX_STATES][J3_EMOTION_NAME_MAX];
    float scores[J3_EMOTION_MAX_STATES];
    char top_text[192];
    /* W20 affect homeostat snapshot (hs_on false when the homeostat is off). */
    bool hs_on;
    float hs_gain;
    int hs_active;
    char hs_active_names[96];  /* comma-joined active state names, "" when none */
} j3_emotion_readout_t;

/* Resolve emotions dir: override > $JERRY3_EMOTIONS_DIR > <exe>/assets/emotions
 * > ./assets/emotions. Returns 0 if it exists. */
int j3_emotions_dir_resolve(const char * override, char * out, size_t out_size);

/* Load index.json + QMAPVEC1 diff rows for the probe band.
 * band_lo/band_hi < 0 -> index probe_band, else floor(0.25L)..floor(0.90L).
 * model_n_layer/model_n_embd are the loaded model's geometry; QMAPVEC1 shape
 * mismatches are rejected. Returns 0 on success, -1 with err on failure. */
int j3_emotion_set_load(j3_emotion_set_t * set, const char * dir_override,
                        int band_lo, int band_hi, int model_n_layer, int model_n_embd,
                        char * err, size_t err_size);
void j3_emotion_set_free(j3_emotion_set_t * set);

/* scores[e] = mean over band layers of cos(delta[il], d_e[il]).
 * delta is [band_layers][n_embd] row-major. Returns 0. */
int j3_emotion_score(const j3_emotion_set_t * set, const float * delta, float * scores);

/* Top-n states descending -> "thinking 0.42 · curious 0.31 · focused 0.22".
 * top_idx (optional) receives the n state indices. Returns 0. */
int j3_emotion_top_text(const j3_emotion_set_t * set, const float * scores,
                        int top_n, char * out, size_t out_size, int * top_idx);

/* Fill a readout payload from names + raw scores + compact top text. */
void j3_emotion_readout_fill(j3_emotion_readout_t * rd, const j3_emotion_set_t * set,
                             const float * scores);

/* State file path: override > $JERRY3_EMOTION_STATE > $HOME/.jerry3/emotion_state.json. */
int j3_emotion_state_path(const char * override, char * out, size_t out_size);

/* Atomically write the state JSON (temp file + rename; creates parent dirs):
 *   {"ts": <unix seconds, 3 decimals>, "role": "...",
 *    "top": [{"state": "...", "score": 0.42}, ...],
 *    "scores": {"state": 0.42, ...},   (all states)
 *    "homeostat": {"gain": 0.42, "active": ["upset", ...]}}  (only when rd->hs_on)
 * Returns 0 on success, -1 on failure. */
int j3_emotion_write_state(const char * path, const char * role,
                           const j3_emotion_readout_t * rd);

#endif /* JERRY3_EMOTION_H */
