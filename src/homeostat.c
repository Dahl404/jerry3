/* Jerry-3 — affect homeostat controller (docs/ARCHITECTURE.md). */
#include "homeostat.h"
#include "json_util.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define J3_HS_STD_FLOOR 1e-4f
#define J3_HS_GAIN_DEN_MIN 1e-3f

void j3_homeostat_cfg_defaults(j3_homeostat_cfg_t * cfg) {
    if (!cfg) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->band_k       = 2.0f;
    cfg->spike_k      = 3.0f;
    cfg->restore_k    = 1.0f;
    cfg->ema_beta     = 0.10f;
    cfg->amp_max      = 0.05f;
    cfg->spike_hold   = 8;
    cfg->update_every = 4;
    cfg->max_active   = 8;
    cfg->enabled      = 1;
    cfg->slow_beta       = 0.01f;
    cfg->drift_k         = 2.5f;
    cfg->drift_restore_k = 1.0f;
    cfg->drift_warm      = 64;
}

static char * hs_read_text(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0 || sz > 8 * 1024 * 1024) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    char * buf = (char *) malloc((size_t) sz + 1);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t) sz, f);
    fclose(f);
    buf[got] = '\0';
    return buf;
}

int j3_homeostat_cfg_load(j3_homeostat_cfg_t * cfg, const char * json_path,
                          int n_states, const char * const * names,
                          char * err, size_t err_size) {
    if (!cfg || !json_path || !names) {
        if (err && err_size) snprintf(err, err_size, "homeostat: bad arguments");
        return -1;
    }
    if (n_states <= 0 || n_states > J3_HS_MAX_STATES) {
        if (err && err_size) snprintf(err, err_size, "homeostat: n_states %d out of range", n_states);
        return -1;
    }
    j3_homeostat_cfg_defaults(cfg);
    cfg->n_states = n_states;
    for (int i = 0; i < n_states; ++i) {
        snprintf(cfg->names[i], sizeof(cfg->names[i]), "%s", names[i] ? names[i] : "");
    }

    char * text = hs_read_text(json_path);
    if (!text) {
        if (err && err_size) snprintf(err, err_size, "homeostat: cannot read %s: %s", json_path, strerror(errno));
        return -1;
    }
    char perr[256];
    perr[0] = '\0';
    j3_json_val_t * doc = j3_json_parse(text, perr, sizeof(perr));
    free(text);
    if (!doc || doc->kind != J3_JSON_OBJECT) {
        if (err && err_size) snprintf(err, err_size, "%s: invalid JSON%s%s", json_path, perr[0] ? ": " : "", perr);
        j3_json_free(doc);
        return -1;
    }

    /* calibration { mean{name->f}, std{name->f} } */
    const j3_json_val_t * cal = j3_json_obj_get(doc, "calibration");
    const j3_json_val_t * mean = cal ? j3_json_obj_get(cal, "mean") : NULL;
    const j3_json_val_t * sd   = cal ? j3_json_obj_get(cal, "std")  : NULL;
    if (!cal || cal->kind != J3_JSON_OBJECT || !mean || mean->kind != J3_JSON_OBJECT ||
        !sd || sd->kind != J3_JSON_OBJECT) {
        if (err && err_size) snprintf(err, err_size, "%s: missing calibration.mean/std", json_path);
        j3_json_free(doc);
        return -1;
    }
    for (int i = 0; i < n_states; ++i) {
        const j3_json_val_t * mv = j3_json_obj_get(mean, cfg->names[i]);
        const j3_json_val_t * sv = j3_json_obj_get(sd, cfg->names[i]);
        if (!mv || mv->kind != J3_JSON_NUMBER) {
            if (err && err_size) snprintf(err, err_size, "%s: missing calibration.mean['%s']", json_path, cfg->names[i]);
            j3_json_free(doc);
            return -1;
        }
        if (!sv || sv->kind != J3_JSON_NUMBER) {
            if (err && err_size) snprintf(err, err_size, "%s: missing calibration.std['%s']", json_path, cfg->names[i]);
            j3_json_free(doc);
            return -1;
        }
        const double m = j3_json_number(mv, 0.0);
        const double s = j3_json_number(sv, 0.0);
        if (!isfinite(m) || !isfinite(s) || s < 0.0) {
            if (err && err_size) snprintf(err, err_size, "%s: bad calibration value for '%s'", json_path, cfg->names[i]);
            j3_json_free(doc);
            return -1;
        }
        cfg->mean[i] = (float) m;
        cfg->std[i]  = (float) s;
    }

    /* control { ... } — all optional, defaults from cfg_defaults */
    const j3_json_val_t * ctrl = j3_json_obj_get(doc, "control");
    if (ctrl && ctrl->kind == J3_JSON_OBJECT) {
        cfg->band_k       = (float) j3_json_number(j3_json_obj_get(ctrl, "band_k"),       cfg->band_k);
        cfg->spike_k      = (float) j3_json_number(j3_json_obj_get(ctrl, "spike_k"),      cfg->spike_k);
        cfg->restore_k    = (float) j3_json_number(j3_json_obj_get(ctrl, "restore_k"),    cfg->restore_k);
        cfg->ema_beta     = (float) j3_json_number(j3_json_obj_get(ctrl, "ema_beta"),     cfg->ema_beta);
        cfg->amp_max      = (float) j3_json_number(j3_json_obj_get(ctrl, "amp_max"),      cfg->amp_max);
        cfg->spike_hold   = (int)   j3_json_int(j3_json_obj_get(ctrl, "spike_hold"),      cfg->spike_hold);
        cfg->update_every = (int)   j3_json_int(j3_json_obj_get(ctrl, "update_every"),    cfg->update_every);
        cfg->max_active   = (int)   j3_json_int(j3_json_obj_get(ctrl, "max_active"),      cfg->max_active);
        cfg->slow_beta       = (float) j3_json_number(j3_json_obj_get(ctrl, "slow_beta"),       cfg->slow_beta);
        cfg->drift_k         = (float) j3_json_number(j3_json_obj_get(ctrl, "drift_k"),         cfg->drift_k);
        cfg->drift_restore_k = (float) j3_json_number(j3_json_obj_get(ctrl, "drift_restore_k"), cfg->drift_restore_k);
        cfg->drift_warm      = (int)   j3_json_int(j3_json_obj_get(ctrl, "drift_warm"),         cfg->drift_warm);
    }
    j3_json_free(doc);

    /* sanity clamp so a bad config cannot produce an unstable loop */
    if (!(cfg->band_k > 0.1f)) cfg->band_k = 0.1f;
    if (!(cfg->spike_k > cfg->band_k)) cfg->spike_k = cfg->band_k + 1.0f;
    if (!(cfg->restore_k >= 0.0f)) cfg->restore_k = 0.0f;
    if (cfg->restore_k >= cfg->band_k) cfg->restore_k = cfg->band_k * 0.5f;
    if (!(cfg->ema_beta > 0.001f) || cfg->ema_beta > 1.0f) cfg->ema_beta = 0.10f;
    if (!(cfg->amp_max >= 0.0f)) cfg->amp_max = 0.0f;
    if (cfg->amp_max > 0.25f) cfg->amp_max = 0.25f;
    if (cfg->spike_hold < 0) cfg->spike_hold = 0;
    if (cfg->update_every < 1) cfg->update_every = 1;
    if (cfg->max_active < 1) cfg->max_active = 1;
    if (cfg->max_active > n_states) cfg->max_active = n_states;
    if (!(cfg->slow_beta > 0.0005f) || cfg->slow_beta > 0.2f) cfg->slow_beta = 0.01f;
    if (!(cfg->drift_k > 0.1f)) cfg->drift_k = 0.1f;
    if (!(cfg->drift_restore_k >= 0.0f)) cfg->drift_restore_k = 0.0f;
    if (cfg->drift_restore_k >= cfg->drift_k) cfg->drift_restore_k = cfg->drift_k * 0.5f;
    if (cfg->drift_warm < 0) cfg->drift_warm = 0;
    return 0;
}

void j3_homeostat_init(j3_homeostat_t * hs, const j3_homeostat_cfg_t * cfg) {
    if (!hs || !cfg) {
        return;
    }
    memset(hs, 0, sizeof(*hs));
    hs->cfg = *cfg;
    if (hs->cfg.n_states < 0) hs->cfg.n_states = 0;
    if (hs->cfg.n_states > J3_HS_MAX_STATES) hs->cfg.n_states = J3_HS_MAX_STATES;
}

void j3_homeostat_reset(j3_homeostat_t * hs) {
    if (!hs) {
        return;
    }
    memset(hs->ema, 0, sizeof(hs->ema));
    memset(hs->z, 0, sizeof(hs->z));
    memset(hs->active, 0, sizeof(hs->active));
    memset(hs->hold, 0, sizeof(hs->hold));
    memset(hs->slow, 0, sizeof(hs->slow));
    memset(hs->zs, 0, sizeof(hs->zs));
    memset(hs->dact, 0, sizeof(hs->dact));
    hs->have_ema = 0;
    hs->have_slow = 0;
    hs->tick = 0;
}

int j3_homeostat_active_flags(const j3_homeostat_t * hs) {
    if (!hs) {
        return 0;
    }
    int c = 0;
    for (int i = 0; i < hs->cfg.n_states && i < J3_HS_MAX_STATES; ++i) {
        if (hs->active[i]) c++;
    }
    return c;
}

int j3_homeostat_step(j3_homeostat_t * hs, const float * scores,
                      float * weights_out, float * gain_out, int * n_active_out) {
    if (weights_out && hs && hs->cfg.n_states > 0) {
        for (int i = 0; i < hs->cfg.n_states; ++i) weights_out[i] = 0.0f;
    }
    if (gain_out) *gain_out = 0.0f;
    if (n_active_out) *n_active_out = 0;
    if (!hs || !scores) {
        return 0;
    }
    const j3_homeostat_cfg_t * c = &hs->cfg;
    const int n = c->n_states;
    if (n <= 0 || !c->enabled) {
        return 0;
    }
    hs->tick++;

    /* 1) EMA */
    if (!hs->have_ema) {
        for (int i = 0; i < n; ++i) hs->ema[i] = scores[i];
        hs->have_ema = 1;
    } else {
        const float b = c->ema_beta;
        for (int i = 0; i < n; ++i) hs->ema[i] = (1.0f - b) * hs->ema[i] + b * scores[i];
    }

    /* 2) z + hysteresis activation */
    for (int i = 0; i < n; ++i) {
        float s = c->std[i];
        if (!(s >= J3_HS_STD_FLOOR)) s = J3_HS_STD_FLOOR;
        const float z = (hs->ema[i] - c->mean[i]) / s;
        hs->z[i] = isfinite(z) ? z : 0.0f;
        const float az = fabsf(hs->z[i]);

        if (hs->hold[i] > 0) hs->hold[i]--;

        if (!hs->active[i]) {
            if (az >= c->spike_k) {
                hs->active[i] = 1;
                hs->hold[i] = c->spike_hold;
            } else if (az >= c->band_k) {
                hs->active[i] = 1;
                hs->hold[i] = 0;
            }
        } else {
            if (az <= c->restore_k && hs->hold[i] == 0) {
                hs->active[i] = 0;
            }
        }
    }

    /* 2b) slow-drift detector: slow EMA of the scores vs the baseline band.
     * Catches the slow accumulation of a state (upset climbing, drive falling)
     * that stays below the fast band per token. Armed only after drift_warm
     * ticks so the EMA start-up transient cannot fire. */
    if (!hs->have_slow) {
        for (int i = 0; i < n; ++i) hs->slow[i] = scores[i];
        hs->have_slow = 1;
    } else {
        const float sb = c->slow_beta;
        for (int i = 0; i < n; ++i) hs->slow[i] = (1.0f - sb) * hs->slow[i] + sb * scores[i];
    }
    for (int i = 0; i < n; ++i) {
        float s = c->std[i];
        if (!(s >= J3_HS_STD_FLOOR)) s = J3_HS_STD_FLOOR;
        const float zsv = (hs->slow[i] - c->mean[i]) / s;
        hs->zs[i] = isfinite(zsv) ? zsv : 0.0f;
        if (hs->tick >= (long) c->drift_warm) {
            const float azs = fabsf(hs->zs[i]);
            if (!hs->dact[i]) {
                if (azs >= c->drift_k) hs->dact[i] = 1;
            } else {
                if (azs <= c->drift_restore_k) hs->dact[i] = 0;
            }
        }
    }

    /* 3) weights: fast band and slow drift each give a weight; the larger wins */
    float w[J3_HS_MAX_STATES];
    float sgn[J3_HS_MAX_STATES];
    for (int i = 0; i < n; ++i) { w[i] = 0.0f; sgn[i] = 1.0f; }
    float den = c->spike_k - c->band_k;
    if (!(den >= J3_HS_GAIN_DEN_MIN)) den = J3_HS_GAIN_DEN_MIN;
    float den_d = c->spike_k - c->drift_k;
    if (!(den_d >= J3_HS_GAIN_DEN_MIN)) den_d = J3_HS_GAIN_DEN_MIN;
    for (int i = 0; i < n; ++i) {
        float wf = 0.0f, wd = 0.0f;
        if (hs->active[i]) {
            float ex = fabsf(hs->z[i]) - c->band_k;
            if (ex > 0.0f) {                       /* hysteresis zone: no push */
                wf = ex / den;
                if (wf > 1.0f) wf = 1.0f;
            }
        }
        if (hs->dact[i]) {
            float ex = fabsf(hs->zs[i]) - c->drift_k;
            if (ex > 0.0f) {
                wd = ex / den_d;
                if (wd > 1.0f) wd = 1.0f;
            }
        }
        if (wd > wf && wd > 0.0f) {
            w[i] = wd;
            sgn[i] = hs->zs[i] > 0.0f ? -1.0f : 1.0f;
        } else if (wf > 0.0f) {
            w[i] = wf;
            sgn[i] = hs->z[i] > 0.0f ? -1.0f : 1.0f;
        }
    }

    /* 4) cap to max_active largest weights (ties: lower index first) */
    int n_w = 0;
    for (int i = 0; i < n; ++i) if (w[i] > 0.0f) n_w++;
    while (n_w > c->max_active) {
        int lo = -1;
        for (int i = 0; i < n; ++i) {
            if (w[i] > 0.0f && (lo < 0 || w[i] < w[lo])) lo = i;
        }
        if (lo < 0) break;
        w[lo] = 0.0f;
        n_w--;
    }

    /* 5) signed weights + gain */
    float maxw = 0.0f;
    int na = 0;
    for (int i = 0; i < n; ++i) {
        if (w[i] <= 0.0f) continue;
        const float ws = w[i] * sgn[i];                      /* high z -> push down */
        if (weights_out) weights_out[i] = ws;
        if (w[i] > maxw) maxw = w[i];
        na++;
    }
    if (n_active_out) *n_active_out = na;
    if (na == 0 || maxw <= 0.0f) {
        return 0;
    }
    if (maxw > 1.0f) maxw = 1.0f;
    if (gain_out) *gain_out = maxw;
    return 1;
}
