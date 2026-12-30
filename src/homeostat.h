/* Jerry-3 — affect homeostat (R7, docs/ARCHITECTURE.md).
 *
 * Model-independent controller: takes the 24 live emotion scores once per probe
 * tick, smooths them, converts to z-scores against the calibrated baseline, and
 * decides whether a corrective steering vector is needed (deadband + hysteresis
 * + spike hold + bounded gain). Inside the healthy band it returns "no action".
 *
 * No llama/j3 includes; fully unit-testable (src/test_homeostat.c).
 */
#ifndef JERRY3_HOMEOSTAT_H
#define JERRY3_HOMEOSTAT_H

#include <stdbool.h>
#include <stddef.h>

#define J3_HS_MAX_STATES 32
#define J3_HS_NAME_MAX 24

typedef struct {
    int   n_states;
    char  names[J3_HS_MAX_STATES][J3_HS_NAME_MAX];
    float mean[J3_HS_MAX_STATES];   /* calibrated baseline per state (score units) */
    float std[J3_HS_MAX_STATES];    /* calibrated baseline std per state          */
    /* controller constants (defaults in j3_homeostat_cfg_defaults) */
    float band_k;                   /* |z| >= band_k -> active (default 2.0)      */
    float spike_k;                  /* |z| >= spike_k -> immediate + hold (3.0)   */
    float restore_k;                /* |z| <= restore_k -> inactive (1.0)         */
    float ema_beta;                 /* EMA smoothing per tick (0.10)              */
    float amp_max;                  /* max effective amplitude (0.05)             */
    int   spike_hold;               /* ticks a spike stays active (8)             */
    int   update_every;             /* caller hint: update dir every N ticks (4)  */
    int   max_active;               /* cap on states contributing to a correction */
    int   enabled;                  /* 0 = never act (default 1)                  */
    /* slow-drift layer (long-term drift correction: slow EMA vs baseline) */
    float slow_beta;                /* slow EMA per tick (0.01 ~ 100-tick time constant) */
    float drift_k;                  /* |z_slow| >= drift_k -> drift-active (2.5)          */
    float drift_restore_k;          /* |z_slow| <= drift_restore_k -> drift-inactive (1.0) */
    int   drift_warm;               /* ticks before the drift detector arms (64)          */
} j3_homeostat_cfg_t;

typedef struct {
    j3_homeostat_cfg_t cfg;
    float ema[J3_HS_MAX_STATES];          /* smoothed scores                     */
    float z[J3_HS_MAX_STATES];            /* last z-scores (0 before first tick)  */
    unsigned char active[J3_HS_MAX_STATES];/* hysteresis state                     */
    int   hold[J3_HS_MAX_STATES];         /* remaining spike-hold ticks           */
    int   have_ema;
    long  tick;                           /* steps observed                       */
    /* slow-drift state */
    float slow[J3_HS_MAX_STATES];         /* slow EMA of scores                   */
    float zs[J3_HS_MAX_STATES];           /* slow z-scores (drift signal)         */
    unsigned char dact[J3_HS_MAX_STATES]; /* drift hysteresis state               */
    int   have_slow;
} j3_homeostat_t;

/* Fill cfg with defaults (n_states 0; band_k 2.0, spike_k 3.0, restore_k 1.0,
 * ema_beta 0.10, amp_max 0.05, spike_hold 8, update_every 4, max_active 8,
 * enabled 1; drift layer: slow_beta 0.01, drift_k 2.5, drift_restore_k 1.0,
 * drift_warm 64). */
void j3_homeostat_cfg_defaults(j3_homeostat_cfg_t * cfg);

/* Load calibration + control from the homeostat JSON (docs/ARCHITECTURE.md):
 *   {"calibration": {"mean": {<state>: f}, "std": {<state>: f}, ...},
 *    "control": {"band_k": .., ...}}
 * `names` is the emotion-set state order (n_states entries); mean/std are looked
 * up by state name and stored in that order. Missing mean/std for a state is an
 * error (no silent defaults). `enabled` starts at 1. */
int j3_homeostat_cfg_load(j3_homeostat_cfg_t * cfg, const char * json_path,
                          int n_states, const char * const * names,
                          char * err, size_t err_size);

/* Copy cfg into hs and reset the dynamic state. */
void j3_homeostat_init(j3_homeostat_t * hs, const j3_homeostat_cfg_t * cfg);

/* Clear ema / z / active / hold / tick (cfg is kept). */
void j3_homeostat_reset(j3_homeostat_t * hs);

/* Feed one probe tick's scores (n_states floats).
 * Two detection paths feed the same correction:
 *  - fast band: EMA(ema_beta) z crosses band_k (spike_k triggers a hold);
 *  - slow drift: EMA(slow_beta) z_slow crosses drift_k (after drift_warm ticks),
 *    catching the slow accumulation of a state away from baseline.
 * Returns 1 when a correction is requested: weights_out[e] receives a signed
 * weight in [-1, 1] (negative = push the state down along d_e, positive = push
 * up), *gain_out in (0, 1] (effective amp = cfg.amp_max * gain), *n_active_out
 * = number of states with a nonzero weight. Returns 0 (gain 0, all weights 0)
 * inside the band or when disabled. All outputs are optional (may be NULL). */
int j3_homeostat_step(j3_homeostat_t * hs, const float * scores,
                      float * weights_out, float * gain_out, int * n_active_out);

/* Number of states currently flagged active (hysteresis). */
int j3_homeostat_active_flags(const j3_homeostat_t * hs);

#endif /* JERRY3_HOMEOSTAT_H */
