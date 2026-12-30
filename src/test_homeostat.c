/* W18 unit tests (model-independent): affect homeostat controller
 * (src/homeostat.c). Run: ./build/test_homeostat */
#include "homeostat.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

#define NEAR(a, b, eps) (fabsf((float)(a) - (float)(b)) <= (eps))

static const char * kNames[4] = { "calm", "upset", "focused", "tired" };

/* $TMPDIR, else the Termux tmp dir when it exists (phone), else /tmp. */
static const char * tmp_dir(void) {
    const char * t = getenv("TMPDIR");
    if (t && *t) return t;
    if (access("/data/data/com.termux/files/usr/tmp", W_OK) == 0)
        return "/data/data/com.termux/files/usr/tmp";
    return "/tmp";
}

static j3_homeostat_cfg_t make_cfg(float beta) {
    j3_homeostat_cfg_t c;
    j3_homeostat_cfg_defaults(&c);
    c.n_states = 4;
    for (int i = 0; i < 4; ++i) snprintf(c.names[i], sizeof(c.names[i]), "%s", kNames[i]);
    for (int i = 0; i < 4; ++i) { c.mean[i] = 0.0f; c.std[i] = 0.01f; }
    c.ema_beta = beta;
    return c;
}

int main(void) {
    /* ---- 1. defaults ---- */
    j3_homeostat_cfg_t d;
    j3_homeostat_cfg_defaults(&d);
    CHECK(NEAR(d.band_k, 2.0f, 1e-6f), "default band_k");
    CHECK(NEAR(d.spike_k, 3.0f, 1e-6f), "default spike_k");
    CHECK(NEAR(d.restore_k, 1.0f, 1e-6f), "default restore_k");
    CHECK(NEAR(d.ema_beta, 0.10f, 1e-6f), "default ema_beta");
    CHECK(NEAR(d.amp_max, 0.05f, 1e-6f), "default amp_max");
    CHECK(d.spike_hold == 8, "default spike_hold");
    CHECK(d.update_every == 4, "default update_every");
    CHECK(d.max_active == 8, "default max_active");
    CHECK(d.enabled == 1, "default enabled");
    CHECK(d.n_states == 0, "default n_states");
    CHECK(NEAR(d.slow_beta, 0.01f, 1e-6f), "default slow_beta");
    CHECK(NEAR(d.drift_k, 2.5f, 1e-6f), "default drift_k");
    CHECK(NEAR(d.drift_restore_k, 1.0f, 1e-6f), "default drift_restore_k");
    CHECK(d.drift_warm == 64, "default drift_warm");
    j3_homeostat_init(NULL, &d);   /* must not crash */

    /* ---- 2. deadband: zero input -> no action ---- */
    j3_homeostat_cfg_t c = make_cfg(1.0f);   /* instantaneous EMA for exact tests */
    j3_homeostat_t hs;
    j3_homeostat_init(&hs, &c);
    CHECK(hs.tick == 0 && hs.have_ema == 0, "init state");

    float s[4] = {0, 0, 0, 0}, w[4], g;
    int rc, na;
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 0, "zero scores -> no action");
    CHECK(g == 0.0f, "zero scores -> gain 0");
    CHECK(na == 0, "zero scores -> no active weights");
    for (int i = 0; i < 4; ++i) CHECK(w[i] == 0.0f, "zero weights init %d", i);
    CHECK(hs.tick == 1 && hs.have_ema == 1, "tick/ema after first step");
    CHECK(j3_homeostat_active_flags(&hs) == 0, "no active flags");

    /* inside the band (|z|=1.5) -> still no action, and remains inactive */
    s[1] = 0.015f;
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 0 && g == 0.0f && na == 0, "z=1.5 inside band -> no action");
    CHECK(NEAR(hs.z[1], 1.5f, 1e-5f), "z computed: %f", hs.z[1]);
    CHECK(j3_homeostat_active_flags(&hs) == 0, "z=1.5 not active");

    /* ---- 3. activate at band, weight sign, weight size ---- */
    s[1] = 0.025f;   /* z = 2.5 */
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 1, "z=2.5 -> action");
    CHECK(na == 1, "one active weight");
    CHECK(NEAR(w[1], -0.5f, 1e-5f), "high z -> negative weight -0.5: %f", w[1]);
    CHECK(NEAR(g, 0.5f, 1e-5f), "gain = max weight 0.5: %f", g);
    CHECK(j3_homeostat_active_flags(&hs) == 1, "active flag set");
    CHECK(w[0] == 0.0f && w[2] == 0.0f && w[3] == 0.0f, "other states untouched");

    /* hysteresis zone: z between restore and band -> no push, still flagged */
    s[1] = 0.015f;   /* z = 1.5 */
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 0 && g == 0.0f, "hysteresis zone: no push");
    CHECK(w[1] == 0.0f && na == 0, "hysteresis zone: weight 0");
    CHECK(j3_homeostat_active_flags(&hs) == 1, "still flagged active in hysteresis zone");

    /* drops to |z| <= restore -> deactivates */
    s[1] = 0.005f;   /* z = 0.5 */
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 0, "z=0.5 -> no action");
    CHECK(j3_homeostat_active_flags(&hs) == 0, "deactivated at restore_k");

    /* re-activate from below */
    s[1] = -0.025f;  /* z = -2.5 -> low: push up */
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 1 && na == 1, "low z -> action");
    CHECK(NEAR(w[1], 0.5f, 1e-5f), "low z -> positive weight 0.5: %f", w[1]);
    CHECK(NEAR(g, 0.5f, 1e-5f), "low z gain 0.5");
    s[1] = 0.0f;
    j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(j3_homeostat_active_flags(&hs) == 0, "back to 0 -> inactive");

    /* ---- 4. spike: immediate activation + hold, saturated weight ---- */
    j3_homeostat_init(&hs, &c);
    s[1] = 0.035f;   /* z = 3.5 -> spike */
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 1 && na == 1, "spike -> action");
    CHECK(NEAR(w[1], -1.0f, 1e-5f), "spike weight saturated to -1: %f", w[1]);
    CHECK(NEAR(g, 1.0f, 1e-5f), "spike gain = 1: %f", g);
    CHECK(hs.hold[1] == 8, "spike sets hold 8: %d", hs.hold[1]);
    /* z drops to 0 immediately; hold keeps it active for 8 more ticks */
    s[1] = 0.0f;
    for (int k = 0; k < 8; ++k) {
        rc = j3_homeostat_step(&hs, s, w, &g, &na);
        CHECK(rc == 0, "hold tick %d: no push (inside band)", k);
        CHECK(j3_homeostat_active_flags(&hs) == (k == 7 ? 0 : 1),
              "hold tick %d: active flag %d", k, j3_homeostat_active_flags(&hs));
    }
    /* after hold expired, a normal band crossing still activates */
    s[1] = 0.022f;   /* z = 2.2 */
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 1 && NEAR(w[1], -0.2f, 1e-5f), "after hold: z=2.2 -> w=-0.2: %f", w[1]);
    CHECK(NEAR(g, 0.2f, 1e-5f), "after hold: gain 0.2");

    /* weight clipping (huge z) */
    s[1] = 0.20f;   /* z = 20 */
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 1 && NEAR(w[1], -1.0f, 1e-5f) && NEAR(g, 1.0f, 1e-5f),
          "huge z clipped to 1: w=%f g=%f", w[1], g);

    /* ---- 5. multiple active states + max_active cap ---- */
    j3_homeostat_cfg_t c2 = make_cfg(1.0f);
    c2.max_active = 2;
    j3_homeostat_init(&hs, &c2);
    float s2[4] = { 0.022f, 0.025f, 0.028f, 0.021f };  /* z .2 .5 .8 .1 => weights .2 .5 .8 .1 */
    rc = j3_homeostat_step(&hs, s2, w, &g, &na);
    CHECK(rc == 1, "4 active -> action");
    CHECK(na == 2, "capped to max_active 2: %d", na);
    CHECK(NEAR(w[0], 0.0f, 1e-5f), "smallest weight dropped (calm)");
    CHECK(NEAR(w[3], 0.0f, 1e-5f), "smallest weight dropped (tired)");
    CHECK(NEAR(w[1], -0.5f, 1e-5f), "upset kept w -0.5");
    CHECK(NEAR(w[2], -0.8f, 1e-5f), "focused kept w -0.8");
    CHECK(NEAR(g, 0.8f, 1e-5f), "gain = max kept weight 0.8");

    /* ---- 6. EMA smoothing: first observation seeds ema exactly ---- */
    j3_homeostat_cfg_t c3 = make_cfg(0.10f);
    j3_homeostat_init(&hs, &c3);
    float a[4] = { 0.01f, 0.0f, 0.0f, 0.0f };
    j3_homeostat_step(&hs, a, w, &g, &na);
    CHECK(NEAR(hs.ema[0], 0.01f, 1e-6f), "first observation seeds ema: %f", hs.ema[0]);
    float b[4] = { 0.03f, 0.0f, 0.0f, 0.0f };
    rc = j3_homeostat_step(&hs, b, w, &g, &na);
    CHECK(NEAR(hs.ema[0], 0.012f, 1e-6f), "ema step beta 0.1: %f", hs.ema[0]);
    /* a one-tick jump does not trigger the band: z after one step = 1.2 (inside) */
    CHECK(rc == 0, "small ema step inside band");
    /* ramping to z>2 takes several ticks (asymptote z = 3) */
    for (int k = 0; k < 6; ++k) rc = j3_homeostat_step(&hs, b, w, &g, &na);
    CHECK(hs.ema[0] > 0.020f, "ema rises over ticks: %f", hs.ema[0]);
    CHECK(rc == 1, "sustained high input eventually triggers: ema %f", hs.ema[0]);

    /* ---- 7. disabled / empty ---- */
    j3_homeostat_cfg_t c4 = make_cfg(1.0f);
    c4.enabled = 0;
    j3_homeostat_init(&hs, &c4);
    float big[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
    rc = j3_homeostat_step(&hs, big, w, &g, &na);
    CHECK(rc == 0 && g == 0.0f && na == 0, "disabled -> never acts");
    j3_homeostat_cfg_t c5 = make_cfg(1.0f);
    c5.n_states = 0;
    j3_homeostat_init(&hs, &c5);
    rc = j3_homeostat_step(&hs, big, NULL, NULL, NULL);
    CHECK(rc == 0, "zero states -> no action");
    /* NULL outputs are tolerated */
    j3_homeostat_init(&hs, &c);
    rc = j3_homeostat_step(&hs, s2, NULL, NULL, NULL);
    CHECK(rc == 1, "NULL outputs tolerated");

    /* ---- 8. reset ---- */
    j3_homeostat_init(&hs, &c);
    s[1] = 0.025f;
    j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(j3_homeostat_active_flags(&hs) == 1 && hs.tick == 1, "pre-reset state");
    j3_homeostat_reset(&hs);
    CHECK(hs.tick == 0 && hs.have_ema == 0, "reset tick/ema");
    CHECK(j3_homeostat_active_flags(&hs) == 0, "reset active flags");
    CHECK(hs.ema[1] == 0.0f && hs.z[1] == 0.0f, "reset ema/z");
    s[1] = 0.0f;
    rc = j3_homeostat_step(&hs, s, w, &g, &na);
    CHECK(rc == 0, "after reset, zero input -> no action");

    /* ---- 9. std floor: std=0 cannot divide by zero ---- */
    j3_homeostat_cfg_t c6 = make_cfg(1.0f);
    c6.std[1] = 0.0f;
    j3_homeostat_init(&hs, &c6);
    float sx[4] = { 0.0f, 0.01f, 0.0f, 0.0f };
    rc = j3_homeostat_step(&hs, sx, w, &g, &na);
    CHECK(isfinite(hs.z[1]) && hs.z[1] > 50.0f, "std floor gives large finite z: %f", hs.z[1]);
    CHECK(rc == 1 && NEAR(w[1], -1.0f, 1e-5f), "std floor: spike weight -1");
    CHECK(isfinite(g) && g <= 1.0f, "gain finite <=1");

    /* ---- 9b. slow-drift layer (long-term drift) ---- */
    {
        j3_homeostat_cfg_t c7 = make_cfg(1.0f);
        c7.band_k = 3.5f; c7.spike_k = 4.5f; c7.restore_k = 1.0f;
        c7.slow_beta = 0.25f; c7.drift_k = 2.5f; c7.drift_restore_k = 1.0f; c7.drift_warm = 4;
        j3_homeostat_init(&hs, &c7);

        /* z = 2.0 steady: inside fast band (3.5) and below drift band (2.5) -> nothing */
        float sd[4] = { 0.0f, 0.020f, 0.0f, 0.0f };
        for (int k = 0; k < 6; ++k) {
            rc = j3_homeostat_step(&hs, sd, w, &g, &na);
            CHECK(rc == 0, "drift: z=2.0 steady no action (tick %d)", k);
        }
        CHECK(NEAR(hs.zs[1], 2.0f, 1e-4f), "slow z tracks steady input: %f", hs.zs[1]);
        CHECK(hs.dact[1] == 0, "drift flag off at z_slow 2.0");

        /* now z = 2.8 steady: fast band still inactive, slow z climbs past 2.5 -> drift fires */
        sd[1] = 0.028f;
        int drifted_at = -1;
        for (int k = 0; k < 12 && drifted_at < 0; ++k) {
            rc = j3_homeostat_step(&hs, sd, w, &g, &na);
            if (rc == 1) drifted_at = k;
        }
        CHECK(drifted_at >= 0, "slow drift fires when z_slow crosses drift_k");
        CHECK(drifted_at > 0, "drift does not fire instantly (slow EMA needs ticks): %d", drifted_at);
        CHECK(na == 1 && w[1] < 0.0f, "drift weight negative (pull down): %f na=%d", w[1], na);
        {
            float expect = (fabsf(hs.zs[1]) - c7.drift_k) / (c7.spike_k - c7.drift_k);
            if (expect > 1.0f) expect = 1.0f;
            CHECK(w[1] > -1.0001f && w[1] < 0.0f, "drift weight in (-1,0): %f", w[1]);
            CHECK(fabsf(-w[1] - expect) < 0.08f, "drift weight ~ clipped excess: w=%f exp=%f", w[1], expect);
            CHECK(g > 0.0f && g <= 1.0f, "drift gain in (0,1]: %f", g);
        }
        CHECK(hs.dact[1] == 1, "drift hysteresis flag on");

        /* drop back to z = 0.5: drift stays on until z_slow <= drift_restore_k (1.0) */
        sd[1] = 0.005f;
        int hyst_ticks = 0, seen_off = 0;
        for (int k = 0; k < 60; ++k) {
            rc = j3_homeostat_step(&hs, sd, w, &g, &na);
            if (!seen_off && hs.dact[1] == 1 && rc == 0) hyst_ticks++;
            if (rc == 0 && hs.dact[1] == 0) { seen_off = 1; break; }
        }
        CHECK(seen_off == 1, "drift deactivates once z_slow <= drift_restore_k");
        CHECK(hyst_ticks > 0, "drift hysteresis flag held in restore..drift_k zone (%d ticks)", hyst_ticks);
    }
    {
        /* drift detector must not arm before drift_warm (start-up transient guard) */
        j3_homeostat_cfg_t c8 = make_cfg(1.0f);
        c8.band_k = 3.5f; c8.spike_k = 4.5f;
        c8.slow_beta = 0.25f; c8.drift_k = 2.5f; c8.drift_restore_k = 1.0f; c8.drift_warm = 64;
        j3_homeostat_init(&hs, &c8);
        float sd[4] = { 0.0f, 0.027f, 0.0f, 0.0f };   /* z=2.7: would be drift if armed */
        for (int k = 0; k < 20; ++k) {
            rc = j3_homeostat_step(&hs, sd, w, &g, &na);
            CHECK(rc == 0, "drift unarmed before drift_warm: tick %d", k);
        }
        CHECK(NEAR(hs.zs[1], 2.7f, 1e-3f), "slow z high but unarmed: %f", hs.zs[1]);
        CHECK(hs.dact[1] == 0, "dact stays 0 while unarmed");
        /* after drift_warm the same input activates the drift path */
        int fired = 0;
        for (int k = 0; k < 100 && !fired; ++k) {
            rc = j3_homeostat_step(&hs, sd, w, &g, &na);
            if (rc == 1) fired = 1;
        }
        CHECK(fired == 1, "drift fires after drift_warm reached (tick %ld)", hs.tick);
    }
    {
        /* slow-drift sign: a low state (drive falling) is pushed UP */
        j3_homeostat_cfg_t c9 = make_cfg(1.0f);
        c9.band_k = 3.5f; c9.spike_k = 4.5f;
        c9.slow_beta = 0.25f; c9.drift_k = 2.5f; c9.drift_restore_k = 1.0f; c9.drift_warm = 2;
        j3_homeostat_init(&hs, &c9);
        float sd[4] = { 0.0f, 0.0f, -0.028f, 0.0f };  /* focused z=-2.8 drift */
        int got = 0;
        float gotw = 0.0f;
        for (int k = 0; k < 20 && !got; ++k) {
            rc = j3_homeostat_step(&hs, sd, w, &g, &na);
            if (rc == 1) { got = 1; gotw = w[2]; }
        }
        CHECK(got == 1 && gotw > 0.0f, "low drift -> positive weight (push up): %f", gotw);
        CHECK(na == 1, "only the drifting state active: %d", na);
    }
    {
        /* cfg_load reads the drift keys from control */
        const char * tdir2 = tmp_dir();
        char dir2[256], err2[256];
        snprintf(dir2, sizeof(dir2), "%s/j3hsdXXXXXX", tdir2);
        if (!mkdtemp(dir2)) { fprintf(stderr, "mkdtemp drift failed\n"); return 2; }
        const char * dctrl =
            "{\"calibration\":{\"mean\":{\"calm\":0,\"upset\":0,\"focused\":0,\"tired\":0},"
            "\"std\":{\"calm\":1,\"upset\":1,\"focused\":1,\"tired\":1}},"
            "\"control\":{\"slow_beta\":0.02,\"drift_k\":2.0,\"drift_restore_k\":0.8,\"drift_warm\":32}}";
        char p2[320];
        snprintf(p2, sizeof(p2), "%s/drift.json", dir2);
        FILE * ff = fopen(p2, "wb"); fwrite(dctrl, 1, strlen(dctrl), ff); fclose(ff);
        j3_homeostat_cfg_t lc2;
        int lr2 = j3_homeostat_cfg_load(&lc2, p2, 4, kNames, err2, sizeof(err2));
        CHECK(lr2 == 0, "cfg_load drift control: %s", err2);
        CHECK(NEAR(lc2.slow_beta, 0.02f, 1e-6f), "loaded slow_beta: %f", lc2.slow_beta);
        CHECK(NEAR(lc2.drift_k, 2.0f, 1e-6f), "loaded drift_k: %f", lc2.drift_k);
        CHECK(NEAR(lc2.drift_restore_k, 0.8f, 1e-6f), "loaded drift_restore_k: %f", lc2.drift_restore_k);
        CHECK(lc2.drift_warm == 32, "loaded drift_warm: %d", lc2.drift_warm);
        /* bad drift values clamped */
        const char * bdctrl =
            "{\"calibration\":{\"mean\":{\"calm\":0,\"upset\":0,\"focused\":0,\"tired\":0},"
            "\"std\":{\"calm\":1,\"upset\":1,\"focused\":1,\"tired\":1}},"
            "\"control\":{\"slow_beta\":0,\"drift_k\":-3,\"drift_restore_k\":99,\"drift_warm\":-4}}";
        FILE * fg = fopen(p2, "wb"); fwrite(bdctrl, 1, strlen(bdctrl), fg); fclose(fg);
        lr2 = j3_homeostat_cfg_load(&lc2, p2, 4, kNames, err2, sizeof(err2));
        CHECK(lr2 == 0, "cfg_load bad drift control loads: %s", err2);
        CHECK(lc2.slow_beta > 0.0005f && lc2.slow_beta <= 0.2f, "clamped slow_beta: %f", lc2.slow_beta);
        CHECK(lc2.drift_k >= 0.1f - 1e-6f, "clamped drift_k: %f", lc2.drift_k);
        CHECK(lc2.drift_restore_k >= 0.0f && lc2.drift_restore_k < lc2.drift_k, "clamped drift_restore_k: %f", lc2.drift_restore_k);
        CHECK(lc2.drift_warm == 0, "clamped drift_warm: %d", lc2.drift_warm);
        char cmd2[320];
        snprintf(cmd2, sizeof(cmd2), "rm -rf '%s'", dir2);
        if (system(cmd2) != 0) fprintf(stderr, "warning: drift cleanup failed\n");
    }

    /* ---- 10. cfg_load from JSON ---- */
    const char * tdir = tmp_dir();
    char dir[256];
    snprintf(dir, sizeof(dir), "%s/j3hsXXXXXX", tdir);
    if (!mkdtemp(dir)) {
        fprintf(stderr, "mkdtemp failed in %s\n", tdir);
        return 2;
    }
    char path[320];
    snprintf(path, sizeof(path), "%s/homeostat.json", dir);

    const char * good =
        "{\"version\":1,\"basis\":\"centered07\","
        "\"calibration\":{\"mean\":{\"calm\":0.001,\"upset\":-0.002,\"focused\":0.003,\"tired\":0.0},"
        "\"std\":{\"calm\":0.01,\"upset\":0.02,\"focused\":0.03,\"tired\":0.04}},"
        "\"control\":{\"band_k\":1.5,\"spike_k\":4.0,\"restore_k\":0.5,\"ema_beta\":0.2,"
        "\"amp_max\":0.04,\"spike_hold\":5,\"update_every\":2,\"max_active\":3}}";
    FILE * f = fopen(path, "wb");
    fwrite(good, 1, strlen(good), f);
    fclose(f);

    j3_homeostat_cfg_t lc;
    char err[256];
    int lr = j3_homeostat_cfg_load(&lc, path, 4, kNames, err, sizeof(err));
    CHECK(lr == 0, "cfg_load good json: %s", err);
    CHECK(lc.n_states == 4, "cfg_load n_states");
    CHECK(strcmp(lc.names[0], "calm") == 0 && strcmp(lc.names[3], "tired") == 0, "cfg_load names");
    CHECK(NEAR(lc.mean[0], 0.001f, 1e-6f), "mean calm: %f", lc.mean[0]);
    CHECK(NEAR(lc.mean[1], -0.002f, 1e-6f), "mean upset: %f", lc.mean[1]);
    CHECK(NEAR(lc.std[2], 0.03f, 1e-6f), "std focused: %f", lc.std[2]);
    CHECK(NEAR(lc.band_k, 1.5f, 1e-6f) && NEAR(lc.spike_k, 4.0f, 1e-6f), "control band/spike");
    CHECK(NEAR(lc.restore_k, 0.5f, 1e-6f) && NEAR(lc.ema_beta, 0.2f, 1e-6f), "control restore/ema");
    CHECK(NEAR(lc.amp_max, 0.04f, 1e-6f) && lc.spike_hold == 5, "control amp/hold");
    CHECK(lc.update_every == 2 && lc.max_active == 3, "control update/max");
    CHECK(lc.enabled == 1, "cfg_load enabled default");

    /* control block omitted -> defaults kept */
    const char * no_ctrl =
        "{\"calibration\":{\"mean\":{\"calm\":0,\"upset\":0,\"focused\":0,\"tired\":0},"
        "\"std\":{\"calm\":1,\"upset\":1,\"focused\":1,\"tired\":1}}}";
    f = fopen(path, "wb"); fwrite(no_ctrl, 1, strlen(no_ctrl), f); fclose(f);
    lr = j3_homeostat_cfg_load(&lc, path, 4, kNames, err, sizeof(err));
    CHECK(lr == 0, "cfg_load no control: %s", err);
    CHECK(NEAR(lc.band_k, 2.0f, 1e-6f) && lc.spike_hold == 8 && lc.max_active == 4,
          "defaults kept when control missing (max_active clamped to n_states)");
    CHECK(NEAR(lc.std[0], 1.0f, 1e-6f) && NEAR(lc.mean[3], 0.0f, 1e-6f), "no-control calibration");

    /* missing state -> error */
    const char * missing =
        "{\"calibration\":{\"mean\":{\"calm\":0,\"upset\":0,\"focused\":0},"
        "\"std\":{\"calm\":1,\"upset\":1,\"focused\":1,\"tired\":1}}}";
    f = fopen(path, "wb"); fwrite(missing, 1, strlen(missing), f); fclose(f);
    lr = j3_homeostat_cfg_load(&lc, path, 4, kNames, err, sizeof(err));
    CHECK(lr != 0, "cfg_load missing mean -> error");
    CHECK(strstr(err, "tired") != NULL, "error mentions the missing state: %s", err);

    /* bad JSON -> error */
    f = fopen(path, "wb"); fwrite("{oops", 1, strlen("{oops"), f); fclose(f);
    lr = j3_homeostat_cfg_load(&lc, path, 4, kNames, err, sizeof(err));
    CHECK(lr != 0, "cfg_load bad json -> error");

    /* missing file -> error */
    lr = j3_homeostat_cfg_load(&lc, "/nonexistent/x.json", 4, kNames, err, sizeof(err));
    CHECK(lr != 0, "cfg_load missing file -> error");

    /* negative std -> error */
    const char * negstd =
        "{\"calibration\":{\"mean\":{\"calm\":0,\"upset\":0,\"focused\":0,\"tired\":0},"
        "\"std\":{\"calm\":1,\"upset\":-1,\"focused\":1,\"tired\":1}}}";
    f = fopen(path, "wb"); fwrite(negstd, 1, strlen(negstd), f); fclose(f);
    lr = j3_homeostat_cfg_load(&lc, path, 4, kNames, err, sizeof(err));
    CHECK(lr != 0, "cfg_load negative std -> error");

    /* bad control values get clamped to a safe loop */
    const char * badctrl =
        "{\"calibration\":{\"mean\":{\"calm\":0,\"upset\":0,\"focused\":0,\"tired\":0},"
        "\"std\":{\"calm\":1,\"upset\":1,\"focused\":1,\"tired\":1}},"
        "\"control\":{\"band_k\":0,\"spike_k\":0,\"ema_beta\":5,\"amp_max\":9,\"max_active\":0,\"restore_k\":99}}";
    f = fopen(path, "wb"); fwrite(badctrl, 1, strlen(badctrl), f); fclose(f);
    lr = j3_homeostat_cfg_load(&lc, path, 4, kNames, err, sizeof(err));
    CHECK(lr == 0, "cfg_load bad control still loads: %s", err);
    CHECK(lc.band_k >= 0.1f && lc.spike_k > lc.band_k, "clamped band/spike (%f/%f)", lc.band_k, lc.spike_k);
    CHECK(lc.restore_k < lc.band_k && lc.restore_k >= 0.0f, "clamped restore (%f)", lc.restore_k);
    CHECK(lc.ema_beta > 0.001f && lc.ema_beta <= 1.0f, "clamped ema_beta (%f)", lc.ema_beta);
    CHECK(lc.amp_max >= 0.0f && lc.amp_max <= 0.25f, "clamped amp_max (%f)", lc.amp_max);
    CHECK(lc.max_active >= 1 && lc.max_active <= 4, "clamped max_active (%d)", lc.max_active);

    /* loaded cfg works in the loop: mean 0.003 focused -> 0.003+0.03*2.5 = 0.078 gives z=2.5 */
    lc.max_active = 8;
    f = fopen(path, "wb"); fwrite(good, 1, strlen(good), f); fclose(f);
    j3_homeostat_cfg_load(&lc, path, 4, kNames, err, sizeof(err));
    j3_homeostat_t hs2;
    j3_homeostat_init(&hs2, &lc);
    float sc[4] = { 0.001f, -0.002f, 0.003f + 0.03f * 2.5f, 0.0f };
    rc = j3_homeostat_step(&hs2, sc, w, &g, &na);
    CHECK(rc == 1 && na == 1 && NEAR(w[2], -0.4f, 1e-4f), "loaded-cfg step: w2=%f na=%d", w[2], na);

    char cmd[320];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    if (system(cmd) != 0) fprintf(stderr, "warning: cleanup failed\n");

    printf("test_homeostat: %d checks, %d failures\n", g_checks, g_fail);
    if (g_fail == 0) printf("ALL HOMEOSTAT TESTS PASSED\n");
    return g_fail == 0 ? 0 : 1;
}
