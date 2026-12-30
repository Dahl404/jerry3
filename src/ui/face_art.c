/* Jerry-3 UI — realistic face-art provider. See face_art.h. */
#include "face_art.h"
#include "ui.h"
#include "theme.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <limits.h>
#include <math.h>

#define MAX_FACES 40 /* realistic set + rubber LOD set */
typedef struct {
    char name[32];
    int rows, cols;
    char *cells;          /* rows*cols chars */
    unsigned char *rgb;   /* rows*cols*3 */
    float *ink15;         /* rows*cols ink^1.5, built at load (no pow
                             per source cell in compute_field) */
    double *sat;          /* (rows+1)*(cols+1) summed-area table of ink15 */
    ui_face_image_t img;
    bool tried;
} face_t;
typedef struct { face_t faces[MAX_FACES]; int n; } cache_t;

static const char *map_expr(const char *e) {
    if (!e || !*e) return "neutral";
    struct { const char *in, *out; } m[] = {
        {"happy","happy"},{"excited","happy"},{"pleased","happy"},
        {"content","happy"},{"hopeful","happy"},{"proud","happy"},
        {"relieved","happy"},{"eureka","happy"},{"speaking","happy"},
        {"grateful","grateful"},
        {"amused","amused"},
        {"grumpy","grumpy"},{"bored","grumpy"},{"embarrassed","grumpy"},
        {"apologetic","sad"},{"sad","sad"},{"bummed","sad"},{"disappointed","sad"},
        {"thinking","thinking"},
        {"focused","focused"},
        {"curious","curious"},
        {"confused","thinking"},{"questioning","thinking"},
        {"pensive","pensive"},
        {"scheming","scheming"},{"working","working"},{"running","working"},
        {"training","working"},{"error","error"},{"surprised","error"},
        {"sleeping","sleeping"},{"listening","listening"},{"wink","wink"},
        {"blink","blink"},{"calm","neutral"},{"neutral","neutral"},
    };
    for (size_t i = 0; i < sizeof(m)/sizeof(m[0]); i++)
        if (strcmp(e, m[i].in) == 0) return m[i].out;
    return "neutral";
}

static void resolve_dir(ui_face_art_t *a) {
    if (a->dir[0]) return;
    const char *env = getenv("JERRY3_FACES_DIR");
    if (env && *env) { snprintf(a->dir, sizeof(a->dir), "%s", env); return; }
    char exe[PATH_MAX]; ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe)-1);
    if (n > 0) {
        exe[n] = 0; char *slash = strrchr(exe, '/');
        if (slash) { *slash = 0;
            snprintf(a->dir, sizeof(a->dir), "%s/assets/faces", exe);
            char probe[1200]; snprintf(probe, sizeof(probe), "%s/neutral.json", a->dir);
            if (access(probe, R_OK) == 0) return;
        }
    }
    snprintf(a->dir, sizeof(a->dir), "assets/faces");
}

/* Minimal parser for our own JSON: extract quoted strings in order.
   lines first (rows of 0/1/space), then colors (6-hex). */
static face_t *load_face(ui_face_art_t *a, const char *name) {
    if (!a->cache) a->cache = calloc(1, sizeof(cache_t));
    cache_t *c = a->cache; if (!c) return NULL;
    for (int i = 0; i < c->n; i++)
        if (strcmp(c->faces[i].name, name) == 0)
            return c->faces[i].cells ? &c->faces[i] : NULL;
    if (c->n >= MAX_FACES) return NULL;
    face_t *f = &c->faces[c->n++];
    snprintf(f->name, sizeof(f->name), "%s", name); f->tried = true;
    resolve_dir(a);
    char path[1200]; snprintf(path, sizeof(path), "%s/%s.json", a->dir, name);
    FILE *fp = fopen(path, "rb"); if (!fp) return NULL;
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 16*1024*1024) { fclose(fp); return NULL; }
    char *buf = malloc(sz + 1);
    if (!buf || fread(buf, 1, sz, fp) != (size_t)sz) { free(buf); fclose(fp); return NULL; }
    fclose(fp); buf[sz] = 0;
    /* collect strings */
    int cap = 16384, ns = 0; char **strs = malloc(cap * sizeof(char*));
    for (char *p = buf; *p; p++) {
        if (*p != '"') continue;
        char *s = ++p; while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; p++; }
        if (!*p) break;
        if (ns < cap) strs[ns++] = strndup(s, p - s);
    }
    free(buf);
    /* find first long 0/1 row */
    int first = -1, cols = 0;
    for (int i = 0; i < ns; i++) {
        size_t l = strlen(strs[i]);
        if (l >= 40 && (strs[i][0] == '0' || strs[i][0] == '1')) { first = i; cols = (int)l; break; }
    }
    if (first < 0) goto fail;
    int rows = 0;
    while (first + rows < ns && (int)strlen(strs[first+rows]) == cols &&
           (strs[first+rows][0] == '0' || strs[first+rows][0] == '1' || strs[first+rows][0] == ' '))
        rows++;
    if (rows < 4) goto fail;
    f->rows = rows; f->cols = cols;
    f->cells = malloc((size_t)rows * cols);
    f->rgb = malloc((size_t)rows * cols * 3);
    f->ink15 = malloc((size_t)rows * cols * sizeof(float));
    f->sat = calloc((size_t)(rows + 1) * (cols + 1), sizeof(double));
    if (!f->cells || !f->rgb || !f->ink15 || !f->sat) goto fail;
    for (int y = 0; y < rows; y++) memcpy(f->cells + (size_t)y*cols, strs[first+y], cols);
    int ci = first + rows;
    for (int i = 0; i < rows * cols; i++) {
        unsigned v = 0xFFFFFF;
        if (ci + i < ns && strlen(strs[ci+i]) == 6) v = strtoul(strs[ci+i], NULL, 16);
        f->rgb[i*3] = (v >> 16) & 255; f->rgb[i*3+1] = (v >> 8) & 255; f->rgb[i*3+2] = v & 255;
        double lum = 0.299*f->rgb[i*3] + 0.587*f->rgb[i*3+1] + 0.114*f->rgb[i*3+2];
        double ink = (255.0 - lum) / 255.0;
        if (strncmp(name, "talk_", 5) == 0 || strncmp(name, "rubber_talk_", 12) == 0) {
            /* Talking mouths are graphite-shaded lips: at panel size the
               faint wash over the whole lip oval passes the particle
               threshold everywhere, so all four frames rendered as the
               same solid oval differing only in brightness -- no lip
               seam, teeth band, or mouth cavity ever read. Contrast-
               normalize talk frames only (expressions/eyes untouched):
               push wash below ~0.07 ink to paper, compress midtones,
               slight gain so closed is not paler than the expression
               mouth it replaces. Seam/cavity (ink ~1) stay saturated,
               teeth/wash clear, and the frames differ in SHAPE. */
            ink = (ink - 0.07) / 0.86;
            if (ink < 0) ink = 0;
            if (ink > 1) ink = 1;
            ink = 1.10 * pow(ink, 1.25);
            if (ink > 1) ink = 1;
        }
        f->ink15[i] = (float)pow(ink, 1.5);
    }
    for (int yy = 0; yy < rows; yy++) {
        double rowsum = 0;
        for (int xx = 0; xx < cols; xx++) {
            rowsum += f->ink15[yy * cols + xx];
            f->sat[(yy + 1) * (cols + 1) + xx + 1] =
                f->sat[yy * (cols + 1) + xx + 1] + rowsum;
        }
    }
    f->img.rows = rows; f->img.cols = cols;
    for (int i = 0; i < ns; i++) free(strs[i]);
    free(strs);
    return f;
fail:
    for (int i = 0; i < ns; i++) free(strs[i]);
    free(strs); free(f->cells); free(f->rgb); free(f->ink15); free(f->sat);
    f->cells = NULL; f->rgb = NULL; f->ink15 = NULL; f->sat = NULL;
    return NULL;
}

static const ui_face_image_t *face_get(const char *role, const char *emotion, void *ud) {
    (void)role;
    ui_face_art_t *a = ud;
    /* Blink is not an expression: always resolve the current expression so
       its mouth survives; draw_image composites blink eyes over it. */
    face_t *f = load_face(a, map_expr(emotion));
    if (!f) f = load_face(a, "neutral");
    if (f) { /* warm rubber-hose LOD counterpart for draw */
        char rn[40]; snprintf(rn, sizeof(rn), "rubber_%s", f->name);
        (void)load_face(a, rn);
    }
    if (a->blink) { (void)load_face(a, "blink"); (void)load_face(a, "rubber_blink"); }
    if (a->talking) { /* warm real talking-mouth frames for draw */
        static const char *tn[] = {"talk_closed","talk_slight","talk_open","talk_wide",
                                   "talkn_closed","talkn_slight","talkn_open","talkn_wide"};
        for (int i = 0; i < 8; i++) {
            (void)load_face(a, tn[i]);
            char rn[48]; snprintf(rn, sizeof(rn), "rubber_%s", tn[i]);
            (void)load_face(a, rn);
        }
    }
    return f ? &f->img : NULL;
}

/* Canonical art is ink-on-white (dark graphite on paper). Renderer works in
   ink amount (0=paper,1=black ink): downscale averages ink^1.5 so dark
   features survive box reduction, paper cells are skipped (no glyph noise),
   dark theme maps ink->teal-graphite brightness with gamma, light theme
   maps ink->graphite grey. Never invert RGB directly: that blows midtones. */
/* ink->attr is a 256-entry LUT per theme built from the exact formula
   (was: pow() + divisions per particle per frame). */
static attr_t ink_lut[2][256];
static bool ink_lut_built[2];
/* Pair allocation (must stay disjoint, 256-pair terminals):
   theme 1..31, face dark ramp 32..63, face light ramp 64..95,
   room3d palette 96..239. The old face LUT used pair==colour
   (16..255) and room3d init_palette() overwrote 60..251 every
   frame -- eyes rendered in room skin/wood/book colours. */
#define FACE_PAIR_DARK 32
#define FACE_PAIR_LIGHT 64
#define FACE_RAMP_STEPS 32
static const attr_t *ink_attr_lut(bool dark) {
    int d = dark ? 1 : 0;
    if (!ink_lut_built[d]) {
        int base = dark ? FACE_PAIR_DARK : FACE_PAIR_LIGHT;
        for (int step = 0; step < FACE_RAMP_STEPS; step++) {
            double v = step / (double)(FACE_RAMP_STEPS - 1);
            int col;
            if (dark) {
                /* ORIGINAL face palette, unchanged: v is pow(ink,0.8)
                   via the step mapping below, RGB exactly as the
                   pre-room face code. Only the pair numbers moved
                   (disjoint from room) so room init_palette cannot
                   overwrite them -- colours themselves are original. */
                int r = (int)(40 + 180*v), g = (int)(70 + 185*v), b = (int)(75 + 180*v);
                int ri = (r * 5 + 127) / 255, gi = (g * 5 + 127) / 255, bi = (b * 5 + 127) / 255;
                col = 16 + 36*ri + 6*gi + bi;
            } else {
                col = 232 + (int)((1.0 - pow(v, 0.42)) * 23.0 + 0.5);
                if (col > 255) col = 255;
            }
            init_pair((short)(base + step), (short)col, -1);
        }
        for (int i = 0; i < 256; i++) {
            double ink = i / 255.0;
            int step = (int)lround(pow(ink, 0.8) * (FACE_RAMP_STEPS - 1));
            if (step < 0) step = 0;
            if (step >= FACE_RAMP_STEPS) step = FACE_RAMP_STEPS - 1;
            ink_lut[d][i] = COLOR_PAIR(base + step);
        }
        ink_lut_built[d] = true;
    }
    return ink_lut[d];
}

/* Sine via 2048-entry LUT + linear interpolation (error ~1e-6),
   argument in cycles. Replaces libm trig per particle per frame
   (drift + shimmer). Arguments are >= 0 (monotonic now_ms,
   non-negative phases/speeds), so truncation is floor. */
#define SIN_LUT_N 2048
static float sin_lut[SIN_LUT_N + 1];
static bool sin_lut_built;
static inline float sin_cycles(double cyc) {
    if (!sin_lut_built) {
        for (int i = 0; i <= SIN_LUT_N; i++)
            sin_lut[i] = (float)sin(i * (6.283185307179586 / SIN_LUT_N));
        sin_lut_built = true;
    }
    double pos = (cyc - (double)(long long)cyc) * SIN_LUT_N;
    int i = (int)pos;
    float fr = (float)(pos - i);
    float a = sin_lut[i];
    return a + (sin_lut[i + 1] - a) * fr;
}


/* Particle morph system. Particles PERSIST and MOVE across expression
   changes: on a (sustained) expression change each existing particle
   is matched to its NEAREST unmatched target cell (greedy by nearest
   distance, expanding-ring search over the target grid; dy weighted
   x2 for cell aspect) and travels there with smoothstep easing over
   ~0.6s. Nearest-neighbour matching preserves topology -- a particle
   only ever moves to a nearby cell, never streams across the face or
   flips sides (the old sorted top-to-bottom matching did both when
   ink distribution differed between expressions). Only the delta
   spawns (at its nearest matched neighbour, fade + travel in) or
   culls (farthest-from-any-target excess, fade out in place).
   Assembly-from-edges runs only on first load.
   MOVEMENT ORDER IS A RANDOM PERMUTATION, never scan order:
   particles are created/matched top-to-bottom (that is just storage),
   but who MOVES first is a shuffled rank assigned after matching,
   with start delays spread evenly over the stagger window by rank.
   The shuffle is seeded deterministically from the transition
   (from-expression -> to-expression / region / panel size), so the
   same transition always unfolds in the same scattered order --
   reproducible, and no top-to-bottom reveal wave. Resize/LOD
   rematches keep delay 0: dragging must track the terminal, not
   stagger behind it.
   PER-PARTICLE MORPH STATE: every particle carries its own start
   position, target, start time and duration. There is NO global
   morph clock. Blink / talking-mouth / glance rematches touch only
   their region's particles and set only those particles' clocks;
   every other particle keeps travelling (or sitting) on its own
   clock, untouched. (The old global morph_start/morph_dur was reset
   by region rematches that only updated region sx/sy, so all other
   particles recomputed position from stale starts against the new
   clock -- the whole face collapsed toward centre on every blink.)
   Expression must be sustained 400ms before morphing (error
   excepted): expression names flip constantly (status, emotion
   wobble) and morphing is travel, not repopulation. */
#define P_MAX_W 256
#define P_MAX_H 128
#define P_MAX (P_MAX_W * P_MAX_H)
typedef struct {
    float x, y;        /* current position (panel cells) */
    float sx, sy;      /* morph start position */
    float tx, ty;      /* target cell */
    float ink, tink;   /* current / target ink */
    float alpha, salpha, talpha; /* current / morph-start / target */
    float phx, phsh;   /* drift/shimmer phase, cycles */
    float spx;         /* drift speed, cycles/sec */
    float diffusion;
    float loc_a, loc_b;/* local = prog*loc_a + loc_b
                          (= (prog-delay)/(1-delay), no division) */
    double mstart, mdur; /* THIS particle's morph clock (ms) */
    float minv;        /* 1/mdur, precomputed at rematch */
    int cell;          /* target cell index ty*dw+tx, -1 if culling */
    unsigned char glyph; /* '0'/'1' from target parity */
    bool culling;
} particle_t;
typedef struct {
    particle_t p[P_MAX];
    int n;
    char cur[32];      /* expression particles currently form */
    char pending[32];  /* candidate expression awaiting sustain */
    double pending_since;
    int dw, dh;
    int glance_dx, glance_dy;
    int talk_frame;    /* -1 not talking */
    bool blink_on;
    float lod_blend;   /* 0 realistic, 1 rubber-hose; -1 uninit */
    double last_now;
    unsigned rng;
    bool init;
    bool settled;      /* every morph done + ink converged: skip sim */
} particles_t;
static float prand(particles_t *ps) {
    unsigned x = ps->rng ? ps->rng : 2463534242u;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5; ps->rng = x;
    return (x >> 8) / 16777216.0f;
}
static void particle_style(particles_t *ps, particle_t *q) {
    q->phx = prand(ps); (void)prand(ps); q->phsh = prand(ps);
    float speed = 0.6f + prand(ps) * 1.2f;
    q->spx = speed * 0.15915494f;          /* /2pi: cycles/sec */
    /* no drift-y phase/speed: amp = diffusion*0.3 <= 0.42 < 0.5, so
       lround() of it was identically 0. Rng draw kept for stability. */
    q->diffusion = 0.6f + prand(ps) * 0.8f;
}
/* Set a particle's morph clock + delay easing coefficients. */
static void particle_morph(particle_t *q, double now, double dur, float delay) {
    q->mstart = now; q->mdur = dur;
    q->minv = dur > 0 ? (float)(1.0 / dur) : 0;
    float inv = 1.0f / (1.0f - delay);
    q->loc_a = inv; q->loc_b = -delay * inv;
}
/* Deterministic seed for a transition's movement order (FNV-1a over
   from/to names + region + panel size). Same transition at the same
   size shuffles identically every time; a different expression pair
   scatters differently. JERRY3_FACE_ORDER_SEED perturbs it (debug /
   screenshots). Local xorshift only -- ps->rng (particle style) is
   untouched, so drift/shimmer do not reshuffle with order. */
static unsigned order_seed(const char *from, const char *to,
                           int region, int dw, int dh) {
    unsigned h = 2166136261u;
    for (const char *s = from; s && *s; s++) { h ^= (unsigned char)*s; h *= 16777619u; }
    h ^= 0x9e3779b9u; h *= 16777619u;
    for (const char *s = to; s && *s; s++) { h ^= (unsigned char)*s; h *= 16777619u; }
    h ^= (unsigned)(region + 1) * 2654435761u;
    h ^= (unsigned)dw * 40503u ^ (unsigned)dh * 65599u;
    const char *e = getenv("JERRY3_FACE_ORDER_SEED");
    if (e && *e) h ^= (unsigned)strtoul(e, NULL, 0) * 2246822519u;
    return h ? h : 2463534242u;
}
/* Assign start delays by shuffled rank: idx[] is the set of particles
   that actually move/fade in this morph (stayers keep delay 0 and do
   not consume ranks). Fisher-Yates with the transition seed, then
   delay = delay_frac * rank/(n-1), so starts are spread evenly over
   the stagger window in random spatial order -- no scanline wave, no
   clumping from independent uniform delays. Only the easing
   coefficients change; mstart/mdur were set by particle_morph, and
   every particle still finishes at mstart+mdur (delay compresses
   travel, smoothstep keeps it smooth). */
static void assign_order_delays(particles_t *ps, const int *idx, int n,
                                unsigned seed, float delay_frac) {
    if (n <= 1 || delay_frac <= 0) return;
    if (delay_frac > 0.8f) delay_frac = 0.8f;
    static int order[P_MAX];
    if (n > P_MAX) n = P_MAX;
    memcpy(order, idx, (size_t)n * sizeof(int));
    unsigned x = seed ? seed : 2463534242u;
    for (int i = n - 1; i > 0; i--) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        int j = (int)((x >> 8) % (unsigned)(i + 1));
        int t = order[i]; order[i] = order[j]; order[j] = t;
    }
    for (int rank = 0; rank < n; rank++) {
        particle_t *q = &ps->p[order[rank]];
        float delay = delay_frac * (float)rank / (float)(n - 1);
        float inv = 1.0f / (1.0f - delay);
        q->loc_a = inv; q->loc_b = -delay * inv;
    }
}
/* Target ink field for a composite face (expression + blink eyes +
   talking mouth frame) at panel resolution. Box-average of ink^1.5,
   then ^(1/1.5). Per-face ink^1.5 and summed-area tables are built at
   load, so a field costs O(dw*dh) regardless of source size or
   downscale factor (was: pow() per output cell + divisions, on every
   blink/talk/morph frame). */
static float field_ink[P_MAX];
static float pow23_lut[2049];
static bool pow23_built;
static inline float pow23(float mean) {
    if (!pow23_built) {
        /* sqrt-spaced: mean^(2/3) has infinite slope at 0, a uniform
           LUT is far too coarse there; in u=sqrt(mean) it is u^(4/3) */
        for (int i = 0; i <= 2048; i++) { double u = i / 2048.0; pow23_lut[i] = (float)pow(u * u, 1.0 / 1.5); }
        pow23_built = true;
    }
    if (mean <= 0) return 0;
    if (mean >= 1) return 1;
    float pos = sqrtf(mean) * 2048.0f;
    int i = (int)pos;
    float a = pow23_lut[i];
    return a + (pow23_lut[i + 1] - a) * (pos - i);
}
/* Sum of ink15 over box [x0,x1)x[y0,y1) with edge replication (glance
   can push the box off-canvas; original clamped each cell). */
static double box_sum(const face_t *sf, int x0, int x1, int y0, int y1) {
    const int cols = sf->cols, rows = sf->rows, stride = cols + 1;
    const double *S = sf->sat;
    if (x0 >= 0 && x1 <= cols && y0 >= 0 && y1 <= rows)
        return S[y1*stride+x1] - S[y0*stride+x1] - S[y1*stride+x0] + S[y0*stride+x0];
    int ix0 = x0 < 0 ? 0 : x0 > cols ? cols : x0;
    int ix1 = x1 < 0 ? 0 : x1 > cols ? cols : x1;
    int iy0 = y0 < 0 ? 0 : y0 > rows ? rows : y0;
    int iy1 = y1 < 0 ? 0 : y1 > rows ? rows : y1;
    /* replicated edge columns/rows (box may lie entirely off-canvas) */
    int lx = x0 < 0 ? (x1 < 0 ? x1 : 0) - x0 : 0;
    int rx = x1 > cols ? x1 - (x0 > cols ? x0 : cols) : 0;
    int ty = y0 < 0 ? (y1 < 0 ? y1 : 0) - y0 : 0;
    int by = y1 > rows ? y1 - (y0 > rows ? y0 : rows) : 0;
    double s = 0;
    if (ix1 > ix0 && iy1 > iy0)
        s += S[iy1*stride+ix1] - S[iy0*stride+ix1] - S[iy1*stride+ix0] + S[iy0*stride+ix0];
    if (iy1 > iy0) { /* edge columns over interior rows */
        if (lx) s += lx * (S[iy1*stride+1] - S[iy0*stride+1] - S[iy1*stride] + S[iy0*stride]);
        if (rx) s += rx * (S[iy1*stride+cols] - S[iy0*stride+cols]
                         - S[iy1*stride+cols-1] + S[iy0*stride+cols-1]);
    }
    if (ix1 > ix0) { /* edge rows over interior columns */
        if (ty) s += ty * (S[stride+ix1] - S[ix1] - S[stride+ix0] + S[ix0]);
        if (by) s += by * (S[rows*stride+ix1] - S[(rows-1)*stride+ix1]
                         - S[rows*stride+ix0] + S[(rows-1)*stride+ix0]);
    }
    /* corners: replicated column x replicated row */
    const float *ink15 = sf->ink15;
    if (lx && ty) s += (double)lx * ty * ink15[0];
    if (rx && ty) s += (double)rx * ty * ink15[cols - 1];
    if (lx && by) s += (double)lx * by * ink15[(rows - 1) * cols];
    if (rx && by) s += (double)rx * by * ink15[rows * cols - 1];
    return s;
}
static void compute_field(face_t *f, face_t *bf, face_t *tf, int dw, int dh,
                          int gdx, int gdy) {
    const int split = (27 * f->rows) / 63;
    face_t *top = bf ? bf : f;   /* source rows < split: the EYES band */
    face_t *bot = tf ? tf : f;   /* source rows >= split: the mouth band */
    int x0s[P_MAX_W], x1s[P_MAX_W];
    float inv_wx[P_MAX_W];
    for (int xx = 0; xx < dw; xx++) {
        int x0 = (xx * f->cols) / dw + gdx, x1 = ((xx+1) * f->cols) / dw + gdx;
        if (x1 <= x0) x1 = x0 + 1;
        x0s[xx] = x0; x1s[xx] = x1; inv_wx[xx] = 1.0f / (x1 - x0);
    }
    bool sat_ok = top->cols == f->cols && top->rows == f->rows &&
                  bot->cols == f->cols && bot->rows == f->rows;
    for (int yy = 0; yy < dh; yy++) {
        int y0 = (yy * f->rows) / dh + gdy, y1 = ((yy+1) * f->rows) / dh + gdy;
        if (y1 <= y0) y1 = y0 + 1;
        float inv_area_row = 1.0f / (y1 - y0);
        float *out = field_ink + yy * dw;
        if (sat_ok) {
            int ty1 = y1 < split ? y1 : split;        /* top band [y0,ty1) */
            int by0 = y0 > split ? y0 : split;        /* bot band [by0,y1) */
            for (int xx = 0; xx < dw; xx++) {
                double s = 0;
                if (ty1 > y0) s += box_sum(top, x0s[xx], x1s[xx], y0, ty1);
                if (y1 > by0) s += box_sum(bot, x0s[xx], x1s[xx], by0, y1);
                out[xx] = pow23((float)s * inv_wx[xx] * inv_area_row);
            }
        } else {
            /* Mismatched face dims: direct box over precomputed ink15
               (no pow/div in the inner loop). */
            for (int xx = 0; xx < dw; xx++) {
                float s = 0;
                for (int by = y0; by < y1; by++) {
                    face_t *sf = by < split ? top : bot;
                    int sy = (by * sf->rows) / f->rows;
                    int cy = sy < 0 ? 0 : (sy >= sf->rows ? sf->rows-1 : sy);
                    const float *row = sf->ink15 + (size_t)cy * sf->cols;
                    for (int bx = x0s[xx]; bx < x1s[xx]; bx++) {
                        int sx = (bx * sf->cols) / f->cols;
                        int cx = sx < 0 ? 0 : (sx >= sf->cols ? sf->cols-1 : sx);
                        s += row[cx];
                    }
                }
                out[xx] = pow23(s * inv_wx[xx] * inv_area_row);
            }
        }
    }
}

/* LOD morph: realistic face at high panel resolution, simpler
   rubber-hose face at low resolution (same outline/feature placement,
   so it reads as the same character simplifying). Blend factor by
   panel width: >=100 realistic, <=32 rubber, smoothstep across the
   FULL width range between, so the whole resize drag is one
   continuous morph, not a tiny middle band.
   The TARGET ink field blends; particles then NN-morph TRAVEL to the
   blended targets (existing particle movement, interrupt-safe), so
   dragging the terminal through the blend zone morphs the face
   continuously instead of swapping/repopulating. Hysteresis is the
   No hysteresis/rematch threshold: targets update on every width
   or blend change, however small, so motion never steps.
   JERRY3_FACE_LOD=0..1 overrides (screenshots/debug). */
static float lod_blend_for_width(int dw) {
    const char *e = getenv("JERRY3_FACE_LOD");
    if (e && *e) { double v = strtod(e, NULL); return v < 0 ? 0 : v > 1 ? 1 : (float)v; }
    if (dw >= 100) return 0;
    if (dw <= 32) return 1;
    float t = (100.0f - dw) / 68.0f;
    return t * t * (3.0f - 2.0f * t);
}
static face_t *rubber_of(ui_face_art_t *a, face_t *f) {
    if (!f) return NULL;
    if (strncmp(f->name, "rubber_", 7) == 0) return f;
    char rn[40]; snprintf(rn, sizeof(rn), "rubber_%s", f->name);
    return load_face(a, rn);
}
static void compute_field_lod(ui_face_art_t *a, face_t *f, face_t *bf, face_t *tf,
                              int dw, int dh, int gdx, int gdy, float blend) {
    if (blend <= 0.001f) { compute_field(f, bf, tf, dw, dh, gdx, gdy); return; }
    face_t *rf = rubber_of(a, f);
    if (!rf) { compute_field(f, bf, tf, dw, dh, gdx, gdy); return; }
    if (blend >= 0.999f) {
        compute_field(rf, rubber_of(a, bf), rubber_of(a, tf), dw, dh, gdx, gdy);
        return;
    }
    static float real_ink[P_MAX];
    compute_field(f, bf, tf, dw, dh, gdx, gdy);
    memcpy(real_ink, field_ink, (size_t)dw * dh * sizeof(float));
    compute_field(rf, rubber_of(a, bf), rubber_of(a, tf), dw, dh, gdx, gdy);
    /* Ink compensation: a plain lerp dilutes both faces (features
       that exist in only one fall below the active threshold at
       mid-blend, face goes sparse/ghostly). Boost peaks at
       blend=0.5 so total ink stays roughly constant across the
       whole morph. */
    float boost = 1.0f / (1.0f - 1.2f * blend * (1.0f - blend));
    for (int i = 0; i < dw * dh; i++) {
        float v = (real_ink[i] * (1.0f - blend) + field_ink[i] * blend) * boost;
        field_ink[i] = v > 1.0f ? 1.0f : v;
    }
}

/* Nearest target cell to (px,py) in the desired claimed state,
   coarse-bucket search: targets are bucketed in BKxBK blocks with
   per-block counts of the desired set, rings expand over blocks and
   only non-empty blocks scan their cells. Plain expanding-ring over
   cells is O(grid area) per query when targets are sparse or mostly
   claimed (blink/talk regions), which made region rematch cost
   5-70ms/frame at large panels; bucket rings cap the scan at
   O(blocks + cells in non-empty blocks near the answer).
   Distance weights dy x2 (terminal cells are ~2:1). Returns target
   index or -1; *out_d2 gets squared distance. */
#define BK 6
#define BK_MAX_W ((P_MAX_W + BK - 1) / BK)
#define BK_MAX_H ((P_MAX_H + BK - 1) / BK)
static int nearest_target(const int *grid, const unsigned char *claimed,
                          bool want_claimed, const unsigned char *bk_cnt,
                          int bw, int bh,
                          int dw, int dh, float px, float py, float *out_d2) {
    int cbx = (int)px / BK, cby = (int)py / BK;
    if (cbx < 0) cbx = 0; if (cbx >= bw) cbx = bw - 1;
    if (cby < 0) cby = 0; if (cby >= bh) cby = bh - 1;
    int best = -1; float best_d2 = 1e30f;
    int rmax = bw > bh ? bw : bh;
    for (int r = 0; r <= rmax; r++) {
        /* unexplored blocks are >= r blocks away: their closest cell
           is at least ~(r-1)*BK cells off horizontally */
        if (best >= 0 && r >= 2) {
            float bound = (float)((r - 1) * BK);
            if (bound * bound > best_d2) break;
        }
        for (int by = cby - r; by <= cby + r; by++) {
            if (by < 0 || by >= bh) continue;
            for (int bx = cbx - r; bx <= cbx + r; bx++) {
                if (bx < 0 || bx >= bw) continue;
                if (r > 0 && bx > cbx - r && bx < cbx + r &&
                    by > cby - r && by < cby + r) continue;
                if (!bk_cnt[by * bw + bx]) continue;
                int y1 = (by + 1) * BK < dh ? (by + 1) * BK : dh;
                int x1 = (bx + 1) * BK < dw ? (bx + 1) * BK : dw;
                for (int y = by * BK; y < y1; y++)
                    for (int x = bx * BK; x < x1; x++) {
                        int ti = grid[y * dw + x];
                        if (ti < 0) continue;
                        if (claimed && (claimed[ti] != 0) != want_claimed)
                            continue;
                        float dx = x - px, dy = 2.0f * (y - py);
                        float d2 = dx * dx + dy * dy;
                        if (d2 < best_d2) { best_d2 = d2; best = ti; }
                    }
            }
        }
    }
    if (out_d2) *out_d2 = best_d2;
    return best;
}
typedef struct { int pi; float d2; } cand_t;
static int cmp_cand(const void *A, const void *B) {
    float a = ((const cand_t *)A)->d2, b = ((const cand_t *)B)->d2;
    return a < b ? -1 : a > b;
}
/* Match particles whose target row is in [ry0,ry1) to active field
   cells in that region by nearest neighbour; travel over dur ms.
   Spawn/cull only the delta. Touches ONLY region particles and sets
   only their per-particle clocks -- non-region particles (and any
   culling ones) are not read, moved, or reclocked. */
static void rematch_ex(particles_t *ps, int ry0, int ry1, double now, double dur,
                       float delay_frac, unsigned seed) {
    int dw = ps->dw, dh = ps->dh;
    if (ry0 < 0) ry0 = 0;
    if (ry1 > dh) ry1 = dh;
    /* target cells in region + grid lookup */
    static int targets[P_MAX]; int nt = 0;
    static short tgt_x[P_MAX], tgt_y[P_MAX];
    static int grid[P_MAX];
    memset(grid, 0xFF, (size_t)dw * dh * sizeof(int));
    for (int y = ry0; y < ry1; y++)
        for (int x = 0; x < dw; x++)
            if (field_ink[y * dw + x] >= 0.28f) {
                grid[y * dw + x] = nt;
                tgt_x[nt] = (short)x; tgt_y[nt] = (short)y;
                targets[nt++] = y * dw + x;
            }
    ps->settled = false;
    static unsigned char claimed[P_MAX];
    memset(claimed, 0, (size_t)nt);
    static unsigned char bk_cnt[BK_MAX_W * BK_MAX_H];
    int bw = (dw + BK - 1) / BK, bh = (dh + BK - 1) / BK;
    memset(bk_cnt, 0, (size_t)bw * bh);
    for (int ti = 0; ti < nt; ti++)
        bk_cnt[(tgt_y[ti] / BK) * bw + tgt_x[ti] / BK]++;
    int matched = 0;
    /* Phase 1: a particle whose target cell is still active stays on
       it. That is the topology-optimal assignment (no movement), and
       it removes most particles from the greedy search below --
       greedy nearest-claim over the whole region is O(n * grid area)
       once claimed holes force wide ring scans (blink/talk rematch
       was 5-20ms/frame at 125x63). tx/ty equality guards the resize
       case, where cell indices are stale. */
    static cand_t cand[P_MAX]; int nc = 0;
    /* particles that actually move/fade get a shuffled start rank
       after matching (assign_order_delays); stayers do not */
    static int movers[P_MAX]; int nm = 0;
    for (int i = 0; i < ps->n; i++) {
        particle_t *q = &ps->p[i];
        if (q->culling || q->ty < ry0 || q->ty >= ry1) continue;
        int ti = (q->cell >= 0 && q->cell < dw * dh) ? grid[q->cell] : -1;
        if (ti >= 0 && !claimed[ti] &&
            q->tx == tgt_x[ti] && q->ty == tgt_y[ti]) {
            claimed[ti] = 1; matched++;
            bk_cnt[(tgt_y[ti] / BK) * bw + tgt_x[ti] / BK]--;
            q->sx = q->x; q->sy = q->y; /* interrupt-safe */
            q->tink = field_ink[q->cell];
            q->salpha = q->alpha; q->talpha = 1;
            if (q->alpha < 0.99f && nm < P_MAX) movers[nm++] = i;
            particle_morph(q, now, dur, 0);
        } else {
            cand[nc].pi = i; cand[nc].d2 = 0; nc++;
        }
    }
    /* Phase 2: the remaining delta, ordered by distance to nearest
       unclaimed target: closest claims first, so nobody steals a
       neighbour's cell and the farthest excess is what culls. */
    if (matched < nt)
        for (int i = 0; i < nc; i++) {
            particle_t *q = &ps->p[cand[i].pi];
            nearest_target(grid, claimed, false, bk_cnt, bw, bh,
                           dw, dh, q->x, q->y, &cand[i].d2);
        }
    qsort(cand, nc, sizeof(cand_t), cmp_cand);
    for (int i = 0; i < nc; i++) {
        particle_t *q = &ps->p[cand[i].pi];
        /* all targets claimed: excess culls without a grid search
           (searching for an unclaimed target that cannot exist was
           the blink/talk rematch blowup) */
        int ti = matched < nt
            ? nearest_target(grid, claimed, false, bk_cnt, bw, bh,
                             dw, dh, q->x, q->y, NULL)
            : -1;
        if (ti < 0) { /* excess: cull, fade out in place */
            q->sx = q->x; q->sy = q->y; q->tx = q->x; q->ty = q->y;
            q->cell = -1; q->culling = true;
            q->salpha = q->alpha; q->talpha = 0;
            if (nm < P_MAX) movers[nm++] = cand[i].pi;
            particle_morph(q, now, dur * 0.7, 0);
            continue;
        }
        claimed[ti] = 1; matched++;
        bk_cnt[(tgt_y[ti] / BK) * bw + tgt_x[ti] / BK]--;
        int cell = targets[ti];
        q->sx = q->x; q->sy = q->y; /* from current pos: interrupt-safe */
        q->tx = tgt_x[ti]; q->ty = tgt_y[ti]; q->cell = cell;
        q->glyph = ((tgt_x[ti] + tgt_y[ti]) & 1) ? '0' : '1';
        q->tink = field_ink[cell]; q->culling = false;
        q->salpha = q->alpha; q->talpha = 1;
        if ((fabsf(q->tx - q->sx) > 0.01f || fabsf(q->ty - q->sy) > 0.01f ||
             q->alpha < 0.99f) && nm < P_MAX)
            movers[nm++] = cand[i].pi;
        particle_morph(q, now, dur, 0);
    }
    /* spawn delta at nearest matched neighbour (fade + travel in);
       with no matched neighbour, fade in at the target itself.
       Bucket counts now track claimed targets for neighbour search. */
    memset(bk_cnt, 0, (size_t)bw * bh);
    for (int ti = 0; ti < nt; ti++)
        if (claimed[ti]) bk_cnt[(tgt_y[ti] / BK) * bw + tgt_x[ti] / BK]++;
    for (int ti = 0; ti < nt && ps->n < P_MAX; ti++) {
        if (claimed[ti]) continue;
        int cell = targets[ti];
        float tx = tgt_x[ti], ty = tgt_y[ti];
        particle_t *q = &ps->p[ps->n++];
        memset(q, 0, sizeof(*q)); particle_style(ps, q);
        q->x = tx; q->y = ty;
        if (matched > 0) {
            /* spawn at nearest claimed target cell (ring search;
               was an O(nt) scan with div/mod per spawn) */
            int tj = nearest_target(grid, claimed, true, bk_cnt, bw, bh,
                                    dw, dh, tx, ty, NULL);
            if (tj >= 0) { q->x = tgt_x[tj]; q->y = tgt_y[tj]; }
        }
        q->sx = q->x; q->sy = q->y;
        q->tx = tx; q->ty = ty; q->cell = cell;
        q->glyph = ((tgt_x[ti] + tgt_y[ti]) & 1) ? '0' : '1';
        q->ink = q->tink = field_ink[cell];
        q->alpha = 0; q->salpha = 0; q->talpha = 1;
        if (nm < P_MAX) movers[nm++] = (int)(q - ps->p);
        particle_morph(q, now, dur, 0);
        claimed[ti] = 1; /* later spawns may neighbour this one */
        bk_cnt[(tgt_y[ti] / BK) * bw + tgt_x[ti] / BK]++;
        matched++;
    }
    /* movement order: shuffled rank, evenly spread start delays */
    assign_order_delays(ps, movers, nm, seed, delay_frac);
}
static void rematch(particles_t *ps, int ry0, int ry1, double now, double dur,
                    unsigned seed) {
    /* stagger window scales with morph length: expression morphs get
       a wide scattered start (0.40 of 600ms), blink/talk keep the old
       tight window so the mouth/eyes still arrive crisp */
    float delay_frac = dur >= 400 ? 0.40f : dur >= 200 ? 0.30f : 0.25f;
    rematch_ex(ps, ry0, ry1, now, dur, delay_frac, seed);
}
/* Raster cell buffer: stamped (no clearing pass), same-cell overdraw
   collapses to the one visible cell exactly as sequential ncurses
   writes did, occupied cells flush as coalesced chtype runs.
   ui_render werases every frame, so unchanged-cell skipping vs last
   frame is not possible from here; dedupe + runs is the equivalent
   win. Multibyte shimmer glyphs flush individually. */
#define BUF_W (P_MAX_W + 6)
#define BUF_H (P_MAX_H + 6)
typedef struct {
    chtype ch;
    unsigned stamp;
    short pair;
    signed char shim; /* multibyte shimmer glyph idx, -1 normal cell */
} cellbuf_t;
static cellbuf_t cellbuf[BUF_W * BUF_H];
static unsigned buf_frame;

static face_t *find_face(cache_t *c, const char *name) {
    if (!c) return NULL;
    for (int i = 0; i < c->n; i++)
        if (strcmp(c->faces[i].name, name) == 0 && c->faces[i].cells) return &c->faces[i];
    return NULL;
}

static void draw_image(ui_ctx_t *ui, int y, int x, int h, int w,
                       const ui_face_image_t *img, void *ud) {
    ui_face_art_t *a = ud;
    cache_t *c = a->cache; face_t *want = NULL;
    if (c) for (int i = 0; i < c->n; i++)
        if (&c->faces[i].img == img) want = &c->faces[i];
    if (!want || w < 4 || h < 3) return;
    bool dark = ui->theme == UI_THEME_DARK;
    int dw = w, dh = h;
    /* Original face aspect, unchanged over the room: 2:1. */
    if (dw > dh * 2) dw = dh * 2;
    if (dh > dw / 2 + 1) dh = dw / 2 + 1;
    if (dw > P_MAX_W) dw = P_MAX_W;
    if (dh > P_MAX_H) dh = P_MAX_H;
    int ox = x + (w - dw) / 2, oy = y + (h - dh) / 2;
    float lod_blend = lod_blend_for_width(dw);
    /* eyes-only look (reading scan): the eye band's particles are
       simply drawn shifted sideways -- the field never changes, so
       nothing is re-matched, culled or re-spawned. -1 = left, +1 =
       right, in panel cells (scales with the face). */
    double now = a->now_ms;
    static particles_t ps;
    double dt = ps.last_now ? now - ps.last_now : 100;
    if (dt < 0) dt = 0; if (dt > 500) dt = 500;
    ps.last_now = now;
    /* talking frame from openness (real mouths, no warp). Two mouth
       sets: talk_* (smiling mouth) for the grin expressions, talkn_*
       (neutral closed lips) for the calm/closed-mouth expressions so
       talking does not snap a straight mouth into a grin. */
    static const char *talk_smile[] = {"talk_closed","talk_slight","talk_open","talk_wide"};
    static const char *talk_neut[]  = {"talkn_closed","talkn_slight","talkn_open","talkn_wide"};
    const char *wname = want ? want->name : "neutral";
    int talk_calm = !strcmp(wname, "thinking") || !strcmp(wname, "working") ||
                    !strcmp(wname, "sleeping") || !strcmp(wname, "listening") ||
                    !strcmp(wname, "focused")  || !strcmp(wname, "pensive");
    const char **talk_names = talk_calm ? talk_neut : talk_smile;
    int talk_frame = -1;
    if (a->talking) {
        double o = a->talk_open;
        talk_frame = o < 0.15 ? 0 : o < 0.45 ? 1 : o < 0.75 ? 2 : 3;
    }
    face_t *bf = a->blink ? find_face(c, "blink") : NULL;
    face_t *tf = talk_frame >= 0 ? find_face(c, talk_names[talk_frame]) : NULL;
    const char *morph_env = getenv("JERRY3_FACE_MORPH"); /* debug freeze 0..1 */
    if (!ps.init) {
        /* First load: assembly from panel edges (only time this runs).
           Debug: JERRY3_FACE_MORPH_FROM builds that face first so a
           frozen morph to the requested expression can be shot. */
        const char *from = getenv("JERRY3_FACE_MORPH_FROM");
        face_t *start = want;
        if (from && *from) {
            face_t *ff = load_face(a, map_expr(from));
            if (ff) start = ff;
        }
        ps.dw = dw; ps.dh = dh; ps.init = true;
        snprintf(ps.cur, sizeof(ps.cur), "%s", start->name);
        ps.glance_dx = a->glance_dx; ps.glance_dy = a->glance_dy;
        ps.blink_on = a->blink; ps.talk_frame = talk_frame;
        ps.lod_blend = lod_blend;
        compute_field_lod(a, start, bf, tf, dw, dh, a->glance_dx, a->glance_dy, lod_blend);
        ps.n = 0;
        for (int yy = 0; yy < dh; yy++) for (int xx = 0; xx < dw; xx++) {
            if (field_ink[yy*dw+xx] < 0.28f || ps.n >= P_MAX) continue;
            particle_t *q = &ps.p[ps.n++];
            memset(q, 0, sizeof(*q)); particle_style(&ps, q);
            /* spawn on a random edge */
            float e = prand(&ps);
            q->x = e < 0.5f ? prand(&ps) * dw : (prand(&ps) < 0.5f ? 0 : dw - 1);
            q->y = e < 0.5f ? (prand(&ps) < 0.5f ? 0 : dh - 1) : prand(&ps) * dh;
            q->sx = q->x; q->sy = q->y; q->tx = xx; q->ty = yy;
            q->cell = yy * dw + xx;
            q->glyph = ((xx + yy) & 1) ? '0' : '1';
            q->ink = q->tink = field_ink[yy*dw+xx];
            q->alpha = 0; q->salpha = 0; q->talpha = 1;
            /* assembly, first load only; start order assigned below */
            particle_morph(q, now, 900, 0);
        }
        {   /* reveal/movement order: shuffled rank over the whole
               face, starts spread over 55% of the 900ms assembly --
               particles stream in from the edges in random spatial
               order, never a top-to-bottom wave */
            static int idx[P_MAX];
            for (int i = 0; i < ps.n; i++) idx[i] = i;
            assign_order_delays(&ps, idx, ps.n,
                                order_seed(start->name, "assembly", 0, dw, dh),
                                0.55f);
        }
        const char *fa = getenv("JERRY3_FACE_ASSEMBLY");
        if (fa && *fa) { /* freeze assembly fraction for screenshots */
            double frac = strtod(fa, NULL);
            for (int i = 0; i < ps.n; i++)
                ps.p[i].mstart = now - frac * ps.p[i].mdur;
        }
        if (start != want) { /* debug morph: retarget immediately */
            compute_field_lod(a, want, bf, tf, dw, dh, a->glance_dx, a->glance_dy, lod_blend);
            /* settle at start positions first */
            for (int i = 0; i < ps.n; i++) { ps.p[i].x = ps.p[i].tx; ps.p[i].y = ps.p[i].ty; ps.p[i].alpha = 1; }
            rematch(&ps, 0, dh, now, 600,
                    order_seed(start->name, want->name, 0, dw, dh));
            snprintf(ps.cur, sizeof(ps.cur), "%s", want->name);
        }
    }
    /* resize: rescale positions, retarget same expression, no assembly */
    if (ps.dw != dw || ps.dh != dh) {
        float fx = (float)dw / ps.dw, fy = (float)dh / ps.dh;
        for (int i = 0; i < ps.n; i++) {
            particle_t *q = &ps.p[i];
            q->x *= fx; q->y *= fy; q->sx *= fx; q->sy *= fy;
            q->tx *= fx; q->ty *= fy;
            q->glyph = (((int)q->tx + (int)q->ty) & 1) ? '0' : '1';
        }
        ps.dw = dw; ps.dh = dh;
        face_t *cur = find_face(c, ps.cur); if (!cur) cur = want;
        compute_field_lod(a, cur, bf, tf, dw, dh, a->glance_dx, a->glance_dy, lod_blend);
        rematch_ex(&ps, 0, dh, now, 180, 0.0f, 0); /* resize: no stagger */
        ps.lod_blend = lod_blend;
    }
    /* LOD blend change (panel resized through the 32..100 blend range,
       or JERRY3_FACE_LOD changed): particles travel to the new blended
       targets. Resize above already rematched at the new blend, so
       this fires for blend-only changes; either way no assembly /
       repopulate, morph only. */
    if (ps.init && fabsf(lod_blend - ps.lod_blend) > 0.002f) {
        face_t *cur0 = find_face(c, ps.cur); if (!cur0) cur0 = want;
        compute_field_lod(a, cur0, bf, tf, dw, dh, a->glance_dx, a->glance_dy, lod_blend);
        rematch_ex(&ps, 0, dh, now, 180, 0.0f, 0); /* LOD drag: no stagger */
        ps.lod_blend = lod_blend;
    }
    /* expression change: must be sustained 400ms (error immediate),
       then particles morph-travel to the new expression. */
    if (strcmp(want->name, ps.cur) != 0) {
        bool immediate = strcmp(want->name, "error") == 0 || morph_env;
        if (strcmp(want->name, ps.pending) != 0) {
            snprintf(ps.pending, sizeof(ps.pending), "%s", want->name);
            ps.pending_since = now;
        }
        if (immediate || now - ps.pending_since >= 400) {
            compute_field_lod(a, want, bf, tf, dw, dh, a->glance_dx, a->glance_dy, lod_blend);
            rematch(&ps, 0, dh, now, 600,
                    order_seed(ps.cur, want->name, 0, dw, dh));
            snprintf(ps.cur, sizeof(ps.cur), "%s", want->name);
            ps.pending[0] = 0;
            ps.blink_on = a->blink; ps.talk_frame = talk_frame;
            ps.glance_dx = a->glance_dx; ps.glance_dy = a->glance_dy;
        }
    } else ps.pending[0] = 0;
    face_t *cur = find_face(c, ps.cur); if (!cur) cur = want;
    int split_dh = (27 * dh) / 63;
    /* region-local changes: blink (eyes), talk frame (mouth), glance */
    if (a->blink != ps.blink_on) {
        compute_field_lod(a, cur, bf, tf, dw, dh, a->glance_dx, a->glance_dy, lod_blend);
        rematch(&ps, 0, split_dh, now, 120,
                order_seed(cur->name, a->blink ? "blink" : "unblink", 1, dw, dh));
        ps.blink_on = a->blink;
    }
    if (talk_frame != ps.talk_frame) {
        compute_field_lod(a, cur, bf, tf, dw, dh, a->glance_dx, a->glance_dy, lod_blend);
        /* 75ms travel: speech frames dwell ~90-200ms, so the mouth
           must ARRIVE and sit crisp for part of each frame. At the
           old 140ms (+ up to 25% delay) particles were still in
           transit when the next frame landed -- perpetual smear,
           no mouth shape ever settled. Still particle travel,
           never an ink crossfade. */
        rematch(&ps, split_dh, dh, now, 75,
                order_seed(cur->name,
                           talk_frame >= 0 ? talk_names[talk_frame] : "notalk",
                           2, dw, dh));
        ps.talk_frame = talk_frame;
    }
    if (a->glance_dx != ps.glance_dx || a->glance_dy != ps.glance_dy) {
        compute_field_lod(a, cur, bf, tf, dw, dh, a->glance_dx, a->glance_dy, lod_blend);
        rematch(&ps, 0, dh, now, 250,
                order_seed(cur->name, "glance",
                           100 + (a->glance_dx + 2) * 5 + (a->glance_dy + 2),
                           dw, dh));
        ps.glance_dx = a->glance_dx; ps.glance_dy = a->glance_dy;
    }
    /* Advance each particle on ITS OWN morph clock. A blink/talk/
       glance rematch above reclocked only its region's particles;
       everyone else's start/target/clock are exactly as they were,
       so nothing else moves, snaps, or collapses. Debug:
       JERRY3_FACE_MORPH=f freezes every particle at fraction f of
       its own morph (for mid-transition screenshots). */
    double freeze = (morph_env && *morph_env) ? strtod(morph_env, NULL) : -1;
    double t = now / 1000.0;
    if (t < 0) t = 0;
    int sway_x = (int)lround(sin(t * 0.88) * 1.0);
    int sway_y = (int)lround(cos(t * 0.64) * 0.5);
    /* eyes-only look: whole eye band slides in panel cells (±6% of the
       face width), the mouth band is untouched */
    int eye_band = (27 * dh) / 63;
    int eye_shift = (int)lroundf(ui->eye_scan * (float)dw * 0.06f);
    const attr_t *lut = ink_attr_lut(dark);
    float k = (float)(dt / 35.0); if (k > 1) k = 1; /* ink approach, fast */
    int bx0 = ox - 3 < x ? x : ox - 3, bx1 = ox + dw + 3 > x + w ? x + w : ox + dw + 3;
    int by0 = oy - 3 < y ? y : oy - 3, by1 = oy + dh + 3 > y + h ? y + h : oy + dh + 3;
    /* Face plane in the room: particles live on a flat plane at
       depth, turned by yaw/pitch, projected through the room
       camera. Basis mirrors room3d.c exactly (right/up/normal;
       yaw+ turns toward the terminal, pitch+ looks down) so the
       face, the IK arms and the speech share one entity transform.
       A small relief along the normal (proportional to ink) gives
       the features depth: eyes/mouth sit proud of the plane and
       parallax against it as he turns. Room off = original flat
       stamp, byte for byte. */
    bool plane = ui->face_over_room && ui->entity_plane;
    float pRx=1,pRy=0,pRz=0, pUx=0,pUy=1,pUz=0, pNx=0,pNy=0,pNz=-1;
    float face_shade = 1.0f;
    if (plane) {
        float cyaw = cosf(ui->entity_yaw), syaw = sinf(ui->entity_yaw);
        float cpit = cosf(ui->entity_pitch), spit = sinf(ui->entity_pitch);
        pRx = cyaw; pRy = 0; pRz = syaw;
        pNx = syaw * cpit; pNy = -spit; pNz = -cyaw * cpit;
        /* up = right x normal */
        pUx = pRy * pNz - pRz * pNy;
        pUy = pRz * pNx - pRx * pNz;
        pUz = pRx * pNy - pRy * pNx;
        face_shade = 0.90f + 0.10f * cyaw * cpit;
        /* projected plane can spill past the flat panel rect */
        int pad_x = dw / 4 + 3, pad_y = dh / 4 + 3;
        bx0 = ox - pad_x; if (bx0 < 0) bx0 = 0;
        by0 = oy - pad_y; if (by0 < 0) by0 = 0;
        bx1 = ox + dw + pad_x; if (bx1 > ui->cols) bx1 = ui->cols;
        by1 = oy + dh + pad_y; if (by1 > ui->rows) by1 = ui->rows;
        if (bx1 - bx0 > BUF_W) bx1 = bx0 + BUF_W;
        if (by1 - by0 > BUF_H) by1 = by0 + BUF_H;
    }
    unsigned frame = ++buf_frame;
    if (!frame) { memset(cellbuf, 0, sizeof(cellbuf)); frame = ++buf_frame; }
    double sh_base = t * 0.3183098861837907; /* 2t/2pi cycles */
    bool any_moving = false, any_ink = false;
    /* reverse order: lowest index wins a shared cell, as with
       sequential ncurses writes */
    for (int i = ps.n - 1; i >= 0; i--) {
        particle_t *q = &ps.p[i];
        if (!ps.settled) {
            float prog = q->mdur > 0 ? (float)(now - q->mstart) * q->minv : 1;
            if (freeze >= 0) prog = (float)freeze;
            if (prog > 1) prog = 1; if (prog < 0) prog = 0;
            if (prog < 1) any_moving = true;
            float local = prog * q->loc_a + q->loc_b;
            local = fminf(fmaxf(local, 0.0f), 1.0f);
            float e = local * local * (3.0f - 2.0f * local); /* smoothstep */
            q->x = q->sx + (q->tx - q->sx) * e;
            q->y = q->sy + (q->ty - q->sy) * e;
            q->alpha = q->salpha + (q->talpha - q->salpha) * e;
            q->ink += (q->tink - q->ink) * k;
            if (fabsf(q->tink - q->ink) > 0.0005f) any_ink = true;
            if (q->culling && q->alpha < 0.03f) { ps.p[i] = ps.p[--ps.n]; continue; }
        }
        if (q->alpha < 0.04f) continue;
        float ink = q->ink * q->alpha;
        if (ink < 0.03f) continue;
        /* drift: amp_x<=0.7 so lround(v) is a threshold; drift-y amp
           <=0.42 so its lround was identically 0 (no sine needed) */
        float vx = sin_cycles(t * q->spx + q->phx) * q->diffusion * 0.5f;
        int dx = (vx >= 0.5f) - (vx <= -0.5f);
        int px, py;
        if (plane) {
            /* plane-local coords (sway/drift ride the plane), then
               exact perspective through the room camera:
               screen = centre + half_extent*(d - a*dz)/(1 + k*dz)
               with d/dz in plane half-width units. Foreshortening,
               depth scale and relief parallax all fall out of it. */
            float u = ((q->x + sway_x + dx + 0.5f) / dw) * 2.0f - 1.0f;
            float v = 1.0f - ((q->y + sway_y + 0.5f) / dh) * 2.0f;
            float rel = ink * 0.10f; /* features proud of the plane */
            float dX = pRx * u + pUx * v + pNx * rel;
            float dY = pRy * u + pUy * v + pNy * rel;
            float dZ = pRz * u + pUz * v + pNz * rel;
            float den = 1.0f + ui->entity_depth_k * dZ;
            if (den < 0.25f) continue;
            float sx = ui->entity_cx +
                ui->entity_hw * (dX - ui->entity_ax * dZ) / den;
            float sy = ui->entity_cy -
                ui->entity_hh * (dY - ui->entity_ay * dZ) / den;
            px = (int)lroundf(sx - 0.5f);
            py = (int)lroundf(sy - 0.5f);
            if (q->ty < eye_band) px += eye_shift;
            /* depth shading: nearer side of the turned plane a
               touch brighter, far side dimmer -- reads as depth,
               never recolours the face */
            ink *= face_shade / den;
            if (ink > 1.0f) ink = 1.0f;
        } else {
            px = ox + (int)(q->x + 0.5f) + sway_x + dx;
            py = oy + (int)(q->y + 0.5f) + sway_y;
            if (q->ty < eye_band) px += eye_shift;
        }
        if (px < bx0 || px >= bx1 || py < by0 || py >= by1) continue;
        int li = (int)(ink * 255.0f + 0.5f); if (li > 255) li = 255;
        attr_t at = lut[li];
        /* shimmer/bold/dim are sine thresholds: test the phase
           fraction against asin() intervals, no sine at all.
           sin>0.95: f in (.19946,.30054); sin>0.88: (.17123,.32877);
           sin<-0.90: (.67822,.82178) */
        double shf = sh_base + q->phsh;
        shf -= (double)(long long)shf;
        cellbuf_t *cb = &cellbuf[(py - by0) * BUF_W + (px - bx0)];
        cb->stamp = frame;
        if (shf > 0.19946 && shf < 0.30054) {
            int g = (px + py) % 5;
            if (g < 2) { /* ASCII shimmer joins the chtype runs */
                cb->shim = -1;
                cb->ch = (chtype)(g ? '+' : '*') | at | A_BOLD;
            } else {
                cb->shim = (signed char)g;
                cb->pair = (short)PAIR_NUMBER(at);
            }
        } else {
            if (shf > 0.17123 && shf < 0.32877) at |= A_BOLD;
            else if (shf > 0.67822 && shf < 0.82178) at |= A_DIM;
            cb->shim = -1;
            cb->ch = (chtype)q->glyph | at;
        }
    }
    if (!ps.settled && !any_moving && !any_ink && freeze < 0)
        ps.settled = true;
    /* flush occupied cells, coalescing normal cells into runs */
    static const char *shimmer_glyphs[] = {"*", "+", "·", "✦", "✧"};
    chtype run[BUF_W];
    for (int py = by0; py < by1; py++) {
        const cellbuf_t *row = cellbuf + (py - by0) * BUF_W;
        int run_x = -1, run_len = 0;
        for (int px = bx0; px < bx1; px++) {
            const cellbuf_t *cb = &row[px - bx0];
            if (cb->stamp != frame) {
                if (run_len) { mvwaddchnstr(ui->scr, py, run_x, run, run_len); run_len = 0; }
                continue;
            }
            if (cb->shim >= 0) {
                if (run_len) { mvwaddchnstr(ui->scr, py, run_x, run, run_len); run_len = 0; }
                mvwaddstr(ui->scr, py, px, shimmer_glyphs[(int)cb->shim]);
                mvwchgat(ui->scr, py, px, 1, A_BOLD, cb->pair, NULL);
            } else {
                if (!run_len) run_x = px;
                run[run_len++] = cb->ch;
            }
        }
        if (run_len) mvwaddchnstr(ui->scr, py, run_x, run, run_len);
    }
    /* eye loading arc: while the agent is busy prefilling / thinking a
       small ring + rotating bright arc spins inside each eye. Drawn in
       face-grid space and projected through the same entity plane as
       the particles (flat stamp when the room is off). */
    if (a->eye_loader) {
        static const float ecx[2] = { 0.235f, 0.757f };
        const float ecy = 0.188f;
        float rx = dw * 0.085f; if (rx < 2.1f) rx = 2.1f;
        float ry = dh * 0.090f; if (ry < 1.3f) ry = 1.3f;
        float phase = (float)fmod(t * 1.35, 1.0);
        enum { NS = 24 };
        for (int side = 0; side < 2; side++) {
            int cx_list[NS], cy_list[NS]; float rel_list[NS]; int nn = 0;
            for (int k = 0; k < NS; k++) {
                float ang = k * 6.2831853f / (float)NS;
                float qx = ecx[side] * dw + cosf(ang) * rx;
                float qy = ecy * dh + sinf(ang) * ry;
                int px, py;
                if (plane) {
                    float u = (qx / dw) * 2.0f - 1.0f;
                    float v = 1.0f - (qy / dh) * 2.0f;
                    float dX = pRx*u + pUx*v, dY = pRy*u + pUy*v, dZ = pRz*u + pUz*v;
                    float den = 1.0f + ui->entity_depth_k * dZ;
                    if (den < 0.25f) continue;
                    float sx = ui->entity_cx + ui->entity_hw * (dX - ui->entity_ax * dZ) / den;
                    float sy = ui->entity_cy - ui->entity_hh * (dY - ui->entity_ay * dZ) / den;
                    px = (int)lroundf(sx - 0.5f); py = (int)lroundf(sy - 0.5f);
                } else {
                    px = ox + (int)(qx + 0.5f); py = oy + (int)(qy + 0.5f);
                }
                if (px < x || px >= x + w || py < y || py >= y + h) continue;
                if (px < 0 || px >= ui->cols || py < 0 || py >= ui->rows) continue;
                float rel = phase - (float)k / (float)NS;
                rel -= (float)(long long)rel; /* 0 = leading edge */
                int found = -1;
                for (int j = 0; j < nn; j++)
                    if (cx_list[j] == px && cy_list[j] == py) { found = j; break; }
                if (found >= 0) { if (rel < rel_list[found]) rel_list[found] = rel; }
                else { cx_list[nn] = px; cy_list[nn] = py; rel_list[nn] = rel; nn++; }
            }
            for (int pass = 0; pass < 2; pass++) {
                for (int j = 0; j < nn; j++) {
                    float rel = rel_list[j];
                    int lead = rel < 0.17f;
                    if ((pass == 1) != (lead != 0)) continue;
                    const char *g = lead ? (rel < 0.06f ? "\xe2\x97\x8f" : "\xe2\x80\xa2") : "\xc2\xb7";
                    attrset(lead ? (ui_col(UI_COL_STREAM) | A_BOLD) : ui_col(UI_COL_STREAM));
                    mvaddstr(cy_list[j], cx_list[j], g);
                }
            }
        }
        attrset(A_NORMAL);
    }
}

void ui_face_art_install(ui_ctx_t *ui, ui_face_art_t *art) {
    ui->face_provider.face_get = face_get;
    ui->face_provider.draw_image = draw_image;
    ui->face_provider.ud = art;
}
