/* Jerry-3 UI — realistic face-art provider (Jerry-1 grid format reimplemented).
   Loads assets/faces/<expression>.json: {"lines":[125-char rows of 0/1],
   "colors":[[6-hex per cell]]} full-cell colour, 125x63. Draws scaled to the
   panel inner rect with 256-colour mapping; dark theme inverts ink. */
#ifndef JERRY3_UI_FACE_ART_H
#define JERRY3_UI_FACE_ART_H
#include "face_panel.h"
#include <stdbool.h>
typedef struct {
    bool blink;      /* composite blink eyes over current expression (mouth unchanged) */
    bool talking;    /* streaming: real mouth frames cycle, eyes keep emotion/blink */
    double talk_open;/* 0..1 mouth openness, advanced by UI tick while talking */
    int eye_loader;  /* 1 = rotating loading arc in the eyes (prefill/thinking) */
    double now_ms;   /* monotonic ms from UI tick; drives particles/sway/shimmer */
    int glance_dx;   /* -2..2 pupil/feature shift on actions */
    int glance_dy;
    char dir[1024];  /* resolved faces dir, empty until first load */
    void *cache;     /* opaque loaded-face cache */
} ui_face_art_t;
/* Install provider into ui (call after ui_init). Assets resolved from
   $JERRY3_FACES_DIR, <exe>/assets/faces, ./assets/faces. Missing art ->
   face_get returns NULL and placeholder draws (degrade, don't crash). */
void ui_face_art_install(struct ui_ctx *ui, ui_face_art_t *art);
#endif
