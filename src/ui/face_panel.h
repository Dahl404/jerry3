/* Jerry-3 UI — face panel box + v0.1 role placeholder + face-art renderer seam. */
#ifndef JERRY3_UI_FACE_PANEL_H
#define JERRY3_UI_FACE_PANEL_H

#include <stdbool.h>

struct ui_ctx;
typedef struct ui_ctx ui_ctx_t;

/* Face art grid (deferred milestone, docs/ARCHITECTURE.md):
   rows × cols characters ('0'/'1'/' ') with an optional parallel per-cell colour grid. */
typedef struct ui_face_image {
    int rows;
    int cols;
    const char *const *lines;
    const char *const *const *colors; /* nullable */
} ui_face_image_t;

/* Renderer seam. v0.1 ships no face art: face_get returns NULL so the panel draws
   the centred `[role]` placeholder. When the particle/face-image renderer lands it
   supplies face_get (load the grid for role/emotion) and draw_image (paint it into
   the panel's inner rect); the box, label and layout stay unchanged. */
typedef struct ui_face_provider {
    const ui_face_image_t *(*face_get)(const char *role, const char *emotion, void *ud);
    void (*draw_image)(ui_ctx_t *ui, int y, int x, int h, int w,
                       const ui_face_image_t *img, void *ud);
    void *ud;
} ui_face_provider_t;

/* Draw the face panel: box with `◦ <emotion>` label; inner content is the provider's
   image (if any) or the centred `[role]` placeholder with the live emotion readout
   text (emotion_text, nullable) wrapped underneath (W16). */
void ui_face_panel_draw(ui_ctx_t *ui, int y, int x, int h, int w,
                        const char *role, const char *emotion,
                        const char *emotion_text,
                        const ui_face_provider_t *provider);

#endif /* JERRY3_UI_FACE_PANEL_H */
