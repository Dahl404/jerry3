/* Jerry-3 UI — face panel box + v0.1 role placeholder + face-art renderer seam. */
#include "face_panel.h"
#include "text.h"
#include "theme.h"
#include "ui.h"

#include <stdio.h>
#include <string.h>

static void draw_placeholder(ui_ctx_t *ui, int y, int x, int h, int w, const char *role,
                             const char *emotion_text) {
    int inner_x = x;
    int inner_y = y;
    int inner_w = w;
    int inner_h = h;
    if (inner_w < 1 || inner_h < 1) return;

    char text[128];
    snprintf(text, sizeof(text), "%s", (role && *role) ? role : "jerry");
    int tw = ui_display_width(text);
    if (tw > inner_w) {
        size_t n = ui_cols_prefix(text, inner_w);
        text[n < sizeof(text) ? n : sizeof(text) - 1] = 0;
        tw = ui_display_width(text);
    }

    /* Live emotion readout wrapped under the role label (W16). */
    ui_lines_t emo_lines;
    ui_lines_init(&emo_lines);
    int n_emo = 0;
    if (emotion_text && *emotion_text && inner_h >= 2) {
        ui_wrap_text(emotion_text, inner_w, &emo_lines, ui_col(UI_COL_JERRY_TXT));
        n_emo = emo_lines.count;
        if (n_emo > inner_h - 1) n_emo = inner_h - 1;
    }
    const int block_h = 1 + n_emo;
    int ty = inner_y + (inner_h - block_h) / 2;
    if (ty < inner_y) ty = inner_y;
    int tx = inner_x + (inner_w - tw) / 2;
    ui_draw_text(ui, ty, tx, inner_w, text, ui_col(UI_COL_STAT_HI) | A_BOLD);
    for (int i = 0; i < n_emo && ty + 1 + i < inner_y + inner_h; ++i) {
        const char *ln = emo_lines.items[i].text ? emo_lines.items[i].text : "";
        int lw = ui_display_width(ln);
        if (lw > inner_w) lw = inner_w;
        int lx = inner_x + (inner_w - lw) / 2;
        ui_draw_text(ui, ty + 1 + i, lx, inner_w, ln, emo_lines.items[i].attr);
    }
    ui_lines_free(&emo_lines);
}

/* Blended oval fade replacing the old square panel border: a soft
   elliptical pool of dim dots behind the features, densest at the
   centre, dissolving at the edge. No box, no title, no square
   clear. In room mode room3d applies the same oval to the room
   framebuffer (following Jerry as he moves), so this only draws
   when the face is NOT over the room -- the blend must not vanish
   with the room. This is the agreed face blend; it is
   NOT the hand drop-shadow / lamp cone that were removed. */
static void draw_oval_fade(ui_ctx_t *ui, int y, int x, int h, int w) {
    int rows, cols;
    getmaxyx(ui->scr, rows, cols);
    float cx = x + w / 2.0f, cy = y + h / 2.0f;
    float rx = w * 0.56f, ry = h * 0.62f;
    if (rx < 2.0f || ry < 1.0f) return;
    attr_t a = ui_col(UI_COL_MUTED) | A_DIM;
    for (int py = (int)(cy - ry); py <= (int)(cy + ry); py++) {
        if (py < 0 || py >= rows) continue;
        for (int px = (int)(cx - rx); px <= (int)(cx + rx); px++) {
            if (px < 0 || px >= cols) continue;
            float nx = (px - cx) / rx, ny = (py - cy) / ry;
            float d = nx * nx + ny * ny;
            if (d >= 1.0f) continue;
            unsigned hash = (unsigned)(px * 2654435761u ^ py * 40503u);
            float t = (hash & 1023) / 1024.0f;
            float density = (1.0f - d) * 0.85f;
            if (t < density)
                ui_draw_text(ui, py, px, 1, d < 0.30f ? ":" : "·", a);
        }
    }
}

void ui_face_panel_draw(ui_ctx_t *ui, int y, int x, int h, int w,
                        const char *role, const char *emotion,
                        const char *emotion_text,
                        const ui_face_provider_t *provider) {
    if (!ui || h < 2 || w < 2) return;
    const char *emo = (emotion && *emotion) ? emotion : "neutral";
    /* No panel/title/border: features only, floating in the
       terminal / over the room, inside the blended oval fade.
       Expression is read off the face, not a label on a box. */
    if (!ui->face_over_room) draw_oval_fade(ui, y, x, h, w);

    const ui_face_image_t *img = NULL;
    if (provider && provider->face_get) img = provider->face_get(role, emo, provider->ud);
    if (img && provider->draw_image) {
        provider->draw_image(ui, y, x, h, w, img, provider->ud);
        return;
    }
    draw_placeholder(ui, y, x, h, w, role, emotion_text);
}
