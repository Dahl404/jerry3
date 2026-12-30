/* Jerry-3 UI — todo sidebar (plan). */
#include "todo.h"
#include "text.h"

#include <stdio.h>
#include <string.h>

void ui_todo_draw(ui_ctx_t *ui, const ui_state_t *state, int y, int x, int h, int w) {
    if (!ui || !state || h < 2 || w < 4) return;
    attr_t border = ui_col(UI_COL_BORDER) | A_DIM;
    ui_draw_box_titled(ui, y, x, h, w, "plan", border, border);

    int iw = w - 3;
    if (iw < 1) iw = 1;
    int row = y + 1;
    for (int i = 0; i < state->n_todos && row < y + h - 1; i++, row++) {
        const ui_todo_t *t = &state->todos[i];
        int slot;
        const char *glyph;
        attr_t extra;
        if (t->done) {
            slot = UI_COL_TD;
            glyph = "✓";
            extra = A_DIM;
        } else if (t->active) {
            slot = UI_COL_TH;
            glyph = "▶";
            extra = A_BOLD;
        } else {
            switch (t->priority) {
            case UI_PRI_HIGH:
                slot = UI_COL_TH;
                glyph = "●";
                extra = A_BOLD;
                break;
            case UI_PRI_MED:
                slot = UI_COL_TM;
                glyph = "◐";
                extra = A_NORMAL;
                break;
            default:
                slot = UI_COL_TL;
                glyph = "○";
                extra = A_DIM;
                break;
            }
        }
        char line[512];
        snprintf(line, sizeof(line), " %s %s", glyph, t->text ? t->text : "");
        if (ui_display_width(line) > iw) {
            size_t n = ui_cols_prefix(line, iw - 1);
            char tmp[512];
            size_t copy = n < sizeof(tmp) - 4 ? n : sizeof(tmp) - 4;
            memcpy(tmp, line, copy);
            tmp[copy] = 0;
            snprintf(line, sizeof(line), "%s…", tmp);
        }
        ui_draw_text(ui, row, x + 1, iw, line, ui_col(slot) | extra);
    }
}

void ui_side_draw(ui_ctx_t *ui, const ui_state_t *state, int y, int x, int h, int w) {
    if (!ui || !state || h < 2 || w < 8) return;
    attr_t border = ui_col(UI_COL_BORDER) | A_DIM;
    const char *title = state->n_todos > 0 ? "plan" : "jerry";
    ui_draw_box_titled(ui, y, x, h, w, title, border, border);
    int iw = w - 3;
    if (iw < 1) iw = 1;
    int row = y + 1;
    int bottom = y + h - 1;
    /* Queued messages render in the full-width strip above status
       (layout.c), not here: side column is plan + emotion only. */
    for (int i = 0; i < state->n_todos && row < bottom; i++, row++) {
        const ui_todo_t *t = &state->todos[i];
        int slot; const char *glyph; attr_t extra;
        if (t->done) { slot = UI_COL_TD; glyph = "✓"; extra = A_DIM; }
        else if (t->active) { slot = UI_COL_TH; glyph = "▶"; extra = A_BOLD; }
        else if (t->priority == UI_PRI_HIGH) { slot = UI_COL_TH; glyph = "●"; extra = A_BOLD; }
        else if (t->priority == UI_PRI_MED) { slot = UI_COL_TM; glyph = "◐"; extra = A_NORMAL; }
        else { slot = UI_COL_TL; glyph = "○"; extra = A_DIM; }
        char line[512];
        snprintf(line, sizeof(line), " %s %s", glyph, t->text ? t->text : "");
        if (ui_display_width(line) > iw) {
            size_t n = ui_cols_prefix(line, iw - 1);
            char tmp[512];
            size_t copy = n < sizeof(tmp) - 4 ? n : sizeof(tmp) - 4;
            memcpy(tmp, line, copy); tmp[copy] = 0;
            snprintf(line, sizeof(line), "%s…", tmp);
        }
        ui_draw_text(ui, row, x + 1, iw, line, ui_col(slot) | extra);
    }
    if (state->emotion_text && *state->emotion_text && row + 1 < bottom) {
        row++;
        ui_lines_t lines; ui_lines_init(&lines);
        ui_wrap_text(state->emotion_text, iw, &lines, ui_col(UI_COL_MUTED) | A_DIM);
        for (int i = 0; i < lines.count && row < bottom; i++, row++)
            ui_draw_text(ui, row, x + 1, iw, lines.items[i].text, lines.items[i].attr);
        ui_lines_free(&lines);
    }
}
