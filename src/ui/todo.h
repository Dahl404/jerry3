/* Jerry-3 UI — todo sidebar (plan). */
#ifndef JERRY3_UI_TODO_H
#define JERRY3_UI_TODO_H

#include "ui_types.h"
#include "ui.h"

/* Draw the plan box at (y, x) with height h, width w: priority glyphs ● ◐ ○ and ✓ done. */
void ui_todo_draw(ui_ctx_t *ui, const ui_state_t *state, int y, int x, int h, int w);
/* Right column: plan (if any), queued messages, emotion readout. */
void ui_side_draw(ui_ctx_t *ui, const ui_state_t *state, int y, int x, int h, int w);

#endif /* JERRY3_UI_TODO_H */
