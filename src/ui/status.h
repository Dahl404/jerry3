/* Jerry-3 UI — status bar (spinner, thinking phrase, loading bar, role, clock). */
#ifndef JERRY3_UI_STATUS_H
#define JERRY3_UI_STATUS_H

#include "ui_types.h"
#include "ui.h"

/* Draw the info row above the input bar: spinner + thinking phrase/label
   (status_text, when set, overrides the default WORKING/CUSTOM label),
   12-char loading bar, then right segments (expression · role · ctx · tps ·
   theme · HH:MM), dropping optional segments and shrinking to fit the width. */
void ui_status_draw(ui_ctx_t *ui, const ui_state_t *state, int y, int cols);

#endif /* JERRY3_UI_STATUS_H */
