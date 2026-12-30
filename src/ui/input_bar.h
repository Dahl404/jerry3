/* Jerry-3 UI — 3-row input bar with slash-command hint. */
#ifndef JERRY3_UI_INPUT_BAR_H
#define JERRY3_UI_INPUT_BAR_H

#include "ui.h"

/* Draw the 3-row input box at row y (y..y+2, width cols) with the hint on the top
   border switching to the command list when the buffer starts with '/'. */
void ui_input_draw(ui_ctx_t *ui, int y, int cols);

#endif /* JERRY3_UI_INPUT_BAR_H */
