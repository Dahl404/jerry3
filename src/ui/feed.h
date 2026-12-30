/* Jerry-3 UI — unified feed (full) and compact chat-only feed. */
#ifndef JERRY3_UI_FEED_H
#define JERRY3_UI_FEED_H

#include "ui_types.h"
#include "ui.h"

/* Full view: merged chat + logs/tools/think/errors with Jerry's glyph vocabulary,
   boxed tool calls, scrollbar and scroll state (feed_scroll). */
void ui_feed_draw_full(ui_ctx_t *ui, const ui_state_t *state,
                       int y, int x, int h, int w);

/* Compact view: chat-only feed (you:/<role>:), wrapped, scroll state (chat_scroll). */
void ui_feed_draw_compact(ui_ctx_t *ui, const ui_state_t *state,
                          int y, int x, int h, int w);

#endif /* JERRY3_UI_FEED_H */
