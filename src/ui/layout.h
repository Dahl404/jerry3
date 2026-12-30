/* Jerry-3 UI — layout computation (phone-first full/compact switch). */
#ifndef JERRY3_UI_LAYOUT_H
#define JERRY3_UI_LAYOUT_H

#include <stdbool.h>

typedef struct {
    int rows, cols;
    int status_y;      /* row H-4 */
    int input_y;       /* rows H-3..H-1 */
    int face_visible;
    int face_y, face_x, face_h, face_w;
    int todo_visible;
    int todo_y, todo_x, todo_h, todo_w;
    int side_visible;   /* side column: plan + emotion (only if plan) */
    int side_y, side_x, side_h, side_w;
    int queue_y, queue_h; /* queued strip above status, always when queued */
    int chat_y, chat_h, chat_w;
    int chat_visible_rows; /* chat_h - 2 (borders) */
    int full_view;         /* 1 = full unified feed, 0 = compact chat-only feed */
    int too_small;         /* 1 = below minimum terminal size */
} ui_layout_t;

/* Computes the phone-first layout: status row H-4, 3-row input bar, queued
   strip (when queued), face panel scaling with the terminal (no absolute
   ceiling; width follows ~2:1 art aspect, centred), chat bounded to
   avail/3 (8..18 rows), plan sidebar only when there is a plan, and the
   full/compact switch at chat_threshold rows. */
void ui_layout_compute(int rows, int cols, bool face_enabled, bool has_todos,
                       int chat_threshold, ui_layout_t *out);
void ui_layout_compute_q(int rows, int cols, bool face_enabled, bool has_todos,
                         int chat_threshold, int n_queued, ui_layout_t *out);

#endif /* JERRY3_UI_LAYOUT_H */
