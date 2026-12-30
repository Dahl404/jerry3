/* Jerry-3 UI — layout computation (phone-first full/compact switch). */
#include "layout.h"
#include "ui_types.h"

#include <string.h>

void ui_layout_compute(int rows, int cols, bool face_enabled, bool has_todos,
                       int chat_threshold, ui_layout_t *out) {
    ui_layout_compute_q(rows, cols, face_enabled, has_todos, chat_threshold, 0, out);
}

void ui_layout_compute_q(int rows, int cols, bool face_enabled, bool has_todos,
                         int chat_threshold, int n_queued, ui_layout_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->rows = rows;
    out->cols = cols;
    /* The input bar is the only chrome: a 3-row bar at the very
       bottom in every mode. The room (or, with /log on, the full
       log) fills everything above it. No status bar, no work
       strip, no queue strip -- queued papers sit in the room and
       the input-bar hint carries busy/queue/dialogue state. */
    out->input_y = rows - 3;
    out->status_y = rows - 3; /* legacy field: no status bar drawn */

    int min_rows = face_enabled ? UI_MIN_ROWS_FACE : UI_MIN_ROWS_NOFACE;
    int min_cols = face_enabled ? UI_MIN_COLS_FACE : UI_MIN_COLS_NOFACE;
    if (rows < min_rows || cols < min_cols) {
        out->too_small = 1;
        return;
    }

    (void)n_queued; /* queue lives on the room papers + input hint */
    int avail = rows - 3; /* everything above the input bar */
    out->queue_h = 0;
    out->queue_y = avail;

    if (face_enabled) {
        /* Room spans the full width and every row above the input
           bar. Face floats in it at room depth; zooming out grows
           room, face (LOD follows panel width) and the monitor
           together. */
        int face_h = avail;
        if (face_h < 3) face_h = 3;
        out->face_visible = 1;
        out->face_y = 0;
        out->face_x = 0;
        out->face_h = face_h;
        out->face_w = cols;
        out->chat_y = face_h;
        out->chat_h = 0; /* no work strip: /log on for the full log */
        out->chat_w = cols;
    } else {
        int todo_w = 0;
        if (has_todos) {
            todo_w = cols / 5;
            if (todo_w < 24) todo_w = 24;
            if (todo_w > 30) todo_w = 30;
            if (todo_w > cols - 8) todo_w = cols - 8;
            if (todo_w < 8) todo_w = 0;
        }
        out->chat_y = 0;
        out->chat_h = avail;
        out->chat_w = cols - todo_w;
        if (todo_w > 0) {
            out->todo_visible = 1;
            out->todo_x = cols - todo_w;
            out->todo_y = 0;
            out->todo_h = avail;
            out->side_visible = 1; out->side_x = out->todo_x;
            out->side_y = 0; out->side_w = todo_w; out->side_h = avail;
            out->todo_w = todo_w;
        }
    }

    out->chat_visible_rows = out->chat_h - 2;
    if (out->chat_visible_rows < 0) out->chat_visible_rows = 0;
    int threshold = chat_threshold > 0 ? chat_threshold : UI_DEFAULT_CHAT_THRESHOLD;
    out->full_view = out->chat_visible_rows >= threshold;
}
