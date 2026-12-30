/* Jerry-3 UI — 3-row input bar with slash-command hint. */
#include "input_bar.h"
#include "text.h"
#include "theme.h"

#include <stdio.h>
#include <string.h>

void ui_input_draw(ui_ctx_t *ui, int y, int cols) {
    if (!ui || y < 0 || cols < 6) return;
    if (cols > ui->cols) cols = ui->cols;

    int slash = ui->input[0] == '/';
    char hint_buf[160];
    const char *hint;
    if (ui->hint_flash[0] && ui->frame < ui->hint_flash_until)
        hint = ui->hint_flash;
    else if (slash) hint = "/log on|off  /help  /theme  /face  /quit";
    else if (ui->queue_focus)
        hint = "queue: \u2191\u2193 select \u00b7 Enter edit \u00b7 Del delete \u00b7 Tab/F2 back";
    else if (ui->log_mode) hint = "log \u00b7 /log off to go back \u00b7 \u2191\u2193 scroll";
    else if (ui->dlg_waiting)
        hint = "\u25bc space: next \u00b7 type + Enter to reply";
    else if (ui->n_queued > 0) {
        snprintf(hint_buf, sizeof(hint_buf),
                 "%d queued \u00b7 Tab/F2 edit queue \u00b7 Enter %s",
                 ui->n_queued, ui->busy ? "queue more" : "send");
        hint = hint_buf;
    } else if (ui->busy && ui->status_hint[0]) {
        snprintf(hint_buf, sizeof(hint_buf),
                 "%s \u2014 Enter queues your message", ui->status_hint);
        hint = hint_buf;
    } else if (ui->busy) hint = "working \u2014 Enter queues your message";
    else hint = "Enter send \u00b7 /log on \u00b7 /help";
    attr_t bd = ui_col(UI_COL_BORDER) | (ui->queue_focus ? A_BOLD : A_DIM);
    ui_draw_box_titled(ui, y, 0, 3, cols, hint, bd, bd);

    const char *prompt = " ›  ";
    int pw = ui_display_width(prompt);
    ui_draw_text(ui, y + 1, 1, cols - 3, prompt, ui_col(UI_COL_INP_PRE) | A_BOLD);

    int avail = cols - pw - 3;
    if (avail < 1) avail = 1;
    size_t start = ui_cols_suffix_start(ui->input, avail);
    const char *disp = ui->input + start;
    int dw = ui_display_width(disp);
    if (dw > avail) dw = avail;
    ui_draw_text(ui, y + 1, 1 + pw, avail, disp, ui_col(UI_COL_INP_TXT));

    int cx = 1 + pw + dw;
    if (cx > cols - 2) cx = cols - 2;
    if (cx < 0) cx = 0;
    wmove(ui->scr, y + 1, cx);
    curs_set(1);
}
