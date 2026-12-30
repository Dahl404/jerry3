/* Jerry-3 UI — unified feed (full) and compact chat-only feed. */
#include "feed.h"
#include "text.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Animated glyphs for think entries in the feed (cycle per frame). */
static const char THINK_FEED[] = "◌◍◎●◉◎◍◌";

/* ── small string helpers ───────────────────────────────────────────────── */

static void append_repeat(char *dst, size_t cap, size_t *len,
                          const char *glyph, int count) {
    size_t gl = strlen(glyph);
    for (int i = 0; i < count; i++) {
        if (*len + gl + 1 > cap) return;
        memcpy(dst + *len, glyph, gl);
        *len += gl;
        dst[*len] = 0;
    }
}

static void append_str(char *dst, size_t cap, size_t *len, const char *s) {
    if (!s) return;
    size_t n = strlen(s);
    if (*len + n + 1 > cap) n = cap - *len - 1;
    memcpy(dst + *len, s, n);
    *len += n;
    dst[*len] = 0;
}

static int cp_count(const char *s) {
    int n = 0;
    while (s && *s) {
        uint32_t cp;
        int b = ui_utf8_decode(s, &cp);
        if (b <= 0) break;
        s += b;
        n++;
    }
    return n;
}

/* Push wrapped text with a first-line prefix and a continuation prefix. */
static void push_wrapped(ui_lines_t *out, const char *text,
                         const char *prefix, const char *cont_prefix,
                         int iw, attr_t attr) {
    int pw = ui_display_width(prefix);
    int cw = ui_display_width(cont_prefix);
    int maxp = pw > cw ? pw : cw;
    int w = iw - maxp;
    if (w < 1) w = 1;
    ui_lines_t chunks;
    ui_lines_init(&chunks);
    ui_wrap_text(text ? text : "", w, &chunks, attr);
    for (int i = 0; i < chunks.count; i++) {
        const char *px = (i == 0) ? prefix : cont_prefix;
        size_t pl = strlen(px);
        size_t tl = strlen(chunks.items[i].text);
        char *line = malloc(pl + tl + 1);
        if (!line) continue;
        memcpy(line, px, pl);
        memcpy(line + pl, chunks.items[i].text, tl + 1);
        ui_lines_push_owned(out, line, attr);
    }
    ui_lines_free(&chunks);
}

/* ── full feed builder ──────────────────────────────────────────────────── */

typedef struct {
    ui_lines_t out;
    int iw;
    int frame;
    char **tool_buf;
    int tool_n;
    int tool_cap;
    attr_t a_user_lbl, a_user_txt, a_jerry_lbl, a_jerry_txt;
    attr_t a_tool_bdr, a_tool_txt, a_think, a_error, a_worker;
    attr_t a_info, a_stream, a_system, a_other, a_sep;
} feed_builder_t;

static void tool_push(feed_builder_t *b, const char *line) {
    if (b->tool_n == b->tool_cap) {
        int nc = b->tool_cap > 0 ? b->tool_cap * 2 : 8;
        char **nb = realloc(b->tool_buf, (size_t)nc * sizeof(*nb));
        if (!nb) return;
        b->tool_buf = nb;
        b->tool_cap = nc;
    }
    b->tool_buf[b->tool_n++] = strdup(line ? line : "");
}

static void tool_free(feed_builder_t *b) {
    for (int i = 0; i < b->tool_n; i++) free(b->tool_buf[i]);
    b->tool_n = 0;
}

static void tool_row(feed_builder_t *b, int inner, const char *chunk, attr_t attr) {
    int cellw = inner - 2;
    if (cellw < 0) cellw = 0;
    int dw = ui_display_width(chunk);
    int pad = cellw - dw;
    if (pad < 0) pad = 0;
    size_t clen = strlen(chunk);
    /* "  │ " is 6 bytes and " │" is 4 bytes (UTF-8 box glyphs). */
    char *line = malloc(6 + clen + (size_t)pad + 4 + 1);
    if (!line) return;
    memcpy(line, "  │ ", 6);
    memcpy(line + 6, chunk, clen);
    memset(line + 6 + clen, ' ', (size_t)pad);
    memcpy(line + 6 + clen + pad, " │", 4);
    line[6 + clen + (size_t)pad + 4] = 0;
    ui_lines_push_owned(&b->out, line, attr);
}

static void flush_tool(feed_builder_t *b) {
    if (b->tool_n == 0) return;
    int inner = b->iw - 4;
    if (inner < 2) inner = 2;
    int cellw = inner - 2;

    size_t cap = (size_t)inner * 4 + 32;
    char *buf = malloc(cap);
    if (buf) {
        size_t len = 0;
        buf[0] = 0;
        append_str(buf, cap, &len, "  ╭");
        append_repeat(buf, cap, &len, "─", inner);
        append_str(buf, cap, &len, "╮");
        ui_lines_push(&b->out, buf, b->a_tool_bdr);

        for (int i = 0; i < b->tool_n; i++) {
            const char *tl = b->tool_buf[i];
            if (!tl || !*tl) {
                tool_row(b, inner, "", b->a_tool_txt);
                continue;
            }
            if (ui_display_width(tl) <= cellw) {
                tool_row(b, inner, tl, b->a_tool_txt);
                continue;
            }
            ui_lines_t chunks;
            ui_lines_init(&chunks);
            ui_wrap_text(tl, cellw > 0 ? cellw : 1, &chunks, b->a_tool_txt);
            for (int j = 0; j < chunks.count; j++)
                tool_row(b, inner, chunks.items[j].text, b->a_tool_txt);
            ui_lines_free(&chunks);
        }

        len = 0;
        buf[0] = 0;
        append_str(buf, cap, &len, "  ╰");
        append_repeat(buf, cap, &len, "─", inner);
        append_str(buf, cap, &len, "╯");
        ui_lines_push(&b->out, buf, b->a_tool_bdr);
        free(buf);
    }
    tool_free(b);
}

static const char *maybe_ts(const ui_event_t *ev) {
    return (ev->ts && *ev->ts) ? ev->ts : NULL;
}

static void build_full_feed(ui_ctx_t *ui, const ui_state_t *st, int iw, ui_lines_t *out) {
    feed_builder_t b;
    memset(&b, 0, sizeof(b));
    b.iw = iw;
    b.frame = ui->frame;
    ui_lines_init(&b.out);
    b.a_user_lbl = ui_col(UI_COL_USER_LBL) | A_BOLD;
    b.a_user_txt = ui_col(UI_COL_USER_TXT);
    b.a_jerry_lbl = ui_col(UI_COL_JERRY_LBL) | A_BOLD;
    b.a_jerry_txt = ui_col(UI_COL_JERRY_TXT);
    b.a_tool_bdr = ui_col(UI_COL_TOOL_BDR) | A_DIM;
    b.a_tool_txt = ui_col(UI_COL_TOOL_TXT) | A_DIM;
    b.a_think = ui_col(UI_COL_THINK) | A_DIM;
    b.a_error = ui_col(UI_COL_ERROR) | A_BOLD;
    b.a_worker = ui_col(UI_COL_WORKER);
    b.a_info = ui_col(UI_COL_INFO) | A_DIM;
    b.a_stream = ui_col(UI_COL_STREAM);
    b.a_system = ui_col(UI_COL_MUTED) | A_DIM;
    b.a_other = ui_col(UI_COL_MUTED) | A_DIM;
    b.a_sep = ui_col(UI_COL_SEP) | A_DIM;

    const char *role = (st && st->role && *st->role) ? st->role : "assistant";
    char glyph_buf[8];
    const char *think_glyph = ui_utf8_nth(THINK_FEED, ui->frame % cp_count(THINK_FEED),
                                          glyph_buf, sizeof(glyph_buf));
    char think_px[16];
    snprintf(think_px, sizeof(think_px), "  %s ", think_glyph);

    for (int i = 0; st && i < st->n_events; i++) {
        const ui_event_t *ev = &st->events[i];
        const char *ts = maybe_ts(ev);
        char label[256];

        switch (ev->kind) {
        case UI_EVT_USER: {
            flush_tool(&b);
            ui_lines_push(&b.out, "", b.a_sep);
            if (ts) snprintf(label, sizeof(label), "you  ·  %s", ts);
            else snprintf(label, sizeof(label), "you");
            ui_lines_push(&b.out, label, b.a_user_lbl);
            push_wrapped(&b.out, ev->text, "  ", "     ", iw, b.a_user_txt);
            char dash[256];
            size_t dl = 0;
            dash[0] = 0;
            int nd = iw - 4;
            if (nd > 40) nd = 40;
            if (nd < 0) nd = 0;
            append_str(dash, sizeof(dash), &dl, "  ");
            append_repeat(dash, sizeof(dash), &dl, "╌", nd);
            ui_lines_push(&b.out, dash, b.a_sep);
            break;
        }
        case UI_EVT_ASSISTANT: {
            flush_tool(&b);
            const char *expr = (ev->expression && *ev->expression) ? ev->expression : NULL;
            if (expr && ts)
                snprintf(label, sizeof(label), "%s  %s  ·  %s", role, expr, ts);
            else if (expr)
                snprintf(label, sizeof(label), "%s  %s", role, expr);
            else if (ts)
                snprintf(label, sizeof(label), "%s  ·  %s", role, ts);
            else
                snprintf(label, sizeof(label), "%s", role);
            ui_lines_push(&b.out, label, b.a_jerry_lbl);
            const char *text = (ev->text && *ev->text) ? ev->text : "(thinking...)";
            push_wrapped(&b.out, text, "  ", "     ", iw, b.a_jerry_txt);
            ui_lines_push(&b.out, "", b.a_sep);
            break;
        }
        case UI_EVT_TOOL: {
            if (ts) snprintf(label, sizeof(label), "⬡ %s  ·  %s", ev->text ? ev->text : "", ts);
            else snprintf(label, sizeof(label), "⬡ %s", ev->text ? ev->text : "");
            tool_push(&b, label);
            break;
        }
        case UI_EVT_RESULT: {
            if (b.tool_n > 0) {
                tool_push(&b, "");
                int inner = b.iw - 4;
                if (inner < 2) inner = 2;
                int cellw = inner - 2;
                int wrapw = cellw - 2;
                if (wrapw < 1) wrapw = 1;
                ui_lines_t chunks;
                ui_lines_init(&chunks);
                ui_wrap_text(ev->text ? ev->text : "", wrapw, &chunks, b.a_tool_txt);
                for (int j = 0; j < chunks.count; j++) {
                    size_t cl = strlen(chunks.items[j].text);
                    char *ln = malloc(cl + 3);
                    if (ln) {
                        ln[0] = ' ';
                        ln[1] = ' ';
                        memcpy(ln + 2, chunks.items[j].text, cl + 1);
                        tool_push(&b, ln);
                        free(ln);
                    }
                }
                ui_lines_free(&chunks);
            } else {
                push_wrapped(&b.out, ev->text, "  ", "  ", iw, b.a_tool_txt);
            }
            break;
        }
        case UI_EVT_THINK:
            flush_tool(&b);
            push_wrapped(&b.out, ev->text, think_px, "    ", iw, b.a_think);
            break;
        case UI_EVT_STREAM:
            flush_tool(&b);
            push_wrapped(&b.out, ev->text, "  ", "  ", iw, b.a_stream);
            break;
        case UI_EVT_ERROR:
            flush_tool(&b);
            push_wrapped(&b.out, ev->text, "  ✕ ", "    ", iw, b.a_error);
            break;
        case UI_EVT_WORKER:
            flush_tool(&b);
            push_wrapped(&b.out, ev->text, "  ◈ ", "    ", iw, b.a_worker);
            break;
        case UI_EVT_SYSTEM:
            flush_tool(&b);
            push_wrapped(&b.out, ev->text, "  ◆ ", "    ", iw, b.a_system);
            break;
        case UI_EVT_INFO:
            flush_tool(&b);
            push_wrapped(&b.out, ev->text, "  ◦ ", "    ", iw, b.a_info);
            break;
        default:
            flush_tool(&b);
            push_wrapped(&b.out, ev->text, "    ", "    ", iw, b.a_other);
            break;
        }
    }
    flush_tool(&b);
    free(b.tool_buf);

    if (b.out.count == 0)
        ui_lines_push(&b.out, "  start typing below  ·  /help for commands",
                      ui_col(UI_COL_MUTED) | A_DIM);

    /* move lines out */
    out->items = b.out.items;
    out->count = b.out.count;
    out->cap = b.out.cap;
}

/* ── full feed draw ─────────────────────────────────────────────────────── */

void ui_feed_draw_full(ui_ctx_t *ui, const ui_state_t *state,
                       int y, int x, int h, int w) {
    if (!ui || h < 2 || w < 4) return;
    attr_t border = ui_col(UI_COL_BORDER) | A_DIM;
    ui_draw_box(ui, y, x, h, w, border);

    int iw = w - 4;
    if (iw < 1) iw = 1;
    int ih = h - 2;
    if (ih < 1) return;

    ui_lines_t lines;
    ui_lines_init(&lines);
    build_full_feed(ui, state, iw, &lines);
    int total = lines.count;
    int max_scroll = total > ih ? total - ih : 0;
    if (ui->feed_scroll > max_scroll) ui->feed_scroll = max_scroll;
    if (ui->feed_scroll < 0) ui->feed_scroll = 0;
    int start = total - ih - ui->feed_scroll;
    if (start < 0) start = 0;

    for (int i = 0; i < ih && start + i < total; i++)
        ui_draw_text(ui, y + 1 + i, x + 2, iw,
                     lines.items[start + i].text, lines.items[start + i].attr);

    if (total > ih) {
        int sbx = x + w - 2;
        int thumb = ih - 1;
        if (max_scroll > 0)
            thumb = ih - 1 - (int)((double)ui->feed_scroll / (double)max_scroll * (double)(ih - 1));
        if (thumb < 0) thumb = 0;
        if (thumb > ih - 1) thumb = ih - 1;
        attr_t sb_a = ui_col(UI_COL_SCROLL) | A_DIM;
        for (int r = 0; r < ih; r++)
            ui_draw_text(ui, y + 1 + r, sbx, 1, r == thumb ? "▐" : "╎", sb_a);
    }
    ui_lines_free(&lines);
}

/* ── compact chat feed ──────────────────────────────────────────────────── */

typedef struct {
    char *text;
    char label[64];
    int label_w;
    int first;
    int is_user;
} compact_line_t;

typedef struct {
    compact_line_t *items;
    int count;
    int cap;
} compact_lines_t;

static void compact_push(compact_lines_t *cl, const char *text,
                         const char *label, int first, int is_user) {
    if (cl->count == cl->cap) {
        int nc = cl->cap > 0 ? cl->cap * 2 : 16;
        compact_line_t *ni = realloc(cl->items, (size_t)nc * sizeof(*ni));
        if (!ni) return;
        cl->items = ni;
        cl->cap = nc;
    }
    compact_line_t *it = &cl->items[cl->count++];
    memset(it, 0, sizeof(*it));
    it->text = strdup(text ? text : "");
    snprintf(it->label, sizeof(it->label), "%s", label ? label : "");
    it->label_w = ui_display_width(it->label);
    it->first = first;
    it->is_user = is_user;
}

static void compact_free(compact_lines_t *cl) {
    for (int i = 0; i < cl->count; i++) free(cl->items[i].text);
    free(cl->items);
    cl->items = NULL;
    cl->count = 0;
    cl->cap = 0;
}

void ui_feed_draw_compact(ui_ctx_t *ui, const ui_state_t *state,
                          int y, int x, int h, int w) {
    if (!ui || h < 2 || w < 4) return;
    attr_t border = ui_col(UI_COL_BORDER) | A_DIM;
    ui_draw_box(ui, y, x, h, w, border);

    int iw = w - 4;
    if (iw < 1) iw = 1;
    int ih = h - 2;
    if (ih < 1) return;

    const char *role = (state && state->role && *state->role) ? state->role : "assistant";
    char asst_label[80];
    snprintf(asst_label, sizeof(asst_label), "%s: ", role);

    compact_lines_t cl;
    memset(&cl, 0, sizeof(cl));
    for (int i = 0; state && i < state->n_events; i++) {
        const ui_event_t *ev = &state->events[i];
        if (ev->kind != UI_EVT_USER && ev->kind != UI_EVT_ASSISTANT) continue;
        int is_user = ev->kind == UI_EVT_USER;
        const char *label = is_user ? "you: " : asst_label;
        int lw = ui_display_width(label);
        int wrapw = iw - 2 - lw;
        if (wrapw < 1) wrapw = 1;
        const char *text = (ev->text && *ev->text) ? ev->text
                          : (is_user ? "" : "(thinking...)");
        ui_lines_t chunks;
        ui_lines_init(&chunks);
        ui_wrap_text(text, wrapw, &chunks, 0);
        for (int j = 0; j < chunks.count; j++) {
            compact_push(&cl, chunks.items[j].text, label, j == 0, is_user);
        }
        ui_lines_free(&chunks);
    }

    int total = cl.count;
    int max_scroll = total > ih ? total - ih : 0;
    if (ui->chat_scroll > max_scroll) ui->chat_scroll = max_scroll;
    if (ui->chat_scroll < 0) ui->chat_scroll = 0;
    int start = total - ih - ui->chat_scroll;
    if (start < 0) start = 0;

    if (total == 0 && ih > 0) {
        ui_draw_text(ui, y + 1, x + 2, iw,
                     "  start typing below  ·  /help for commands",
                     ui_col(UI_COL_MUTED) | A_DIM);
    }

    for (int i = 0; i < ih && start + i < total; i++) {
        compact_line_t *ln = &cl.items[start + i];
        int row = y + 1 + i;
        if (ln->first) {
            attr_t lbl_attr = ln->is_user
                ? ui_col(UI_COL_USER_LBL) | A_BOLD
                : ui_col(UI_COL_JERRY_LBL) | A_BOLD;
            attr_t txt_attr = ln->is_user
                ? ui_col(UI_COL_USER_TXT)
                : ui_col(UI_COL_JERRY_TXT);
            ui_draw_text(ui, row, x + 2, iw - 2, ln->label, lbl_attr);
            int tx = x + 2 + ln->label_w;
            int tcols = iw - 2 - ln->label_w;
            if (tcols > 0)
                ui_draw_text(ui, row, tx, tcols, ln->text, txt_attr);
        } else {
            attr_t txt_attr = ln->is_user
                ? ui_col(UI_COL_USER_TXT)
                : ui_col(UI_COL_JERRY_TXT);
            int tx = x + 2 + ln->label_w;
            int tcols = iw - 2 - ln->label_w;
            if (tcols > 0)
                ui_draw_text(ui, row, tx, tcols, ln->text, txt_attr);
        }
    }
    compact_free(&cl);
}
