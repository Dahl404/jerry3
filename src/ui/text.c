/* Jerry-3 UI — UTF-8 text helpers, display-column drawing, box chrome, wrapping. */
#include "text.h"
#include "ui.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

/* ── line lists ─────────────────────────────────────────────────────────── */

void ui_lines_init(ui_lines_t *lines) {
    lines->items = NULL;
    lines->count = 0;
    lines->cap = 0;
}

void ui_lines_free(ui_lines_t *lines) {
    for (int i = 0; i < lines->count; i++) free(lines->items[i].text);
    free(lines->items);
    lines->items = NULL;
    lines->count = 0;
    lines->cap = 0;
}

static void lines_reserve(ui_lines_t *lines, int need) {
    if (need <= lines->cap) return;
    int cap = lines->cap > 0 ? lines->cap * 2 : 32;
    while (cap < need) cap *= 2;
    ui_line_t *items = realloc(lines->items, (size_t)cap * sizeof(*items));
    if (!items) return;
    lines->items = items;
    lines->cap = cap;
}

void ui_lines_push_owned(ui_lines_t *lines, char *text, attr_t attr) {
    lines_reserve(lines, lines->count + 1);
    if (lines->count >= lines->cap) {
        free(text);
        return;
    }
    lines->items[lines->count].text = text ? text : strdup("");
    lines->items[lines->count].attr = attr;
    lines->count++;
}

void ui_lines_push(ui_lines_t *lines, const char *text, attr_t attr) {
    ui_lines_push_owned(lines, strdup(text ? text : ""), attr);
}

/* ── UTF-8 / display columns ────────────────────────────────────────────── */

int ui_utf8_decode(const char *s, uint32_t *cp) {
    const unsigned char *p = (const unsigned char *)s;
    if (!p || p[0] == 0) {
        if (cp) *cp = 0;
        return 0;
    }
    if (p[0] < 0x80) {
        if (cp) *cp = p[0];
        return 1;
    }
    int n;
    uint32_t v;
    if ((p[0] & 0xE0) == 0xC0) {
        v = p[0] & 0x1F;
        n = 2;
    } else if ((p[0] & 0xF0) == 0xE0) {
        v = p[0] & 0x0F;
        n = 3;
    } else if ((p[0] & 0xF8) == 0xF0) {
        v = p[0] & 0x07;
        n = 4;
    } else {
        if (cp) *cp = 0xFFFD;
        return 1;
    }
    for (int i = 1; i < n; i++) {
        if (p[i] == 0 || (p[i] & 0xC0) != 0x80) {
            if (cp) *cp = 0xFFFD;
            return 1;
        }
        v = (v << 6) | (uint32_t)(p[i] & 0x3F);
    }
    if (cp) *cp = v;
    return n;
}

int ui_utf8_encode(uint32_t cp, char out[5]) {
    if (cp < 0x80) {
        out[0] = (char)cp;
        out[1] = 0;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = 0;
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        out[3] = 0;
        return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18));
    out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (char)(0x80 | (cp & 0x3F));
    out[4] = 0;
    return 4;
}

int ui_cp_width(uint32_t cp) {
    if (cp == 0) return 0;
    int w = wcwidth((wchar_t)cp);
    return w < 0 ? 1 : w;
}

int ui_display_width(const char *s) {
    if (!s) return 0;
    int w = 0;
    const char *p = s;
    while (*p) {
        uint32_t cp;
        int n = ui_utf8_decode(p, &cp);
        if (n <= 0) break;
        w += ui_cp_width(cp);
        p += n;
    }
    return w;
}

const char *ui_utf8_nth(const char *s, int index, char buf[8], size_t bufsz) {
    if (bufsz > 0) buf[0] = 0;
    if (!s || index < 0 || bufsz < 2) return buf;
    const char *p = s;
    for (int i = 0; i < index && *p; i++) {
        uint32_t cp;
        int n = ui_utf8_decode(p, &cp);
        if (n <= 0) break;
        p += n;
    }
    if (!*p) return buf;
    uint32_t cp;
    ui_utf8_decode(p, &cp);
    char enc[5];
    int en = ui_utf8_encode(cp, enc);
    if ((size_t)en + 1 > bufsz) return buf;
    memcpy(buf, enc, (size_t)en);
    buf[en] = 0;
    return buf;
}

size_t ui_cols_prefix(const char *s, int max_cols) {
    if (!s || max_cols <= 0) return 0;
    size_t total = 0;
    int w = 0;
    const char *p = s;
    while (*p) {
        uint32_t cp;
        int n = ui_utf8_decode(p, &cp);
        if (n <= 0) break;
        int cw = ui_cp_width(cp);
        if (w + cw > max_cols) break;
        w += cw;
        total += (size_t)n;
        p += n;
    }
    return total;
}

size_t ui_cols_suffix_start(const char *s, int max_cols) {
    if (!s) return 0;
    if (max_cols < 0) max_cols = 0;
    int total_w = ui_display_width(s);
    size_t len = strlen(s);
    size_t off = 0;
    while (off < len && total_w > max_cols) {
        uint32_t cp;
        int n = ui_utf8_decode(s + off, &cp);
        if (n <= 0) break;
        total_w -= ui_cp_width(cp);
        off += (size_t)n;
    }
    return off;
}

/* ── drawing ────────────────────────────────────────────────────────────── */

void ui_draw_text(ui_ctx_t *ui, int y, int x, int max_cols, const char *text, attr_t attr) {
    if (!ui || !ui->scr || !text || !*text || max_cols <= 0) return;
    if (y < 0 || y >= ui->rows || x < 0 || x >= ui->cols) return;
    int avail = ui->cols - x;
    if (max_cols > avail) max_cols = avail;
    size_t n = ui_cols_prefix(text, max_cols);
    if (n == 0) return;
    wattrset(ui->scr, attr);
    /* The lower-right cell returns ERR on some terminals after writing; ignore. */
    mvwaddnstr(ui->scr, y, x, text, (int)n);
    wattrset(ui->scr, A_NORMAL);
}

static void draw_hline(ui_ctx_t *ui, int y, int x, int count, attr_t attr) {
    for (int i = 0; i < count; i++) ui_draw_text(ui, y, x + i, 1, "─", attr);
}

void ui_draw_box(ui_ctx_t *ui, int y, int x, int h, int w, attr_t attr) {
    if (!ui || h < 2 || w < 2) return;
    ui_draw_text(ui, y, x, 1, "╭", attr);
    draw_hline(ui, y, x + 1, w - 2, attr);
    ui_draw_text(ui, y, x + w - 1, 1, "╮", attr);
    for (int r = y + 1; r < y + h - 1; r++) {
        ui_draw_text(ui, r, x, 1, "│", attr);
        ui_draw_text(ui, r, x + w - 1, 1, "│", attr);
    }
    ui_draw_text(ui, y + h - 1, x, 1, "╰", attr);
    draw_hline(ui, y + h - 1, x + 1, w - 2, attr);
    ui_draw_text(ui, y + h - 1, x + w - 1, 1, "╯", attr);
}

void ui_draw_box_titled(ui_ctx_t *ui, int y, int x, int h, int w,
                        const char *title, attr_t attr, attr_t title_attr) {
    ui_draw_box(ui, y, x, h, w, attr);
    if (!title || !*title || h < 2 || w < 8) return;
    char tbuf[256];
    size_t tn = ui_cols_prefix(title, w - 6);
    if (tn > sizeof(tbuf) - 1) tn = sizeof(tbuf) - 1;
    memcpy(tbuf, title, tn);
    tbuf[tn] = 0;
    char line[260];
    snprintf(line, sizeof(line), " %s ", tbuf);
    ui_draw_text(ui, y, x + 2, w - 4, line, title_attr);
}

/* ── word wrapping ──────────────────────────────────────────────────────── */

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
    int w;
    int last_sp;
} wrap_cur_t;

static void wc_append(wrap_cur_t *c, const char *s, size_t n) {
    if (c->len + n + 1 > c->cap) {
        size_t nc = c->cap > 0 ? c->cap * 2 : 64;
        while (nc < c->len + n + 1) nc *= 2;
        char *nb = realloc(c->buf, nc);
        if (!nb) return;
        c->buf = nb;
        c->cap = nc;
    }
    memcpy(c->buf + c->len, s, n);
    c->len += n;
    c->buf[c->len] = 0;
}

static void wc_flush(wrap_cur_t *c, ui_lines_t *out, attr_t attr) {
    if (!c->buf) {
        /* Blank line before any bytes were appended (leading newline). */
        ui_lines_push(out, "", attr);
        c->len = 0;
        c->w = 0;
        c->last_sp = -1;
        return;
    }
    size_t len = c->len;
    while (len > 0 && c->buf[len - 1] == ' ') len--;
    c->buf[len] = 0;
    ui_lines_push(out, c->buf, attr);
    c->len = 0;
    c->w = 0;
    c->last_sp = -1;
    if (c->buf) c->buf[0] = 0;
}

static void push_trimmed(ui_lines_t *out, char *text, attr_t attr) {
    size_t len = strlen(text);
    while (len > 0 && text[len - 1] == ' ') len--;
    text[len] = 0;
    ui_lines_push_owned(out, text, attr);
}

void ui_wrap_text(const char *text, int width, ui_lines_t *out, attr_t attr) {
    if (width < 1) width = 1;
    if (!text) text = "";
    wrap_cur_t c = {0};
    int emitted = 0;
    const char *p = text;
    while (*p) {
        uint32_t cp;
        int n = ui_utf8_decode(p, &cp);
        if (n <= 0) break;
        if (cp == '\r') {
            p += n;
            continue;
        }
        if (cp == '\n') {
            wc_flush(&c, out, attr);
            emitted = 1;
            p += n;
            continue;
        }
        if (cp == ' ' || cp == '\t') {
            if (c.len > 0 && c.buf[c.len - 1] != ' ') {
                wc_append(&c, " ", 1);
                c.last_sp = (int)c.len - 1;
                c.w += 1;
            }
            p += n;
            continue;
        }
        int cw = ui_cp_width(cp);
        char enc[5];
        int en = ui_utf8_encode(cp, enc);
        size_t cp_off = c.len;
        wc_append(&c, enc, (size_t)en);
        c.w += cw;
        if (c.w > width) {
            if (c.last_sp > 0) {
                size_t brk = (size_t)c.last_sp;
                char *prefix = malloc(brk + 1);
                if (prefix) {
                    memcpy(prefix, c.buf, brk);
                    prefix[brk] = 0;
                    push_trimmed(out, prefix, attr);
                    emitted = 1;
                }
                size_t rem_start = brk + 1;
                size_t rem_len = c.len - rem_start;
                memmove(c.buf, c.buf + rem_start, rem_len);
                c.len = rem_len;
                c.buf[c.len] = 0;
                c.w = ui_display_width(c.buf);
                c.last_sp = -1;
                for (size_t i = 0; i < c.len; i++)
                    if (c.buf[i] == ' ') c.last_sp = (int)i;
                if (c.w > width && c.len > (size_t)en) {
                    size_t keep = c.len - (size_t)en;
                    if (keep > 0 && c.buf[keep - 1] != ' ') {
                        char *head = malloc(keep + 1);
                        if (head) {
                            memcpy(head, c.buf, keep);
                            head[keep] = 0;
                            push_trimmed(out, head, attr);
                            emitted = 1;
                        }
                        memmove(c.buf, c.buf + keep, (size_t)en);
                        c.len = (size_t)en;
                        c.w = cw;
                        c.buf[c.len] = 0;
                        c.last_sp = -1;
                    }
                }
            } else if (cp_off > 0) {
                size_t keep = cp_off;
                char *head = malloc(keep + 1);
                if (head) {
                    memcpy(head, c.buf, keep);
                    head[keep] = 0;
                    push_trimmed(out, head, attr);
                    emitted = 1;
                }
                memmove(c.buf, c.buf + keep, (size_t)en);
                c.len = (size_t)en;
                c.w = cw;
                c.buf[c.len] = 0;
                c.last_sp = -1;
            }
        }
        p += n;
    }
    if (c.len > 0 || c.buf) {
        size_t len = c.len;
        while (len > 0 && c.buf[len - 1] == ' ') len--;
        c.buf[len] = 0;
        if (len > 0 || !emitted) {
            ui_lines_push(out, c.buf, attr);
            emitted = 1;
        }
    }
    if (!emitted) ui_lines_push(out, "", attr);
    free(c.buf);
}

void ui_fmt_tokens(int n, char *buf, size_t bufsz) {
    if (n >= 1000000)
        snprintf(buf, bufsz, "%.1fM", (double)n / 1000000.0);
    else if (n >= 1000)
        snprintf(buf, bufsz, "%.1fk", (double)n / 1000.0);
    else
        snprintf(buf, bufsz, "%d", n);
}
