/* Jerry-3 UI — UTF-8 text helpers, display-column drawing, box chrome, wrapping. */
#ifndef JERRY3_UI_TEXT_H
#define JERRY3_UI_TEXT_H

#include <stddef.h>
#include <stdint.h>
#include <curses.h>

struct ui_ctx;
typedef struct ui_ctx ui_ctx_t;

/* One rendered line: text + colour/attribute. */
typedef struct {
    char *text;
    attr_t attr;
} ui_line_t;

typedef struct {
    ui_line_t *items;
    int count;
    int cap;
} ui_lines_t;

void ui_lines_init(ui_lines_t *lines);
void ui_lines_free(ui_lines_t *lines);
void ui_lines_push(ui_lines_t *lines, const char *text, attr_t attr);
void ui_lines_push_owned(ui_lines_t *lines, char *text, attr_t attr);

/* UTF-8 helpers. Decode returns bytes consumed (>=1); invalid bytes yield U+FFFD. */
int ui_utf8_decode(const char *s, uint32_t *cp);
int ui_utf8_encode(uint32_t cp, char out[5]);
int ui_cp_width(uint32_t cp);
int ui_display_width(const char *s);
const char *ui_utf8_nth(const char *s, int index, char buf[8], size_t bufsz);

/* Byte length of the longest prefix whose display width fits max_cols. */
size_t ui_cols_prefix(const char *s, int max_cols);
/* Byte offset where the suffix of s with display width <= max_cols begins. */
size_t ui_cols_suffix_start(const char *s, int max_cols);

/* Draw clipped text at (y, x), whole glyphs only, in display columns. */
void ui_draw_text(ui_ctx_t *ui, int y, int x, int max_cols, const char *text, attr_t attr);

/* Box chrome with Jerry's ╭─╮│╰╯ glyphs. */
void ui_draw_box(ui_ctx_t *ui, int y, int x, int h, int w, attr_t attr);
void ui_draw_box_titled(ui_ctx_t *ui, int y, int x, int h, int w,
                        const char *title, attr_t attr, attr_t title_attr);

/* Word-wrap text (whitespace-collapsing, display-column aware) into lines with attr. */
void ui_wrap_text(const char *text, int width, ui_lines_t *out, attr_t attr);

void ui_fmt_tokens(int n, char *buf, size_t bufsz);

#endif /* JERRY3_UI_TEXT_H */
