/* Jerry-3 UI — colour pairs, dark/light themes, auto-detect (fixes B10/B28 basics). */
#ifndef JERRY3_UI_THEME_H
#define JERRY3_UI_THEME_H

#include <stdbool.h>
#include <curses.h>

/* Colour slot ids are the ncurses pair numbers (1..29), matching Jerry's _C table. */
typedef enum {
    UI_COL_BORDER = 1,
    UI_COL_USER_LBL,
    UI_COL_USER_TXT,
    UI_COL_JERRY_LBL,
    UI_COL_JERRY_TXT,
    UI_COL_TOOL_HDR,
    UI_COL_TOOL_BDR,
    UI_COL_TOOL_TXT,
    UI_COL_THINK,
    UI_COL_ERROR,
    UI_COL_WORKER,
    UI_COL_INFO,
    UI_COL_STREAM,
    UI_COL_TH,
    UI_COL_TM,
    UI_COL_TL,
    UI_COL_TD,
    UI_COL_INP_PRE,
    UI_COL_INP_TXT,
    UI_COL_MUTED,
    UI_COL_TS,
    UI_COL_SCROLL,
    UI_COL_SEP,
    UI_COL_STAT_LO,
    UI_COL_STAT_HI,
    UI_COL_BAR_FILL,
    UI_COL_BAR_DIM,
    UI_COL_CTX,
    UI_COL_TPS,
    UI_COL_THINK_BLUE, /* thinking above the face: bright blue */
    UI_COL_COUNT = 31
} ui_color_slot_t;

typedef enum {
    UI_THEME_DARK = 0,
    UI_THEME_LIGHT
} ui_theme_t;

/* Detect light/dark from COLORFGBG then TERM; default dark (matches Jerry). */
ui_theme_t ui_theme_detect(void);
/* Initialise all 29 pairs for the given theme (safe when colours unavailable). */
void ui_theme_apply(ui_theme_t theme);
const char *ui_theme_name(ui_theme_t theme);

/* Parse /theme argument: "dark", "light", "auto". Returns true on success. */
bool ui_theme_parse(const char *arg, ui_theme_t *theme, bool *auto_detect);

static inline attr_t ui_col(int slot) {
    return COLOR_PAIR(slot);
}

#endif /* JERRY3_UI_THEME_H */
