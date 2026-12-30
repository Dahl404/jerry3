/* Jerry-3 UI — colour pairs, dark/light themes, auto-detect. */
#include "theme.h"

#include <stdlib.h>
#include <string.h>

/* Dark theme: readable foregrounds on a dark default background.
   muted/td are white (not black) — Jerry's dark theme made them invisible (B10). */
static const short THEME_DARK_FG[UI_COL_COUNT] = {
    [UI_COL_BORDER] = COLOR_BLUE,
    [UI_COL_USER_LBL] = COLOR_BLUE,
    [UI_COL_USER_TXT] = COLOR_WHITE,
    [UI_COL_JERRY_LBL] = COLOR_GREEN,
    [UI_COL_JERRY_TXT] = COLOR_WHITE,
    [UI_COL_TOOL_HDR] = COLOR_MAGENTA,
    [UI_COL_TOOL_BDR] = COLOR_MAGENTA,
    [UI_COL_TOOL_TXT] = COLOR_WHITE,
    [UI_COL_THINK] = COLOR_BLUE,
    [UI_COL_THINK_BLUE] = COLOR_BLUE,
    [UI_COL_ERROR] = COLOR_RED,
    [UI_COL_WORKER] = COLOR_MAGENTA,
    [UI_COL_INFO] = COLOR_CYAN,
    [UI_COL_STREAM] = COLOR_GREEN,
    [UI_COL_TH] = COLOR_RED,
    [UI_COL_TM] = COLOR_MAGENTA,
    [UI_COL_TL] = COLOR_GREEN,
    [UI_COL_TD] = COLOR_WHITE,
    [UI_COL_INP_PRE] = COLOR_GREEN,
    [UI_COL_INP_TXT] = COLOR_WHITE,
    [UI_COL_MUTED] = COLOR_WHITE,
    [UI_COL_TS] = COLOR_WHITE,
    [UI_COL_SCROLL] = COLOR_BLUE,
    [UI_COL_SEP] = COLOR_BLUE,
    [UI_COL_STAT_LO] = COLOR_WHITE,
    [UI_COL_STAT_HI] = COLOR_GREEN,
    [UI_COL_BAR_FILL] = COLOR_BLUE,
    [UI_COL_BAR_DIM] = COLOR_WHITE,
    [UI_COL_CTX] = COLOR_CYAN,
    [UI_COL_TPS] = COLOR_GREEN,
};

/* Light theme: dark foregrounds on a light default background. */
static const short THEME_LIGHT_FG[UI_COL_COUNT] = {
    [UI_COL_BORDER] = COLOR_BLUE,
    [UI_COL_USER_LBL] = COLOR_BLUE,
    [UI_COL_USER_TXT] = COLOR_BLACK,
    [UI_COL_JERRY_LBL] = COLOR_GREEN,
    [UI_COL_JERRY_TXT] = COLOR_BLACK,
    [UI_COL_TOOL_HDR] = COLOR_MAGENTA,
    [UI_COL_TOOL_BDR] = COLOR_MAGENTA,
    [UI_COL_TOOL_TXT] = COLOR_BLACK,
    [UI_COL_THINK] = COLOR_BLUE,
    [UI_COL_THINK_BLUE] = COLOR_BLUE,
    [UI_COL_ERROR] = COLOR_RED,
    [UI_COL_WORKER] = COLOR_MAGENTA,
    [UI_COL_INFO] = COLOR_CYAN,
    [UI_COL_STREAM] = COLOR_GREEN,
    [UI_COL_TH] = COLOR_RED,
    [UI_COL_TM] = COLOR_MAGENTA,
    [UI_COL_TL] = COLOR_GREEN,
    [UI_COL_TD] = COLOR_BLACK,
    [UI_COL_INP_PRE] = COLOR_GREEN,
    [UI_COL_INP_TXT] = COLOR_BLACK,
    [UI_COL_MUTED] = COLOR_BLACK,
    [UI_COL_TS] = COLOR_BLACK,
    [UI_COL_SCROLL] = COLOR_BLUE,
    [UI_COL_SEP] = COLOR_BLUE,
    [UI_COL_STAT_LO] = COLOR_BLACK,
    [UI_COL_STAT_HI] = COLOR_GREEN,
    [UI_COL_BAR_FILL] = COLOR_BLUE,
    [UI_COL_BAR_DIM] = COLOR_BLACK,
    [UI_COL_CTX] = COLOR_CYAN,
    [UI_COL_TPS] = COLOR_GREEN,
};

ui_theme_t ui_theme_detect(void) {
    const char *fgbg = getenv("COLORFGBG");
    if (fgbg && *fgbg) {
        const char *sep = strchr(fgbg, ';');
        if (sep) {
            char *end = NULL;
            long bg = strtol(sep + 1, &end, 10);
            if (end != sep + 1) {
                if (bg == 7 || bg == 15 || bg >= 8) return UI_THEME_LIGHT;
                if (bg == 0) return UI_THEME_DARK;
            }
        }
    }
    const char *term = getenv("TERM");
    if (term) {
        if (strstr(term, "light")) return UI_THEME_LIGHT;
        if (strstr(term, "dark") || strstr(term, "black")) return UI_THEME_DARK;
    }
    return UI_THEME_DARK;
}

void ui_theme_apply(ui_theme_t theme) {
    if (!has_colors()) return;
    const short *fg = theme == UI_THEME_LIGHT ? THEME_LIGHT_FG : THEME_DARK_FG;
    for (int slot = 1; slot < UI_COL_COUNT; slot++)
        init_pair((short)slot, fg[slot], -1);
    /* Thinking text is blue, but plain COLOR_BLUE is near-invisible
       on the dark room: use the bright-blue cube colour when the
       terminal has 256 colours (pair 30 is free: theme 1..30,
       face ramp 32.., room palette 96..). */
    if (COLORS >= 256)
        init_pair(UI_COL_THINK_BLUE, 69, -1); /* #5f87ff */
}

const char *ui_theme_name(ui_theme_t theme) {
    return theme == UI_THEME_LIGHT ? "light" : "dark";
}

bool ui_theme_parse(const char *arg, ui_theme_t *theme, bool *auto_detect) {
    if (!arg || !*arg) return false;
    if (strcmp(arg, "dark") == 0) {
        if (theme) *theme = UI_THEME_DARK;
        if (auto_detect) *auto_detect = false;
        return true;
    }
    if (strcmp(arg, "light") == 0) {
        if (theme) *theme = UI_THEME_LIGHT;
        if (auto_detect) *auto_detect = false;
        return true;
    }
    if (strcmp(arg, "auto") == 0) {
        if (theme) *theme = ui_theme_detect();
        if (auto_detect) *auto_detect = true;
        return true;
    }
    return false;
}
