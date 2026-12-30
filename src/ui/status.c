/* Jerry-3 UI — status bar (spinner, thinking phrase, loading bar, role, clock). */
#include "status.h"
#include "text.h"
#include "theme.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Spinner sequences per status (cycle by codepoint, not byte). */
static const char SPIN_IDLE[] = "○";
static const char SPIN_THINK[] = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏";
static const char SPIN_RUN[] = "⣀⣄⣆⣇⣧⣷⣿⣶⣴⣠";
static const char SPIN_STREAM[] = "▏▎▍▌▋▊▉█▊▋▌▍▎▏";
static const char SPIN_WORK[] = "◜◝◞◟";
static const char SPIN_ERR[] = "✕";

/* Cycling phrases typed out character-by-character when thinking. */
static const char *const THINK_PHRASES[] = {
    "trying to figure this out",
    "working through it",
    "doing my best here",
    "thinking really hard",
    "hope this works",
    "putting the pieces together",
    "doing the thing",
    "almost got it",
    "bear with me",
    "working on it",
    "giving it a shot",
    "doing my job",
    "trying my best",
    "hang in there",
};
#define THINK_PHRASE_COUNT ((int)(sizeof(THINK_PHRASES) / sizeof(THINK_PHRASES[0])))

static const char BAR_FULL[] = "█";
static const char BAR_MED[] = "▓";
static const char BAR_LOW[] = "▒";
static const char BAR_EMPTY[] = "░";
#define BAR_WIDTH 12

enum bar_mode {
    BAR_SOLID = 0,
    BAR_PULSE,
    BAR_BOUNCE,
    BAR_FLASH
};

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

static const char *select_spinner(ui_status_kind_t kind) {
    switch (kind) {
    case UI_STATUS_IDLE: return SPIN_IDLE;
    case UI_STATUS_THINKING: return SPIN_THINK;
    case UI_STATUS_STREAMING: return SPIN_STREAM;
    case UI_STATUS_WORKING: return SPIN_WORK;
    case UI_STATUS_RUNNING: return SPIN_RUN;
    case UI_STATUS_ERROR: return SPIN_ERR;
    case UI_STATUS_CUSTOM:
    default: return "·";
    }
}

static void advance_think(ui_ctx_t *ui, ui_status_kind_t status) {
    if (status != UI_STATUS_THINKING) {
        ui->think_char_count = 0;
        ui->think_phase = 0;
        ui->think_pause_cnt = 0;
        return;
    }
    const char *phrase = THINK_PHRASES[ui->think_phrase_idx % THINK_PHRASE_COUNT];
    int plen = (int)strlen(phrase);
    if (ui->think_phase == 0) {
        if (ui->frame % 2 == 0) {
            ui->think_char_count++;
            if (ui->think_char_count >= plen) {
                ui->think_phase = 1;
                ui->think_pause_cnt = 0;
            }
        }
    } else if (ui->think_phase == 1) {
        ui->think_pause_cnt++;
        if (ui->think_pause_cnt >= 30) ui->think_phase = 2;
    } else {
        ui->think_char_count--;
        if (ui->think_char_count <= 0) {
            ui->think_char_count = 0;
            ui->think_phrase_idx++;
            ui->think_phase = 0;
        }
    }
}

static void status_label(ui_ctx_t *ui, ui_status_kind_t kind, const char *text,
                         char *out, size_t outsz) {
    switch (kind) {
    case UI_STATUS_IDLE:
        snprintf(out, outsz, "idle");
        break;
    case UI_STATUS_THINKING: {
        const char *phrase = THINK_PHRASES[ui->think_phrase_idx % THINK_PHRASE_COUNT];
        int plen = (int)strlen(phrase);
        int vis = ui->think_char_count;
        if (vis > plen) vis = plen;
        if (vis < 0) vis = 0;
        char shown[128];
        memcpy(shown, phrase, (size_t)vis);
        shown[vis] = 0;
        const char *cursor = ((ui->frame / 6) % 2 == 0) ? "▌" : " ";
        snprintf(out, outsz, "%s%s", shown, cursor);
        break;
    }
    case UI_STATUS_STREAMING:
        snprintf(out, outsz, "streaming");
        break;
    case UI_STATUS_WORKING:
        if (text && *text) snprintf(out, outsz, "%s", text);
        else snprintf(out, outsz, "working");
        break;
    case UI_STATUS_RUNNING:
        snprintf(out, outsz, "running");
        break;
    case UI_STATUS_ERROR:
        snprintf(out, outsz, "error");
        break;
    case UI_STATUS_CUSTOM:
    default:
        if (text && *text) snprintf(out, outsz, "%s", text);
        else snprintf(out, outsz, "working");
        break;
    }
}

static int select_bar_mode(ui_status_kind_t kind, const char *text) {
    switch (kind) {
    case UI_STATUS_IDLE: return BAR_SOLID;
    case UI_STATUS_THINKING: return BAR_PULSE;
    case UI_STATUS_STREAMING: return BAR_BOUNCE;
    case UI_STATUS_WORKING:
    case UI_STATUS_RUNNING: return BAR_BOUNCE;
    case UI_STATUS_ERROR: return BAR_FLASH;
    case UI_STATUS_CUSTOM:
    default: {
        char low[128];
        size_t n = 0;
        if (text) {
            for (; text[n] && n < sizeof(low) - 1; n++) {
                char c = text[n];
                if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                low[n] = c;
            }
        }
        low[n] = 0;
        if (strstr(low, "error")) return BAR_FLASH;
        if (strncmp(low, "\xE2\x86\x92", 3) == 0 || strncmp(low, "->", 2) == 0 ||
            strstr(low, "running") || strstr(low, "working") || strstr(low, "executing"))
            return BAR_BOUNCE;
        if (strstr(low, "thinking")) return BAR_PULSE;
        if (strstr(low, "streaming")) return BAR_BOUNCE;
        return BAR_SOLID;
    }
    }
}

static void append_glyph(char *out, size_t cap, size_t *len, const char *g) {
    size_t n = strlen(g);
    if (*len + n + 1 > cap) return;
    memcpy(out + *len, g, n);
    *len += n;
    out[*len] = 0;
}

static void build_bar(int width, int mode, int frame, char *out, size_t cap) {
    out[0] = 0;
    size_t len = 0;
    if (width < 1) return;
    switch (mode) {
    case BAR_SOLID:
        for (int i = 0; i < width; i++) append_glyph(out, cap, &len, BAR_EMPTY);
        break;
    case BAR_PULSE: {
        double pulse = (sin((double)frame * 0.3) + 1.0) / 2.0;
        const char *g = pulse > 0.6 ? BAR_FULL : (pulse > 0.3 ? BAR_MED : BAR_LOW);
        for (int i = 0; i < width; i++) append_glyph(out, cap, &len, g);
        break;
    }
    case BAR_BOUNCE: {
        int span = width * 2 - 2;
        int cycle = span > 0 ? (frame * 2) % span : 0;
        int pos = cycle < width ? cycle : span - cycle;
        for (int i = 0; i < width; i++) {
            int d = abs(i - pos);
            const char *g = d == 0 ? BAR_FULL : d == 1 ? BAR_MED
                          : d == 2 ? BAR_LOW : d == 3 ? BAR_EMPTY : " ";
            append_glyph(out, cap, &len, g);
        }
        break;
    }
    case BAR_FLASH:
        if ((frame / 10) % 2 == 0) {
            for (int i = 0; i < width; i++) append_glyph(out, cap, &len, BAR_FULL);
        } else {
            for (int i = 0; i < width; i++) append_glyph(out, cap, &len, " ");
        }
        break;
    }
}

/* Right-side segments; drop_rank 0 = always kept, higher ranks survive longer
   (fit tries dropped = 0..4 and keeps rank 0 or rank > dropped). */
typedef struct {
    char text[128];
    attr_t attr;
    int drop_rank;
} status_seg_t;

static int segs_include(const status_seg_t *s, int dropped) {
    return s->drop_rank == 0 || s->drop_rank > dropped;
}

static int segs_width(const status_seg_t *segs, int nsegs, int dropped,
                      int *included) {
    int w = 0;
    int cnt = 0;
    for (int i = 0; i < nsegs; i++) {
        if (!segs_include(&segs[i], dropped)) continue;
        int sw = ui_display_width(segs[i].text);
        w += sw + (cnt > 0 ? 5 : 0); /* "  ·  " between segments */
        cnt++;
    }
    if (included) *included = cnt;
    return w;
}

void ui_status_draw(ui_ctx_t *ui, const ui_state_t *state, int y, int cols) {
    if (!ui || y < 0 || y >= ui->rows || cols < 8) return;
    if (cols > ui->cols) cols = ui->cols;

    ui_status_kind_t kind = state ? state->status : UI_STATUS_IDLE;
    const char *text = state ? state->status_text : NULL;
    advance_think(ui, kind);

    /* left: spinner + phrase/label */
    const char *spin_seq = select_spinner(kind);
    int spin_n = cp_count(spin_seq);
    char spin_buf[8];
    ui_utf8_nth(spin_seq, spin_n > 0 ? ui->frame % spin_n : 0, spin_buf, sizeof(spin_buf));

    char label[160];
    status_label(ui, kind, text, label, sizeof(label));
    char left[256];
    snprintf(left, sizeof(left), "  %s  %s", spin_buf, label);
    int left_w = ui_display_width(left);

    /* right segments */
    status_seg_t segs[8];
    int nsegs = 0;
    const char *role = (state && state->role && *state->role) ? state->role : "assistant";
    {
        status_seg_t *s = &segs[nsegs++];
        snprintf(s->text, sizeof(s->text), "◈ %s", role);
        s->attr = ui_col(UI_COL_STAT_HI) | A_BOLD;
        s->drop_rank = 0;
    }
    if (state && state->ctx_tokens > 0) {
        char tok[32];
        ui_fmt_tokens(state->ctx_tokens, tok, sizeof(tok));
        status_seg_t *s = &segs[nsegs++];
        snprintf(s->text, sizeof(s->text), "⟨%s⟩", tok);
        s->attr = ui_col(UI_COL_CTX) | A_DIM;
        s->drop_rank = 4;
    }
    if (state && state->tps > 0.5f) {
        status_seg_t *s = &segs[nsegs++];
        snprintf(s->text, sizeof(s->text), "%.0f t/s", (double)state->tps);
        s->attr = ui_col(UI_COL_TPS) | A_DIM;
        s->drop_rank = 3;
    }
    if (state && state->n_queued > 0) {
        status_seg_t *s = &segs[nsegs++];
        snprintf(s->text, sizeof(s->text), "queued %d", state->n_queued);
        s->attr = ui_col(UI_COL_INFO) | A_BOLD;
        s->drop_rank = 5;
    }
    {
        time_t now = time(NULL);
        struct tm tm;
        localtime_r(&now, &tm);
        char clock_s[16];
        strftime(clock_s, sizeof(clock_s), "%H:%M", &tm);
        status_seg_t *s = &segs[nsegs++];
        snprintf(s->text, sizeof(s->text), "%s", clock_s);
        s->attr = ui_col(UI_COL_STAT_LO) | A_DIM;
        s->drop_rank = 0;
    }

    /* Fit: drop optional right segments first, then tighten the bar padding,
       then shrink the loading bar, and only then drop the bar; role + clock
       stay on the row. */
    static const struct { int width; int pad; } BAR_TRY[] = {
        {BAR_WIDTH, 2}, {BAR_WIDTH, 1}, {8, 1}, {6, 1}, {4, 1}, {0, 0}
    };
    int dropped = 4;
    int right_w = 0;
    int bar_w = 0;
    int bar_pad = 0;
    int chosen = 0;
    for (int bi = 0;
         bi < (int)(sizeof(BAR_TRY) / sizeof(BAR_TRY[0])) && !chosen; bi++) {
        int bw = BAR_TRY[bi].width;
        int pad = BAR_TRY[bi].pad;
        int block = bw > 0 ? bw + 2 * pad : 0;
        for (int d = 0; d <= 5; d++) {
            int rw = segs_width(segs, nsegs, d, NULL);
            if (left_w + 1 + block + rw <= cols) {
                dropped = d;
                right_w = rw;
                bar_w = bw;
                bar_pad = pad;
                chosen = 1;
                break;
            }
        }
    }
    if (!chosen) {
        dropped = 5;
        right_w = segs_width(segs, nsegs, 5, NULL);
    }
    int bar_block_w = bar_w > 0 ? bar_w + 2 * bar_pad : 0;
    char bar[128];
    bar[0] = 0;
    if (bar_w > 0 && state && state->progress >= 0.0f) {
        /* Determinate: filled fraction + label in left text area. */
        float f = state->progress > 1.0f ? 1.0f : state->progress;
        int filled = (int)(f * (float)bar_w + 0.5f);
        size_t bl = 0;
        for (int i = 0; i < bar_w; i++)
            append_glyph(bar, sizeof(bar), &bl, i < filled ? BAR_FULL : BAR_EMPTY);
        if (state->progress_label && *state->progress_label) {
            snprintf(left, sizeof(left), "  %s  %s %.0f%%", spin_buf,
                     state->progress_label, (double)(f * 100.0f));
            left_w = ui_display_width(left);
        }
    } else if (bar_w > 0)
        build_bar(bar_w, select_bar_mode(kind, text), ui->frame, bar, sizeof(bar));
    if (left_w + 1 + bar_block_w + right_w > cols) {
        int max_left = cols - 1 - right_w;
        if (max_left < 0) max_left = 0;
        size_t n = ui_cols_prefix(left, max_left);
        left[n] = 0;
        left_w = ui_display_width(left);
    }

    int gap = cols - left_w - bar_block_w - right_w;
    if (gap < 0) gap = 0;

    /* base row: dim left label + spinner */
    attr_t stat_lo = ui_col(UI_COL_STAT_LO) | A_DIM;
    ui_draw_text(ui, y, 0, cols, left, stat_lo);
    if (left_w >= 3)
        ui_draw_text(ui, y, 2, cols - 2, spin_buf, ui_col(UI_COL_STAT_HI) | A_BOLD);

    /* loading bar */
    if (bar_w > 0) {
        int bx = left_w + gap + bar_pad;
        int x = bx;
        const char *p = bar;
        attr_t bar_a = ui_col(UI_COL_BAR_FILL) | A_DIM;
        while (*p && x < cols) {
            uint32_t cp;
            int nb = ui_utf8_decode(p, &cp);
            if (nb <= 0) break;
            char g[8];
            int en = ui_utf8_encode(cp, g);
            g[en] = 0;
            int cw = ui_cp_width(cp);
            if (x + cw > cols) break;
            ui_draw_text(ui, y, x, cw, g, bar_a);
            x += cw;
            p += nb;
        }
    }

    /* right segments, painted last so role + clock survive narrow widths */
    int rx = cols - right_w;
    if (rx < 0) rx = 0;
    int first = 1;
    for (int i = 0; i < nsegs; i++) {
        if (!segs_include(&segs[i], dropped)) continue;
        if (!first) {
            ui_draw_text(ui, y, rx, 5, "  ·  ", stat_lo);
            rx += 5;
        }
        int sw = ui_display_width(segs[i].text);
        ui_draw_text(ui, y, rx, sw, segs[i].text, segs[i].attr);
        rx += sw;
        first = 0;
    }
}
