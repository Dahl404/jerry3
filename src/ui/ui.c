/* Jerry-3 UI — standalone ncurses phone-first TUI: lifecycle, 10 fps loop, keys. */
#include "ui.h"
#include "text.h"
#include "feed.h"
#include "todo.h"
#include "input_bar.h"
#include "room3d.h"
#include <time.h>

#include <locale.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static volatile sig_atomic_t g_ui_signal = 0;

static void ui_signal_handler(int sig) {
    (void)sig;
    g_ui_signal = 1;
}

static void draw_centered(ui_ctx_t *ui, int row, const char *text, attr_t attr) {
    int w = ui_display_width(text);
    int x = (ui->cols - w) / 2;
    if (x < 0) x = 0;
    ui_draw_text(ui, row, x, ui->cols, text, attr);
}

static void draw_min_size_warning(ui_ctx_t *ui) {
    int need_w = ui->face_enabled ? UI_MIN_COLS_FACE : UI_MIN_COLS_NOFACE;
    int need_h = ui->face_enabled ? UI_MIN_ROWS_FACE : UI_MIN_ROWS_NOFACE;
    int row = ui->rows / 2 - 1;
    if (row < 0) row = 0;
    char msg[160];
    attr_t err = ui_col(UI_COL_ERROR) | A_BOLD;
    attr_t dim = ui_col(UI_COL_MUTED) | A_DIM;
    if (ui->cols >= 44) {
        snprintf(msg, sizeof(msg), "Terminal too small! Need %dx%d, have %dx%d",
                 need_w, need_h, ui->cols, ui->rows);
        draw_centered(ui, row, msg, err);
        draw_centered(ui, row + 2, "resize the terminal, or /face hide", dim);
    } else {
        draw_centered(ui, row, "Terminal too small!", err);
        snprintf(msg, sizeof(msg), "need %dx%d", need_w, need_h);
        draw_centered(ui, row + 1, msg, dim);
        draw_centered(ui, row + 2, "/face hide", dim);
    }
}

void ui_set_theme(ui_ctx_t *ui, ui_theme_t theme, bool auto_detect) {
    if (!ui) return;
    ui->theme_auto = auto_detect;
    ui->theme = theme;
    ui_theme_apply(theme);
}

int ui_init(ui_ctx_t *ui) {
    if (!ui) return -1;
    memset(ui, 0, sizeof(*ui));
    ui->face_enabled = true;
    ui->chat_threshold = UI_DEFAULT_CHAT_THRESHOLD;
    ui->theme_auto = true;

    setlocale(LC_ALL, "");
    /* Curses gets its OWN /dev/tty stream. initscr() puts curses on
       stdout, which every library thread in the process (llama/ggml/
       vendor NPU/Vulkan) also printf()s to: a vendor write holding the
       stdout lock, or flooding the pty, stalls wrefresh and the screen
       never paints past the shell line. With a private tty stream the
       host can redirect stdout+stderr to the log and curses is the
       only writer to the terminal. */
    ui->tty_out = fopen("/dev/tty", "w");
    if (ui->tty_out) {
        ui->screen = newterm(NULL, ui->tty_out, stdin);
        if (ui->screen) set_term(ui->screen);
    }
    ui->scr = ui->screen ? stdscr : initscr();
    if (!ui->scr) return -1;
    cbreak();
    noecho();
    nonl();
    keypad(ui->scr, TRUE);
    nodelay(ui->scr, TRUE);
#ifdef NCURSES_VERSION
    /* A bare Esc is a key, not the start of a function-key sequence: do not
     * sit on a 1s ESCDELAY (default) before delivering it, or the stop key
     * feels dead and stalls the 10 fps loop while waiting. */
    set_escdelay(25);
#endif
    scrollok(ui->scr, FALSE);
    curs_set(1);
    if (has_colors()) {
        start_color();
        use_default_colors();
    }
    ui->theme = ui_theme_detect();
    ui_theme_apply(ui->theme);

    getmaxyx(ui->scr, ui->rows, ui->cols);
    ui_layout_compute(ui->rows, ui->cols, ui->face_enabled, true,
                      ui->chat_threshold, &ui->layout);
    return 0;
}

void ui_shutdown(ui_ctx_t *ui) {
    if (!ui || !ui->scr) return;
    curs_set(1);
    endwin();
    if (ui->screen) { delscreen(ui->screen); ui->screen = NULL; }
    if (ui->tty_out) { fclose(ui->tty_out); ui->tty_out = NULL; }
    ui->scr = NULL;
}

/* The room frame contains Jerry; movement inside it reads
   alive/unbound. The only chrome below the room is the input
   bar; /log on swaps the room for the full log above that bar. */

/* ── thinking / dialogue / monitor terminal ─────────────────────────────
   Thinking scrolls in blue above his head. His spoken output is
   game dialogue: 3 lines under his mouth, then it waits for Space
   (with an empty input) to scroll to the next 3 -- and while he
   is outputting text to the user he comes to the front (the main
   window) to talk, he does not speak from over at the computer.
   The in-room monitor is terminal code/tool output only: tool
   calls, results, errors and fenced code, scaled by projection.
   Your typed line lives in the input bar below the room. */

static void clear_span(ui_ctx_t *ui, int y, int x, int w) {
    if (y < 0 || y >= ui->rows) return;
    for (int i = 0; i < w; i++) {
        int cx = x + i;
        if (cx >= 0 && cx < ui->cols) mvaddch(y, cx, ' ');
    }
}

static char *dup_range(const char *a, const char *b) {
    size_t n = (size_t)(b - a);
    char *out = malloc(n + 1);
    if (!out) return NULL;
    memcpy(out, a, n);
    out[n] = 0;
    return out;
}

/* Latest assistant/stream event (his voice), or NULL. */
static const ui_event_t *latest_voice(const ui_state_t *state, int *idx) {
    for (int i = state->n_events - 1; i >= 0; i--) {
        const ui_event_t *ev = &state->events[i];
        if ((ev->kind == UI_EVT_ASSISTANT || ev->kind == UI_EVT_STREAM) &&
            ev->text && *ev->text) {
            if (idx) *idx = i;
            return ev;
        }
    }
    return NULL;
}

/* Thinking text: the live THINK event while he is busy, else a
   <think> block inside the streaming voice. Malloc'd or NULL. */
static char *thinking_text(const ui_state_t *state) {
    if (state->status == UI_STATUS_THINKING) {
        for (int i = state->n_events - 1; i >= 0; i--) {
            const ui_event_t *ev = &state->events[i];
            if (ev->kind == UI_EVT_THINK && ev->text && *ev->text)
                return strdup(ev->text);
            if (ev->kind == UI_EVT_USER) break; /* older turn's think */
        }
    }
    const ui_event_t *voice = latest_voice(state, NULL);
    if (voice) {
        const char *open = strstr(voice->text, "<think>");
        if (open) {
            open += 7;
            const char *close = strstr(open, "</think>");
            if (!close) close = open + strlen(open);
            if (close > open) return dup_range(open, close);
        }
    }
    return NULL;
}

/* Dialogue text: his voice with the <think> block and fenced code
   removed (thinking goes above his head, code goes to the monitor).
   Malloc'd, may be empty. */
static char *dialogue_text(const ui_state_t *state, int *idx) {
    const ui_event_t *voice = latest_voice(state, idx);
    if (!voice) return NULL;
    const char *text = voice->text;
    const char *end_think = strstr(text, "</think>");
    if (end_think) text = end_think + 8;
    else if (strstr(text, "<think>")) return strdup(""); /* still thinking */
    size_t cap = strlen(text) + 1;
    char *out = malloc(cap);
    if (!out) return NULL;
    size_t len = 0;
    const char *p = text;
    while (*p) {
        if (strncmp(p, "```", 3) == 0) {          /* skip fenced block */
            const char *close = strstr(p + 3, "```");
            if (!close) break;
            p = close + 3;
            continue;
        }
        out[len++] = *p++;
    }
    out[len] = 0;
    /* trim */
    char *a = out;
    while (*a == ' ' || *a == '\n' || *a == '\t') a++;
    if (a != out) memmove(out, a, strlen(a) + 1);
    size_t n = strlen(out);
    while (n > 0 && (out[n - 1] == ' ' || out[n - 1] == '\n' || out[n - 1] == '\t'))
        out[--n] = 0;
    return out;
}

static unsigned dlg_hash_of(const char *text) {
    unsigned h = 2166136261u;
    for (int i = 0; text[i] && i < 96; i++) {
        h ^= (unsigned char)text[i];
        h *= 16777619u;
    }
    return h;
}

/* Thinking, blue, scrolling above his head: the last 3 wrapped
   lines, newest brightest, centred on the face plane. As tokens
   stream in the lines scroll up over his head. */
static void draw_thinking(ui_ctx_t *ui, const ui_state_t *state,
                          int ry, int rx, int rh, int rw) {
    (void)rh;
    char *text = thinking_text(state);
    if (!text) return;
    int maxw = rw - 10;
    if (maxw > 64) maxw = 64;
    if (maxw < 16) maxw = 16;
    ui_lines_t lines;
    ui_lines_init(&lines);
    ui_wrap_text(text, maxw, &lines, 0);
    free(text);
    if (lines.count == 0) { ui_lines_free(&lines); return; }
    int show = lines.count < 3 ? lines.count : 3;
    int bottom = ui->entity_top_y - 1;
    if (bottom < ry + show - 1) bottom = ry + show - 1;
    int cx = ui->entity_cx > 0 ? (int)(ui->entity_cx + 0.5f) : rx + rw / 2;
    for (int i = 0; i < show; i++) {
        const char *ln = lines.items[lines.count - show + i].text;
        int lw = ui_display_width(ln);
        int lx = cx - lw / 2;
        if (lx < rx + 1) lx = rx + 1;
        if (lx + lw > rx + rw - 1) lx = rx + rw - 1 - lw;
        if (lx < rx + 1) lx = rx + 1;
        int y = bottom - (show - 1 - i);
        clear_span(ui, y, lx - 1, lw + 2);
        /* older lines dimmer: the scroll reads upward into blue */
        attr_t a = ui_col(UI_COL_THINK_BLUE) |
                   (i == show - 1 ? A_BOLD : (i == show - 2 ? 0 : A_DIM));
        if (i == 0 && lines.count > show)
            ui_draw_text(ui, y, lx - 2, 1, "◌", a | A_DIM);
        ui_draw_text(ui, y, lx, rw - 2, ln, a);
    }
    ui_lines_free(&lines);
}

/* Game dialogue: his output prints 3 lines under his mouth, then
   waits for Space to scroll to the next 3. Streaming growth never
   auto-advances past the reader; a new message resets to page 0. */
static void draw_dialogue(ui_ctx_t *ui, const ui_state_t *state,
                          int ry, int rx, int rh, int rw) {
    int idx = -1;
    char *text = dialogue_text(state, &idx);
    ui->dlg_waiting = false;
    if (!text || !*text) { free(text); ui->dlg_pages = 0; return; }
    unsigned h = dlg_hash_of(text);
    if (h != ui->dlg_hash) {          /* new message: back to page 0 */
        ui->dlg_hash = h;
        ui->dlg_event = idx;
        ui->dlg_page = 0;
    }
    int maxw = rw - 10;
    if (maxw > 72) maxw = 72;
    if (maxw < 16) maxw = 16;
    ui_lines_t lines;
    ui_lines_init(&lines);
    ui_wrap_text(text, maxw, &lines, 0);
    free(text);
    int pages = (lines.count + 2) / 3;
    if (pages < 1) pages = 1;
    ui->dlg_pages = pages;
    if (ui->dlg_page > pages - 1) ui->dlg_page = pages - 1;
    if (ui->dlg_page < 0) ui->dlg_page = 0;
    ui->dlg_waiting = ui->dlg_page < pages - 1;

    /* dialogue sits lower, clear of the mouth: dot trail bridges
       mouth -> text, the words are not all around his mouth */
    int sy = ui->entity_mouth_y + 4;
    int need = pages > 1 ? 4 : 3;   /* + prompt row */
    if (sy + need > ry + rh) sy = ry + rh - need;
    if (sy < ry + 2) sy = ry + 2;
    attr_t a = ui_col(UI_COL_INFO) | A_BOLD;
    int cx = ui->entity_mouth_x > 0 ? (int)(ui->entity_mouth_x + 0.5f)
                                    : rx + rw / 2 + (int)ui->entity_dx;
    if (cx < rx + 2) cx = rx + 2;
    if (cx > rx + rw - 3) cx = rx + rw - 3;
    for (int y = sy - 3; y < sy; y++)
        if (y > ry) ui_draw_text(ui, y, cx, 1, "·", a | A_DIM);
    for (int i = 0; i < 3; i++) {
        int li = ui->dlg_page * 3 + i;
        if (li >= lines.count) break;
        const char *ln = lines.items[li].text;
        int lw = ui_display_width(ln);
        int lx = cx - lw / 2;
        if (lx < rx + 2) lx = rx + 2;
        if (lx + lw > rx + rw - 2) lx = rx + rw - 2 - lw;
        if (lx < rx + 2) lx = rx + 2;
        clear_span(ui, sy + i, lx - 1, lw + 2);
        ui_draw_text(ui, sy + i, lx, rw - 4, ln, a);
    }
    if (pages > 1) {
        /* page count + blinking advance prompt, bottom-right of the
           dialogue block like a game textbox */
        char ind[24];
        snprintf(ind, sizeof(ind), "%d/%d", ui->dlg_page + 1, pages);
        int ix = cx + maxw / 2 - ui_display_width(ind);
        if (ix > rx + rw - 2 - (int)strlen(ind)) ix = rx + rw - 2 - (int)strlen(ind);
        if (ix < rx + 1) ix = rx + 1;
        clear_span(ui, sy + 3, ix - 1, (int)strlen(ind) + 2);
        ui_draw_text(ui, sy + 3, ix, 12, ind, ui_col(UI_COL_MUTED) | A_DIM);
        if (ui->dlg_waiting && (ui->frame / 5) % 2 == 0) {
            const char *prompt = "▼ space";
            int px = ix - ui_display_width(prompt) - 1;
            if (px < rx + 1) px = rx + 1;
            clear_span(ui, sy + 3, px - 1, ui_display_width(prompt) + 1);
            ui_draw_text(ui, sy + 3, px, 12, prompt, a);
        }
    }
    ui_lines_free(&lines);
}

/* Terminal code/tool output on the in-room computer monitor. The CRT
   glass is braille-subpixel text now (room3d + btext.c): the monitor
   carries a FIXED character grid (UI_MON_COLS x UI_MON_ROWS), so the
   lines are wrapped at that fixed width and handed to the room, which
   draws them on the projected glass with the room's perspective and
   occlusion. Resizing the terminal only sharpens the glyphs -- the
   screen never holds more or fewer characters. Nothing else lives
   here: no user echo, no spoken dialogue, no typed line (that is the
   input bar below the room). */
typedef struct { char text[UI_MON_COLS + 1]; unsigned char style; } mline_t;
#define MLINE_MAX 40

/* Wrap one entry (prefix + text) to the monitor grid and append it.
   style: 0 normal phosphor, 1 dim (results), 2 error (red). */
static int mon_append(mline_t *out, int n, const char *prefix,
                      const char *text, unsigned char style) {
    if (!text) text = "";
    size_t cap = strlen(prefix) + strlen(text) + 2;
    char *buf = malloc(cap);
    if (!buf) return n;
    snprintf(buf, cap, "%s%s", prefix, text);
    ui_lines_t lines;
    ui_lines_init(&lines);
    ui_wrap_text(buf, UI_MON_COLS, &lines, 0);
    free(buf);
    for (int i = 0; i < lines.count && n < MLINE_MAX; i++) {
        snprintf(out[n].text, sizeof(out[n].text), "%s", lines.items[i].text);
        out[n].style = style;
        n++;
    }
    ui_lines_free(&lines);
    return n;
}

/* Fenced code from his voice goes to the monitor, line by line. */
static int mon_append_code(mline_t *out, int n, const char *text,
                           unsigned char style) {
    const char *p = text;
    while ((p = strstr(p, "```")) != NULL && n < MLINE_MAX) {
        p += 3;
        while (*p && *p != '\n') p++;          /* language tag */
        if (*p == '\n') p++;
        const char *close = strstr(p, "```");
        if (!close) close = p + strlen(p);
        const char *ls = p;
        while (ls < close && n < MLINE_MAX) {
            const char *le = ls;
            while (le < close && *le != '\n') le++;
            char *line = dup_range(ls, le);
            if (line) {
                n = mon_append(out, n, "", line, style);
                free(line);
            }
            ls = (le < close) ? le + 1 : le;
        }
        p = close + (*close ? 3 : 0);
    }
    return n;
}

static int build_monitor_lines(ui_ctx_t *ui, const ui_state_t *state,
                               ui_mon_line_t *out, int cap) {
    (void)ui;
    if (!out || cap <= 0) return 0;
    mline_t ml[MLINE_MAX];
    int n = 0;
    for (int i = 0; i < state->n_events && n < MLINE_MAX; i++) {
        const ui_event_t *ev = &state->events[i];
        if (!ev->text) continue;
        switch (ev->kind) {
        case UI_EVT_TOOL:
            n = mon_append(ml, n, "$ ", ev->text, 0);
            break;
        case UI_EVT_RESULT:
            n = mon_append(ml, n, "", ev->text, 1);
            break;
        case UI_EVT_ERROR:
            n = mon_append(ml, n, "! ", ev->text, 2);
            break;
        case UI_EVT_ASSISTANT:
        case UI_EVT_STREAM:
            n = mon_append_code(ml, n, ev->text, 0);
            break;
        default:
            /* user / think / system / info / worker: log only.
               Thinking lives above his head, speech comes to the
               front, the rest is /log territory. */
            break;
        }
    }
    /* scrollback: the room keeps the last cap lines */
    int start = n > cap ? n - cap : 0;
    int m = 0;
    for (int i = start; i < n && m < cap; i++, m++) {
        snprintf(out[m].text, sizeof(out[m].text), "%s", ml[i].text);
        out[m].style = ml[i].style;
    }
    return m;
}

typedef struct { ui_ctx_t *ui; const ui_state_t *state; } monitor_cb_t;
static int monitor_cb(void *ud, ui_mon_line_t *out, int cap){
    monitor_cb_t *c=ud;
    return build_monitor_lines(c->ui, c->state, out, cap);
}
typedef struct { ui_ctx_t *ui; int y,x,h,w; const char *role,*emotion,*emotion_text; } face_cb_t;
static void face_cb(void *ud){ face_cb_t *c=ud;
    /* Original face sizing/aspect (2:1), unchanged, floating over
       the room inside the blended oval fade: no square block. */
    /* Face inside the room at room depth (mirrors room3d.c):
       scaled so room objects sit around him and the wireframe
       shoulders/arms/hands fit below the chin. Art unchanged. */
    int fw=(c->w<80?c->w*80/100:c->w*60/100);
    if(fw>c->h*124/100)fw=c->h*124/100;
    float esc=c->ui->entity_scale>0?c->ui->entity_scale:1.0f;
    fw=(int)(fw*esc);
    if(fw<20)fw=c->w<20?c->w:20; if(fw>c->w-2)fw=c->w-2;
    int fh=fw/2; if(fh<3)fh=3;
    ui_face_panel_draw(c->ui,c->y+c->h*20/100+(int)c->ui->entity_dy,
                       c->x+(c->w-fw)/2+(int)c->ui->entity_dx,fh,fw,
                       c->role,c->emotion,c->emotion_text,&c->ui->face_provider);
}
void ui_render(ui_ctx_t *ui, const ui_state_t *state) {
    if (!ui || !ui->scr) return;
    getmaxyx(ui->scr, ui->rows, ui->cols);

    ui_state_t empty;
    memset(&empty, 0, sizeof(empty));
    if (!state) state = &empty;

    int has_todos = state->n_todos > 0;
    ui->busy = state->busy;
    if (state->progress >= 0 && state->progress_label &&
        *state->progress_label)
        snprintf(ui->status_hint, sizeof(ui->status_hint), "%s %.0f%%",
                 state->progress_label, (double)(state->progress * 100.0f));
    else if (state->status_text && *state->status_text)
        snprintf(ui->status_hint, sizeof(ui->status_hint), "%s",
                 state->status_text);
    else
        ui->status_hint[0] = 0;
    ui->n_queued = state->n_queued;
    if (ui->queue_sel >= state->n_queued) ui->queue_sel = state->n_queued - 1;
    if (ui->queue_sel < 0) ui->queue_sel = 0;
    if (state->n_queued == 0) ui->queue_focus = false;
    ui_layout_compute_q(ui->rows, ui->cols, ui->face_enabled, has_todos,
                        ui->chat_threshold, state->n_queued, &ui->layout);
    const ui_layout_t *L = &ui->layout;

    werase(ui->scr);

    if (L->too_small) {
        draw_min_size_warning(ui);
        wrefresh(ui->scr);
        ui->frame++;
        return;
    }

    const char *role = (state->role && *state->role) ? state->role : "assistant";
    const char *emotion = (state->expression && *state->expression)
        ? state->expression : "neutral";

    if (ui->log_mode) {
        /* /log on: the full log fills the screen above the input
           bar (thinking, tools, everything); /log off goes back
           to Jerry in his room. The input bar stays either way,
           so /log off is always typeable. */
        ui_feed_draw_full(ui, state, 0, 0, L->input_y, ui->cols);
    } else if (L->face_visible) {
        /* Room choreography: Jerry interacts with the room, he is
           not a centred portrait. Thinking/recall -> memory shelf
           (particles shelf -> Jerry); tool/code/info output ->
           wander to the workbench terminal and work there;
           plain speech -> return to the main window, lean in and
           talk to the user; consolidating -> learning, particles
           Jerry -> shelf, a new book forms there. */
        int activity = state->room_activity;
        int consolidating = (state->progress>=0 && state->progress_label &&
                             strstr(state->progress_label,"consolidat"));
        if (consolidating) activity |= UI_ROOM_ACT_LEARNING;
        /* thinking is NOT recall: he stays at the front thinking
           (state 8), he does not back away to the shelf. Recall
           particles only on explicit UI_ROOM_ACT_RECALL. */
        if (state->status==UI_STATUS_WORKING ||
            state->status==UI_STATUS_RUNNING)
            activity |= UI_ROOM_ACT_TERMINAL;
        /* Spoken output to the user brings him to the FRONT: the
           main window, talking -- never speaking from over at the
           computer. Code/tool output is the monitor's job and
           keeps him at the terminal only while there is no spoken
           text to deliver (code-only stream, tool call/result). */
        int voice_idx = -1;
        const ui_event_t *voice = latest_voice(state, &voice_idx);
        char *spoken = dialogue_text(state, NULL);
        bool has_spoken = spoken && *spoken;
        bool code_only = voice && voice->text &&
                         strstr(voice->text, "```") && !has_spoken;
        /* Is that voice still the current output, or has he moved
           on (user/tool/result/think after it)? A stale stream
           event must not drag him front while he is working. */
        /* A stream event only counts while it is streaming; a
           finished assistant message counts until superseded. */
        bool voice_current = voice && voice->kind == UI_EVT_ASSISTANT;
        for (int i = voice_idx + 1; voice_current && i < state->n_events; i++) {
            ui_event_kind_t k = state->events[i].kind;
            if (k == UI_EVT_USER || k == UI_EVT_TOOL ||
                k == UI_EVT_RESULT || k == UI_EVT_THINK)
                voice_current = false;
        }
        if (has_spoken && voice_current &&
            dlg_hash_of(spoken) != ui->dlg_hash)
            ui->dlg_front_until = ui->frame + 80; /* new output: front */
        if (ui->dlg_waiting)
            ui->dlg_front_until = ui->frame + 80; /* unread pages: stay */
        bool front_talk = has_spoken &&
            (state->status == UI_STATUS_STREAMING ||
             (voice_current && ui->frame < ui->dlg_front_until));
        free(spoken);
        /* Terminal latch for the whole tool turn. A tool call only
           reports WORKING while the tool itself executes -- often
           under a second -- and the result flips status straight
           back to THINKING for the next generation step. If that
           thinking maps to the front (state 8), he turns around
           before the travel glide ever gets him to the computer:
           he never visibly goes there at all. So once this turn
           has tool/result activity, he STAYS at the PC through
           the thinking that follows -- that thinking is him
           reading the command output, head scanning the monitor
           left to right -- until spoken output brings him front
           (front_talk) or the turn ends. Stateless: derived from
           this turn's events (after the last user message), so a
           new user message or a spoken reply releases it. */
        int turn_user = -1;
        for (int i = state->n_events - 1; i >= 0; i--)
            if (state->events[i].kind == UI_EVT_USER) { turn_user = i; break; }
        bool tool_turn = false;
        for (int i = turn_user + 1; i < state->n_events; i++) {
            ui_event_kind_t k = state->events[i].kind;
            if (k == UI_EVT_TOOL || k == UI_EVT_RESULT) tool_turn = true;
        }
        if (tool_turn && state->busy) activity |= UI_ROOM_ACT_TERMINAL;
        if (code_only && state->status == UI_STATUS_STREAMING)
            activity |= UI_ROOM_ACT_TERMINAL;
        if (front_talk) activity &= ~UI_ROOM_ACT_TERMINAL;
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts);
        double now_ms=ts.tv_sec*1000.0+ts.tv_nsec/1e6;
        /* Input processing: a fresh user message is READ first --
           gaze down at the input box, head scanning left to right
           at autoregressive speed (~44 chars/s) for as long as the
           message takes to read, THEN thinking. He stays at the
           front for both; neither backs away from the camera. */
        int last_user = -1;
        for (int i = state->n_events - 1; i >= 0; i--)
            if (state->events[i].kind == UI_EVT_USER) { last_user = i; break; }
        bool reading_input = false;
        if (state->busy && last_user >= 0 &&
            state->status != UI_STATUS_STREAMING) {
            if (ui->read_event != last_user) {
                ui->read_event = last_user;
                ui->read_start_ms = now_ms;
            }
            double chars = state->events[last_user].text
                         ? (double)strlen(state->events[last_user].text) : 0;
            double read_ms = chars / 44.0 * 1000.0;
            if (read_ms < 1200) read_ms = 1200;
            if (read_ms > 3500) read_ms = 3500;
            /* only while nothing newer than the user message has
               happened (tool/result/think means he has moved on) */
            bool moved_on = false;
            for (int i = last_user + 1; i < state->n_events; i++) {
                ui_event_kind_t k = state->events[i].kind;
                if (k == UI_EVT_TOOL || k == UI_EVT_RESULT ||
                    k == UI_EVT_THINK) moved_on = true;
            }
            reading_input = !moved_on &&
                            (now_ms - ui->read_start_ms) < read_ms;
        }
        /* model loading: defer room/GPU until ready (state 5) */
        int rstate = (state->status_text &&
                      strstr(state->status_text,"loading model")) ? 5
                   : consolidating ? 4
                   : front_talk ? 1 /* front, talking to the user */
                   : (tool_turn || code_only) && state->busy ? 2
                     /* at the computer for the whole tool turn,
                        including the thinking after a result: he is
                        reading its output there, not thinking at
                        the front. This MUST outrank reading/thinking
                        or the brief WORKING window never moves him. */
                   : reading_input ? 7 /* reading the input box */
                   : state->status==UI_STATUS_THINKING ? 8 /* thinking, front */
                   : state->n_queued>0 && state->busy &&
                     !(activity & UI_ROOM_ACT_TERMINAL) ? 3
                   : (activity & UI_ROOM_ACT_TERMINAL) && state->busy ? 2
                   : state->status==UI_STATUS_STREAMING ? 1 /* talking */
                   : (activity & UI_ROOM_ACT_RECALL) ? 6
                   : state->busy ? 2 : 0;
        if (rstate == 1) activity &= ~UI_ROOM_ACT_TERMINAL;
        /* while he is reading the fresh user message: attentive listening face */
        const char *face_emotion = reading_input ? "listening" : emotion;
        face_cb_t cb={ui,L->face_y,L->face_x,L->face_h,L->face_w,role,face_emotion,state->emotion_text};
        ui->entity_dx=0; ui->entity_dy=0; ui->entity_scale=1.0f;
        ui->entity_plane=false; ui->entity_yaw=0; ui->entity_pitch=0;
        ui->eye_scan=0.0f;
        ui->entity_mouth_x=0;
        ui->entity_mouth_y=L->face_y+L->face_h*3/4;
        ui->entity_top_y=L->face_y+L->face_h/8;
        ui->entity_cx=L->face_x+L->face_w/2;
        monitor_cb_t mcb={ui,state};
        /* the monitor text and the wall todo board are drawn inside
           room3d as braille-subpixel text on their room surfaces:
           the computer and the board sit behind Jerry in depth, so
           his hands/face occlude them like the rest of the room */
        ui_room3d_draw(ui,L->face_y,L->face_x,L->face_h,L->face_w,rstate,
                       state->n_queued,activity,state->progress,
                       now_ms,face_cb,&cb,
                       state->todos,state->n_todos,
                       monitor_cb,&mcb);
        /* thinking above his head, and paged dialogue only while
           he is at the front talking to the user */
        draw_thinking(ui, state, L->face_y, L->face_x, L->face_h, L->face_w);
        if (front_talk)
            draw_dialogue(ui, state, L->face_y, L->face_x, L->face_h, L->face_w);
        else
            ui->dlg_waiting = false;
        /* no square border around face; blended oval fade only */
    } else {
        ui_feed_draw_full(ui, state, L->chat_y, 0, L->chat_h, L->chat_w);
    }
    if (L->side_visible)
        ui_side_draw(ui, state, L->side_y, L->side_x, L->side_h, L->side_w);
    else if (L->todo_visible)
        ui_todo_draw(ui, state, L->todo_y, L->todo_x, L->todo_h, L->todo_w);
    /* The input bar is the only chrome below the room/log. It is
       drawn last so the cursor lands in it. */
    ui_input_draw(ui, L->input_y, ui->cols);

    wrefresh(ui->scr);
    ui->frame++;
}

/* ── input / commands ───────────────────────────────────────────────────── */

static int ascii_lower(int c) {
    return (c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c;
}

static void lower_token(char *dst, size_t dstsz, const char *src) {
    size_t i = 0;
    if (!src) src = "";
    for (; src[i] && i + 1 < dstsz; i++) dst[i] = (char)ascii_lower(src[i]);
    dst[i] = 0;
}

/* Returns true when the command was handled by the UI itself. Only the command
   word is lowercased; the argument keeps its case (fixes B7/B8). */
static bool ui_handle_command(ui_ctx_t *ui, const char *line) {
    char cmd[32];
    size_t ci = 0;
    const char *p = line + 1; /* skip '/' */
    while (*p && *p != ' ' && *p != '\t' && ci + 1 < sizeof(cmd))
        cmd[ci++] = (char)ascii_lower((unsigned char)*p++);
    cmd[ci] = 0;
    while (*p == ' ' || *p == '\t') p++;
    const char *arg = p;

    if (strcmp(cmd, "quit") == 0 || strcmp(cmd, "q") == 0 || strcmp(cmd, "exit") == 0) {
        ui->quit = true;
        return true;
    }
    if (strcmp(cmd, "theme") == 0) {
        if (!*arg) {
            ui_set_theme(ui, ui->theme == UI_THEME_DARK ? UI_THEME_LIGHT : UI_THEME_DARK, false);
            return true;
        }
        char a[16];
        lower_token(a, sizeof(a), arg);
        ui_theme_t t;
        bool auto_detect;
        if (ui_theme_parse(a, &t, &auto_detect)) ui_set_theme(ui, t, auto_detect);
        return true;
    }
    if (strcmp(cmd, "face") == 0) {
        char a[16];
        lower_token(a, sizeof(a), arg);
        if (!*a || strcmp(a, "toggle") == 0) ui->face_enabled = !ui->face_enabled;
        else if (strcmp(a, "show") == 0) ui->face_enabled = true;
        else if (strcmp(a, "hide") == 0) ui->face_enabled = false;
        return true;
    }
    if (strcmp(cmd, "log") == 0) {
        char a[16];
        lower_token(a, sizeof(a), arg);
        if (!*a || strcmp(a, "toggle") == 0) ui->log_mode = !ui->log_mode;
        else if (strcmp(a, "on") == 0) ui->log_mode = true;
        else if (strcmp(a, "off") == 0) ui->log_mode = false;
        else {
            snprintf(ui->hint_flash, sizeof(ui->hint_flash),
                     "usage: /log on | /log off");
            ui->hint_flash_until = ui->frame + 30;
            return true;
        }
        ui->feed_scroll = 0;
        return true;
    }
    if (strcmp(cmd, "chat_threshold") == 0) {
        int n = atoi(arg);
        if (n > 0) ui->chat_threshold = n;
        return true;
    }
    if (ui->hooks && ui->hooks->command)
        return ui->hooks->command(ui, cmd, arg, ui->hooks->ud);
    return false;
}

static void ui_submit_line(ui_ctx_t *ui) {
    char raw[UI_INPUT_MAX];
    memcpy(raw, ui->input, sizeof(raw));
    raw[sizeof(raw) - 1] = 0;
    ui->input_len = 0;
    ui->input[0] = 0;

    char *s = raw;
    while (*s == ' ' || *s == '\t') s++;
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == ' ' || s[n - 1] == '\t')) s[--n] = 0;
    if (!*s) return;

    if (*s == '/' && ui_handle_command(ui, s)) return;
    if (ui->hooks && ui->hooks->submit) {
        ui->hooks->submit(ui, s, ui->hooks->ud);
        ui->feed_scroll = 0;
        ui->chat_scroll = 0;
    }
}

static void ui_backspace(ui_ctx_t *ui) {
    if (ui->input_len <= 0) return;
    int i = ui->input_len - 1;
    while (i > 0 && ((unsigned char)ui->input[i] & 0xC0) == 0x80) i--;
    ui->input_len = i;
    ui->input[i] = 0;
}

static void ui_scroll_by(ui_ctx_t *ui, int delta) {
    if (1) {
        ui->feed_scroll += delta;
        if (ui->feed_scroll < 0) ui->feed_scroll = 0;
    } else {
        ui->chat_scroll += delta;
        if (ui->chat_scroll < 0) ui->chat_scroll = 0;
    }
}

bool ui_handle_key(ui_ctx_t *ui, int key) {
    if (!ui) return false;
    if (key == KEY_F(3) || key == 18) { /* F3 / Ctrl+R: /log toggle */
        ui->log_mode = !ui->log_mode;
        ui->feed_scroll = 0;
        return true;
    }
    if (key == KEY_F(4)) { ui->tool_expand = !ui->tool_expand; return true; }
    /* Queue focus: Tab (9, Termux extra-key), Shift-Tab (KEY_BTAB),
       F2, or Ctrl+Q (17). Tab alone was undiscoverable and silent when
       the queue was empty, which read as "Tab isn't focusing". */
    if (key == '\t' || key == 9 || key == KEY_BTAB ||
        key == KEY_F(2) || key == 17) {
        if (ui->n_queued > 0) {
            ui->queue_focus = !ui->queue_focus;
        } else {
            ui->queue_focus = false;
            snprintf(ui->hint_flash, sizeof(ui->hint_flash),
                     "queue empty \u2014 type + Enter while Jerry works to queue");
            ui->hint_flash_until = ui->frame + 30; /* ~3 s at 10 fps */
        }
        return true;
    }
    if (ui->queue_focus && ui->n_queued > 0) {
        if (key == KEY_UP || key == 'k') {
            if (ui->queue_sel > 0) ui->queue_sel--;
            return true;
        }
        if (key == KEY_DOWN || key == 'j') {
            if (ui->queue_sel < ui->n_queued - 1) ui->queue_sel++;
            return true;
        }
        if (key == KEY_DC || key == KEY_BACKSPACE || key == 127 ||
            key == 'd' || key == 'x') {
            if (ui->hooks && ui->hooks->queue_action)
                ui->hooks->queue_action(ui, 0, ui->queue_sel, ui->hooks->ud);
            return true;
        }
        if (key == '\r' || key == '\n' || key == KEY_ENTER) {
            if (ui->hooks && ui->hooks->queue_action)
                ui->hooks->queue_action(ui, 1, ui->queue_sel, ui->hooks->ud);
            ui->queue_focus = false;
            return true;
        }
        if (key == 27) { ui->queue_focus = false; return true; }
        /* other keys fall through to typing/scroll */
    }
    if (key == 27) {
        /* Esc = stop everything (outside queue focus, where Esc just leaves the
         * queue). Host cancels the generation in place and may pull queued
         * text into the input bar. */
        ui->dlg_waiting = false;
        if (ui->hooks && ui->hooks->interrupt)
            ui->hooks->interrupt(ui, ui->hooks->ud);
        return true;
    }
    /* Game dialogue: Space scrolls to the next 3 lines. Only with
       an empty input, so typing a message keeps its spaces. */
    if (key == ' ' && ui->dlg_waiting && ui->input_len == 0 &&
        !ui->queue_focus && !ui->log_mode) {
        ui->dlg_page++;
        ui->dlg_waiting = false; /* render recomputes */
        return true;
    }
    switch (key) {
    case KEY_RESIZE:
        /* Refresh dimensions now; layout is recomputed on the next render. */
        getmaxyx(ui->scr, ui->rows, ui->cols);
        return true;
    case KEY_UP:
        ui_scroll_by(ui, 1);
        return true;
    case KEY_DOWN:
        ui_scroll_by(ui, -1);
        return true;
    case KEY_PPAGE:
        ui_scroll_by(ui, 8);
        return true;
    case KEY_NPAGE:
        ui_scroll_by(ui, -8);
        return true;
    case 3:  /* Ctrl+C when not delivered as SIGINT (Ctrl+Q = queue) */
        ui->quit = true;
        return false;
    case KEY_BACKSPACE:
    case 127:
    case 8:
        ui_backspace(ui);
        return true;
    case '\r':
    case '\n':
    case KEY_ENTER:
        ui_submit_line(ui);
        return !ui->quit;
    default:
        break;
    }
    if (key >= 32 && key <= 255) {
        if (ui->input_len < UI_INPUT_MAX - 1) {
            ui->input[ui->input_len++] = (char)key;
            ui->input[ui->input_len] = 0;
        }
    }
    return true;
}

int ui_run(ui_ctx_t *ui, const ui_hooks_t *hooks, int duration_ms) {
    if (!ui || !ui->scr) return -1;
    ui->hooks = hooks;
    g_ui_signal = 0;

    struct sigaction sa, old_int, old_term;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = ui_signal_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, &old_int);
    sigaction(SIGTERM, &sa, &old_term);

    /* Paint BEFORE the first tick. The host tick spawns the agent
       worker (model/HTP/Vulkan load); spawning it before the first
       render races first paint against that load and the terminal
       sits on the shell line for the whole load. One snapshot+render
       here puts the loading face on screen first, unconditionally. */
    {
        const ui_state_t *st = hooks && hooks->snapshot ? hooks->snapshot(hooks->ud) : NULL;
        ui_render(ui, st);
    }
    struct timespec start, next;
    clock_gettime(CLOCK_MONOTONIC, &start);
    next = start;
    const long tick_ns = 100L * 1000L * 1000L; /* 100 ms tick = 10 fps */

    while (!ui->quit) {
        if (g_ui_signal) {
            ui->quit = true;
            break;
        }
        int ch;
        /* Bounded key drain: an input/resize flood must never starve
           tick+render (unbounded drain = screen never paints). */
        for (int nk = 0; nk < 64 && (ch = wgetch(ui->scr)) != ERR; nk++) {
            if (!ui_handle_key(ui, ch)) break;
        }
        if (ui->quit) break;

        if (hooks && hooks->tick) hooks->tick(ui, hooks->ud);
        const ui_state_t *st = (hooks && hooks->snapshot) ? hooks->snapshot(hooks->ud) : NULL;
        ui_render(ui, st);

        if (duration_ms > 0) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            long elapsed = (now.tv_sec - start.tv_sec) * 1000L +
                           (now.tv_nsec - start.tv_nsec) / 1000000L;
            if (elapsed >= duration_ms) break;
        }

        next.tv_nsec += tick_ns;
        if (next.tv_nsec >= 1000000000L) {
            next.tv_sec += 1;
            next.tv_nsec -= 1000000000L;
        }
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (now.tv_sec > next.tv_sec ||
            (now.tv_sec == next.tv_sec && now.tv_nsec >= next.tv_nsec)) {
            next = now; /* slow frame: do not accumulate backlog */
            continue;
        }
        struct timespec req;
        req.tv_sec = next.tv_sec - now.tv_sec;
        req.tv_nsec = next.tv_nsec - now.tv_nsec;
        if (req.tv_nsec < 0) {
            req.tv_sec -= 1;
            req.tv_nsec += 1000000000L;
        }
        nanosleep(&req, NULL);
    }

    ui->hooks = NULL;
    sigaction(SIGINT, &old_int, NULL);
    sigaction(SIGTERM, &old_term, NULL);
    return 0;
}
