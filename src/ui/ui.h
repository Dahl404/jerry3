/* Jerry-3 UI — standalone ncurses phone-first TUI (model-independent). */
#ifndef JERRY3_UI_H
#define JERRY3_UI_H

#include <curses.h>
#include <stdbool.h>
#include <stdio.h>

#include "ui_types.h"
#include "layout.h"
#include "theme.h"
#include "face_panel.h"

#define UI_INPUT_MAX 512

typedef struct ui_ctx ui_ctx_t;

/* Hooks supplied by the host (demo or jerry3 agent bridge). */
typedef struct ui_hooks {
    /* Current state snapshot; called once per frame. May return NULL (empty UI). */
    const ui_state_t *(*snapshot)(void *ud);
    /* Called once per frame after key handling and before drawing. */
    void (*tick)(ui_ctx_t *ui, void *ud);
    /* Called for non-command submitted input; may append events to its state. */
    void (*submit)(ui_ctx_t *ui, const char *text, void *ud);
    /* Slash commands the UI does not handle itself (/quit /theme /face
       /log /chat_threshold): cmd is lowercased, arg keeps its case. Return true
       if handled (e.g. /help); false lets the line reach submit. */
    bool (*command)(ui_ctx_t *ui, const char *cmd, const char *arg, void *ud);
    /* Queued-message action: 0=delete index, 1=edit index (pull into input). */
    bool (*queue_action)(ui_ctx_t *ui, int action, int index, void *ud);
    /* Esc outside queue focus = stop everything. The host cancels the in-flight
       generation in place (the agent stays alive and goes back to idle/front)
       and may write ui->input / ui->input_len (e.g. pull queued text into the
       input bar). */
    void (*interrupt)(ui_ctx_t *ui, void *ud);
    void *ud;
} ui_hooks_t;

struct ui_ctx {
    WINDOW *scr;
    FILE *tty_out; /* dedicated curses output; stdout belongs to libraries */
    SCREEN *screen;
    int rows, cols;
    int frame;           /* tick counter; 10 fps render loop */
    int feed_scroll;     /* 0 = latest; >0 = scrolled up */
    int chat_scroll;
    char input[UI_INPUT_MAX];
    int input_len;
    bool quit;
    bool busy;           /* mirrored from snapshot for input hint */
    int n_queued;        /* mirrored from snapshot */
    int queue_sel;       /* selected queued message */
    bool queue_focus;    /* Tab/F2/Ctrl+Q: Up/Down/Delete/Enter act on queue */
    bool log_mode;       /* /log on: full log above the input bar; /log off: room */
    bool tool_expand;    /* F4: expand tool results in full */
    char hint_flash[80]; /* transient input hint (e.g. queue empty) */
    char status_hint[96];/* busy/progress label shown on the input bar
                           (the input bar is the only chrome) */
    int hint_flash_until;/* frame at which hint_flash expires */
    bool face_enabled;
    bool face_over_room; /* face ink stamped over braille room */
    float eye_scan;      /* -1..1: eyes look left..right (reading scan,
                            eyes only -- the head does not turn) */
    float entity_dx, entity_dy, entity_scale; /* Jerry's position in the room (cells), set by room3d */
    int entity_mouth_y; /* absolute row under his mouth, for speech */
    int entity_top_y;   /* absolute row of the top of the face plane */
    /* In-room computer monitor + wall todo board: both are braille-
       subpixel text on room surfaces now (room3d.c + btext.c), drawn
       into the room framebuffer before the hands/face pass -- depth
       and occlusion come from the room itself, no cell rects. */
    /* Game-dialogue paging: assistant output prints 3 lines at a
       time under his mouth and waits for Space (input empty) to
       scroll to the next 3. dlg_event/dlg_hash identify the current
       message so a new one resets to page 0; streaming growth of
       the same message never auto-advances past the reader. */
    int dlg_page, dlg_pages, dlg_event;
    unsigned dlg_hash;
    bool dlg_waiting;   /* more pages below: Space advances */
    int dlg_front_until;/* frame until which spoken output keeps him
                           at the main window talking to the user */
    int read_event;     /* user event index being read (input scan) */
    double read_start_ms;/* when reading that input began */
    float entity_mouth_x; /* absolute col of his mouth (plane-projected) */
    /* Face plane in the room's 3D space, set by room3d each frame.
       The face is a flat plane of particles at depth entity_jz,
       turned by entity_yaw/entity_pitch; face_art projects every
       particle through the room camera (exact perspective, plus a
       small ink relief toward the camera) instead of stamping it
       flat in panel cells. Hands/IK/speech use the same basis, so
       face and arms move as one entity. entity_plane=false (room
       off / loading) keeps the original flat face untouched. */
    bool entity_plane;
    float entity_yaw, entity_pitch;   /* radians; yaw+ turns to terminal, pitch+ looks down */
    float entity_cx, entity_cy;       /* absolute cell centre of the plane */
    float entity_hw, entity_hh;       /* plane half extents (cells) */
    float entity_depth_k;             /* plane half-width (world) / depth: perspective strength */
    float entity_ax, entity_ay;       /* centre world x/depth, y/depth (exact projection) */
    int chat_threshold;
    bool theme_auto;
    ui_theme_t theme;
    ui_layout_t layout;
    ui_face_provider_t face_provider; /* zeroed = v0.1 placeholder only */
    /* thinking-phrase animation */
    int think_phrase_idx;
    int think_char_count;
    int think_phase;     /* 0 typing, 1 pause, 2 erasing */
    int think_pause_cnt;
    const ui_hooks_t *hooks;
};

/* Enter curses, colours, theme, nodelay. Returns 0 on success. */
int ui_init(ui_ctx_t *ui);
/* Restore cursor, leave curses. */
void ui_shutdown(ui_ctx_t *ui);

/* Draw one frame from a state snapshot and refresh. */
void ui_render(ui_ctx_t *ui, const ui_state_t *state);

/* Handle one key; returns false when quit is requested. */
bool ui_handle_key(ui_ctx_t *ui, int key);

/* 10 fps (100 ms) render loop: drain keys, tick, render, sleep remainder.
   duration_ms > 0 auto-exits after that much wall time (demo/evidence capture). */
int ui_run(ui_ctx_t *ui, const ui_hooks_t *hooks, int duration_ms);

/* Switch theme at runtime (/theme); auto_detect re-enables COLORFGBG detection. */
void ui_set_theme(ui_ctx_t *ui, ui_theme_t theme, bool auto_detect);

#endif /* JERRY3_UI_H */
