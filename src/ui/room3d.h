#ifndef JERRY3_UI_ROOM3D_H
#define JERRY3_UI_ROOM3D_H
#include "ui_types.h"
struct ui_ctx; typedef struct ui_ctx ui_ctx_t;
/* In-room computer monitor: terminal output drawn on the CRT glass as
   braille-subpixel text (btext.c) on a FIXED character grid -- resizing
   the terminal changes the dot resolution, never the character count. */
#define UI_MON_COLS 24
#define UI_MON_ROWS 8
/* Wall todo board: fixed character grid (same rule). */
#define UI_WB_COLS 14
#define UI_WB_ROWS 10
/* Set in the list-change tracker (matches the app's todo cap). */
#define UI_TW_MAX_TODOS 16
/* One line of monitor text. style: 0 normal phosphor, 1 dim (tool
   results), 2 error (red). */
typedef struct { char text[64]; unsigned char style; } ui_mon_line_t;

/* state: 0 idle 1 talking 2 working/terminal 3 queued 4 sleeping/
   learning 5 loading 6 recalling (at the memory shelf).
   activity: UI_ROOM_ACT_* bits (terminal/learning/recall particles).
   progress: consolidation 0..1 or <0 (drives the new book forming).
   face_draw paints transparent ink particles over the room, inside
   the blended oval fade that follows Jerry around the room.
   monitor_lines fills the terminal lines to draw on the CRT glass
   (returns the count; the last UI_MON_ROWS are shown, bottom-aligned).
   todos/n_todos: the live plan -- drawn on the wall board, and a
   change (new item or one marked done) makes Jerry walk over to the
   board and write it (the marked-off line gets a red strike).
   state also: 7 reading input, 8 thinking (both at the front). */
void ui_room3d_draw(ui_ctx_t *ui,int y,int x,int h,int w,int state,int queued_n,
                    int activity,float progress,double now_ms,
                    void (*face_draw)(void*),void *face_ud,
                    const ui_todo_t *todos,int n_todos,
                    int (*monitor_lines)(void*,ui_mon_line_t*,int),void *monitor_ud);
#endif
