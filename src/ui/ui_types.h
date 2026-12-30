/* Jerry-3 UI — model-independent shared types (no llama includes). */
#ifndef JERRY3_UI_TYPES_H
#define JERRY3_UI_TYPES_H

#include <stdbool.h>

#define UI_DEFAULT_CHAT_THRESHOLD 15
#define UI_CHAT_MIN_ROWS 3
#define UI_FACE_MIN_H 10
#define UI_MIN_ROWS_FACE 13
#define UI_MIN_ROWS_NOFACE 10
#define UI_MIN_COLS_FACE 30
#define UI_MIN_COLS_NOFACE 40

/* Unified feed entry kinds: chat roles and log kinds share one enum (fixes B6). */
typedef enum {
    UI_EVT_USER = 0,
    UI_EVT_ASSISTANT,
    UI_EVT_TOOL,
    UI_EVT_RESULT,
    UI_EVT_THINK,
    UI_EVT_STREAM,
    UI_EVT_ERROR,
    UI_EVT_WORKER,
    UI_EVT_SYSTEM,
    UI_EVT_INFO,
    UI_EVT_OTHER
} ui_event_kind_t;

typedef enum {
    UI_PRI_LOW = 0,
    UI_PRI_MED,
    UI_PRI_HIGH
} ui_priority_t;

typedef struct {
    ui_event_kind_t kind;
    const char *text;
    const char *ts;         /* "HH:MM" display timestamp, nullable */
    const char *expression; /* assistant only, nullable */
} ui_event_t;

typedef struct {
    const char *text;
    ui_priority_t priority;
    bool done;
    bool active;   /* status == in_progress */
} ui_todo_t;

typedef enum {
    UI_STATUS_IDLE = 0,
    UI_STATUS_THINKING,
    UI_STATUS_STREAMING,
    UI_STATUS_WORKING,
    UI_STATUS_RUNNING,
    UI_STATUS_ERROR,
    UI_STATUS_CUSTOM
} ui_status_kind_t;

/* Snapshot of everything the UI draws. Owned by the caller; read-only for the UI. */
/* Room interaction activity: what Jerry is doing with the room.
   TERMINAL = outputting code/info at the workbench terminal,
   LEARNING = consolidating (new book forms on the memory shelf),
   RECALL   = using memories (particles shelf -> Jerry). */
#define UI_ROOM_ACT_TERMINAL 1
#define UI_ROOM_ACT_LEARNING 2
#define UI_ROOM_ACT_RECALL   4

typedef struct {
    const ui_event_t *events;
    int n_events;
    const ui_todo_t *todos;
    int n_todos;
    ui_status_kind_t status;
    const char *status_text; /* optional label for CUSTOM/WORKING (e.g. "→ todo_write") */
    const char *expression;  /* probe/expression label, nullable */
    const char *emotion_text; /* live emotion readout (top-3 text), nullable (W16) */
    const char *role;        /* current role name for face placeholder + status, e.g. "doctor" */
    int ctx_tokens;
    float tps;
    float progress;       /* determinate progress 0..1, <0 = none */
    const char *progress_label; /* e.g. "consolidating: training" */
    const char *const *queued;  /* messages waiting for the current turn */
    int n_queued;
    bool busy;                  /* turn in flight: Enter queues instead of sends */
    int room_activity;          /* UI_ROOM_ACT_* bits; 0 = derive in ui.c */
} ui_state_t;

#endif /* JERRY3_UI_TYPES_H */
