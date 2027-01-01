/* Jerry-3 — `jerry3 ui`: ncurses phone-first TUI wired to the agent harness.
 *
 * Threading model (docs/ARCHITECTURE.md):
 *   - UI main thread: owns curses, all drawing, key handling and the session
 *     state (events, todos, status, emotion readout). Runs the existing ~10 fps ui_run().
 *   - Worker thread: owns the agent (model load, agent_open / agent_run_turn,
 *     llama generation). Agent callbacks run on the worker; they only build
 *     heap pending messages and push them onto a mutex-protected queue. They
 *     never touch curses or UI-owned state and never draw.
 *   - shared_t (one mutex + condvar) guards both directions: UI -> worker
 *     (prompt / quit) and worker -> UI (pending event queue). The UI drains
 *     the queue at the start of each tick (~100 ms) and owns the snapshot it
 *     renders, so the render loop is never blocked by generation.
 */
#include "ui_cli.h"

#include "agent.h"
#include "emotion.h"
#include "json_util.h"
#include "tools.h"
#include "ui/text.h"
#include "ui/ui.h"
#include "ui/face_art.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define UI_APP_MAX_EVENTS 256
#define UI_APP_MAX_TODOS 16
#define UI_APP_TODO_TEXT 160
#define UI_APP_LABEL_MAX 16
#define UI_APP_STATUS_TEXT 96
#define UI_APP_TOOL_ARG_MAX 100
#define UI_APP_RESULT_MAX 1600
#define UI_APP_PROMPT_MAX 2048

/* ── cross-thread pending queue ─────────────────────────────────────────── */

typedef enum {
    PEND_EVENT = 0,   /* append feed event: ev_kind + s1 */
    PEND_STREAM,      /* append s1 to the live assistant event */
    PEND_THINK,       /* append s1 to the live think event */
    PEND_FINAL,       /* end of step: s1 = content, s2 = reasoning */
    PEND_STATUS,      /* i1 = ui_status_kind_t, s1 = status_text */
    PEND_STATS,       /* i1 = prompt/context tokens, d1 = tok/s */
    PEND_TODO,        /* s1 = todo_write "todos" JSON array */
    PEND_READY,       /* s1 = session path */
    PEND_TURN_DONE,
    PEND_TURN_CANCELLED, /* Esc: turn stopped in place (agent still alive) */
    PEND_EMOTION,     /* emo = live emotion readout (raw scores + top text) */
    PEND_PROGRESS,    /* s1 = label, d1 = fraction (<0 clears) */
    PEND_FATAL        /* s1 = error text; UI exits cleanly */
} pend_kind_t;

typedef struct pending {
    struct pending *next;
    int kind;
    int ev_kind;
    int i1;
    int i2;
    double d1;
    char *s1;
    char *s2;
    j3_emotion_readout_t *emo;
} pending_t;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_cond_t done_cv; /* worker -> UI: worker_done set */
    bool worker_done;
    pending_t *head;
    pending_t *tail;
    bool quit;        /* UI -> worker: stop after the current turn */
    bool have_prompt; /* UI -> worker: prompt waiting */
    char *prompt;
} shared_t;

typedef struct {
    ui_event_t ev[UI_APP_MAX_EVENTS];
    char *text[UI_APP_MAX_EVENTS];
    char ts[UI_APP_MAX_EVENTS][8];
    int n;
} event_store_t;

typedef struct ui_app {
    shared_t sh;
    agent_config_t cfg;      /* strings borrowed from argv / system prompt buffer */
    bool enable_thinking;

    /* UI-owned state (only touched on the UI thread after init). */
    event_store_t store;
    ui_todo_t todos[UI_APP_MAX_TODOS];
    char todo_text[UI_APP_MAX_TODOS][UI_APP_TODO_TEXT];
    int n_todos;
    char label[UI_APP_LABEL_MAX];
    char expression[32];        /* shown expression (sustained) */
    char expr_desired[32];      /* candidate; promoted after 450ms */
    double expr_since_ms;
    char emo_candidate[32]; double emo_candidate_since_ms;
    ui_face_art_t face_art;
    /* emotion smoothing: EMA scores + dominant hysteresis */
    float emo_ema[J3_EMOTION_MAX_STATES];
    char emo_names[J3_EMOTION_MAX_STATES][J3_EMOTION_NAME_MAX];
    int emo_n; char emo_dominant[32]; double emo_since_ms;
    double next_blink_ms, blink_until_ms;
    unsigned blink_rng; bool blink_double_pending;
    /* talking-mouth cadence (see app_tick): current/target frame
       0=closed 1=slight 2=open 3=wide, next step time, and when the
       last visible stream delta landed (mouth only moves while
       tokens are actually arriving). Zero-init = closed/idle. */
    int talk_frame, talk_target;
    double talk_next_ms, last_stream_ms;
    char emotion_text[192];
    j3_emotion_readout_t last_emotion;
    bool have_emotion;
    bool emotion_dirty;
    double last_state_ms;
    char state_path[1200];
    char status_text[UI_APP_STATUS_TEXT];
    ui_status_kind_t status;
    int ctx_tokens;
    float tps;
    float progress;
    char progress_label[64];
    ui_state_t snap;
    int live_assistant; /* index of the streaming assistant event, or -1 */
    int live_think;     /* index of the streaming think event, or -1 */
    bool turn_active;
    agent_ctx_t *agent; /* set by worker after agent_open; for Esc cancel */
    bool ready;
    bool worker_started;
    pthread_t worker;
    bool fatal;
    int exit_code;
    char fatal_msg[1024];
    /* Queued user messages (UI thread + agent thread). Typed while a turn is
       in flight: the agent takes them at the NEXT prompt processing (step) of
       the running turn via take_injected_user, so he reads them mid-turn
       instead of after the turn ends; anything left when the turn ends is
       dispatched as the next turn. Persisted so a crash or close does not lose
       them. qmu guards the array: the UI thread pushes/edits while the agent
       thread takes injected messages. */
    char *queue[32];
    int n_queue;
    char queue_path[1200];
    pthread_mutex_t qmu;
    /* Per-frame copy of the queue for the UI thread's snapshot/render (the
       agent thread may pop at any time, so the render never reads queue[]). */
    char snap_q[32][UI_INPUT_MAX];
    const char *snap_qp[32];
    int snap_nq;
} ui_app_t;

/* Worker-thread-only streaming filter state (one generation step at a time). */
enum { ST_NORMAL = 0, ST_THINK, ST_TOOL };

typedef enum {
    ACT_SKIP = 0,
    ACT_THINK_ON,
    ACT_THINK_OFF,
    ACT_TOOL_ON,
    ACT_TOOL_OFF
} tag_action_t;

typedef struct {
    ui_app_t *app;
    int state;
    char buf[512];
    size_t len;
} worker_t;

/* ── small helpers ──────────────────────────────────────────────────────── */

static double app_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e3 + (double) ts.tv_nsec / 1e6;
}

/* Blink scheduling: exponential-ish inter-blink interval (mean ~3.2s,
   clamped 1.2-7.5s) so timing feels organic, not metronomic. xorshift32
   seeded once from the monotonic clock; no rand() global state. */
static double blink_unit(ui_app_t *a) {
    if (!a->blink_rng) a->blink_rng = (unsigned)app_now_ms() * 2654435761u | 1u;
    unsigned x = a->blink_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    a->blink_rng = x;
    return (x >> 8) / 16777216.0; /* [0,1) */
}
static double blink_interval_ms(ui_app_t *a) {
    double u = blink_unit(a);
    double ms = 1200.0 - log(1.0 - u) * 2000.0; /* exponential tail */
    if (ms > 7500.0) ms = 7500.0;
    return ms;
}

static void ts_now(char out[8]) {
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    strftime(out, 8, "%H:%M", &tm);
}

static pending_t *pending_new(int kind, int ev_kind, const char *s1, const char *s2,
                              int i1, double d1) {
    pending_t *p = (pending_t *) calloc(1, sizeof(*p));
    if (!p) {
        return NULL;
    }
    p->kind = kind;
    p->ev_kind = ev_kind;
    p->i1 = i1;
    p->d1 = d1;
    p->s1 = s1 ? strdup(s1) : NULL;
    p->s2 = s2 ? strdup(s2) : NULL;
    if ((s1 && !p->s1) || (s2 && !p->s2)) {
        free(p->s1);
        free(p->s2);
        free(p);
        return NULL;
    }
    return p;
}

static void app_queue(ui_app_t *a, pending_t *p) {
    if (!p) {
        return;
    }
    pthread_mutex_lock(&a->sh.mu);
    if (a->sh.tail) {
        a->sh.tail->next = p;
    } else {
        a->sh.head = p;
    }
    a->sh.tail = p;
    pthread_mutex_unlock(&a->sh.mu);
}

static void queue_event(ui_app_t *a, ui_event_kind_t kind, const char *text) {
    app_queue(a, pending_new(PEND_EVENT, (int) kind, text, NULL, 0, 0.0));
}

/* ── UI-owned event store (UI thread only) ──────────────────────────────── */

static void store_fix_indices(ui_app_t *a, int removed) {
    if (a->live_assistant == removed) a->live_assistant = -1;
    else if (a->live_assistant > removed) a->live_assistant--;
    if (a->live_think == removed) a->live_think = -1;
    else if (a->live_think > removed) a->live_think--;
}

static void store_remove(ui_app_t *a, int idx) {
    event_store_t *s = &a->store;
    if (idx < 0 || idx >= s->n) {
        return;
    }
    free(s->text[idx]);
    int tail = s->n - idx - 1;
    if (tail > 0) {
        memmove(&s->ev[idx], &s->ev[idx + 1], (size_t) tail * sizeof(s->ev[0]));
        memmove(&s->text[idx], &s->text[idx + 1], (size_t) tail * sizeof(s->text[0]));
        memmove(&s->ts[idx], &s->ts[idx + 1], (size_t) tail * sizeof(s->ts[0]));
    }
    s->n--;
    s->text[s->n] = NULL;
    store_fix_indices(a, idx);
}

static int store_add(ui_app_t *a, ui_event_kind_t kind, const char *text) {
    event_store_t *s = &a->store;
    if (s->n >= UI_APP_MAX_EVENTS) {
        store_remove(a, 0);
    }
    int i = s->n++;
    s->text[i] = strdup(text ? text : "");
    if (!s->text[i]) {
        s->n--;
        return -1;
    }
    s->ev[i].kind = kind;
    s->ev[i].text = s->text[i];
    ts_now(s->ts[i]);
    s->ev[i].ts = s->ts[i];
    s->ev[i].expression = NULL;
    return i;
}

static void store_set_text(ui_app_t *a, int idx, const char *text) {
    event_store_t *s = &a->store;
    if (idx < 0 || idx >= s->n) {
        return;
    }
    char *copy = strdup(text ? text : "");
    if (!copy) {
        return;
    }
    free(s->text[idx]);
    s->text[idx] = copy;
    s->ev[idx].text = copy;
}

static void store_append_text(ui_app_t *a, int idx, const char *piece) {
    event_store_t *s = &a->store;
    if (idx < 0 || idx >= s->n || !piece || !*piece) {
        return;
    }
    size_t old_len = s->text[idx] ? strlen(s->text[idx]) : 0;
    size_t add = strlen(piece);
    char *nb = (char *) realloc(s->text[idx], old_len + add + 1);
    if (!nb) {
        return;
    }
    memcpy(nb + old_len, piece, add + 1);
    s->text[idx] = nb;
    s->ev[idx].text = nb;
}

/* ── pending queue handlers (UI thread) ─────────────────────────────────── */

static bool str_is_ws(const char *s) {
    for (; s && *s; s++) {
        if (*s != ' ' && *s != '\t' && *s != '\r' && *s != '\n') {
            return false;
        }
    }
    return true;
}

/* Expression stability: status flips (thinking/streaming/working) and
   emotion wobble used to rename the expression constantly, restarting
   face assembly. Desired expression must be sustained 450ms before it
   is shown (error immediate); face_art additionally morphs particles
   instead of repopulating. */
static void want_expression(ui_app_t *a, const char *name) {
    if (strcmp(a->expr_desired, name) != 0) {
        snprintf(a->expr_desired, sizeof(a->expr_desired), "%s", name);
        a->expr_since_ms = app_now_ms();
    }
    if (strcmp(name, "error") == 0)
        snprintf(a->expression, sizeof(a->expression), "%s", name);
}
static void set_status(ui_app_t *a, ui_status_kind_t kind, const char *text) {
    a->status = kind;
    snprintf(a->status_text, sizeof(a->status_text), "%s", text ? text : "");
    switch (kind) {
    case UI_STATUS_THINKING: want_expression(a, "thinking"); break;
    case UI_STATUS_STREAMING: want_expression(a, "speaking"); break;
    case UI_STATUS_WORKING:
    case UI_STATUS_RUNNING: want_expression(a, "working"); break;
    case UI_STATUS_ERROR: want_expression(a, "error"); break;
    case UI_STATUS_IDLE:
    default: want_expression(a, "neutral"); break;
    }
}

static void app_apply_todos(ui_app_t *a, const char *json) {
    if (!json || !*json) {
        return;
    }
    char err[128];
    err[0] = '\0';
    j3_json_val_t *arr = j3_json_parse(json, err, sizeof(err));
    if (!arr || arr->kind != J3_JSON_ARRAY) {
        j3_json_free(arr);
        return;
    }
    size_t n = j3_json_len(arr);
    if (n > UI_APP_MAX_TODOS) {
        n = UI_APP_MAX_TODOS;
    }
    a->n_todos = 0;
    for (size_t i = 0; i < n; i++) {
        const j3_json_val_t *item = j3_json_at(arr, i);
        if (!item || item->kind != J3_JSON_OBJECT) {
            continue;
        }
        const char *content = j3_json_str(j3_json_obj_get(item, "content"));
        if (!content || !*content) {
            continue;
        }
        const char *prio = j3_json_str(j3_json_obj_get(item, "priority"));
        const char *status = j3_json_str(j3_json_obj_get(item, "status"));
        /* Standard shape carries status; the legacy `completed` bool is the
         * fallback when status is absent. */
        const bool done = (status && *status)
                        ? strcmp(status, "completed") == 0
                        : j3_json_bool(j3_json_obj_get(item, "completed"), false);
        const bool active = (status && strcmp(status, "in_progress") == 0);
        int k = a->n_todos++;
        snprintf(a->todo_text[k], sizeof(a->todo_text[k]), "%s", content);
        a->todos[k].text = a->todo_text[k];
        a->todos[k].priority = (prio && strcmp(prio, "high") == 0) ? UI_PRI_HIGH
                            : (prio && strcmp(prio, "low") == 0) ? UI_PRI_LOW
                            : UI_PRI_MED;
        a->todos[k].done = done;
        a->todos[k].active = active;
    }
    j3_json_free(arr);
}

/* ── queued user messages ───────────────────────────────────────────────── */

/* All queue helpers below expect a->qmu to be held. */
static void queue_persist_locked(ui_app_t *a) {
    if (!a->queue_path[0]) return;
    char tmp[1240];
    snprintf(tmp, sizeof(tmp), "%s.tmp", a->queue_path);
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    for (int i = 0; i < a->n_queue; i++) {
        for (const char *p = a->queue[i]; *p; p++) {
            if (*p == '\\') fputs("\\\\", f);
            else if (*p == '\n') fputs("\\n", f);
            else fputc(*p, f);
        }
        fputc('\n', f);
    }
    fflush(f);
    fsync(fileno(f));
    fclose(f);
    rename(tmp, a->queue_path);
}

static void queue_load(ui_app_t *a) {
    const char *home = getenv("HOME");
    snprintf(a->queue_path, sizeof(a->queue_path),
             "%s/.jerry3/queued_messages.txt", home ? home : ".");
    FILE *f = fopen(a->queue_path, "r");
    if (!f) return;
    char line[UI_INPUT_MAX];
    while (a->n_queue < 32 && fgets(line, sizeof(line), f)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n-1] == '\n' || line[n-1] == '\r')) line[--n] = 0;
        if (!n) continue;
        char out[UI_INPUT_MAX]; size_t o = 0;
        for (size_t i = 0; i < n && o + 1 < sizeof(out); i++) {
            if (line[i] == '\\' && i + 1 < n) {
                i++;
                out[o++] = line[i] == 'n' ? '\n' : line[i];
            } else out[o++] = line[i];
        }
        out[o] = 0;
        a->queue[a->n_queue] = strdup(out);
        if (a->queue[a->n_queue]) a->n_queue++;
    }
    fclose(f);
}

static bool queue_push(ui_app_t *a, const char *text) {
    pthread_mutex_lock(&a->qmu);
    bool ok = false;
    if (a->n_queue < 32) {
        a->queue[a->n_queue] = strdup(text);
        if (a->queue[a->n_queue]) {
            a->n_queue++;
            queue_persist_locked(a);
            ok = true;
        }
    }
    pthread_mutex_unlock(&a->qmu);
    return ok;
}

/* Pop the oldest message (ownership passes to the caller); NULL when empty. */
static char *queue_pop(ui_app_t *a) {
    pthread_mutex_lock(&a->qmu);
    char *text = NULL;
    if (a->n_queue > 0) {
        text = a->queue[0];
        memmove(&a->queue[0], &a->queue[1],
                (size_t)(a->n_queue - 1) * sizeof(a->queue[0]));
        a->n_queue--;
        a->queue[a->n_queue] = NULL;
        queue_persist_locked(a);
    }
    pthread_mutex_unlock(&a->qmu);
    return text;
}

/* Esc = stop everything: pull every queued message into `out`, joined in order
 * with a space (single-line input bar), and empty the queue. */
static void queue_take_all(ui_app_t *a, char *out, size_t outsz) {
    if (!out || outsz == 0) return;
    out[0] = '\0';
    size_t len = 0;
    pthread_mutex_lock(&a->qmu);
    for (int i = 0; i < a->n_queue; i++) {
        const char *s = a->queue[i] ? a->queue[i] : "";
        for (; *s; s++) {
            if (*s == '\n' || *s == '\r' || *s == '\t') {
                /* keep the input single-line */
                if (len + 1 < outsz) out[len++] = ' ';
                continue;
            }
            if (len + 1 < outsz) out[len++] = *s;
        }
        free(a->queue[i]);
        a->queue[i] = NULL;
        if (i + 1 < a->n_queue && len + 1 < outsz) out[len++] = ' ';
    }
    a->n_queue = 0;
    if (len > 0 || out[0]) queue_persist_locked(a);
    out[len] = '\0';
    pthread_mutex_unlock(&a->qmu);
}

static void queue_remove(ui_app_t *a, int idx) {
    pthread_mutex_lock(&a->qmu);
    if (idx >= 0 && idx < a->n_queue) {
        free(a->queue[idx]);
        memmove(&a->queue[idx], &a->queue[idx + 1],
                (size_t)(a->n_queue - idx - 1) * sizeof(a->queue[0]));
        a->n_queue--;
        a->queue[a->n_queue] = NULL;
        queue_persist_locked(a);
    }
    pthread_mutex_unlock(&a->qmu);
}

/* Send one message to the worker now. Caller ensures no turn active. */
static void dispatch_prompt(ui_app_t *a, const char *text) {
    store_add(a, UI_EVT_USER, text);
    a->turn_active = true;
    if (a->ready) set_status(a, UI_STATUS_THINKING, "");
    else set_status(a, UI_STATUS_WORKING, "loading model…");
    pthread_mutex_lock(&a->sh.mu);
    agent_ctx_t *ctx = a->agent;
    if (ctx) {
        /* A new turn starts clean: an earlier Esc cancel must not leak into it. */
        agent_clear_cancel(ctx);
    }
    free(a->sh.prompt);
    a->sh.prompt = strdup(text);
    a->sh.have_prompt = a->sh.prompt != NULL;
    pthread_cond_signal(&a->sh.cv);
    pthread_mutex_unlock(&a->sh.mu);
}

static void dispatch_next_queued(ui_app_t *a) {
    if (a->turn_active || a->fatal || !a->worker_started) return;
    char *next = queue_pop(a);
    if (next) {
        dispatch_prompt(a, next);
        free(next);
    }
}

static void handle_pending(ui_app_t *a, pending_t *p) {
    const char *s1 = p->s1 ? p->s1 : "";
    switch (p->kind) {
    case PEND_EVENT:
        store_add(a, (ui_event_kind_t) p->ev_kind, s1);
        break;
    case PEND_STREAM:
        if (*s1) {
            /* Do not open the chat entry on leading whitespace only (e.g. the
               newline after </think>); the step-final text is authoritative. */
            if (a->live_assistant < 0 && str_is_ws(s1)) break;
            if (a->live_assistant < 0)
                a->live_assistant = store_add(a, UI_EVT_ASSISTANT, "");
            store_append_text(a, a->live_assistant, s1);
            a->last_stream_ms = app_now_ms();
            set_status(a, UI_STATUS_STREAMING, "");
        }
        break;
    case PEND_THINK:
        if (*s1) {
            if (a->live_think < 0 && str_is_ws(s1)) break;
            if (a->live_think < 0)
                a->live_think = store_add(a, UI_EVT_THINK, "");
            store_append_text(a, a->live_think, s1);
            set_status(a, UI_STATUS_THINKING, "");
        }
        break;
    case PEND_FINAL: {
        const char *content = s1;
        const char *reason = p->s2 ? p->s2 : "";
        if (*content) {
            if (a->live_assistant >= 0) store_set_text(a, a->live_assistant, content);
            else a->live_assistant = store_add(a, UI_EVT_ASSISTANT, content);
        } else if (a->live_assistant >= 0) {
            store_remove(a, a->live_assistant);
        }
        if (*reason) {
            if (a->live_think >= 0) store_set_text(a, a->live_think, reason);
            else a->live_think = store_add(a, UI_EVT_THINK, reason);
        } else if (a->live_think >= 0) {
            store_remove(a, a->live_think);
        }
        a->progress = -1.0f;
    a->live_assistant = -1;
        a->live_think = -1;
        break;
    }
    case PEND_STATUS:
        set_status(a, (ui_status_kind_t) p->i1, s1);
        break;
    case PEND_STATS:
        a->ctx_tokens = p->i1;
        a->tps = (float) p->d1;
        break;
    case PEND_TODO:
        app_apply_todos(a, s1);
        break;
    case PEND_EMOTION:
        if (p->emo && p->emo->n_states > 0) {
            a->last_emotion = *p->emo;
            a->have_emotion = true;
            a->emotion_dirty = true;
            /* EMA (alpha .35) + relative-intensity readout: raw cosines sit
               ~0.06 flat, so display share-of-top and pick dominant by EMA
               with hysteresis (challenger must beat incumbent by 15% and
               incumbent held >=800ms) to stop face flicker. */
            int n = p->emo->n_states;
            if (a->emo_n != n) { a->emo_n = n; memset(a->emo_ema,0,sizeof(a->emo_ema)); }
            int best = -1; float bv = -1e9f;
            for (int i = 0; i < n; i++) {
                snprintf(a->emo_names[i], sizeof(a->emo_names[i]), "%s", p->emo->names[i]);
                a->emo_ema[i] = a->emo_ema[i] == 0 ? p->emo->scores[i]
                    : 0.65f*a->emo_ema[i] + 0.35f*p->emo->scores[i];
                if (a->emo_ema[i] > bv) { bv = a->emo_ema[i]; best = i; }
            }
            /* top-3 by EMA, intensity = score/top */
            int idx[3] = {-1,-1,-1};
            for (int k = 0; k < 3; k++) { float v=-1e9f;
                for (int i=0;i<n;i++){ bool used=false;
                    for(int j=0;j<k;j++) if(idx[j]==i) used=true;
                    if(!used && a->emo_ema[i]>v){v=a->emo_ema[i];idx[k]=i;} } }
            char *o = a->emotion_text; size_t cap = sizeof(a->emotion_text);
            o[0]=0;
            for (int k=0;k<3 && idx[k]>=0;k++) {
                char part[64];
                snprintf(part,sizeof(part),"%s%s %.2f", k?" \u00b7 ":"",
                         a->emo_names[idx[k]], bv>0.001f? a->emo_ema[idx[k]]/bv : 0.0f);
                strncat(o, part, cap - strlen(o) - 1);
            }
            if (best >= 0) {
                double now = app_now_ms();
                float inc = -1e9f;
                for (int i=0;i<n;i++) if (strcmp(a->emo_names[i],a->emo_dominant)==0) inc=a->emo_ema[i];
                if (strcmp(a->emo_candidate, a->emo_names[best]) != 0) {
                    snprintf(a->emo_candidate,sizeof(a->emo_candidate),"%s",a->emo_names[best]);
                    a->emo_candidate_since_ms = now;
                }
                if (!a->emo_dominant[0] ||
                    (bv > inc*1.15f + 0.005f &&
                     now - a->emo_candidate_since_ms >= 700 &&
                     now - a->emo_since_ms >= 800)) {
                    if (strcmp(a->emo_dominant, a->emo_names[best]) != 0) {
                        snprintf(a->emo_dominant,sizeof(a->emo_dominant),"%s",a->emo_names[best]);
                        a->emo_since_ms = now;
                    }
                }
                if ((a->status == UI_STATUS_IDLE || a->status == UI_STATUS_STREAMING) &&
                    a->emo_dominant[0])
                    want_expression(a, a->emo_dominant);
            }
        }
        break;
    case PEND_PROGRESS:
        a->progress = (float) p->d1;
        snprintf(a->progress_label, sizeof(a->progress_label), "%s",
                 p->d1 >= 0.0 ? s1 : "");
        if (p->d1 >= 0.0) set_status(a, UI_STATUS_WORKING, s1);
        /* consolidation is his sleep: closed eyes, soft smile */
        if (p->d1 >= 0.0 && s1 && strstr(s1, "consolidat"))
            want_expression(a, "sleeping");
        break;
    case PEND_READY: {
        a->ready = true;
        char msg[UI_APP_PROMPT_MAX];
        snprintf(msg, sizeof(msg), "agent ready · session %s", s1);
        store_add(a, UI_EVT_INFO, msg);
        if (a->turn_active) set_status(a, UI_STATUS_THINKING, "");
        else {
            set_status(a, UI_STATUS_IDLE, "");
            dispatch_next_queued(a);
        }
        break;
    }
    case PEND_TURN_DONE:
        a->progress = -1.0f;
        a->progress_label[0] = '\0';
        a->turn_active = false;
        a->live_assistant = -1;
        a->live_think = -1;
        set_status(a, UI_STATUS_IDLE, "");
        dispatch_next_queued(a);
        break;
    case PEND_TURN_CANCELLED:
        /* Esc = stop everything: the turn ended in place, the agent is idle
         * again and back at the window. Queued messages were pulled into the
         * input bar by the Esc handler, so anything still queued was typed
         * AFTER the stop and starts the next turn. */
        a->progress = -1.0f;
        a->progress_label[0] = '\0';
        a->turn_active = false;
        a->live_assistant = -1;
        a->live_think = -1;
        set_status(a, UI_STATUS_IDLE, "");
        store_add(a, UI_EVT_INFO, "stopped");
        dispatch_next_queued(a);
        break;
    case PEND_FATAL:
        store_add(a, UI_EVT_ERROR, s1);
        set_status(a, UI_STATUS_ERROR, "error");
        a->turn_active = false;
        a->fatal = true;
        a->exit_code = 1;
        snprintf(a->fatal_msg, sizeof(a->fatal_msg), "%s", s1);
        break;
    default:
        break;
    }
}

static void app_drain(ui_app_t *a) {
    pthread_mutex_lock(&a->sh.mu);
    pending_t *list = a->sh.head;
    a->sh.head = NULL;
    a->sh.tail = NULL;
    pthread_mutex_unlock(&a->sh.mu);

    while (list) {
        pending_t *p = list;
        list = p->next;
        handle_pending(a, p);
        free(p->s1);
        free(p->s2);
        free(p->emo);
        free(p);
    }
}

/* ── worker thread: agent callbacks ─────────────────────────────────────── */

static void push_delta(worker_t *w, int kind, const char *s, size_t n) {
    if (n == 0 || !s) {
        return;
    }
    char *tmp = (char *) malloc(n + 1);
    if (!tmp) {
        return;
    }
    memcpy(tmp, s, n);
    tmp[n] = '\0';
    app_queue(w->app, pending_new(kind, 0, tmp, NULL, 0, 0.0));
    free(tmp);
}

static const struct {
    const char *tag;
    tag_action_t act;
} STREAM_TAGS[] = {
    { "<think>", ACT_THINK_ON },
    { "</think>", ACT_THINK_OFF },
    { "<function", ACT_TOOL_ON },
    { "</function>", ACT_TOOL_OFF },
    { "<tool_call>", ACT_TOOL_ON },
    { "</tool_call>", ACT_TOOL_OFF },
};
#define STREAM_TAG_COUNT ((int) (sizeof(STREAM_TAGS) / sizeof(STREAM_TAGS[0])))

static bool tag_relevant(int state, tag_action_t act) {
    if (state == ST_TOOL) return act == ACT_TOOL_OFF;
    if (state == ST_THINK)
        return act == ACT_THINK_OFF || act == ACT_THINK_ON || act == ACT_TOOL_ON;
    return true;
}

/* Incremental raw-stream filter: think blocks go to the think feed entry,
   tool-call XML is suppressed (the structured on_tool_call event draws the
   tool box), everything else is visible assistant chat text. Handles tags
   split across token pieces by holding a partial-tag tail. */
static void stream_process(worker_t *w) {
    size_t pos = 0;
    while (pos < w->len) {
        const char *p = w->buf + pos;
        size_t avail = w->len - pos;
        int state = w->state;
        if (p[0] != '<') {
            size_t run = 0;
            while (run < avail && p[run] != '<') run++;
            if (state == ST_NORMAL) push_delta(w, PEND_STREAM, p, run);
            else if (state == ST_THINK) push_delta(w, PEND_THINK, p, run);
            pos += run;
            continue;
        }
        int matched = -1;
        bool partial = false;
        for (int i = 0; i < STREAM_TAG_COUNT; i++) {
            if (!tag_relevant(state, STREAM_TAGS[i].act)) continue;
            size_t tl = strlen(STREAM_TAGS[i].tag);
            if (avail >= tl && memcmp(p, STREAM_TAGS[i].tag, tl) == 0) {
                matched = i;
                break;
            }
            if (avail < tl && memcmp(p, STREAM_TAGS[i].tag, avail) == 0) {
                partial = true;
            }
        }
        if (matched >= 0) {
            switch (STREAM_TAGS[matched].act) {
            case ACT_THINK_ON:  w->state = ST_THINK; break;
            case ACT_THINK_OFF: w->state = ST_NORMAL; break;
            case ACT_TOOL_ON:   w->state = ST_TOOL; break;
            case ACT_TOOL_OFF:  w->state = ST_NORMAL; break;
            case ACT_SKIP:
            default: break;
            }
            pos += strlen(STREAM_TAGS[matched].tag);
        } else if (partial) {
            break; /* wait for more bytes to complete the tag */
        } else {
            if (state == ST_NORMAL) push_delta(w, PEND_STREAM, p, 1);
            else if (state == ST_THINK) push_delta(w, PEND_THINK, p, 1);
            pos += 1;
        }
    }
    if (pos > 0) {
        memmove(w->buf, w->buf + pos, w->len - pos);
        w->len -= pos;
    }
}

static void stream_flush(worker_t *w) {
    if (w->len == 0) {
        return;
    }
    if (w->state == ST_NORMAL) push_delta(w, PEND_STREAM, w->buf, w->len);
    else if (w->state == ST_THINK) push_delta(w, PEND_THINK, w->buf, w->len);
    w->len = 0;
}

static void ui_on_token(const char *piece, size_t len, void *ud) {
    worker_t *w = (worker_t *) ud;
    if (!piece || len == 0) {
        return;
    }
    size_t off = 0;
    while (off < len) {
        size_t space = sizeof(w->buf) - 1 - w->len;
        if (space == 0) {
            stream_process(w);
            space = sizeof(w->buf) - 1 - w->len;
            if (space == 0) break;
        }
        size_t take = len - off;
        if (take > space) take = space;
        memcpy(w->buf + w->len, piece + off, take);
        w->len += take;
        off += take;
        stream_process(w);
    }
}

static void ui_on_assistant_message(const jerry_msg_t *msg, void *ud) {
    worker_t *w = (worker_t *) ud;
    stream_flush(w);
    const char *content = (msg && msg->content) ? msg->content : "";
    const char *reasoning = (msg && msg->reasoning) ? msg->reasoning : "";
    app_queue(w->app, pending_new(PEND_FINAL, 0, content, reasoning, 0, 0.0));
    w->state = w->app->enable_thinking ? ST_THINK : ST_NORMAL;
    w->len = 0;
}

static char *format_tool_call(const jerry_tool_call_t *call) {
    const char *name = (call && call->name) ? call->name : "?";
    if (strcmp(name, "todo_write") == 0) {
        const char *todos = jerry_tool_call_arg(call, "todos");
        char perr[128];
        perr[0] = '\0';
        j3_json_val_t *arr = todos ? j3_json_parse(todos, perr, sizeof(perr)) : NULL;
        if (arr && arr->kind == J3_JSON_ARRAY) {
            char buf[128];
            size_t n = j3_json_len(arr);
            snprintf(buf, sizeof(buf), "todo_write  (%zu todo%s)", n, n == 1 ? "" : "s");
            j3_json_free(arr);
            return j3_strdup(buf);
        }
        j3_json_free(arr);
    }
    j3_buf_t b;
    j3_buf_init(&b);
    j3_buf_append_str(&b, name);
    for (size_t i = 0; call && i < call->n_args; i++) {
        const char *an = call->args[i].name ? call->args[i].name : "?";
        const char *av = call->args[i].value ? call->args[i].value : "";
        char clean[UI_APP_TOOL_ARG_MAX + 1];
        size_t k = 0;
        for (size_t j = 0; av[j] && k < UI_APP_TOOL_ARG_MAX; j++) {
            char c = av[j];
            clean[k++] = (c == '\n' || c == '\r' || c == '\t') ? ' ' : c;
        }
        bool clipped = av[k] != '\0';
        /* Do not leave a partial UTF-8 sequence at the clip point. */
        while (k > 0 && ((unsigned char) clean[k - 1] & 0xC0) == 0x80) k--;
        if (k > 0 && ((unsigned char) clean[k - 1] & 0xC0) == 0xC0) k--;
        clean[k] = '\0';
        j3_buf_appendf(&b, "  %s=", an);
        j3_buf_append(&b, clean, k);
        if (clipped) j3_buf_append_str(&b, "…");
    }
    return b.data ? b.data : j3_strdup(name);
}

static void ui_on_tool_call(const jerry_tool_call_t *call, void *ud) {
    worker_t *w = (worker_t *) ud;
    ui_app_t *a = w->app;
    const char *name = (call && call->name) ? call->name : "?";
    if (strcmp(name, "todo_write") == 0) {
        const char *todos = jerry_tool_call_arg(call, "todos");
        if (todos) {
            app_queue(a, pending_new(PEND_TODO, 0, todos, NULL, 0, 0.0));
        }
    }
    char *desc = format_tool_call(call);
    if (desc) {
        queue_event(a, UI_EVT_TOOL, desc);
        free(desc);
    }
    char stext[UI_APP_STATUS_TEXT];
    snprintf(stext, sizeof(stext), "→ %s", name);
    app_queue(a, pending_new(PEND_STATUS, 0, stext, NULL, UI_STATUS_WORKING, 0.0));
}

static void ui_on_tool_result(const char *name, const char *result, bool is_error, void *ud) {
    (void) name;
    worker_t *w = (worker_t *) ud;
    ui_app_t *a = w->app;
    const char *res = result ? result : "";
    size_t rl = strlen(res);
    /* Tool errors already carry the "ERROR: " prefix from tools.c; add it only
     * when the result does not have it yet (avoids "ERROR: ERROR: ..."). */
    const bool has_error_prefix = rl >= 7 && strncmp(res, "ERROR: ", 7) == 0;
    const char *prefix = (is_error && !has_error_prefix) ? "ERROR: " : "";
    const size_t plen = strlen(prefix);
    if (plen + rl > UI_APP_RESULT_MAX) {
        size_t keep = UI_APP_RESULT_MAX;
        const char *suffix = "\n… (truncated for display)";
        const size_t suffix_len = strlen(suffix);
        char *buf = (char *) malloc(plen + keep + suffix_len + 1);
        if (buf) {
            memcpy(buf, prefix, plen);
            memcpy(buf + plen, res, keep);
            strcpy(buf + plen + keep, suffix);
            queue_event(a, UI_EVT_RESULT, buf);
            free(buf);
        }
    } else if (plen > 0) {
        size_t need = plen + rl + 1;
        char *buf = (char *) malloc(need);
        if (buf) {
            memcpy(buf, prefix, plen);
            memcpy(buf + plen, res, rl + 1);
            queue_event(a, UI_EVT_RESULT, buf);
            free(buf);
        }
    } else {
        queue_event(a, UI_EVT_RESULT, res);
    }
    /* The tool loop starts another generation step after the result. */
    app_queue(a, pending_new(PEND_STATUS, 0, "", NULL, UI_STATUS_THINKING, 0.0));
}

static void ui_on_stats(const agent_stats_t *stats, void *ud) {
    worker_t *w = (worker_t *) ud;
    if (!stats) {
        return;
    }
    app_queue(w->app, pending_new(PEND_STATS, 0, NULL, NULL,
                                  (int) stats->prompt_tokens, stats->tok_s));
}

static void ui_on_emotion(const j3_emotion_readout_t *rd, void *ud) {
    worker_t *w = (worker_t *) ud;
    if (!w || !rd || rd->n_states <= 0) {
        return;
    }
    pending_t *p = pending_new(PEND_EMOTION, 0, NULL, NULL, 0, 0.0);
    if (!p) {
        return;
    }
    p->emo = (j3_emotion_readout_t *) malloc(sizeof(*p->emo));
    if (!p->emo) {
        free(p);
        return;
    }
    *p->emo = *rd;
    app_queue(w->app, p);
}

static void ui_on_progress(const char *label, float frac, void *ud) {
    worker_t *w = (worker_t *) ud;
    if (!w) return;
    app_queue(w->app, pending_new(PEND_PROGRESS, 0, label ? label : "",
                                  NULL, 0, (double) frac));
}

/* Prompt-processing commit point (runs on the AGENT thread at the start of
 * every tool-loop step): hand the oldest queued user message to the agent so
 * it is appended to the conversation and read in THIS step's prompt -- he sees
 * what you typed while the previous step was generating/running tools, inside
 * the same turn, instead of waiting for the whole turn to end. The UI queue
 * entry is removed and the message shows up in the feed as a user event. */
static char *ui_take_injected_user(void *ud) {
    worker_t *w = (worker_t *) ud;
    if (!w) return NULL;
    ui_app_t *a = w->app;
    char *text = NULL;
    pthread_mutex_lock(&a->qmu);
    if (a->n_queue > 0) {
        text = a->queue[0];
        memmove(&a->queue[0], &a->queue[1],
                (size_t)(a->n_queue - 1) * sizeof(a->queue[0]));
        a->n_queue--;
        a->queue[a->n_queue] = NULL;
        queue_persist_locked(a);
    }
    pthread_mutex_unlock(&a->qmu);
    if (text) {
        fprintf(stderr, "jerry3: queued user message injected at prompt processing (%zu bytes)\n",
                strlen(text));
        queue_event(a, UI_EVT_USER, text);
    }
    return text; /* ownership passes to the agent, which frees it */
}

/* Portable bounded-join signal: bionic has no timed pthread join,
   so the worker sets worker_done under sh.mu and broadcasts done_cv
   on every exit path; shutdown timed-waits on it (POSIX condvar). */
static void worker_mark_done(ui_app_t *a) {
    pthread_mutex_lock(&a->sh.mu);
    a->sh.worker_done = true;
    pthread_cond_broadcast(&a->sh.done_cv);
    pthread_mutex_unlock(&a->sh.mu);
}

static void *worker_main(void *arg) {
    ui_app_t *a = (ui_app_t *) arg;
    jerry_tools_set_workspace(NULL);

    worker_t w;
    memset(&w, 0, sizeof(w));
    w.app = a;
    w.state = a->enable_thinking ? ST_THINK : ST_NORMAL;

    agent_callbacks_t cbs;
    memset(&cbs, 0, sizeof(cbs));
    cbs.on_token = ui_on_token;
    cbs.on_tool_call = ui_on_tool_call;
    cbs.on_tool_result = ui_on_tool_result;
    cbs.on_assistant_message = ui_on_assistant_message;
    cbs.on_stats = ui_on_stats;
    cbs.on_emotion = ui_on_emotion;
    cbs.on_progress = ui_on_progress;
    cbs.take_injected_user = ui_take_injected_user;
    cbs.ud = &w;

    app_queue(a, pending_new(PEND_STATUS, 0, "loading model…", NULL, UI_STATUS_WORKING, 0.0));

    agent_ctx_t *ctx = NULL;
    char err[1024];
    err[0] = '\0';
    if (agent_open(&a->cfg, &cbs, &ctx, err, sizeof(err)) != 0) {
        app_queue(a, pending_new(PEND_FATAL, 0, err[0] ? err : "failed to open agent",
                                 NULL, 0, 0.0));
        worker_mark_done(a);
        return NULL;
    }
    fprintf(stderr,"jerry3: worker agent ready, queueing READY\n");
    pthread_mutex_lock(&a->sh.mu);
    a->agent = ctx; /* published for Esc cancel (UI thread reads it under sh.mu) */
    pthread_mutex_unlock(&a->sh.mu);
    const char *session = agent_session_path(ctx);
    app_queue(a, pending_new(PEND_READY, 0, session ? session : "", NULL, 0, 0.0));

    for (;;) {
        pthread_mutex_lock(&a->sh.mu);
        while (!a->sh.quit && !a->sh.have_prompt) {
            pthread_cond_wait(&a->sh.cv, &a->sh.mu);
        }
        if (a->sh.quit) {
            pthread_mutex_unlock(&a->sh.mu);
            break;
        }
        char *prompt = NULL;
        if (a->sh.have_prompt) {
            prompt = a->sh.prompt;
            a->sh.prompt = NULL;
            a->sh.have_prompt = false;
        }
        pthread_mutex_unlock(&a->sh.mu);
        if (!prompt) {
            continue;
        }

        char *answer = NULL;
        err[0] = '\0';
        fprintf(stderr,"jerry3: worker turn start prompt_bytes=%zu\n",prompt?strlen(prompt):0);
        const int rc = agent_run_turn_deferred_persist(ctx, prompt ? prompt : "", &answer, err, sizeof(err));
        free(prompt);
        free(answer);
        if (rc == AGENT_TURN_CANCELLED) {
            /* Esc = stop everything: generation abandoned in place. The turn is
             * over but the agent loop keeps running -- do NOT exit, do not
             * treat this as a fatal error; the next message starts a new turn. */
            fprintf(stderr, "jerry3: worker turn cancelled by user (Esc); loop continues\n");
            /* The raw stream filter may be mid-<think>/mid-tool-call: reset it so
             * the next turn's tokens are not swallowed (and drop a held partial
             * tag tail instead of emitting it). */
            w.state = a->enable_thinking ? ST_THINK : ST_NORMAL;
            w.len = 0;
            app_queue(a, pending_new(PEND_TURN_CANCELLED, 0, NULL, NULL, 0, 0.0));
            agent_persist_memory(ctx);
            continue;
        }
        if (rc != 0) {
            app_queue(a, pending_new(PEND_FATAL, 0, err[0] ? err : "agent turn failed",
                                     NULL, 0, 0.0));
            agent_persist_memory(ctx);
            break;
        }
        app_queue(a, pending_new(PEND_TURN_DONE, 0, NULL, NULL, 0, 0.0));
        /* Register persist after TURN_DONE: the answer is final, so the UI
         * accepts the next prompt while serialize+write runs here. A prompt
         * submitted meanwhile queues in sh.prompt and runs after persist. */
        agent_persist_memory(ctx);
    }

    agent_close(ctx);
    worker_mark_done(a);
    return NULL;
}

/* ── UI hooks ───────────────────────────────────────────────────────────── */

static const ui_state_t *app_snapshot(void *ud) {
    ui_app_t *a = (ui_app_t *) ud;
    ui_state_t *s = &a->snap;
    s->events = a->store.ev;
    s->n_events = a->store.n;
    s->todos = a->todos;
    s->n_todos = a->n_todos;
    s->status = a->status;
    s->status_text = a->status_text[0] ? a->status_text : NULL;
    { const char *fe = getenv("JERRY3_FACE_EXPR"); /* debug/evidence override */
      s->expression = (fe && *fe) ? fe : (a->expression[0] ? a->expression : NULL); }
    s->emotion_text = a->emotion_text[0] ? a->emotion_text : NULL;
    s->role = a->label;
    s->ctx_tokens = a->ctx_tokens;
    s->tps = a->tps;
    s->progress = a->progress;
    s->progress_label = a->progress_label[0] ? a->progress_label : NULL;
    /* Copy the queue under qmu: the agent thread may take an injected message
     * at any time, so the render must not read queue[] directly. */
    pthread_mutex_lock(&a->qmu);
    int nq = a->n_queue;
    if (nq > (int)(sizeof(a->snap_q) / sizeof(a->snap_q[0])))
        nq = (int)(sizeof(a->snap_q) / sizeof(a->snap_q[0]));
    for (int i = 0; i < nq; i++) {
        snprintf(a->snap_q[i], sizeof(a->snap_q[i]), "%s",
                 a->queue[i] ? a->queue[i] : "");
        a->snap_qp[i] = a->snap_q[i];
    }
    pthread_mutex_unlock(&a->qmu);
    a->snap_nq = nq;
    s->queued = (const char *const *) a->snap_qp;
    s->n_queued = a->snap_nq;
    s->busy = a->turn_active || !a->ready;
    s->room_activity = 0; /* ui.c derives terminal/learning/recall */
    return s;
}

static bool app_ensure_worker(ui_ctx_t *ui, ui_app_t *a) {
    if (a->worker_started) {
        return true;
    }
    a->worker_started = true;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 8u * 1024u * 1024u);
    const int rc = pthread_create(&a->worker, &attr, worker_main, a);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        a->worker_started = false;
        a->fatal = true;
        a->exit_code = 1;
        snprintf(a->fatal_msg, sizeof(a->fatal_msg),
                 "failed to start agent thread (%d)", rc);
        if (ui) {
            ui->quit = true;
        }
        return false;
    }
    return true;
}

static void app_tick(ui_ctx_t *ui, void *ud) {
    ui_app_t *a = (ui_app_t *) ud;
    if (!a->worker_started) {
        if (!app_ensure_worker(ui, a)) {
            return;
        }
    }
    app_drain(a);
    {   /* alive: randomized blink (eyes only, mouth unchanged), glance on action.
           Interval exponential-ish 1.2-7.5s, duration 120-180ms, ~15%
           double-blink (second blink ~280ms after first). */
        double now = app_now_ms();
        if (a->next_blink_ms == 0) a->next_blink_ms = now + blink_interval_ms(a);
        if (now >= a->next_blink_ms) {
            a->blink_until_ms = now + 120.0 + blink_unit(a) * 60.0;
            if (a->blink_double_pending) {
                a->blink_double_pending = false;
                a->next_blink_ms = now + blink_interval_ms(a);
            } else if (blink_unit(a) < 0.15) {
                a->blink_double_pending = true;
                a->next_blink_ms = a->blink_until_ms + 160.0 + blink_unit(a) * 120.0;
            } else {
                a->next_blink_ms = now + blink_interval_ms(a);
            }
        }
        const char *fb = getenv("JERRY3_FACE_BLINK"); /* debug/evidence override */
        a->face_art.blink = ((fb && *fb && *fb != '0') || now < a->blink_until_ms) &&
            a->status != UI_STATUS_ERROR;
        a->face_art.glance_dx = a->progress >= 0 ? 2 :
            a->status == UI_STATUS_WORKING || a->status == UI_STATUS_RUNNING ? 2 :
            a->status == UI_STATUS_THINKING ? -2 :
            a->status == UI_STATUS_ERROR ? 0 : 0;
        a->face_art.glance_dy = a->status == UI_STATUS_THINKING ? -1 : 0;
        /* Talking: speech-like syllable cadence, real mouth frames.
           The old driver was a sine beat (880ms period x 3.85s
           envelope): a slow symmetric jaw flap that swept
           closed->wide->closed every cycle, sat shut for up to
           ~1.4s mid-stream, then grinned wide again -- metronomic,
           not speech, and it kept flapping through token gaps /
           hidden tool-call generation as long as status stayed
           STREAMING, then snapped shut on idle.
           Now: a target-frame state machine. Mostly slight/open,
           wide rare and brief, closed as word/phrase pauses.
           Frame only ever steps +-1 toward the target (never a
           closed<->wide jump), ~70ms per step, then holds the
           syllable 90-200ms (closed pause 140-320ms). Mouth moves
           only while visible tokens arrived within 650ms; when
           they stop (idle/tool/thinking/gap) it steps back down
           to closed before releasing to the expression mouth,
           instead of snapping. */
        a->face_art.now_ms = now;
        {   /* rotating loading arc in the eyes while the agent waits on
               the model (prefill / thinking) or the model is loading */
            const char *fl = getenv("JERRY3_FACE_LOADER");
            int ld = (fl && *fl && *fl != '0')
                  || (a->turn_active && a->status == UI_STATUS_THINKING)
                  || (a->status == UI_STATUS_WORKING && a->status_text[0] &&
                      strstr(a->status_text, "loading model"));
            a->face_art.eye_loader = ld;
        }
        if (a->expr_desired[0] && strcmp(a->expr_desired, a->expression) != 0 &&
            now - a->expr_since_ms >= 450)
            snprintf(a->expression, sizeof(a->expression), "%s", a->expr_desired);
        const char *ft = getenv("JERRY3_FACE_TALK"); /* debug/evidence override: 0..1 openness */
        if (ft && *ft) {
            a->face_art.talking = true;
            a->face_art.talk_open = strtod(ft, NULL);
            if (a->face_art.talk_open < 0) a->face_art.talk_open = 0;
            if (a->face_art.talk_open > 1) a->face_art.talk_open = 1;
        } else {
            bool speaking = a->status == UI_STATUS_STREAMING &&
                            a->last_stream_ms > 0 &&
                            now - a->last_stream_ms < 650.0;
            if (speaking) {
                if (now >= a->talk_next_ms) {
                    if (a->talk_frame != a->talk_target) {
                        a->talk_frame += a->talk_target > a->talk_frame ? 1 : -1;
                        a->talk_next_ms = now + 65.0 + blink_unit(a) * 30.0;
                    } else {
                        /* pick next syllable target: slight/open
                           dominate, wide ~8%, closed = pause */
                        double u = blink_unit(a);
                        int t = u < 0.12 ? 0 : u < 0.58 ? 1 : u < 0.93 ? 2 : 3;
                        if (t == a->talk_frame) t = t == 0 ? 1 : t - 1;
                        a->talk_target = t;
                        double hold = a->talk_next_ms == 0 ? 0 /* first syllable: no lead-in pause */
                                    : a->talk_frame == 0 ? 140.0 + blink_unit(a) * 180.0
                                    : a->talk_frame == 3 ? 80.0 + blink_unit(a) * 60.0
                                    : 90.0 + blink_unit(a) * 110.0;
                        a->talk_next_ms = now + hold;
                    }
                }
                a->face_art.talking = true;
            } else if (a->talk_frame > 0) {
                /* ramp shut one frame at a time, then release */
                if (now >= a->talk_next_ms) {
                    a->talk_frame--;
                    a->talk_target = a->talk_frame;
                    a->talk_next_ms = now + 80.0;
                }
                a->face_art.talking = true;
            } else {
                a->talk_target = 0;
                a->talk_next_ms = 0;
                a->face_art.talking = false;
            }
            /* frame -> openness band centre (face_art thresholds
               0.15/0.45/0.75) */
            static const double talk_open_of[4] = {0.05, 0.30, 0.60, 0.90};
            a->face_art.talk_open = a->face_art.talking
                ? talk_open_of[a->talk_frame] : 0;
        }
    }
    if (a->have_emotion && a->emotion_dirty && a->state_path[0]) {
        const double now = app_now_ms();
        if (now - a->last_state_ms >= 200.0) {
            a->last_state_ms = now;
            a->emotion_dirty = false;
            j3_emotion_write_state(a->state_path, a->label, &a->last_emotion);
        }
    }
    if (a->fatal) {
        ui->quit = true;
    }
}

static void restore_input(ui_ctx_t *ui, const char *text) {
    size_t n = strlen(text);
    if (n >= UI_INPUT_MAX) {
        n = UI_INPUT_MAX - 1;
    }
    memcpy(ui->input, text, n);
    ui->input[n] = '\0';
    ui->input_len = (int) n;
}

/* Agent pointer for the UI thread (the worker publishes it under sh.mu). */
static agent_ctx_t *app_agent(ui_app_t *a) {
    pthread_mutex_lock(&a->sh.mu);
    agent_ctx_t *ctx = a->agent;
    pthread_mutex_unlock(&a->sh.mu);
    return ctx;
}

/* Esc = stop everything (ui_hooks_t.interrupt, runs on the UI thread):
 *   1. cancel the in-flight generation in place -- the agent stops at the next
 *      token / prefill-chunk / tool boundary and goes back to idle at the
 *      window; the worker thread and the agent loop keep running, nothing is
 *      torn down, and the next message starts a normal turn;
 *   2. pull every queued user message into the input bar (appended in order),
 *      so the stop hands back what you typed mid-turn to edit or send. */
static void app_interrupt(ui_ctx_t *ui, void *ud) {
    ui_app_t *a = (ui_app_t *) ud;
    if (!a || !ui) return;
    agent_ctx_t *ctx = app_agent(a);
    if (ctx && a->turn_active) {
        agent_cancel(ctx);
        fprintf(stderr, "jerry3: esc: cancel requested (generation stops at next boundary)\n");
    }
    char queued[UI_INPUT_MAX];
    queue_take_all(a, queued, sizeof(queued));
    if (queued[0]) {
        if (ui->input_len > 0) {
            /* keep what is already typed, then append the queued text */
            char merged[UI_INPUT_MAX];
            snprintf(merged, sizeof(merged), "%s %s", ui->input, queued);
            restore_input(ui, merged);
        } else {
            restore_input(ui, queued);
        }
        snprintf(ui->hint_flash, sizeof(ui->hint_flash),
                 "stopped \u00b7 queued text moved to the input \u00b7 Enter sends");
        ui->hint_flash_until = ui->frame + 40;
    } else if (ui->busy) {
        snprintf(ui->hint_flash, sizeof(ui->hint_flash), "stopping\u2026");
        ui->hint_flash_until = ui->frame + 25;
    }
    ui->queue_focus = false;
    ui->feed_scroll = 0;
}

static void app_submit(ui_ctx_t *ui, const char *text, void *ud) {
    (void) ui;
    ui_app_t *a = (ui_app_t *) ud;
    if (a->fatal) {
        /* keep it queued+persisted rather than losing it */
        queue_push(a, text);
        return;
    }
    if (a->turn_active || !a->worker_started || !a->ready) {
        if (!queue_push(a, text))
            store_add(a, UI_EVT_INFO, "queue full (32) — message not queued");
        return;
    }
    dispatch_prompt(a, text);
}

static bool app_queue_action(ui_ctx_t *ui, int action, int index, void *ud) {
    ui_app_t *a = (ui_app_t *) ud;
    if (index < 0 || index >= a->n_queue) return false;
    if (action == 0) { /* delete */
        queue_remove(a, index);
        return true;
    }
    if (action == 1) { /* edit: pull back into input, Enter re-queues/sends */
        char text[UI_INPUT_MAX];
        snprintf(text, sizeof(text), "%s", a->queue[index]);
        queue_remove(a, index);
        restore_input(ui, text);
        return true;
    }
    return false;
}

static bool app_command(ui_ctx_t *ui, const char *cmd, const char *arg, void *ud) {
    (void) ui;
    (void) arg;
    ui_app_t *a = (ui_app_t *) ud;
    if (strcmp(cmd, "help") == 0) {
        store_add(a, UI_EVT_INFO,
                  "commands: /log on|off \xC2\xB7 /theme dark|light|auto"
                  " \xC2\xB7 /face show|hide|toggle \xC2\xB7 /quit \xC2\xB7 /help"
                  "   Enter send/queue while working (queued text is read at the next prompt processing, inside the running turn) \xC2\xB7 Esc stop everything \xC2\xB7 Tab edit queue (\xE2\x86\x91\xE2\x86\x93 select, Enter edit, Del delete)");
        return true;
    }
    return false;
}

/* ── CLI ────────────────────────────────────────────────────────────────── */

static void ui_usage(FILE *f) {
    fprintf(f,
        "Usage:\n"
        "  jerry3 ui -m <model.gguf> [options]        ncurses phone-first UI + agent\n"
        "\n"
        "Options:\n"
        "  -m <gguf>              model file to load (required)\n"
        "  --no-emotion           disable the live emotion probe (capture + readout)\n"
        "  --no-homeostat         disable the affect homeostat (default: on with the probe)\n"
        "  --emotion-stride <n>   probe every Nth decoded token (default 1)\n"
        "  --emotion-log <path>   write per-tick emotion scores as JSONL to <path>\n"
        "  --no-cls               disable CLS-v2 memory (register, hippocampus KV prefix, escalation)\n"
        "  --session <path>       explicit session .jsonl path (reloaded if it exists)\n"
        "  --session-dir <dir>    session directory (default $JERRY3_SESSION_DIR or ~/.jerry3/sessions)\n"
        "  -n <tokens>            per-generation token cap (default unlimited; 0 = unlimited)\n"
        "  -t <threads>           CPU threads (default 1)\n"
        "  -dev <device>          accelerator device to try (default HTP0; CPU forces CPU)\n"
        "  -c <n_ctx>             main KV cells (default hippo budget + decode reserve = 4096+2048,\n"
        "                         $JERRY3_HIPPO_NATIVE_BUDGET / $JERRY3_DECODE_RESERVE / $JERRY3_N_CTX)\n"
        "  --moe-slot-bank <n>    routed-expert slot bank (-1 auto from GGUF, default)\n"
        "  --moe-decode-window <n> per-layer decode window (-1 auto, default)\n"
        "  --moe-prefetch-k <n>   lookahead prefetch depth (-1 llama default)\n"
        "  --system <text>        system prompt text\n"
        "  --system-file <path>   read system prompt from file\n"
        "                         (else $JERRY3_SYSTEM_PROMPT / $JERRY3_SYSTEM_FILE;\n"
        "                          default: \"%s\")\n"
        "  --no-think             disable the template's enable_thinking mode\n"
        "  --max-steps <n>        max tool-loop iterations per turn (default unlimited; 0 = unlimited)\n"
        "  -h, --help             show this help\n"
        "\n"
        "In-UI: /log on|off  /theme dark|light|auto  /face show|hide|toggle  /help  /quit\n"
        "Keys:  ↑↓ PgUp PgDn scroll · Enter submit · Esc stop everything · Ctrl-C quits cleanly\n"
        "\n"
        "Assets: emotion vectors from <exe>/assets/emotions ($JERRY3_EMOTIONS_DIR),\n"
        "homeostat calibration <emotions dir>/homeostat.json, state file\n"
        "~/.jerry3/emotion_state.json ($JERRY3_EMOTION_STATE).\n",
        agent_default_system_prompt());
}

static bool parse_i32_cli(const char *s, int32_t *out) {
    if (!s || !*s) return false;
    char *end = NULL;
    errno = 0;
    const long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < INT32_MIN || v > INT32_MAX) {
        return false;
    }
    *out = (int32_t) v;
    return true;
}

static char *read_file_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        return NULL;
    }
    j3_buf_t b;
    j3_buf_init(&b);
    char chunk[4096];
    size_t n;
    bool too_big = false;
    while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
        if (b.len > 1024 * 1024) {
            too_big = true;
            break;
        }
        if (j3_buf_append(&b, chunk, n) != 0) {
            fclose(f);
            j3_buf_free(&b);
            return NULL;
        }
    }
    fclose(f);
    if (too_big || !b.data) {
        j3_buf_free(&b);
        return NULL;
    }
    while (b.len > 0 && (b.data[b.len - 1] == '\n' || b.data[b.len - 1] == '\r')) {
        b.data[--b.len] = '\0';
    }
    return b.data;
}

static void app_init(ui_app_t *a) {
    memset(a, 0, sizeof(*a));
    pthread_mutex_init(&a->sh.mu, NULL);
    pthread_cond_init(&a->sh.cv, NULL);
    pthread_cond_init(&a->sh.done_cv, NULL);
    pthread_mutex_init(&a->qmu, NULL);
    a->live_assistant = -1;
    a->live_think = -1;
    a->status = UI_STATUS_WORKING;
    /* Loading from frame 1: the worker's PEND_STATUS may not drain
       before the first render, and ui.c defers room/GPU init while
       status_text says "loading model". Without this the first
       frame ran synchronous Vulkan init beside the model load. */
    snprintf(a->status_text, sizeof(a->status_text), "loading model…");
    snprintf(a->expression, sizeof(a->expression), "neutral");
    snprintf(a->label, sizeof(a->label), "jerry");
    a->snap.events = a->store.ev;
    queue_load(a);
}

static void app_free(ui_app_t *a) {
    for (int i = 0; i < a->n_queue; i++) free(a->queue[i]);
    for (int i = 0; i < a->store.n; i++) {
        free(a->store.text[i]);
    }
    /* Anything the worker queued after the UI stopped draining. */
    pthread_mutex_lock(&a->sh.mu);
    pending_t *p = a->sh.head;
    a->sh.head = a->sh.tail = NULL;
    char *prompt = a->sh.prompt;
    a->sh.prompt = NULL;
    pthread_mutex_unlock(&a->sh.mu);
    while (p) {
        pending_t *next = p->next;
        free(p->s1);
        free(p->s2);
        free(p->emo);
        free(p);
        p = next;
    }
    free(prompt);
    pthread_mutex_destroy(&a->qmu);
    pthread_mutex_destroy(&a->sh.mu);
    pthread_cond_destroy(&a->sh.cv);
    pthread_cond_destroy(&a->sh.done_cv);
}

int ui_cli_main(int argc, char **argv, const char *npu_libs_dir) {
    agent_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.device_name = "HTP0";
    /* Main KV allocation cap: hippocampus is the native limit and the
     * active window is reader-KV translated, so main KV only needs the
     * hippo budget plus decode positions -- not a fixed 32768 cells
     * (~480 MiB Q8) resident beside the reader. Both knobs are user
     * configurable; $JERRY3_N_CTX / -c still override outright. */
    { long hippo = 4096, reserve = 2048;
      const char * eh = getenv("JERRY3_HIPPO_NATIVE_BUDGET");
      const char * er = getenv("JERRY3_DECODE_RESERVE");
      if (eh && *eh) { long v = strtol(eh, NULL, 10); if (v >= 0) hippo = v; }
      if (er && *er) { long v = strtol(er, NULL, 10); if (v >= 32) reserve = v; }
      cfg.n_ctx = 49152; (void)hippo; (void)reserve; /* native Q8 KV window */ }
    { const char * e = getenv("JERRY3_N_CTX");
      if (e && *e) { long v = strtol(e, NULL, 10); if (v >= 32) cfg.n_ctx = (uint32_t) v; } }
    cfg.n_predict = 0; /* unlimited */
    cfg.threads = 1;
    cfg.moe_slot_bank = -1;
    cfg.moe_decode_window = -1;
    cfg.moe_prefetch_k = -1;
    cfg.moe_prefill_resident = -1;
    cfg.max_steps = 0; /* unlimited */
    cfg.enable_thinking = true;
    cfg.npu_libs_dir = npu_libs_dir;
    cfg.emotion_probe = true;
    cfg.homeostat = true;
    cfg.emotion_stride = 4; /* probe fetch = 19 layer readbacks/token; stride 4 keeps steering responsive at 1/4 cost. --emotion-stride 1 restores per-token. */
    cfg.cls_memory = true;

    const char *system_text = NULL;
    const char *system_file = NULL;

    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        int32_t v = 0;
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            ui_usage(stdout);
            return 0;
        } else if (strcmp(a, "-m") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 ui: -m needs a path\n");
                return 2;
            }
            cfg.model_path = argv[i];
        } else if (strcmp(a, "--no-emotion") == 0) {
            cfg.emotion_probe = false;
        } else if (strcmp(a, "--no-homeostat") == 0) {
            cfg.homeostat = false;
        } else if (strcmp(a, "--no-cls") == 0) {
            cfg.cls_memory = false;
        } else if (strcmp(a, "--emotion-log") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 ui: --emotion-log needs a path\n");
                return 2;
            }
            cfg.emotion_log = argv[i];
        } else if (strcmp(a, "--emotion-stride") == 0) {
            if (++i >= argc || !parse_i32_cli(argv[i], &v) || v < 1) {
                fprintf(stderr, "jerry3 ui: --emotion-stride needs a positive integer\n");
                return 2;
            }
            cfg.emotion_stride = v;
        } else if (strcmp(a, "-n") == 0) {
            if (++i >= argc || !parse_i32_cli(argv[i], &v) || v < 0) {
                fprintf(stderr, "jerry3 ui: -n needs a non-negative integer\n");
                return 2;
            }
            cfg.n_predict = v;
        } else if (strcmp(a, "-t") == 0) {
            if (++i >= argc || !parse_i32_cli(argv[i], &v) || v < 1) {
                fprintf(stderr, "jerry3 ui: -t needs a positive integer\n");
                return 2;
            }
            cfg.threads = v;
        } else if (strcmp(a, "-dev") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 ui: -dev needs a device name\n");
                return 2;
            }
            cfg.device_name = argv[i];
        } else if (strcmp(a, "-c") == 0) {
            if (++i >= argc || !parse_i32_cli(argv[i], &v) || v < 32) {
                fprintf(stderr, "jerry3 ui: -c needs an integer >= 32\n");
                return 2;
            }
            cfg.n_ctx = (uint32_t) v;
        } else if (strcmp(a, "--moe-slot-bank") == 0) {
            if (++i >= argc || !parse_i32_cli(argv[i], &v)) {
                fprintf(stderr, "jerry3 ui: --moe-slot-bank needs an integer\n");
                return 2;
            }
            cfg.moe_slot_bank = v;
        } else if (strcmp(a, "--moe-decode-window") == 0) {
            if (++i >= argc || !parse_i32_cli(argv[i], &v)) {
                fprintf(stderr, "jerry3 ui: --moe-decode-window needs an integer\n");
                return 2;
            }
            cfg.moe_decode_window = v;
        } else if (strcmp(a, "--moe-prefetch-k") == 0) {
            if (++i >= argc || !parse_i32_cli(argv[i], &v)) {
                fprintf(stderr, "jerry3 ui: --moe-prefetch-k needs an integer\n");
                return 2;
            }
            cfg.moe_prefetch_k = v;
        } else if (strcmp(a, "--moe-prefill-resident") == 0) {
            if (++i >= argc || !parse_i32_cli(argv[i], &v)) {
                fprintf(stderr, "jerry3 ui: --moe-prefill-resident needs an integer\n");
                return 2;
            }
            cfg.moe_prefill_resident = v;
        } else if (strcmp(a, "--system") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 ui: --system needs text\n");
                return 2;
            }
            system_text = argv[i];
        } else if (strcmp(a, "--system-file") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 ui: --system-file needs a path\n");
                return 2;
            }
            system_file = argv[i];
        } else if (strcmp(a, "--no-think") == 0) {
            cfg.enable_thinking = false;
        } else if (strcmp(a, "--max-steps") == 0) {
            if (++i >= argc || !parse_i32_cli(argv[i], &v) || v < 0) {
                fprintf(stderr, "jerry3 ui: --max-steps needs a non-negative integer\n");
                return 2;
            }
            cfg.max_steps = v;
        } else if (strcmp(a, "--session-dir") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 ui: --session-dir needs a directory\n");
                return 2;
            }
            cfg.session_dir = argv[i];
        } else if (strcmp(a, "--session") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 ui: --session needs a path\n");
                return 2;
            }
            cfg.session_file = argv[i];
        } else {
            fprintf(stderr, "jerry3 ui: unknown argument '%s'\n\n", a);
            ui_usage(stderr);
            return 2;
        }
    }

    if (!cfg.model_path) {
        fprintf(stderr, "jerry3 ui: missing -m <model.gguf>\n\n");
        ui_usage(stderr);
        return 2;
    }

    char *system_from_file = NULL;
    if (!system_text && !system_file) {
        const char *env_text = getenv("JERRY3_SYSTEM_PROMPT");
        if (env_text && *env_text) {
            system_text = env_text;
        }
        const char *env_file = getenv("JERRY3_SYSTEM_FILE");
        if (!system_text && env_file && *env_file) {
            system_file = env_file;
        }
    }
    if (system_file) {
        system_from_file = read_file_text(system_file);
        if (!system_from_file) {
            fprintf(stderr, "jerry3 ui: cannot read system prompt file '%s'\n", system_file);
            return 2;
        }
        system_text = system_from_file;
    }
    cfg.system_prompt = system_text;

    ui_app_t app;
    app_init(&app);
    app.cfg = cfg;
    app.enable_thinking = cfg.enable_thinking;
    j3_emotion_state_path(NULL, app.state_path, sizeof(app.state_path));

    ui_ctx_t ui;
    if (ui_init(&ui) != 0) {
        fprintf(stderr, "jerry3 ui: failed to initialise ncurses terminal\n");
        app_free(&app);
        free(system_from_file);
        return 1;
    }

    /* Curses owns the terminal from here on. Keep agent/llama stderr logs off
       the screen; restore stderr as soon as curses is shut down. Fatal errors
       are reported on stderr after restoration. */
    const int saved_stderr = dup(STDERR_FILENO);
    const int saved_stdout = dup(STDOUT_FILENO);
    /* Log to a file, not /dev/null: CLS/TTT/LES diagnostics stay available
       for validation without polluting the curses screen. */
    const char *log_path = getenv("JERRY3_UI_LOG");
    char log_buf[512];
    if (!log_path || !*log_path) {
        const char *home = getenv("HOME");
        snprintf(log_buf, sizeof(log_buf), "%s/.jerry3/ui.log", home ? home : ".");
        log_path = log_buf;
    }
    int logfd = open(log_path, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (logfd < 0) logfd = open("/dev/null", O_WRONLY);
    if (logfd >= 0) {
        dup2(logfd, STDERR_FILENO);
        /* stdout too: curses now writes to its own /dev/tty stream
           (ui_init), so stdout is library chatter only. Leaving it
           on the pty lets worker/vendor printf flood or lock the
           terminal path curses paints through. */
        dup2(logfd, STDOUT_FILENO);
        close(logfd);
    }

    ui_face_art_install(&ui, &app.face_art);
    ui_hooks_t hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.snapshot = app_snapshot;
    hooks.tick = app_tick;
    hooks.submit = app_submit;
    hooks.command = app_command;
    hooks.queue_action = app_queue_action;
    hooks.interrupt = app_interrupt;
    hooks.ud = &app;

    const int rc = ui_run(&ui, &hooks, 0);
    ui_shutdown(&ui);

    if (saved_stderr >= 0) {
        dup2(saved_stderr, STDERR_FILENO);
        close(saved_stderr);
    }
    if (saved_stdout >= 0) {
        dup2(saved_stdout, STDOUT_FILENO);
        close(saved_stdout);
    }

    /* Stop the worker. If a generation is in flight, llama cannot be aborted
       mid-graph; the terminal is already restored and we wait for it to end. */
    pthread_mutex_lock(&app.sh.mu);
    app.sh.quit = true;
    pthread_mutex_unlock(&app.sh.mu);
    pthread_cond_signal(&app.sh.cv);
    if (app.worker_started) {
        if (app.turn_active) {
            fprintf(stderr, "jerry3 ui: waiting for the in-flight generation to stop...\n");
            fflush(stderr);
        }
        /* Bounded join: curses is already shut down and the terminal
           restored; joining a worker wedged in model load / an
           unlimited turn hangs forever on the shell line. The user
           quit -- give the worker 2s to finish cleanly, then exit. */
        struct timespec deadline;
        clock_gettime(CLOCK_REALTIME, &deadline);
        deadline.tv_sec += 2;
        pthread_mutex_lock(&app.sh.mu);
        while (!app.sh.worker_done) {
            if (pthread_cond_timedwait(&app.sh.done_cv, &app.sh.mu,
                                       &deadline) == ETIMEDOUT)
                break;
        }
        const bool worker_done = app.sh.worker_done;
        pthread_mutex_unlock(&app.sh.mu);
        if (!worker_done) {
            fprintf(stderr, "jerry3 ui: worker did not stop in 2s, exiting\n");
            fflush(stderr);
            _exit(app.fatal ? (app.exit_code ? app.exit_code : 1) : 0);
        }
        /* Done flag is set just before worker_main returns, so this
           join only waits for thread teardown. */
        pthread_join(app.worker, NULL);
    }

    if (app.fatal) {
        fprintf(stderr, "jerry3 ui: %s\n", app.fatal_msg[0] ? app.fatal_msg : "agent error");
    }
    const int exit_code = app.fatal ? (app.exit_code ? app.exit_code : 1)
                                    : (rc == 0 ? 0 : 1);
    app_free(&app);
    free(system_from_file);
    return exit_code;
}
