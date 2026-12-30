/* Jerry-3 UI — demo harness: fake feed/todos, no model required.
 *
 *   ./ui_demo                       run interactively until /quit or Ctrl+C
 *   ./ui_demo --duration 3000       auto-exit after 3 s (evidence capture)
 *   ./ui_demo --freeze 1300         hold virtual time at 1.3 s (deterministic state)
 *   ./ui_demo --layout 40x48        print computed layout for a terminal size, no curses
 *   ./ui_demo --no-face             start with the face panel hidden (/face toggles)
 */
#include "ui.h"
#include "face_art.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#define MAX_EVENTS 48
#define MAX_TODOS 8
#define EVENT_TEXT_MAX 1024
#define TODO_TEXT_MAX 96

typedef struct {
    ui_event_t events[MAX_EVENTS];
    char ev_text[MAX_EVENTS][EVENT_TEXT_MAX];
    char ev_ts[MAX_EVENTS][8];
    int n_events;

    ui_todo_t todos[MAX_TODOS];
    char todo_text[MAX_TODOS][TODO_TEXT_MAX];
    int n_todos;

    ui_state_t snap;
    int freeze_ms; /* >= 0: fixed virtual time for deterministic capture */
    int start_ms;
    int duration_ms;
    int no_face;
    int threshold;
    const char *force_state; /* idle|talking|working|queued|sleeping|recall|terminal|learning|journey */
    ui_face_art_t face_art;
    char queue_text[4][128];
    const char *queue_ptrs[4];
    int n_queue;
} demo_t;

static long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long)ts.tv_sec * 1000L + (long)ts.tv_nsec / 1000000L;
}

static void add_event(demo_t *d, ui_event_kind_t kind, const char *ts,
                      const char *expr, const char *text) {
    if (d->n_events >= MAX_EVENTS) return;
    int i = d->n_events++;
    snprintf(d->ev_ts[i], sizeof(d->ev_ts[i]), "%s", ts ? ts : "");
    snprintf(d->ev_text[i], sizeof(d->ev_text[i]), "%s", text ? text : "");
    d->events[i].kind = kind;
    d->events[i].text = d->ev_text[i];
    d->events[i].ts = d->ev_ts[i];
    d->events[i].expression = expr;
}

static void add_todo(demo_t *d, ui_priority_t pri, int done, const char *text) {
    if (d->n_todos >= MAX_TODOS) return;
    int i = d->n_todos++;
    snprintf(d->todo_text[i], sizeof(d->todo_text[i]), "%s", text ? text : "");
    d->todos[i].text = d->todo_text[i];
    d->todos[i].priority = pri;
    d->todos[i].done = done != 0;
    d->todos[i].active = false;
}

static void demo_seed(demo_t *d) {
    /* Older filler so the feed scrolls (scrollbar visible) and the showcase fits below it. */
    add_event(d, UI_EVT_SYSTEM, "09:08", NULL, "session started · jerry3 ui demo");
    add_event(d, UI_EVT_INFO, "09:09", NULL, "memory: 3 notes recalled from CLS");
    add_event(d, UI_EVT_OTHER, "09:09", NULL, "trace: frame 0 · layout full · threshold 15");

    /* Showcase: every feed glyph / line style + tool box + chat labels. */
    add_event(d, UI_EVT_USER, "09:12", NULL, "Can you check my schedule for tomorrow?");
    add_event(d, UI_EVT_TOOL, "09:12", NULL, "read_file  schedule.json");
    add_event(d, UI_EVT_RESULT, "09:12", NULL, "09:00 standup · 14:00 dentist");
    add_event(d, UI_EVT_ASSISTANT, "09:12", "helpful",
              "Tomorrow: standup 09:00, design review 10:30, dentist 14:00.");
    add_event(d, UI_EVT_THINK, "09:13", NULL, "double-checking the dentist time");
    add_event(d, UI_EVT_WORKER, "09:13", NULL, "worker summarised 3 calendar entries");
    add_event(d, UI_EVT_ERROR, "09:13", NULL, "calendar offline: using cached copy");
    add_event(d, UI_EVT_STREAM, "09:13", NULL, "tmux preview: ~/notes/plan.md · line 12");
    add_event(d, UI_EVT_INFO, "09:13", NULL, "todos updated: 5 items");
    add_event(d, UI_EVT_OTHER, "09:13", NULL, "raw log line rendered muted");

    add_todo(d, UI_PRI_HIGH, 0, "Check tomorrow's schedule");
    add_todo(d, UI_PRI_HIGH, 0, "Confirm dentist appointment");
    add_todo(d, UI_PRI_MED, 0, "Refill prescription");
    add_todo(d, UI_PRI_LOW, 0, "Reply to Sam's message");
    add_todo(d, UI_PRI_LOW, 1, "Tidy notes folder");
}

static const ui_state_t *demo_snapshot(void *ud) {
    demo_t *d = ud;
    long elapsed = d->freeze_ms >= 0 ? d->freeze_ms : now_ms() - d->start_ms;

    d->snap.role = "jerry";

    d->snap.busy=false; d->snap.n_queued=0; d->snap.queued=NULL;
    d->snap.room_activity=0;
    d->snap.progress=-1; d->snap.progress_label=NULL;
    if(d->force_state){
        const char *fs=d->force_state;
        /* thinking/recall are pre-tool states: the seed feed contains
           a finished tool turn, which the terminal latch in ui.c
           would (correctly, for a real turn) keep him at the PC for.
           Give these states a clean current turn instead. */
        if(!strcmp(fs,"thinking")||!strcmp(fs,"recall")||
           (!strcmp(fs,"journey")&&(now_ms()-d->start_ms)/4500%4==0)){
            d->n_events=0;
            add_event(d,UI_EVT_USER,"13:31",NULL,"what do my notes say about tomorrow?");
            add_event(d,UI_EVT_THINK,"13:31",NULL,
                "the schedule says dentist at fourteen hundred, but the "
                "note from yesterday moved it to fifteen thirty, so I "
                "should check which one is current before answering");
        }
        if(!strcmp(fs,"talking")||!strcmp(fs,"dialogue")){ d->snap.status=UI_STATUS_STREAMING; d->snap.expression="happy"; d->snap.busy=true; }
        else if(!strcmp(fs,"todo")){
            /* wall-board choreography: the plan gains an item, then one
               is marked off, so the room animation (walk to the board,
               write it, red strike on done) is visible in captures.
               4.2s per step. */
            d->snap.status=UI_STATUS_WORKING; d->snap.expression="working";
            d->snap.busy=true;
            long el=now_ms()-d->start_ms;
            long ph=(el%16800)/4200;      /* 0..3 */
            long cyc=(el/16800)%2;        /* second cycle starts done */
            if(d->n_todos<3) d->n_todos=3; else d->n_todos=3;
            if(cyc&&d->n_todos>0) d->todos[0].done=true;
            if(ph>=1) add_todo(d,UI_PRI_MED,0,"Water the plants");
            if(ph>=2&&d->n_todos>0) d->todos[0].done=true;
            if(ph>=3&&d->n_todos>0) d->todos[d->n_todos-1].done=true;
        }
        else if(!strcmp(fs,"thinking")){ d->snap.status=UI_STATUS_THINKING; d->snap.expression="thinking"; d->snap.busy=true; }
        else if(!strcmp(fs,"reading")){
            /* reading the user's input, on a loop: the user event index
               alternates so the UI re-arms its read timer and Jerry
               keeps reading (eyes-only scan) instead of moving on. */
            d->snap.status=UI_STATUS_WORKING; d->snap.expression="listening";
            d->snap.busy=true;
            long el=now_ms()-d->start_ms;
            long leg=(el/3200)%2;
            d->n_events=0;
            if(leg) add_event(d,UI_EVT_INFO,"13:31",NULL,"re-read");
            add_event(d,UI_EVT_USER,"13:31",NULL,
                "can you check the build log from last night and tell me whether "
                "the adapter load time got any better");
        }
        else if(!strcmp(fs,"working")){ d->snap.status=UI_STATUS_WORKING; d->snap.expression="working"; d->snap.busy=true; }
        else if(!strcmp(fs,"queued")){ d->snap.status=UI_STATUS_WORKING; d->snap.expression="working"; d->snap.busy=true;
            if(d->n_queue==0){ snprintf(d->queue_text[0],128,"check the build log next");
                snprintf(d->queue_text[1],128,"then run the tests"); d->n_queue=2; }
            for(int i=0;i<d->n_queue;i++) d->queue_ptrs[i]=d->queue_text[i];
            d->snap.queued=d->queue_ptrs; d->snap.n_queued=d->n_queue; }
        else if(!strcmp(fs,"sleeping")){ d->snap.status=UI_STATUS_WORKING; d->snap.expression="sleeping";
            d->snap.progress=0.42f; d->snap.progress_label="consolidating: training";
            d->snap.room_activity=UI_ROOM_ACT_LEARNING; }
        else if(!strcmp(fs,"recall")){ d->snap.status=UI_STATUS_THINKING; d->snap.expression="thinking";
            d->snap.busy=true; d->snap.room_activity=UI_ROOM_ACT_RECALL; }
        else if(!strcmp(fs,"terminal")){ d->snap.status=UI_STATUS_WORKING; d->snap.expression="working";
            d->snap.busy=true; d->snap.room_activity=UI_ROOM_ACT_TERMINAL; }
        else if(!strcmp(fs,"learning")){ d->snap.status=UI_STATUS_WORKING; d->snap.expression="neutral";
            d->snap.busy=true; d->snap.progress=0.55f;
            d->snap.progress_label="consolidating: training";
            d->snap.room_activity=UI_ROOM_ACT_LEARNING; }
        else if(!strcmp(fs,"toolturn")){
            /* The REAL turn sequence from ui_cli.c, which the plain
               journey state does not reproduce: dispatch THINKING,
               tool call WORKING only while the tool executes, result
               flips straight back to THINKING, then spoken STREAMING.
               Leg 2 (thinking after the result) is the regression:
               he must stay at the computer reading the output, not
               turn back to the front before he ever arrives.
               3.5s per leg. Events are rebuilt per leg. */
            long leg=(now_ms()-d->start_ms)/3500%4;
            d->snap.busy=true;
            d->n_events=0;
            add_event(d,UI_EVT_USER,"13:31",NULL,"check the build and fix it");
            add_event(d,UI_EVT_THINK,"13:31",NULL,"reading the request, checking the tree first");
            if(leg>=1) add_event(d,UI_EVT_TOOL,"13:31",NULL,"bash  make 2>&1 | tail -20");
            if(leg>=2) add_event(d,UI_EVT_RESULT,"13:31",NULL,
                "cc -O2 -c src/ui/ui.c\ncc -O2 -c src/ui/room3d.c\nerror: room3d.c:612: state undeclared\nmake: *** [ui_demo] Error 1");
            if(leg>=2) add_event(d,UI_EVT_THINK,"13:31",NULL,"the error is on line 612, state is not in scope there");
            if(leg==0){ d->snap.status=UI_STATUS_THINKING; d->snap.expression="thinking"; }
            else if(leg==1){ d->snap.status=UI_STATUS_WORKING; d->snap.expression="working"; }
            else if(leg==2){ d->snap.status=UI_STATUS_THINKING; d->snap.expression="thinking"; }
            else { d->snap.status=UI_STATUS_STREAMING; d->snap.expression="happy";
                add_event(d,UI_EVT_ASSISTANT,"13:31","helpful",
                    "Found it. The build broke on line 612 where state "
                    "went out of scope. I moved the declaration up and "
                    "the demo builds clean again."); }
        }
        else if(!strcmp(fs,"journey")){
            /* full choreography: recall at shelf -> output code at
               terminal -> return to main window and talk -> learn
               (new book) -> repeat. 4.5s per leg. */
            long leg=(now_ms()-d->start_ms)/4500%4;
            d->snap.busy=true;
            if(leg==0){ d->snap.status=UI_STATUS_THINKING; d->snap.expression="thinking";
                d->snap.room_activity=UI_ROOM_ACT_RECALL; }
            else if(leg==1){ d->snap.status=UI_STATUS_WORKING; d->snap.expression="working";
                d->snap.room_activity=UI_ROOM_ACT_TERMINAL; }
            else if(leg==2){ d->snap.status=UI_STATUS_STREAMING; d->snap.expression="happy"; }
            else { d->snap.status=UI_STATUS_WORKING; d->snap.expression="neutral";
                d->snap.progress=0.55f; d->snap.progress_label="consolidating: training";
                d->snap.room_activity=UI_ROOM_ACT_LEARNING; }
        }
        else { d->snap.status=UI_STATUS_IDLE; d->snap.expression="neutral"; }
        d->face_art.now_ms=(double)now_ms();
        { const char *fl=getenv("JERRY3_FACE_LOADER");
          d->face_art.eye_loader=(fl&&*fl&&*fl!='0')?atoi(fl):
              (d->snap.status==UI_STATUS_THINKING&&d->snap.busy); }
        d->face_art.talking=!strcmp(fs,"talking")||
            (!strcmp(fs,"journey")&&d->snap.status==UI_STATUS_STREAMING&&
             !(d->snap.room_activity&UI_ROOM_ACT_TERMINAL));
        if(d->face_art.talking) d->face_art.talk_open=0.5+0.5*sin((double)now_ms()/180.0);
        d->snap.status_text=NULL; d->snap.events=d->events; d->snap.n_events=d->n_events;
        d->snap.todos=d->todos; d->snap.n_todos=d->n_todos;
        d->snap.ctx_tokens=1234; d->snap.tps=37.0f;
        return &d->snap;
    }
    /* status cycle: thinking 4 s → streaming 3 s → working 2 s → idle 3 s */
    long phase = elapsed % 12000;
    if (phase < 4000) {
        d->snap.status = UI_STATUS_THINKING;
        d->snap.expression = "thinking";
    } else if (phase < 7000) {
        d->snap.status = UI_STATUS_STREAMING;
        d->snap.expression = "speaking";
    } else if (phase < 9000) {
        d->snap.status = UI_STATUS_WORKING;
        d->snap.expression = "working";
    } else {
        d->snap.status = UI_STATUS_IDLE;
        d->snap.expression = "neutral";
    }
    d->snap.status_text = NULL;
    d->snap.events = d->events;
    d->snap.n_events = d->n_events;
    d->snap.todos = d->todos;
    d->snap.n_todos = d->n_todos;
    d->snap.ctx_tokens = 1234;
    d->snap.tps = 37.0f;
    return &d->snap;
}

static void demo_submit(ui_ctx_t *ui, const char *text, void *ud) {
    (void)ui;
    demo_t *d = ud;
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    char ts[8];
    strftime(ts, sizeof(ts), "%H:%M", &tm);
    char reply[EVENT_TEXT_MAX];
    snprintf(reply, sizeof(reply),
             "demo reply: received \"%.60s\". I have put it on the "
             "list, checked it against the notes from last night, and "
             "nothing collides with anything else today. The next "
             "step is yours: say go and I will start, or leave it "
             "queued and I will pick it up after the current job.", text);
    if(d->force_state && (!strcmp(d->force_state,"working")||!strcmp(d->force_state,"queued"))){
        if(d->n_queue<4){ snprintf(d->queue_text[d->n_queue],128,"%s",text); d->n_queue++; }
        return;
    }
    add_event(d, UI_EVT_USER, ts, NULL, text);
    add_event(d, UI_EVT_ASSISTANT, ts, "helpful", reply);
}

static void demo_tick(ui_ctx_t *ui, void *ud) {
    (void)ud;
    /* keep the cursor at the end of the input line */
    (void)ui;
}

static void print_layout(int rows, int cols, int face, int todos, int threshold) {
    ui_layout_t L;
    ui_layout_compute(rows, cols, face, todos, threshold, &L);
    printf("layout rows=%d cols=%d face=%d todos=%d threshold=%d\n",
           rows, cols, face, todos, threshold);
    if (L.too_small) {
        printf("  too_small=1\n");
        return;
    }
    if (L.face_visible)
        printf("  face: x=%d y=%d w=%d h=%d\n", L.face_x, L.face_y, L.face_w, L.face_h);
    if (L.todo_visible)
        printf("  todo: x=%d y=%d w=%d h=%d\n", L.todo_x, L.todo_y, L.todo_w, L.todo_h);
    printf("  feed: x=0 y=%d w=%d h=%d visible_rows=%d\n",
           L.chat_y, L.chat_w, L.chat_h, L.chat_visible_rows);
    printf("  status_y=%d input_y=%d\n", L.status_y, L.input_y);
    printf("  view=%s\n", L.full_view ? "FULL" : "COMPACT");
}

static void usage(const char *argv0) {
    fprintf(stderr,
            "usage: %s [--duration MS] [--freeze MS] [--layout ROWSxCOLS]\n"
            "          [--no-face] [--threshold N]\n",
            argv0);
}

int main(int argc, char **argv) {
    demo_t demo;
    memset(&demo, 0, sizeof(demo));
    demo.freeze_ms = -1;
    demo.threshold = UI_DEFAULT_CHAT_THRESHOLD;
    int layout_mode = 0;
    int layout_rows = 0, layout_cols = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
            demo.duration_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--freeze") == 0 && i + 1 < argc) {
            demo.freeze_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threshold") == 0 && i + 1 < argc) {
            demo.threshold = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--state") == 0 && i + 1 < argc) {
            demo.force_state = argv[++i];
        } else if (strcmp(argv[i], "--no-face") == 0) {
            demo.no_face = 1;
        } else if (strcmp(argv[i], "--layout") == 0 && i + 1 < argc) {
            const char *spec = argv[++i];
            if (sscanf(spec, "%dx%d", &layout_rows, &layout_cols) != 2) {
                usage(argv[0]);
                return 2;
            }
            layout_mode = 1;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    demo_seed(&demo);
    /* State-specific content for mock screenshots / input tests:
       long thinking (scrolls blue above his head), long spoken
       output (3-line dialogue pages, Space advances), and terminal
       traffic (tool/result/code for the in-room monitor). */
    if (demo.force_state) {
        const char *fs = demo.force_state;
        if (!strcmp(fs,"thinking") || !strcmp(fs,"recall") || !strcmp(fs,"journey"))
            add_event(&demo, UI_EVT_THINK, "09:14", NULL,
                "the schedule says dentist at fourteen hundred, but the "
                "note from yesterday moved it to fifteen thirty, so I "
                "should check which one is current before answering, "
                "and the standup notes mention a design review that "
                "might collide with both of them");
        if (!strcmp(fs,"dialogue") || !strcmp(fs,"talking") || !strcmp(fs,"journey"))
            add_event(&demo, UI_EVT_ASSISTANT, "09:14", "helpful",
                "Here is what I found in your notes from last night. "
                "The build finished clean, the tests all pass, and the "
                "only loose end is the adapter load time on startup. "
                "I also moved the dentist appointment so it no longer "
                "collides with the design review, and I left the "
                "standup exactly where it was. If you want, I can "
                "start on the load-time fix next, or leave it until "
                "after lunch and work on the room instead.\n"
                "```c\nint main(void) { return run_jerry(); }\n```");
        if (!strcmp(fs,"reading"))
            add_event(&demo, UI_EVT_USER, "09:14", NULL,
                "can you check the build log from last night and tell "
                "me whether the adapter load time got any better");
        if (!strcmp(fs,"terminal") || !strcmp(fs,"working") || !strcmp(fs,"journey")) {
            add_event(&demo, UI_EVT_USER, "09:14", NULL, "run the build and show me");
            add_event(&demo, UI_EVT_TOOL, "09:14", NULL, "bash  make -j8");
            add_event(&demo, UI_EVT_RESULT, "09:14", NULL,
                "[3/17] Building C object ui.c.o\n"
                "[7/17] Building C object face_art.c.o\n"
                "[12/17] Building C object room3d.c.o\n"
                "[14/17] Building C object room_gpu.c.o\n"
                "[17/17] Linking executable jerry3\n"
                "build ok in 4.2s, 0 warnings\n"
                "adapter load 87ms, register sync clean\n"
                "room frame 4.0ms at 109x39, cpu raster\n"
                "queue empty, hippocampus 4096 tokens\n"
                "$ ./jerry3 ui ready");
            /* code-only voice: stays on the monitor, he stays at
               the computer; spoken text would bring him front */
            add_event(&demo, UI_EVT_ASSISTANT, "09:14", "working",
                "```c\nint main(void) {\n    return run_jerry();\n}\n```");
        }
    }

    if (layout_mode) {
        print_layout(layout_rows, layout_cols, !demo.no_face, 1, demo.threshold);
        return 0;
    }

    ui_ctx_t ui;
    if (ui_init(&ui) != 0) {
        fprintf(stderr, "ui_init failed\n");
        return 1;
    }
    ui.face_enabled = !demo.no_face;
    if (demo.force_state && !strcmp(demo.force_state, "log"))
        ui.log_mode = true; /* /log on: full log above input bar */
    ui_face_art_install(&ui, &demo.face_art); /* real face, not placeholder */
    ui.chat_threshold = demo.threshold;
    demo.start_ms = (int)now_ms();

    ui_hooks_t hooks;
    memset(&hooks, 0, sizeof(hooks));
    hooks.snapshot = demo_snapshot;
    hooks.tick = demo_tick;
    hooks.submit = demo_submit;
    hooks.ud = &demo;

    int rc = ui_run(&ui, &hooks, demo.duration_ms);
    ui_shutdown(&ui);
    return rc == 0 ? 0 : 1;
}
