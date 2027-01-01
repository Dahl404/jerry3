/* Jerry-3 — minimal agent harness (qma-minimal style).
 *
 * One system prompt + user turn -> streaming generation -> parse MiniCPM5 XML
 * tool calls -> execute tools -> feed tool results back as tool messages ->
 * repeat until a final text answer. Session log is append-only JSONL.
 *
 * UI/CLS integration seams: open once with agent_open(), call agent_run_turn()
 * per user turn, receive streaming tokens and tool events through callbacks.
 * Callbacks run on the agent thread; the UI must only update shared state
 * under its own lock and draw on its own thread. */
#ifndef JERRY3_AGENT_H
#define JERRY3_AGENT_H

#include "chat.h"
#include "emotion.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct agent_ctx agent_ctx_t;

typedef struct {
    const char * model_path;      /* GGUF (required)                                  */
    const char * device_name;     /* NULL -> "HTP0"                                   */
    const char * npu_libs_dir;    /* dir with HTP libs or NULL                        */
    const char * system_prompt;   /* NULL -> agent_default_system_prompt()            */
    const char * session_dir;     /* NULL -> $JERRY3_SESSION_DIR or ~/.jerry3/sessions */
    const char * session_file;    /* optional explicit .jsonl path                    */
    uint32_t n_ctx;
    int32_t n_predict;            /* per-generation cap (<=0 = unlimited to EOG/room) */
    int32_t threads;
    int32_t moe_slot_bank;
    int32_t moe_decode_window;
    int32_t moe_prefetch_k;
    int32_t moe_prefill_resident;
    int max_steps;                /* tool-loop iterations (<=0 = unlimited)           */
    bool enable_thinking;         /* template enable_thinking variable                */
    bool verbose;                 /* verbose harness logs to stderr                   */
    bool show_prompt;             /* dump rendered prompt to stderr                   */

    /* W16 live emotion probe (optional). */
    bool emotion_probe;           /* load emotion vectors + enable J3 capture         */
    const char * emotions_dir;    /* NULL -> $JERRY3_EMOTIONS_DIR or <exe>/assets/emotions */
    int emotion_stride;           /* probe every Nth decoded token; <=0 -> 1          */
    /* W20 affect homeostat (requires emotion_probe). */
    bool homeostat;               /* enable the affect homeostat steering            */
    const char * homeostat_config;/* NULL/empty -> <emotions dir>/homeostat.json      */
    const char * emotion_log;     /* optional JSONL probe-score log path              */
    /* W21 CLS-v2 bounded memory (prompt-level phase 2; CLI/UI default on).
     * JERRY3_CLS_BUDGET_BYTES overrides the register budget (uint64 bytes;
     * unset/0 = geometry default; memory.c clamps above the CLS 32 MiB max). */
    bool cls_memory;              /* ingest/query/persist CLS register; false = legacy */
    bool sleep_mode;              /* sleep consolidation: TTT on, no new session log */
} agent_config_t;

/* Per-generation statistics for the host UI (status bar ctx tokens / tok/s). */
typedef struct {
    int32_t prompt_tokens; /* tokens in the prompt prefilled this step (context size) */
    int32_t generated;     /* tokens generated this step */
    double  tok_s;         /* decode tokens/s for this step (0 when unavailable) */
    /* W21 CLS memory readout (0/false when CLS memory is off). */
    int     mem_tokens;    /* hippocampus tokens injected into this step's prompt */
    int     mem_cap;       /* retrieval cap (max_context_tokens) */
    bool    mem_needs_exact; /* spill boundary: memory capacity exceeded for query */
    /* W29 CLS escalation: session count of needs_exact steps that injected a
     * bounded exact excerpt (re-read from a recent read file or tool result). */
    uint64_t escalate_excerpts;
} agent_stats_t;

typedef struct {
    /* Streaming generation output (raw, including <think>/tool-call markup). */
    void (*on_token)(const char * piece, size_t len, void * ud);
    /* One parsed tool call about to be executed. */
    void (*on_tool_call)(const jerry_tool_call_t * call, void * ud);
    /* Result of one tool execution (result is NUL-terminated, heap-owned by agent). */
    void (*on_tool_result)(const char * name, const char * result, bool is_error, void * ud);
    /* Completed assistant message appended to history (content + tool_calls/reasoning). */
    void (*on_assistant_message)(const jerry_msg_t * msg, void * ud);
    /* Generation-step stats (ctx tokens, generated, tok/s) after each step. */
    void (*on_stats)(const agent_stats_t * stats, void * ud);
    /* W16 live emotion readout (throttled ~8/s during generation). */
    void (*on_emotion)(const j3_emotion_readout_t * rd, void * ud);
    /* Long blocking work progress (CLS consolidation): label + fraction
     * 0..1; fraction < 0 clears. Fired on agent thread at stage boundaries
     * so the UI can show a determinate bar instead of blind waiting. */
    void (*on_progress)(const char * label, float frac, void * ud);
    /* Prompt-processing commit point (design: mid-turn user messages).
     * Called on the agent thread at the START of every tool-loop step, before
     * the prompt for that step is assembled/prefilled. Return a malloc'd user
     * message to append to the conversation right now -- the agent takes
     * ownership and frees it (the model reads it in this step's prompt, in
     * the same turn, instead of after the whole turn ends) -- or NULL when
     * nothing is queued. Called repeatedly until NULL. */
    char * (*take_injected_user)(void * ud);
    void * ud;
} agent_callbacks_t;

/* agent_run_turn / agent_run_turn_deferred_persist return codes. */
#define AGENT_TURN_OK 0
#define AGENT_TURN_ERROR (-1)
/* Stopped by agent_cancel(): generation abandoned in place, tool calls that
 * were already requested answered with a cancellation result, turn ended with
 * the agent idle. The agent loop itself keeps running; the next turn
 * starts normally. */
#define AGENT_TURN_CANCELLED 1

/* Plain assistant system prompt used by default (R7: only Jerry). */
const char * agent_default_system_prompt(void);

int agent_open(const agent_config_t * cfg, const agent_callbacks_t * cbs,
               agent_ctx_t ** out, char * err, size_t err_size);
void agent_close(agent_ctx_t * ctx);

const char * agent_session_path(const agent_ctx_t * ctx);
const jerry_msg_list_t * agent_messages(const agent_ctx_t * ctx);

/* Run one user turn through the tool loop. On success *out_answer is a malloc'd
 * final assistant text (never NULL). Returns AGENT_TURN_OK (0), AGENT_TURN_ERROR
 * (-1) or AGENT_TURN_CANCELLED (1, see agent_cancel). */
int agent_run_turn(agent_ctx_t * ctx, const char * user_text,
                   char ** out_answer, char * err, size_t err_size);

/* Same turn, but register persistence is deferred to agent_persist_memory()
 * so a UI can mark the turn done (and accept the next prompt) before the
 * serialize+write. Caller must persist before the next turn or close. */
int agent_run_turn_deferred_persist(agent_ctx_t * ctx, const char * user_text,
                                    char ** out_answer, char * err, size_t err_size);
void agent_persist_memory(agent_ctx_t * ctx);

/* Esc = stop everything. Safe from any thread: asks the in-flight turn to stop
 * at the next boundary (between prefill chunks, at a token boundary, or before
 * the next tool call) and kills a running bash tool. The turn returns
 * AGENT_TURN_CANCELLED; the worker/agent loop is NOT stopped and the next turn
 * runs normally. Nothing is cancelled if no turn is in flight, but the request
 * stays pending until agent_clear_cancel() -- the host clears it when it
 * dispatches a new turn, so a cancel cannot leak into the next turn. */
void agent_cancel(agent_ctx_t * ctx);
/* Clear a pending cancel request (call when a new turn is dispatched). */
void agent_clear_cancel(agent_ctx_t * ctx);
/* True while a cancel request is pending. */
bool agent_cancel_requested(const agent_ctx_t * ctx);

/* Sleep consolidation: replay session JSONL log(s) through gated 256-token
 * TTT chunks, checkpointing register + watermark per chunk (resumable).
 * session_file non-NULL replays only it; else all *.jsonl in session_dir
 * (NULL -> default). Returns 0 on success. */
int agent_sleep_consolidate(agent_ctx_t * ctx, const char * session_dir,
                            const char * session_file, char * err, size_t err_size);

/* TTT corpus consolidation: same gated 256-token TTT chunk pipeline and
 * resumable watermark as sleep, but over arbitrary documents/datasets instead
 * of the session log. Each path may be a file or a directory (walked
 * recursively, dotfiles skipped, binary files skipped):
 *   .jsonl/.ndjson  one JSON record per line; session-log {type, content}
 *                   plus {prompt, completion}, {instruction, input, output},
 *                   {question, answer}, {text} and {messages:[...]} shapes
 *   .json            one record or an array of records (<= 48 MiB)
 *   anything else    plain text, fed verbatim (documents, plans, notes)
 * Chunks that are not novel enough are skipped by the habituation gate unless
 * JERRY3_CLS_TTT_GATE=0. Returns 0 on success. */
int agent_ttt_corpus_consolidate(agent_ctx_t * ctx,
                                 const char * const * paths, size_t n_paths,
                                 char * err, size_t err_size);

/* CLI entry (`jerry3 agent ...`); provided by agent_cli.c. */
int agent_cli_main(int argc, char ** argv, const char * npu_libs_dir);

#endif /* JERRY3_AGENT_H */
