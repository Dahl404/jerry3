/* Jerry-3 — `jerry3 agent` CLI: one-shot (-p) and interactive (--interactive). */

#include "agent.h"
#include "emotion.h"
#include "tools.h"
#include "json_util.h"
#include "util.h"

#include <errno.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void agent_usage(FILE * f) {
    fprintf(f,
        "Usage:\n"
        "  jerry3 agent -m <model.gguf> -p <prompt> [options]     one-shot tool loop\n"
        "  jerry3 agent -m <model.gguf> --interactive [options]   line-based REPL\n"
        "  jerry3 sleep -m <model.gguf> [options]                 overnight TTT consolidation\n"
        "  jerry3 ttt -m <model.gguf> --corpus <path> [options]   TTT on documents/datasets\n"
        "  jerry3 agent -m <model.gguf> --sleep [options]         same\n"
        "\n"
        "Options:\n"
        "  -m <gguf>              model file to load (required)\n"
        "  -p <prompt>            user prompt; run one agent turn and exit\n"
        "  --interactive          read prompts from stdin until EOF/exit\n"
        "  -n <tokens>            per-generation token cap (default unlimited; 0 = unlimited)\n"
        "  -t <threads>           CPU threads (default 1)\n"
        "  -dev <device>          accelerator device to try (default HTP0; CPU forces CPU)\n"
        "  -c <n_ctx>             main KV cells (default hippo budget + decode reserve = 4096+2048,\n"
        "                         $JERRY3_HIPPO_NATIVE_BUDGET / $JERRY3_DECODE_RESERVE / $JERRY3_N_CTX)\n"
        "  --sleep                replay session logs through gated TTT, checkpoint per chunk\n"
        "  --corpus <path>        TTT-train on documents/datasets instead of the session log\n"
        "                         (repeatable; file or directory, .jsonl/.json/text).\n"
        "                         Resumable via the sleep watermark; gate/chunk/lr knobs:\n"
        "                         JERRY3_CLS_TTT_GATE=0 trains every chunk,\n"
        "                         JERRY3_CLS_TTT_CHUNK_TOKENS, JERRY3_CLS_TTT_LR,\n"
        "                         JERRY3_SLEEP_FLUSH_PARTIAL=1, JERRY3_SLEEP_WATERMARK\n"
        "  --moe-slot-bank <n>    routed-expert slot bank (-1 auto from GGUF, default)\n"
        "  --moe-decode-window <n> per-layer decode window (-1 auto, default)\n"
        "  --moe-prefetch-k <n>   lookahead prefetch depth (-1 llama default)\n"
        "  --moe-prefill-resident <n> experts/layer copied from prefill into decode window\n"
        "                         (-1 auto default, 0 off, >0 explicit)\n"
        "  --system <text>        system prompt text\n"
        "  --system-file <path>   read system prompt from file\n"
        "                         (else $JERRY3_SYSTEM_PROMPT / $JERRY3_SYSTEM_FILE;\n"
        "                          default: \"%s\")\n"
        "  --no-think             disable the template's enable_thinking mode\n"
        "  --max-steps <n>        max tool-loop iterations per turn (default unlimited; 0 = unlimited)\n"
        "  --session-dir <dir>    session directory (default $JERRY3_SESSION_DIR or ~/.jerry3/sessions)\n"
        "  --session <path>       explicit session .jsonl path (reloaded if it exists)\n"
        "  --emotion              enable the live emotion probe (QMAPVEC1 vectors) and\n"
        "                         write the readout to $JERRY3_EMOTION_STATE or\n"
        "                         ~/.jerry3/emotion_state.json\n"
        "  --emotion-stride <n>   probe every Nth decoded token (default 1)\n"
        "  --homeostat on|off     affect homeostat steering (default: on when --emotion is given)\n"
        "  --emotion-log <path>   write per-tick emotion scores as JSONL to <path>\n"
        "  --no-cls               disable CLS-v2 memory (register, hippocampus KV prefix, escalation)\n"
        "  --show-prompt          dump each rendered chat prompt to stderr\n"
        "  --verbose              stream raw generated tokens + step timings to stderr\n"
        "  -h, --help             show this help\n"
        "\n"
        "Tool calls/results are always printed to stderr; the final answer goes to stdout.\n",
        agent_default_system_prompt());
}

static bool parse_i32(const char * s, int32_t * out) {
    if (!s || !*s) return false;
    char * end = NULL;
    errno = 0;
    const long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < INT32_MIN || v > INT32_MAX) {
        return false;
    }
    *out = (int32_t) v;
    return true;
}

static char * read_file_text(const char * path) {
    FILE * f = fopen(path, "rb");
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

static void print_indented(FILE * f, const char * text, const char * indent) {
    if (!text || !*text) {
        fprintf(f, "%s(empty)\n", indent);
        return;
    }
    const char * p = text;
    while (*p) {
        const char * nl = strchr(p, '\n');
        if (nl) {
            fprintf(f, "%s%.*s\n", indent, (int) (nl - p), p);
            p = nl + 1;
        } else {
            fprintf(f, "%s%s\n", indent, p);
            break;
        }
    }
}

/* ---- CLI callbacks ---- */

typedef struct {
    bool verbose;
    agent_ctx_t * ctx;
    char state_path[1200];
    double last_state_ms;
} cli_ud_t;

static double cli_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e3 + (double) ts.tv_nsec / 1e6;
}

static void cli_on_token(const char * piece, size_t len, void * ud) {
    cli_ud_t * u = (cli_ud_t *) ud;
    if (!u || !u->verbose) {
        return;
    }
    fwrite(piece, 1, len, stderr);
    fflush(stderr);
}

static void cli_on_tool_call(const jerry_tool_call_t * call, void * ud) {
    (void) ud;
    fprintf(stderr, "[tool call] %s(", call->name ? call->name : "?");
    for (size_t i = 0; i < call->n_args; ++i) {
        if (i) fprintf(stderr, ", ");
        fprintf(stderr, "%s=", call->args[i].name ? call->args[i].name : "?");
        if (call->args[i].value && strlen(call->args[i].value) > 400) {
            j3_json_write_string(stderr, "<long value omitted>");
        } else {
            j3_json_write_string(stderr, call->args[i].value ? call->args[i].value : "");
        }
    }
    fprintf(stderr, ")\n");
}

static void cli_on_tool_result(const char * name, const char * result, bool is_error, void * ud) {
    (void) ud;
    fprintf(stderr, "[tool result] %s%s:\n", name ? name : "?", is_error ? " (error)" : "");
    print_indented(stderr, result, "  ");
    fflush(stderr);
}

static void cli_on_emotion(const j3_emotion_readout_t * rd, void * ud) {
    cli_ud_t * u = (cli_ud_t *) ud;
    if (!u || !rd || !u->state_path[0]) {
        return;
    }
    const double now = cli_now_ms();
    if (now - u->last_state_ms < 200.0) {
        return;
    }
    u->last_state_ms = now;
    j3_emotion_write_state(u->state_path, "jerry", rd);
}

static void cli_on_assistant_message(const jerry_msg_t * msg, void * ud) {
    cli_ud_t * u = (cli_ud_t *) ud;
    if (!u || !u->verbose) {
        return;
    }
    fprintf(stderr, "[agent] assistant message: content=%zu bytes reasoning=%zu bytes tool_calls=%zu\n",
            msg->content ? strlen(msg->content) : 0,
            msg->reasoning ? strlen(msg->reasoning) : 0, msg->n_tool_calls);
}

int agent_cli_main(int argc, char ** argv, const char * npu_libs_dir) {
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
    cfg.sleep_mode = (argc > 0 && argv[0] &&
        (strcmp(argv[0], "sleep") == 0 || strcmp(argv[0], "ttt") == 0 ||
         strcmp(argv[0], "--sleep") == 0));
    cfg.n_predict = 0; /* unlimited */
    cfg.threads = 1;
    cfg.moe_slot_bank = -1;
    cfg.moe_decode_window = -1;
    cfg.moe_prefetch_k = -1;
    cfg.moe_prefill_resident = -1;
    cfg.max_steps = 0; /* unlimited */
    cfg.enable_thinking = true;
    cfg.cls_memory = true;
    cfg.npu_libs_dir = npu_libs_dir;

    const char * prompt = NULL;
    const char * system_text = NULL;
    const char * system_file = NULL;
    const char * corpus_paths[64];
    size_t n_corpus = 0;
    bool interactive = false;
    int homeostat_opt = -1;   /* -1 unset, 0 off, 1 on */

    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        int32_t v = 0;
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            agent_usage(stdout);
            return 0;
        } else if (strcmp(a, "-m") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: -m needs a path\n");
                return 2;
            }
            cfg.model_path = argv[i];
        } else if (strcmp(a, "-p") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: -p needs a prompt\n");
                return 2;
            }
            prompt = argv[i];
        } else if (strcmp(a, "--interactive") == 0) {
            interactive = true;
        } else if (strcmp(a, "--sleep") == 0) {
            cfg.sleep_mode = true;
        } else if (strcmp(a, "--corpus") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: --corpus needs a path\n");
                return 2;
            }
            if (n_corpus >= sizeof(corpus_paths) / sizeof(corpus_paths[0])) {
                fprintf(stderr, "jerry3 agent: too many --corpus paths (max %zu)\n",
                        sizeof(corpus_paths) / sizeof(corpus_paths[0]));
                return 2;
            }
            corpus_paths[n_corpus++] = argv[i];
            cfg.sleep_mode = true;
        } else if (strcmp(a, "-n") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v) || v < 0) {
                fprintf(stderr, "jerry3 agent: -n needs a non-negative integer\n");
                return 2;
            }
            cfg.n_predict = v;
        } else if (strcmp(a, "-t") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v) || v < 1) {
                fprintf(stderr, "jerry3 agent: -t needs a positive integer\n");
                return 2;
            }
            cfg.threads = v;
        } else if (strcmp(a, "-dev") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: -dev needs a device name\n");
                return 2;
            }
            cfg.device_name = argv[i];
        } else if (strcmp(a, "-c") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v) || v < 32) {
                fprintf(stderr, "jerry3 agent: -c needs an integer >= 32\n");
                return 2;
            }
            cfg.n_ctx = (uint32_t) v;
        } else if (strcmp(a, "--moe-slot-bank") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v)) {
                fprintf(stderr, "jerry3 agent: --moe-slot-bank needs an integer\n");
                return 2;
            }
            cfg.moe_slot_bank = v;
        } else if (strcmp(a, "--moe-decode-window") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v)) {
                fprintf(stderr, "jerry3 agent: --moe-decode-window needs an integer\n");
                return 2;
            }
            cfg.moe_decode_window = v;
        } else if (strcmp(a, "--moe-prefetch-k") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v)) {
                fprintf(stderr, "jerry3 agent: --moe-prefetch-k needs an integer\n");
                return 2;
            }
            cfg.moe_prefetch_k = v;
        } else if (strcmp(a, "--moe-prefill-resident") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v)) {
                fprintf(stderr, "jerry3 agent: --moe-prefill-resident needs an integer\n");
                return 2;
            }
            cfg.moe_prefill_resident = v;
        } else if (strcmp(a, "--system") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: --system needs text\n");
                return 2;
            }
            system_text = argv[i];
        } else if (strcmp(a, "--system-file") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: --system-file needs a path\n");
                return 2;
            }
            system_file = argv[i];
        } else if (strcmp(a, "--no-think") == 0) {
            cfg.enable_thinking = false;
        } else if (strcmp(a, "--max-steps") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v) || v < 0) {
                fprintf(stderr, "jerry3 agent: --max-steps needs a non-negative integer\n");
                return 2;
            }
            cfg.max_steps = v;
        } else if (strcmp(a, "--session-dir") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: --session-dir needs a directory\n");
                return 2;
            }
            cfg.session_dir = argv[i];
        } else if (strcmp(a, "--session") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: --session needs a path\n");
                return 2;
            }
            cfg.session_file = argv[i];
        } else if (strcmp(a, "--emotion") == 0) {
            cfg.emotion_probe = true;
        } else if (strcmp(a, "--emotion-stride") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v) || v < 1) {
                fprintf(stderr, "jerry3 agent: --emotion-stride needs a positive integer\n");
                return 2;
            }
            cfg.emotion_stride = v;
        } else if (strcmp(a, "--homeostat") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: --homeostat needs on|off\n");
                return 2;
            }
            if (strcmp(argv[i], "on") == 0) {
                homeostat_opt = 1;
            } else if (strcmp(argv[i], "off") == 0) {
                homeostat_opt = 0;
            } else {
                fprintf(stderr, "jerry3 agent: --homeostat expects on or off (got '%s')\n", argv[i]);
                return 2;
            }
        } else if (strcmp(a, "--emotion-log") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3 agent: --emotion-log needs a path\n");
                return 2;
            }
            cfg.emotion_log = argv[i];
        } else if (strcmp(a, "--no-cls") == 0) {
            cfg.cls_memory = false;
        } else if (strcmp(a, "--show-prompt") == 0) {
            cfg.show_prompt = true;
        } else if (strcmp(a, "--verbose") == 0 || strcmp(a, "-v") == 0) {
            cfg.verbose = true;
        } else {
            fprintf(stderr, "jerry3 agent: unknown argument '%s'\n\n", a);
            agent_usage(stderr);
            return 2;
        }
    }

    /* W20: homeostat defaults on whenever the emotion probe is enabled; an
     * explicit --homeostat on|off is respected as given. */
    cfg.homeostat = (homeostat_opt >= 0) ? (homeostat_opt != 0) : cfg.emotion_probe;
    if (cfg.homeostat && !cfg.emotion_probe) {
        fprintf(stderr, "jerry3 agent: --homeostat requires --emotion; homeostat will not run\n");
    }

    if (!cfg.model_path) {
        fprintf(stderr, "jerry3 agent: missing -m <model.gguf>\n\n");
        agent_usage(stderr);
        return 2;
    }
    if (!prompt && !interactive && !cfg.sleep_mode) {
        fprintf(stderr, "jerry3 agent: need -p <prompt>, --interactive, or --sleep\n\n");
        agent_usage(stderr);
        return 2;
    }

    char * system_from_file = NULL;
    if (!system_text && !system_file) {
        const char * env_text = getenv("JERRY3_SYSTEM_PROMPT");
        if (env_text && *env_text) {
            system_text = env_text;
        }
        const char * env_file = getenv("JERRY3_SYSTEM_FILE");
        if (!system_text && env_file && *env_file) {
            system_file = env_file;
        }
    }
    if (system_file) {
        system_from_file = read_file_text(system_file);
        if (!system_from_file) {
            fprintf(stderr, "jerry3 agent: cannot read system prompt file '%s'\n", system_file);
            return 2;
        }
        system_text = system_from_file;
    }
    cfg.system_prompt = system_text;

    jerry_tools_set_workspace(NULL);

    cli_ud_t cli_ud;
    memset(&cli_ud, 0, sizeof(cli_ud));
    cli_ud.verbose = cfg.verbose;
    agent_callbacks_t cbs;
    memset(&cbs, 0, sizeof(cbs));
    cbs.on_token = cli_on_token;
    cbs.on_tool_call = cli_on_tool_call;
    cbs.on_tool_result = cli_on_tool_result;
    cbs.on_assistant_message = cli_on_assistant_message;
    cbs.on_emotion = cli_on_emotion;
    cbs.ud = &cli_ud;

    agent_ctx_t * ctx = NULL;
    char err[1024];
    err[0] = '\0';
    if (agent_open(&cfg, &cbs, &ctx, err, sizeof(err)) != 0) {
        fprintf(stderr, "jerry3 agent: %s\n", err[0] ? err : "failed to open agent");
        free(system_from_file);
        return 1;
    }
    cli_ud.ctx = ctx;
    if (cfg.emotion_probe) {
        j3_emotion_state_path(NULL, cli_ud.state_path, sizeof(cli_ud.state_path));
    }
    if (!cfg.sleep_mode)
        fprintf(stderr, "jerry3: session=%s\n", agent_session_path(ctx));

    int rc = 0;
    if (cfg.sleep_mode) {
        err[0] = '\0';
        int src_rc;
        if (n_corpus > 0) {
            src_rc = agent_ttt_corpus_consolidate(ctx, corpus_paths, n_corpus,
                                                  err, sizeof(err));
        } else {
            src_rc = agent_sleep_consolidate(ctx, cfg.session_dir, cfg.session_file,
                                             err, sizeof(err));
        }
        if (src_rc != 0) {
            fprintf(stderr, "jerry3 %s: %s\n", n_corpus > 0 ? "ttt" : "sleep",
                    err[0] ? err : "failed");
            rc = 1;
        }
    } else if (prompt) {
        char * answer = NULL;
        err[0] = '\0';
        const int trc = agent_run_turn(ctx, prompt, &answer, err, sizeof(err));
        if (trc == AGENT_TURN_CANCELLED) {
            fprintf(stderr, "jerry3 agent: turn cancelled\n");
        } else if (trc != 0) {
            fprintf(stderr, "jerry3 agent: %s\n", err[0] ? err : "turn failed");
            rc = 1;
        } else {
            if (cfg.verbose) {
                fputc('\n', stderr);
            }
            fputs(answer ? answer : "", stdout);
            fputc('\n', stdout);
            fflush(stdout);
        }
        free(answer);
    } else {
        char * line = NULL;
        size_t cap = 0;
        ssize_t nread;
        for (;;) {
            fprintf(stderr, "you> ");
            fflush(stderr);
            nread = getline(&line, &cap, stdin);
            if (nread < 0) {
                break;
            }
            while (nread > 0 && (line[nread - 1] == '\n' || line[nread - 1] == '\r')) {
                line[--nread] = '\0';
            }
            if (nread == 0) {
                continue;
            }
            if (strcmp(line, "exit") == 0 || strcmp(line, "quit") == 0 ||
                strcmp(line, "/exit") == 0 || strcmp(line, "/quit") == 0) {
                break;
            }
            char * answer = NULL;
            err[0] = '\0';
            const int trc = agent_run_turn(ctx, line, &answer, err, sizeof(err));
            if (trc == AGENT_TURN_CANCELLED) {
                fprintf(stderr, "jerry3 agent: turn cancelled\n");
                free(answer);
                continue;
            }
            if (trc != 0) {
                fprintf(stderr, "jerry3 agent: %s\n", err[0] ? err : "turn failed");
                free(answer);
                rc = 1;
                break;
            }
            if (cfg.verbose) {
                fputc('\n', stderr);
            }
            fputs(answer ? answer : "", stdout);
            fputc('\n', stdout);
            fflush(stdout);
            free(answer);
        }
        free(line);
    }

    agent_close(ctx);
    free(system_from_file);
    return rc;
}
