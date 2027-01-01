/* Jerry-3 entry point (PoC, W6 / gates G1 + G1m).
 *
 * CLI + NPU runtime environment setup only; all llama.cpp contact lives in
 * llm_jerry.c.  Chat templating is not applied in this PoC: the prompt is sent
 * as raw text (v1 templating per D5 is a later workstream). */

#include "llm_jerry.h"
#include "agent.h"
#include "ui_cli.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define JERRY3_PATH_MAX 4096

static void usage(FILE * f) {
    fprintf(f,
        "Usage:\n"
        "  jerry3 --list-devices\n"
        "  jerry3 -m <model.gguf> [-p <prompt>] [-n <tokens>] [-t <threads>]\n"
        "         [-dev <device>] [-c <n_ctx>]\n"
        "         [--moe-slot-bank <n>] [--moe-decode-window <n>] [--moe-prefetch-k <n>]\n"
        "  jerry3 agent -m <model.gguf> -p <prompt> [options]   chat template + tool loop\n"
        "  jerry3 agent -m <model.gguf> --interactive [options]  interactive agent\n"
        "  jerry3 ui -m <model.gguf> [options]                    ncurses UI front end\n"
        "  jerry3 sleep -m <model.gguf> [options]                 overnight TTT consolidation\n"
        "  jerry3 ttt -m <model.gguf> --corpus <path> [options]   TTT on documents/datasets\n"
        "  jerry3 --sleep -m <model.gguf> [options]               same\n"
        "  (run `jerry3 agent --help` / `jerry3 ui --help` for subcommand options)\n"
        "\n"
        "Options (raw PoC mode):\n"
        "  --list-devices         enumerate llama backends (HTP0 + CPU) and exit\n"
        "  -m <gguf>              model file to load (required unless --list-devices)\n"
        "  -p <prompt>            raw prompt text, no chat template (default: \"%s\")\n"
        "  -n <tokens>            tokens to generate (default: 48)\n"
        "  -t <threads>           CPU threads for generation/batch (default: 1)\n"
        "  -dev <device>          accelerator device to try (default: HTP0; CPU forces CPU)\n"
        "  -c <n_ctx>             context size (default: 4096)\n"
        "  --moe-slot-bank <n>    routed-expert slot bank; -1 = auto from GGUF geometry\n"
        "                         (default), 0 = off, >0 = explicit slots\n"
        "  --moe-decode-window <n> per-layer decode window; -1 = auto RAM-aware (default),\n"
        "                         0 = off, >0 = slots/layer\n"
        "  --moe-prefetch-k <n>   lookahead prefetch depth; -1 = llama default (default),\n"
        "                         0 = off, >0 = depth\n"
        "  --moe-prefill-resident <n> experts/layer copied from prefill into the decode window;\n"
        "                         -1 = auto (default), 0 = off, >0 = explicit\n"
        "\n"
        "Steering / capture (W9 / G4, J3 layers: L = residual entering block L, pre-norm):\n"
        "  --capture <out.bin>    prompt-only capture mode: evaluate prompts and write\n"
        "                         per-layer last-token residual means (JR3CAP1), no generation\n"
        "  --capture-layers a:b   inclusive J3 layer band for --capture (default: 0..n_layer-1)\n"
        "  --capture-prompts <f>  prompt file for --capture, one prompt per line\n"
        "                         (\\n, \\t and \\\\ escapes decoded; default: the -p prompt)\n"
        "  --steer <vec.bin>      install J3 residual steering from a direction file\n"
        "                         (JR3VEC1, JR3CAP1, JR3ROL1 direction file, or legacy QMAPVEC1\n"
        "                         state-vector file; rows normalised to unit RMS)\n"
        "  --steer-layers a:b     inclusive J3 layer band for steering (default: the file's\n"
        "                         stored band for JR3ROL1, else 1..n_layer-1)\n"

        "  --steer-amp <f>        amplitude in residual-RMS units (default 0.03)\n"
        "  --steer-mode <m>       add | sub | ablate (default: add)\n"
        "\n"
        "NPU runtime libs: if <exe_dir>/npu-libs exists, jerry3 re-execs itself once\n"
        "with LD_LIBRARY_PATH/ADSP_LIBRARY_PATH pointing at it (D3).\n",
        "The capital of France is");
}

/* Directory containing the running executable (no trailing slash), or "" on failure. */
static bool exe_dir(char * out, size_t out_size) {
    char buf[JERRY3_PATH_MAX];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0 || (size_t) n >= sizeof(buf)) {
        return false;
    }
    buf[n] = '\0';
    char * slash = strrchr(buf, '/');
    if (!slash) {
        return false;
    }
    *slash = '\0';
    if (strlen(buf) + 1 > out_size) {
        return false;
    }
    strcpy(out, buf);
    return true;
}

/* <exe_dir>/npu-libs if it is a directory, else NULL (CPU-only layout). */
static const char * find_npu_libs(const char * dir, char * buf, size_t buf_size) {
    const int n = snprintf(buf, buf_size, "%s/npu-libs", dir);
    if (n <= 0 || (size_t) n >= buf_size) {
        return NULL;
    }
    struct stat st;
    if (stat(buf, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return NULL;
    }
    return buf;
}

/* D3: Bionic ignores in-process setenv and DT_RPATH for the dlopen'ed libcdsprpc.so
 * and its transitive vendor deps, so re-exec once with the env set at launch. */
static void ensure_npu_runtime_env(int argc, char ** argv, const char * npu_libs) {
    (void) argc;
    if (!npu_libs) {
        return;
    }
    const char * ld = getenv("LD_LIBRARY_PATH");
    const char * adsp = getenv("ADSP_LIBRARY_PATH");
    const bool ld_ok = ld && strstr(ld, npu_libs);
    const bool adsp_ok = adsp && strstr(adsp, npu_libs);
    if (ld_ok && adsp_ok) {
        return;
    }
    if (getenv("JERRY3_REEXEC")) {
        fprintf(stderr, "jerry3: warning: NPU env still incomplete after re-exec; continuing\n");
        return;
    }

    char new_ld[JERRY3_PATH_MAX * 2];
    if (ld && *ld && !ld_ok) {
        snprintf(new_ld, sizeof(new_ld), "%s:%s", npu_libs, ld);
    } else {
        snprintf(new_ld, sizeof(new_ld), "%s", npu_libs);
    }
    setenv("LD_LIBRARY_PATH", new_ld, 1);
    if (!adsp_ok) {
        setenv("ADSP_LIBRARY_PATH", npu_libs, 1);
    }
    setenv("JERRY3_REEXEC", "1", 1);

    fprintf(stderr,
            "jerry3: self-reexec with NPU runtime env: LD_LIBRARY_PATH=%s ADSP_LIBRARY_PATH=%s\n",
            new_ld, npu_libs);
    fflush(NULL);
    execv("/proc/self/exe", argv);
    perror("jerry3: execv /proc/self/exe (continuing without re-exec)");
}

/* Peak/current RSS from /proc/self/status (VmHWM survives teardown). */
static void log_process_memory(void) {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) {
        return;
    }
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0 || strncmp(line, "VmRSS:", 6) == 0) {
            fprintf(stderr, "jerry3: %s", line);
        }
    }
    fclose(f);
}

static bool parse_i32(const char * s, int32_t * out) {
    if (!s || !*s) {
        return false;
    }
    char * end = NULL;
    errno = 0;
    const long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < INT32_MIN || v > INT32_MAX) {
        return false;
    }
    *out = (int32_t) v;
    return true;
}

static bool parse_f32(const char * s, float * out) {
    if (!s || !*s) {
        return false;
    }
    char * end = NULL;
    errno = 0;
    const float v = strtof(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v)) {
        return false;
    }
    *out = v;
    return true;
}

/* Parse an inclusive J3 layer band "a:b" (both non-negative, a <= b). */
static bool parse_layer_range(const char * s, int32_t * lo, int32_t * hi) {
    if (!s || !*s) {
        return false;
    }
    const char * colon = strchr(s, ':');
    if (!colon || colon == s || colon[1] == '\0') {
        return false;
    }
    const size_t llen = (size_t) (colon - s);
    if (llen >= 32) {
        return false;
    }
    char left[32];
    memcpy(left, s, llen);
    left[llen] = '\0';
    int32_t a = 0, b = 0;
    if (!parse_i32(left, &a) || !parse_i32(colon + 1, &b)) {
        return false;
    }
    if (a < 0 || b < 0 || a > b) {
        return false;
    }
    *lo = a;
    *hi = b;
    return true;
}

int main(int argc, char ** argv) {
    const bool is_sleep = argc > 1 &&
        (strcmp(argv[1], "sleep") == 0 || strcmp(argv[1], "ttt") == 0 ||
         strcmp(argv[1], "--sleep") == 0);
    const bool is_agent = argc > 1 && (strcmp(argv[1], "agent") == 0 || is_sleep);
    const bool is_ui = argc > 1 && strcmp(argv[1], "ui") == 0;
    if (is_agent || is_ui) {
        char agent_dir[JERRY3_PATH_MAX];
        char agent_npu_buf[JERRY3_PATH_MAX];
        const char * agent_npu = NULL;
        if (exe_dir(agent_dir, sizeof(agent_dir))) {
            agent_npu = find_npu_libs(agent_dir, agent_npu_buf, sizeof(agent_npu_buf));
        }
        bool want_help = false;
        for (int i = 2; i < argc; ++i) {
            if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
                want_help = true;
                break;
            }
        }
        if (!want_help) {
            ensure_npu_runtime_env(argc, argv, agent_npu);
        }
        if (is_ui) {
            return ui_cli_main(argc - 1, argv + 1, agent_npu);
        }
        return agent_cli_main(argc - 1, argv + 1, agent_npu);
    }

    struct jerry_llm_options opts;
    memset(&opts, 0, sizeof(opts));
    opts.device_name = "HTP0";
    opts.prompt = "The capital of France is";
    opts.threads = 1;
    opts.n_ctx = 4096;
    opts.n_predict = 48;
    opts.moe_slot_bank = -1;     /* auto from GGUF geometry */
    opts.moe_decode_window = -1; /* auto, RAM-aware */
    opts.moe_prefetch_k = -1;    /* llama default */
    opts.moe_prefill_resident = -1; /* auto */
    opts.steer_layers_lo = -1;   /* model default: 1 */
    opts.steer_layers_hi = -1;   /* model default: n_layer-1 */
    opts.steer_amp = 0.03f;      /* default amp */
    opts.steer_mode = JERRY_STEER_ADD;
    opts.capture_layers_lo = -1; /* model default: 0 */
    opts.capture_layers_hi = -1; /* model default: n_layer-1 */

    bool list_devices = false;

    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        int32_t v = 0;

        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            usage(stdout);
            return 0;
        } else if (strcmp(a, "--list-devices") == 0) {
            list_devices = true;
        } else if (strcmp(a, "-m") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3: -m needs a path\n");
                return 2;
            }
            opts.model_path = argv[i];
        } else if (strcmp(a, "-p") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3: -p needs a prompt\n");
                return 2;
            }
            opts.prompt = argv[i];
        } else if (strcmp(a, "-n") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v) || v < 0) {
                fprintf(stderr, "jerry3: -n needs a non-negative integer\n");
                return 2;
            }
            opts.n_predict = v;
        } else if (strcmp(a, "-t") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v) || v < 1) {
                fprintf(stderr, "jerry3: -t needs a positive integer\n");
                return 2;
            }
            opts.threads = v;
        } else if (strcmp(a, "-dev") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3: -dev needs a device name\n");
                return 2;
            }
            opts.device_name = argv[i];
        } else if (strcmp(a, "-c") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v) || v < 32) {
                fprintf(stderr, "jerry3: -c needs an integer >= 32\n");
                return 2;
            }
            opts.n_ctx = (uint32_t) v;
        } else if (strcmp(a, "--moe-slot-bank") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v)) {
                fprintf(stderr, "jerry3: --moe-slot-bank needs an integer\n");
                return 2;
            }
            opts.moe_slot_bank = v;
        } else if (strcmp(a, "--moe-decode-window") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v)) {
                fprintf(stderr, "jerry3: --moe-decode-window needs an integer\n");
                return 2;
            }
            opts.moe_decode_window = v;
        } else if (strcmp(a, "--moe-prefetch-k") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v)) {
                fprintf(stderr, "jerry3: --moe-prefetch-k needs an integer\n");
                return 2;
            }
            opts.moe_prefetch_k = v;
        } else if (strcmp(a, "--moe-prefill-resident") == 0) {
            if (++i >= argc || !parse_i32(argv[i], &v)) {
                fprintf(stderr, "jerry3: --moe-prefill-resident needs an integer\n");
                return 2;
            }
            opts.moe_prefill_resident = v;
        } else if (strcmp(a, "--capture") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3: --capture needs an output path\n");
                return 2;
            }
            opts.capture_path = argv[i];
        } else if (strcmp(a, "--capture-layers") == 0) {
            if (++i >= argc || !parse_layer_range(argv[i], &opts.capture_layers_lo, &opts.capture_layers_hi)) {
                fprintf(stderr, "jerry3: --capture-layers needs an inclusive band a:b\n");
                return 2;
            }
        } else if (strcmp(a, "--capture-prompts") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3: --capture-prompts needs a path\n");
                return 2;
            }
            opts.capture_prompts_path = argv[i];
        } else if (strcmp(a, "--steer") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3: --steer needs a vector file path\n");
                return 2;
            }
            opts.steer_vec_path = argv[i];
        } else if (strcmp(a, "--steer-amp") == 0) {
            if (++i >= argc || !parse_f32(argv[i], &opts.steer_amp)) {
                fprintf(stderr, "jerry3: --steer-amp needs a finite number\n");
                return 2;
            }
        } else if (strcmp(a, "--steer-layers") == 0) {
            if (++i >= argc || !parse_layer_range(argv[i], &opts.steer_layers_lo, &opts.steer_layers_hi)) {
                fprintf(stderr, "jerry3: --steer-layers needs an inclusive band a:b\n");
                return 2;
            }
        } else if (strcmp(a, "--steer-mode") == 0) {
            if (++i >= argc) {
                fprintf(stderr, "jerry3: --steer-mode needs add|sub|ablate\n");
                return 2;
            }
            if (strcmp(argv[i], "add") == 0) {
                opts.steer_mode = JERRY_STEER_ADD;
            } else if (strcmp(argv[i], "sub") == 0) {
                opts.steer_mode = JERRY_STEER_SUB;
            } else if (strcmp(argv[i], "ablate") == 0) {
                opts.steer_mode = JERRY_STEER_ABLATE;
            } else {
                fprintf(stderr, "jerry3: --steer-mode must be add|sub|ablate (got '%s')\n", argv[i]);
                return 2;
            }
        } else {
            fprintf(stderr, "jerry3: unknown argument '%s'\n\n", a);
            usage(stderr);
            return 2;
        }
    }

    if (!list_devices && !opts.model_path) {
        fprintf(stderr, "jerry3: missing -m <model.gguf>\n\n");
        usage(stderr);
        return 2;
    }

    char dir[JERRY3_PATH_MAX];
    char npu_libs_buf[JERRY3_PATH_MAX];
    const char * npu_libs = NULL;
    if (exe_dir(dir, sizeof(dir))) {
        npu_libs = find_npu_libs(dir, npu_libs_buf, sizeof(npu_libs_buf));
    }
    opts.npu_libs_dir = npu_libs;
    ensure_npu_runtime_env(argc, argv, npu_libs);

    if (list_devices) {
        return jerry_llm_list_devices();
    }

    struct jerry_llm_result res;
    const int rc = jerry_llm_generate(&opts, &res);
    if (rc == 0 && !(opts.capture_path && *opts.capture_path)) {
        const double tok_s = (res.n_generated > 0 && res.t_decode_ms > 0.0)
            ? (double) res.n_generated * 1000.0 / res.t_decode_ms
            : 0.0;
        fprintf(stderr,
                "jerry3: result: prompt_tokens=%d generated=%d load_ms=%.1f prefill_ms=%.1f"
                " decode_ms=%.1f decode_tok_s=%.2f\n",
                (int) res.n_prompt_tokens, (int) res.n_generated, res.t_load_ms,
                res.t_prefill_ms, res.t_decode_ms, tok_s);
        log_process_memory();
    }
    return rc;
}
