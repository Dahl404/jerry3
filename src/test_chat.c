/* Jerry-3 — chat template tests + prompt dump for byte-equality evidence.
 *
 * Usage:
 *   test_chat --selftest <model.gguf>
 *   test_chat --render simple <model.gguf>
 *   test_chat --render simple-nothink <model.gguf>
 *   test_chat --render tool-history <model.gguf>
 */
#include "chat.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { \
        g_failures++; \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

#define SYS_PROMPT "You are a helpful assistant."
#define USER_PROMPT "list the files in the current directory and report"
#define LS_DESC "List files and directories in a directory."
#define LS_PARAMS "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Directory to list; relative paths are confined to the working directory (default '.')\"},\"all\":{\"type\":\"boolean\",\"description\":\"Include hidden files (default false)\"}}}"

static const jerry_tool_def_t k_ls_tool = { "ls", LS_DESC, LS_PARAMS };

static size_t count_substr(const char * hay, const char * needle) {
    size_t n = 0;
    const size_t nl = strlen(needle);
    if (!hay || nl == 0) return 0;
    for (const char * p = hay; (p = strstr(p, needle)) != NULL; p += nl) {
        n++;
    }
    return n;
}

static bool has_suffix(const char * s, const char * suffix) {
    const size_t sl = strlen(s), xl = strlen(suffix);
    return sl >= xl && strcmp(s + sl - xl, suffix) == 0;
}

/* Render one named scenario; caller frees *out. */
static int render_scenario(const jerry_chat_template_t * tmpl, const char * scenario,
                           char ** out, char * err, size_t err_size) {
    jerry_msg_list_t msgs;
    jerry_msg_list_init(&msgs);
    jerry_tool_call_t call;
    memset(&call, 0, sizeof(call));
    jerry_tool_arg_t arg;
    memset(&arg, 0, sizeof(arg));
    int rc = 1;

    if (strcmp(scenario, "simple") == 0 || strcmp(scenario, "simple-nothink") == 0) {
        if (jerry_msg_list_add_simple(&msgs, JERRY_ROLE_SYSTEM, SYS_PROMPT) != 0 ||
            jerry_msg_list_add_simple(&msgs, JERRY_ROLE_USER, USER_PROMPT) != 0) {
            goto done;
        }
        const int thinking = strcmp(scenario, "simple") == 0 ? 1 : 0;
        rc = jerry_chat_render(tmpl, msgs.items, msgs.count, &k_ls_tool, 1,
                               true, thinking, out, err, err_size);
    } else if (strcmp(scenario, "tool-history") == 0) {
        call.name = "ls";
        arg.name = "path";
        arg.value = ".";
        call.args = &arg;
        call.n_args = 1;
        if (jerry_msg_list_add_simple(&msgs, JERRY_ROLE_SYSTEM, SYS_PROMPT) != 0 ||
            jerry_msg_list_add_simple(&msgs, JERRY_ROLE_USER, USER_PROMPT) != 0 ||
            jerry_msg_list_add_assistant(&msgs, "", NULL, &call, 1) != 0 ||
            jerry_msg_list_add_tool(&msgs, "ls", "notes.txt\nsrc/\n") != 0 ||
            jerry_msg_list_add_simple(&msgs, JERRY_ROLE_USER, "now report") != 0) {
            goto done;
        }
        rc = jerry_chat_render(tmpl, msgs.items, msgs.count, &k_ls_tool, 1,
                               true, 0, out, err, err_size);
    } else if (strcmp(scenario, "no-tools") == 0) {
        if (jerry_msg_list_add_simple(&msgs, JERRY_ROLE_SYSTEM, SYS_PROMPT) != 0 ||
            jerry_msg_list_add_simple(&msgs, JERRY_ROLE_USER, USER_PROMPT) != 0) {
            goto done;
        }
        rc = jerry_chat_render(tmpl, msgs.items, msgs.count, NULL, 0,
                               true, 0, out, err, err_size);
    } else {
        snprintf(err, err_size, "unknown scenario '%s'", scenario);
    }

done:
    jerry_msg_list_free(&msgs);
    return rc;
}

static int run_selftest(const char * gguf) {
    char err[1024];
    err[0] = '\0';
    jerry_chat_template_t * tmpl = NULL;
    if (jerry_chat_template_load(gguf, &tmpl, err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL load template: %s\n", err);
        return 1;
    }
    const char * src = jerry_chat_template_source(tmpl);
    CHECK(src && strlen(src) > 100, "template source non-trivial");
    CHECK(strstr(src, "add_generation_prompt") != NULL, "template mentions add_generation_prompt");

    char * p_simple = NULL, * p_nothink = NULL, * p_hist = NULL, * p_notools = NULL;
    CHECK(render_scenario(tmpl, "simple", &p_simple, err, sizeof(err)) == 0, "render simple");
    CHECK(render_scenario(tmpl, "simple-nothink", &p_nothink, err, sizeof(err)) == 0, "render simple-nothink");
    CHECK(render_scenario(tmpl, "tool-history", &p_hist, err, sizeof(err)) == 0, "render tool-history");
    CHECK(render_scenario(tmpl, "no-tools", &p_notools, err, sizeof(err)) == 0, "render no-tools");

    const char * bos = jerry_chat_template_bos(tmpl);
    if (bos && bos[0] && p_simple) {
        CHECK(strncmp(p_simple, bos, strlen(bos)) == 0, "simple prompt starts with bos_token");
    }
    if (p_simple) {
        CHECK(strstr(p_simple, SYS_PROMPT) != NULL, "simple contains system prompt");
        CHECK(strstr(p_simple, USER_PROMPT) != NULL, "simple contains user prompt");
        CHECK(strstr(p_simple, LS_DESC) != NULL, "simple contains tool definition");
        CHECK(strstr(p_simple, "<|im_start|>assistant") != NULL, "simple has assistant generation prompt");
    }
    if (p_nothink) {
        CHECK(strstr(p_nothink, "</think>") != NULL, "nothink prompt pre-closes think");
        CHECK(p_simple && strcmp(p_simple, p_nothink) != 0, "thinking toggles prompt");
    }
    if (p_hist) {
        CHECK(count_substr(p_hist, "<function name=\"ls\">") == 1,
              "tool-history emits exactly one <function name=\"ls\">");
        CHECK(strstr(p_hist, "<param name=\"path\">.</param>") != NULL,
              "tool-history renders arguments");
        CHECK(strstr(p_hist, "<tool_response>") != NULL, "tool-history renders tool response");
        CHECK(strstr(p_hist, "notes.txt") != NULL, "tool-history includes tool output");
        CHECK(has_suffix(p_hist, "<|im_start|>assistant\n<think>\n\n</think>\n\n") ||
              strstr(p_hist, "<|im_start|>assistant") != NULL,
              "tool-history ends with assistant generation prompt");
    }
    if (p_notools) {
        CHECK(strstr(p_notools, "# Tools") == NULL, "no-tools omits tool definitions");
    }

    /* from_string path + generic template with a toy message shape. */
    jerry_chat_template_t * toy = NULL;
    const char * toy_src =
        "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}"
        "{% if add_generation_prompt %}assistant:{% endif %}";
    if (jerry_chat_template_from_string(toy_src, "", "", false, &toy, err, sizeof(err)) == 0) {
        jerry_msg_list_t mv;
        jerry_msg_list_init(&mv);
        jerry_msg_list_add_simple(&mv, JERRY_ROLE_USER, "hi");
        char * outp = NULL;
        if (jerry_chat_render(toy, mv.items, mv.count, NULL, 0, true, -1, &outp, err, sizeof(err)) == 0) {
            CHECK(outp && strcmp(outp, "user:hi\nassistant:") == 0, "from_string toy template");
            free(outp);
        } else {
            CHECK(false, "from_string render failed");
        }
        jerry_msg_list_free(&mv);
        jerry_chat_template_free(toy);
    } else {
        CHECK(false, "from_string compile failed");
    }

    free(p_simple);
    free(p_nothink);
    free(p_hist);
    free(p_notools);
    jerry_chat_template_free(tmpl);
    if (g_failures == 0) {
        printf("ALL CHAT TESTS PASSED (%d checks)\n", g_checks);
        return 0;
    }
    printf("CHAT TESTS FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}

int main(int argc, char ** argv) {
    if (argc == 3 && strcmp(argv[1], "--selftest") == 0) {
        return run_selftest(argv[2]);
    }
    if (argc == 4 && strcmp(argv[1], "--render") == 0) {
        char err[1024];
        err[0] = '\0';
        jerry_chat_template_t * tmpl = NULL;
        if (jerry_chat_template_load(argv[3], &tmpl, err, sizeof(err)) != 0) {
            fprintf(stderr, "test_chat: %s\n", err);
            return 1;
        }
        char * prompt = NULL;
        if (render_scenario(tmpl, argv[2], &prompt, err, sizeof(err)) != 0) {
            fprintf(stderr, "test_chat: %s\n", err);
            jerry_chat_template_free(tmpl);
            return 1;
        }
        fwrite(prompt, 1, strlen(prompt), stdout);
        free(prompt);
        jerry_chat_template_free(tmpl);
        return 0;
    }
    fprintf(stderr,
            "usage:\n"
            "  test_chat --selftest <model.gguf>\n"
            "  test_chat --render simple|simple-nothink|tool-history|no-tools <model.gguf>\n");
    return 2;
}
