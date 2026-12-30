/* Jerry-3 — unit tests for the W15 native chat/tool path (chat_native.h).
 *
 * Uses only GGUF metadata (no model weights loaded): the template source and
 * bos/eos tokens are read by jerry_chat_template_load() and handed to
 * common_chat_templates_init() as overrides, so the same common/ chat
 * machinery builds the grammar/triggers/parser as in a real agent run.
 *
 * Usage: test_chat_native <model.gguf>
 */
#include "chat.h"
#include "chat_native.h"
#include "tools.h"

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;
static int g_fail = 0;

static void check(bool cond, const char * what) {
    g_checks++;
    if (!cond) {
        g_fail++;
        fprintf(stderr, "FAIL: %s\n", what);
    }
}

static void check_str(const char * got, const char * want, const char * what) {
    g_checks++;
    if (!got || strcmp(got, want) != 0) {
        g_fail++;
        fprintf(stderr, "FAIL: %s (got '%s', want '%s')\n", what,
                got ? got : "(null)", want);
    }
}

static uint64_t fnv1a64(const char * s, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (unsigned char) s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void print_prompt_stats(const char * label, const char * prompt) {
    const size_t len = strlen(prompt);
    printf("%s: len=%zu fnv1a64=%016" PRIx64 "\n", label, len, fnv1a64(prompt, len));
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: test_chat_native <model.gguf>\n");
        return 2;
    }
    const char * gguf = argv[1];
    char err[2048];
    err[0] = '\0';

    /* 1. Read the GGUF template metadata (no weights). */
    jerry_chat_template_t * legacy = NULL;
    if (jerry_chat_template_load(gguf, &legacy, err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL: load GGUF template metadata: %s\n", err);
        return 1;
    }
    const char * src = jerry_chat_template_source(legacy);
    const char * bos = jerry_chat_template_bos(legacy);
    const char * eos = jerry_chat_template_eos(legacy);
    printf("template: len=%zu bos=[%s] eos=[%s] add_bos=%d\n",
           strlen(src), bos ? bos : "", eos ? eos : "",
           jerry_chat_template_add_bos(legacy) ? 1 : 0);

    struct jerry_native_templates * ntmpl = jerry_native_templates_init(
        NULL, src, bos, eos, err, sizeof(err));
    if (!ntmpl) {
        fprintf(stderr, "FAIL: native templates init: %s\n", err);
        jerry_chat_template_free(legacy);
        return 1;
    }

    /* 2. Conversation + tool definitions (same built-ins the agent uses). */
    jerry_msg_list_t msgs;
    jerry_msg_list_init(&msgs);
    if (jerry_msg_list_add_simple(&msgs, JERRY_ROLE_SYSTEM, "You are a helpful assistant.") != 0 ||
        jerry_msg_list_add_simple(&msgs, JERRY_ROLE_USER, "can you test your todo?") != 0) {
        fprintf(stderr, "FAIL: build message list\n");
        return 1;
    }
    size_t n_tools = 0;
    const jerry_tool_t * tools = jerry_tools_builtin(&n_tools);
    size_t n_defs = 0;
    jerry_tool_def_t * defs = jerry_tools_defs(tools, n_tools, &n_defs);
    if (!defs || n_defs != 5) {
        fprintf(stderr, "FAIL: tool defs\n");
        return 1;
    }

    struct jerry_native_params * np = NULL;
    if (jerry_native_apply(ntmpl, &msgs, defs, n_defs, true, true, &np,
                           err, sizeof(err)) != 0) {
        fprintf(stderr, "FAIL: native apply (think): %s\n", err);
        return 1;
    }

    const char * prompt = jerry_native_prompt(np);
    const char * grammar = jerry_native_grammar(np);
    printf("prompt: len=%zu\n", strlen(prompt));
    print_prompt_stats("native prompt (think=true, 5 tools)", prompt);

    /* Prompt must be byte-identical to the W10 template render for the same input. */
    {
        char * legacy_prompt = NULL;
        if (jerry_chat_render(legacy, msgs.items, msgs.count, defs, n_defs,
                              true, 1, &legacy_prompt, err, sizeof(err)) == 0 &&
            legacy_prompt) {
            print_prompt_stats("legacy render  (think=true, 5 tools)", legacy_prompt);
            check(strcmp(prompt, legacy_prompt) == 0,
                  "native prompt byte-identical to legacy chat render");
            free(legacy_prompt);
        } else {
            check(false, "legacy chat render succeeded");
        }
    }
    check(strstr(prompt, "<|im_start|>user\ncan you test your todo?<|im_end|>") != NULL,
          "prompt contains user turn");
    check(strstr(prompt, "\"name\": \"todo_write\"") != NULL,
          "prompt exposes todo_write tool definition");

    /* 3. Grammar / lazy triggers / parser were generated from the tool schemas. */
    const size_t glen = strlen(grammar);
    printf("grammar: len=%zu lazy=%d parser_generation_prompt_len=%zu supports_thinking=%d\n",
           glen, jerry_native_grammar_lazy(np) ? 1 : 0,
           strlen(jerry_native_generation_prompt(np)),
           jerry_native_supports_thinking(np) ? 1 : 0);
    check(glen > 100, "grammar non-empty");
    check(strstr(grammar, "tool-todo-write-arg-todos-schema") != NULL,
          "grammar constrains todo_write.todos schema");
    check(strstr(grammar, "tool-bash-arg-command") != NULL,
          "grammar constrains bash.command");
    check(strstr(grammar, "json-string") != NULL,
          "grammar uses JSON string rule (double quotes only)");
    check(jerry_native_grammar_lazy(np), "grammar is lazy");

    const size_t n_pat = jerry_native_trigger_pattern_count(np);
    const size_t n_tok = jerry_native_trigger_token_count(np);
    printf("triggers: patterns=%zu tokens=%zu\n", n_pat, n_tok);
    for (size_t i = 0; i < n_pat; ++i) {
        printf("  trigger pattern[%zu]=[%s]\n", i, jerry_native_trigger_pattern(np, i));
    }
    check(n_pat + n_tok > 0, "lazy grammar has at least one trigger");
    check(n_pat == 1 && strcmp(jerry_native_trigger_pattern(np, 0), "<function name=\"") == 0,
          "trigger pattern is the <function name=\" opener");
    const size_t n_pres = jerry_native_preserved_token_count(np);
    printf("preserved_tokens=%zu stops=%zu\n", n_pres, jerry_native_stop_count(np));
    for (size_t i = 0; i < n_pres; ++i) {
        printf("  preserved[%zu]=[%s]\n", i, jerry_native_preserved_token(np, i));
    }
    check(n_pres > 0, "preserved tokens present");

    /* 4. Parse a crafted valid output: reasoning + tool call with schema-valid todos JSON. */
    {
        const char * raw =
            "I should update the todo list.\n"
            "</think>\n\n"
            "<function name=\"todo_write\"><param name=\"todos\">"
            "[{\"content\":\"test the todo tool\"}]"
            "</param></function>";
        jerry_msg_t m;
        err[0] = '\0';
        const int rc = jerry_native_parse(np, raw, false, &m, err, sizeof(err));
        check(rc == 0, "native parse valid todo_write output");
        if (rc == 0) {
            printf("valid parse: content=[%s] reasoning=[%s] calls=%zu\n",
                   m.content ? m.content : "", m.reasoning ? m.reasoning : "",
                   m.n_tool_calls);
            check_str(m.reasoning ? m.reasoning : "", "I should update the todo list.\n",
                      "reasoning separated by <think>");
            check_str(m.content ? m.content : "", "", "tool-call turn content empty");
            check(m.n_tool_calls == 1, "one tool call parsed");
            if (m.n_tool_calls == 1) {
                check_str(m.tool_calls[0].name, "todo_write", "tool call name");
                const char * todos = jerry_tool_call_arg(&m.tool_calls[0], "todos");
                printf("valid parse: todos arg=[%s]\n", todos ? todos : "(null)");
                check_str(todos, "[{\"content\":\"test the todo tool\"}]",
                          "todos argument is exact JSON array");
                check(todos && strchr(todos, '\'') == NULL,
                      "todos JSON uses double quotes only");
            }
            jerry_msg_free(&m);
        }
    }

    /* 4b. Multi-argument and optional-argument tool calls. */
    {
        const char * raw =
            "Run it.\n</think>\n\n"
            "<function name=\"bash\"><param name=\"command\">ls -la</param>"
            "<param name=\"timeout\">5</param></function>";
        jerry_msg_t m;
        err[0] = '\0';
        const int rc = jerry_native_parse(np, raw, false, &m, err, sizeof(err));
        check(rc == 0, "native parse bash (command + timeout)");
        if (rc == 0) {
            check(m.n_tool_calls == 1, "bash call parsed");
            if (m.n_tool_calls == 1) {
                check_str(jerry_tool_call_arg(&m.tool_calls[0], "command"), "ls -la",
                          "bash command arg");
                check_str(jerry_tool_call_arg(&m.tool_calls[0], "timeout"), "5",
                          "bash timeout arg");
            }
            jerry_msg_free(&m);
        }
    }
    {
        const char * raw =
            "List.\n</think>\n\n"
            "<function name=\"ls\"><param name=\"path\">.</param></function>";
        jerry_msg_t m;
        err[0] = '\0';
        const int rc = jerry_native_parse(np, raw, false, &m, err, sizeof(err));
        check(rc == 0, "native parse ls (optional args)");
        if (rc == 0) {
            check(m.n_tool_calls == 1, "ls call parsed");
            if (m.n_tool_calls == 1) {
                check_str(jerry_tool_call_arg(&m.tool_calls[0], "path"), ".",
                          "ls path arg");
            }
            jerry_msg_free(&m);
        }
    }

    /* 4c. CDATA-wrapped string args: common_chat_parse has no CDATA concept and
     *     returns the wrapper literally in the JSON string; flatten_arguments
     *     must unwrap it or tool_bash gets `sh -c '<![CDATA[...]]>'` and dies
     *     with "Syntax error: end of file unexpected" (screenshot bug). The
     *     legacy toolparse unwraps CDATA but only runs on native parse
     *     failure, and native parse succeeds here. Exact + whitespace forms. */
    {
        const char * cases[2] = {
            "go\n</think>\n\n"
            "<function name=\"bash\"><param name=\"command\">"
            "<![CDATA[cd demo-work && ls -la]]></param></function>",
            "go\n</think>\n\n"
            "<function name=\"bash\">\n  <param name=\"command\">\n"
            "  <![CDATA[cd demo-work && ls -la]]>\n  </param>\n</function>",
        };
        for (int i = 0; i < 2; ++i) {
            jerry_msg_t m;
            err[0] = '\0';
            const int rc = jerry_native_parse(np, cases[i], false, &m, err, sizeof(err));
            check(rc == 0, "native parse CDATA bash");
            if (rc == 0) {
                check(m.n_tool_calls == 1, "CDATA bash call parsed");
                if (m.n_tool_calls == 1) {
                    check_str(jerry_tool_call_arg(&m.tool_calls[0], "command"),
                              "cd demo-work && ls -la",
                              "CDATA wrapper stripped from bash command");
                }
                jerry_msg_free(&m);
            }
        }
        /* Whitespace inside CDATA is content and must survive exactly. */
        const char * raw =
            "go\n</think>\n\n"
            "<function name=\"write\"><param name=\"path\">notes.txt</param>"
            "<param name=\"content\"><![CDATA[\nline1\n]]></param></function>";
        jerry_msg_t m;
        err[0] = '\0';
        const int rc = jerry_native_parse(np, raw, false, &m, err, sizeof(err));
        check(rc == 0, "native parse CDATA write");
        if (rc == 0) {
            check(m.n_tool_calls == 1, "CDATA write call parsed");
            if (m.n_tool_calls == 1) {
                check_str(jerry_tool_call_arg(&m.tool_calls[0], "content"),
                          "\nline1\n", "CDATA inner whitespace preserved exactly");
            }
            jerry_msg_free(&m);
        }
    }

    /* 5. Python single-quotes sample (the W15 demo bug): native parse must reject it
     *    rather than silently passing invalid JSON to a tool. */
    {
        const char * raw =
            "I will update the todo list.\n</think>\n\n"
            "<function name=\"todo_write\"><param name=\"todos\">"
            "[{'content': 'test the todo tool'}]"
            "</param></function>";
        jerry_msg_t m;
        err[0] = '\0';
        const int rc = jerry_native_parse(np, raw, false, &m, err, sizeof(err));
        printf("python-quotes sample: rc=%d err=[%s]\n", rc, err);
        check(rc != 0, "native parse rejects Python-quoted JSON");
        check(m.n_tool_calls == 0, "python-quotes sample yields no tool call");
        jerry_msg_free(&m);
    }

    /* 6. Plain final answer: reasoning + content split. */
    {
        const char * raw = "let me think\n</think>\n\nHello there.";
        jerry_msg_t m;
        err[0] = '\0';
        const int rc = jerry_native_parse(np, raw, false, &m, err, sizeof(err));
        check(rc == 0, "native parse final answer");
        if (rc == 0) {
            check_str(m.content ? m.content : "", "Hello there.", "final answer content");
            check_str(m.reasoning ? m.reasoning : "", "let me think\n", "final answer reasoning");
            check(m.n_tool_calls == 0, "final answer has no tool calls");
            jerry_msg_free(&m);
        }
    }

    /* 7. --no-think: template prompt closes the think block, grammar still present. */
    {
        struct jerry_native_params * np2 = NULL;
        err[0] = '\0';
        const int rc = jerry_native_apply(ntmpl, &msgs, defs, n_defs, true, false, &np2,
                                          err, sizeof(err));
        check(rc == 0, "native apply (think=false)");
        if (rc == 0) {
            const char * p2 = jerry_native_prompt(np2);
            printf("nothink prompt: len=%zu tail=[%s]\n", strlen(p2),
                   strlen(p2) > 40 ? p2 + strlen(p2) - 40 : p2);
            check(strstr(p2, "</think>") != NULL, "no-think prompt pre-closes think block");
            check(strlen(jerry_native_grammar(np2)) > 100, "no-think grammar still generated");
            jerry_msg_t m;
            err[0] = '\0';
            const int prc = jerry_native_parse(np2, "Hello there.", false, &m, err, sizeof(err));
            check(prc == 0, "no-think parse plain answer");
            if (prc == 0) {
                check_str(m.content ? m.content : "", "Hello there.", "no-think content");
                check(m.n_tool_calls == 0, "no-think no tool calls");
                jerry_msg_free(&m);
            }
            jerry_native_params_free(np2);
        }
    }

    jerry_native_params_free(np);
    jerry_tools_defs_free(defs);
    jerry_msg_list_free(&msgs);
    jerry_native_templates_free(ntmpl);
    jerry_chat_template_free(legacy);

    if (g_fail == 0) {
        printf("ALL CHAT_NATIVE TESTS PASSED (%d checks)\n", g_checks);
        return 0;
    }
    printf("CHAT_NATIVE TESTS FAILED (%d/%d checks failed)\n", g_fail, g_checks);
    return 1;
}
