/* Jerry-3 — unit tests for src/toolparse.c (MiniCPM5 XML tool calls). */
#include "toolparse.h"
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

static void check_str(const char * got, const char * want, const char * what) {
    g_checks++;
    if (!got || strcmp(got, want) != 0) {
        g_failures++;
        fprintf(stderr, "FAIL %s: got \"%s\" want \"%s\"\n", what, got ? got : "(null)", want);
    }
}

static void test_simple(void) {
    const char * in = "<function name=\"ls\"><param name=\"path\">.</param></function>";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) == 0, "parse simple");
    CHECK(n == 1, "simple: one call");
    CHECK(reason == NULL, "simple: no reasoning");
    check_str(content, "", "simple: empty content");
    if (n == 1) {
        check_str(calls[0].name, "ls", "simple: name");
        CHECK(calls[0].n_args == 1, "simple: one arg");
        check_str(jerry_tool_call_arg(&calls[0], "path"), ".", "simple: path arg");
    }
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

static void test_think_and_trailing_text(void) {
    const char * in =
        "<think>I should list the files first.</think>\n"
        "<function name=\"ls\"><param name=\"path\">src</param></function>\n"
        "All done.";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) == 0, "parse think");
    CHECK(n == 1, "think: one call");
    check_str(reason, "I should list the files first.", "think: reasoning");
    check_str(content, "All done.", "think: trailing content");
    if (n == 1) {
        check_str(jerry_tool_call_arg(&calls[0], "path"), "src", "think: path arg");
    }
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

static void test_cdata(void) {
    const char * in =
        "<function name='write'>"
        "<param name='path'>notes.txt</param>"
        "<param name='content'><![CDATA[line1\nline2 <tag> & stuff\n]]></param>"
        "</function>";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) == 0, "parse cdata");
    CHECK(n == 1, "cdata: one call");
    if (n == 1) {
        check_str(calls[0].name, "write", "cdata: name");
        CHECK(calls[0].n_args == 2, "cdata: two args");
        check_str(jerry_tool_call_arg(&calls[0], "path"), "notes.txt", "cdata: path");
        check_str(jerry_tool_call_arg(&calls[0], "content"),
                  "line1\nline2 <tag> & stuff\n", "cdata: content preserved exactly");
    }
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

static void test_multiple_calls(void) {
    const char * in =
        "<tool_call><function name=\"ls\"><param name=\"path\">.</param></function>\n"
        "<function name=\"read\"><param name=\"path\">a.txt</param></function></tool_call>";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) == 0, "parse multi");
    CHECK(n == 2, "multi: two calls");
    check_str(content, "", "multi: wrapper stripped, empty content");
    if (n == 2) {
        check_str(calls[0].name, "ls", "multi: first name");
        check_str(calls[1].name, "read", "multi: second name");
        check_str(jerry_tool_call_arg(&calls[1], "path"), "a.txt", "multi: second arg");
    }
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

static void test_whitespace_param_trim(void) {
    const char * in =
        "<function name=\"ls\">\n"
        "  <param name=\"path\">\n  .\n  </param>\n"
        "</function>";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) == 0, "parse ws");
    CHECK(n == 1, "ws: one call");
    if (n == 1) {
        check_str(jerry_tool_call_arg(&calls[0], "path"), ".", "ws: trimmed non-CDATA value");
    }
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

static void test_truncated_missing_close(void) {
    const char * in = "<function name=\"ls\"><param name=\"path\">.</param>";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) == 0, "parse truncated");
    CHECK(n == 1, "truncated: accepted at end");
    if (n == 1) {
        check_str(jerry_tool_call_arg(&calls[0], "path"), ".", "truncated: arg");
    }
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

static void test_plain_text(void) {
    const char * in = "<think>just thinking</think>\nHere is the answer: 42.";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) == 0, "parse text");
    CHECK(n == 0, "text: zero calls");
    check_str(reason, "just thinking", "text: reasoning");
    check_str(content, "Here is the answer: 42.", "text: content");
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

static void test_missing_name_error(void) {
    const char * in = "<function><param name=\"path\">.</param></function>";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) != 0,
          "missing name should error");
    CHECK(err[0] != '\0', "missing name: error message set");
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

static void test_parse_only(void) {
    const char * in = "<think>x</think><function name=\"bash\"><param name=\"command\">ls -la</param><param name=\"timeout\">5</param></function>";
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_parse(in, &calls, &n, err, sizeof(err)) == 0, "parse-only");
    CHECK(n == 1, "parse-only: one call");
    if (n == 1) {
        check_str(calls[0].name, "bash", "parse-only: name");
        check_str(jerry_tool_call_arg(&calls[0], "command"), "ls -la", "parse-only: command");
        check_str(jerry_tool_call_arg(&calls[0], "timeout"), "5", "parse-only: timeout");
    }
    jerry_tool_calls_free(calls, n);
}

static void test_unclosed_think(void) {
    const char * in = "<think>still thinking and cut off";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) == 0, "unclosed think");
    CHECK(n == 0, "unclosed think: no calls");
    check_str(reason, "still thinking and cut off", "unclosed think: reasoning");
    check_str(content, "", "unclosed think: empty content");
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

/* Exact raw output captured from the MiniCPM5 HTP run (prompt opened <think>;
 * generation returned reasoning, closing think tag, then the XML call). */
static void test_real_model_output(void) {
    const char * in =
        "The user wants me to list files in the current directory. Let me use the ls tool.\n"
        "</think>\n"
        "\n"
        "<function name=\"ls\"><param name=\"path\">.</param></function>";
    char * reason = NULL, * content = NULL;
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_split(in, &reason, &content, &calls, &n, err, sizeof(err)) == 0,
          "real output: parse");
    CHECK(n == 1, "real output: one call");
    check_str(reason, "The user wants me to list files in the current directory. Let me use the ls tool.",
              "real output: reasoning");
    check_str(content, "", "real output: empty visible content");
    if (n == 1) {
        check_str(calls[0].name, "ls", "real output: name");
        check_str(jerry_tool_call_arg(&calls[0], "path"), ".", "real output: path");
    }
    free(reason);
    free(content);
    jerry_tool_calls_free(calls, n);
}

/* jerry_toolparse_unwrap_value: the shared unwrap used by the native parse
 * path (chat_native, trim_if_plain=true) and tool dispatch (false). */
static void test_unwrap_value(void) {
    struct { const char * in; bool trim; const char * want; const char * what; } cases[] = {
        { "<![CDATA[cd demo-work && ls -la]]>", true,
          "cd demo-work && ls -la", "unwrap: exact CDATA" },
        { "\n  <![CDATA[cd demo-work && ls -la]]>\n  ", true,
          "cd demo-work && ls -la", "unwrap: whitespace around CDATA" },
        { "<![CDATA[\nline1\n]]>", true,
          "\nline1\n", "unwrap: CDATA inner whitespace exact" },
        { "<![CDATA[ls -la", true,
          "ls -la", "unwrap: unterminated CDATA opener dropped" },
        { "  ls -la\n", true,
          "ls -la", "unwrap: plain value trimmed (parser path)" },
        { "\nhello\n", false,
          "\nhello\n", "unwrap: plain value exact (dispatch path)" },
        { "  <![CDATA[ls]]>  ", false,
          "ls", "unwrap: wrapper still stripped (dispatch path)" },
        { "<![CDATA[]]>", true, "", "unwrap: empty CDATA" },
        { "", true, "", "unwrap: empty" },
        { NULL, true, "", "unwrap: NULL" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        char * got = jerry_toolparse_unwrap_value(cases[i].in, cases[i].trim);
        check_str(got, cases[i].want, cases[i].what);
        free(got);
    }
    /* Exact screenshot string through the legacy parser (fallback path). */
    const char * in =
        "<function name=\"bash\"><param name=\"command\">"
        "<![CDATA[cd demo-work && ls -la]]></param></function>";
    jerry_tool_call_t * calls = NULL;
    size_t n = 0;
    char err[256];
    CHECK(jerry_toolparse_parse(in, &calls, &n, err, sizeof(err)) == 0,
          "unwrap: exact bash string parses");
    CHECK(n == 1, "unwrap: exact bash one call");
    if (n == 1) {
        check_str(jerry_tool_call_arg(&calls[0], "command"),
                  "cd demo-work && ls -la", "unwrap: exact bash command");
    }
    jerry_tool_calls_free(calls, n);
}

int main(void) {
    test_simple();
    test_think_and_trailing_text();
    test_cdata();
    test_multiple_calls();
    test_whitespace_param_trim();
    test_truncated_missing_close();
    test_plain_text();
    test_missing_name_error();
    test_parse_only();
    test_unclosed_think();
    test_real_model_output();
    test_unwrap_value();
    if (g_failures == 0) {
        printf("ALL TOOLPARSE TESTS PASSED (%d checks)\n", g_checks);
        return 0;
    }
    printf("TOOLPARSE TESTS FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
