/* Jerry-3 — session JSONL append/reload round-trip test. */
#include "session.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

int main(void) {
    char dir_tmpl[] = "test_session_XXXXXX";
    char * dir = mkdtemp(dir_tmpl);
    if (!dir) {
        fprintf(stderr, "FAIL: mkdtemp failed\n");
        return 1;
    }

    char err[512];
    err[0] = '\0';
    session_log_t * log = NULL;
    CHECK(session_open(&log, dir, NULL, "/models/test.gguf", err, sizeof(err)) == 0,
          "session_open");
    if (!log) {
        rmdir(dir);
        return 1;
    }
    char path[4096];
    snprintf(path, sizeof(path), "%s", session_path(log));

    jerry_msg_list_t msgs;
    jerry_msg_list_init(&msgs);
    jerry_tool_call_t call;
    memset(&call, 0, sizeof(call));
    jerry_tool_arg_t arg;
    memset(&arg, 0, sizeof(arg));
    call.name = "ls";
    arg.name = "path";
    arg.value = ".";
    call.args = &arg;
    call.n_args = 1;

    CHECK(jerry_msg_list_add_simple(&msgs, JERRY_ROLE_SYSTEM, "You are a helpful assistant.") == 0, "add system");
    CHECK(jerry_msg_list_add_simple(&msgs, JERRY_ROLE_USER, "list files") == 0, "add user");
    CHECK(jerry_msg_list_add_assistant(&msgs, "", "need to list", &call, 1) == 0, "add assistant tool call");
    CHECK(jerry_msg_list_add_tool(&msgs, "ls", "a.txt\nb.txt\n") == 0, "add tool");
    CHECK(jerry_msg_list_add_assistant(&msgs, "The files are a.txt and b.txt.", NULL, NULL, 0) == 0, "add final");

    for (size_t i = 0; i < msgs.count; ++i) {
        CHECK(session_append_message(log, &msgs.items[i]) == 0, "append message");
        if (i == 2) {
            CHECK(session_append_tool_call(log, &msgs.items[i].tool_calls[0]) == 0, "append tool_call event");
        }
        if (i == 3) {
            CHECK(session_append_tool_result(log, "ls", "a.txt\nb.txt\n", false) == 0, "append tool_result event");
        }
    }
    session_close(log);

    /* File should be non-empty JSONL with meta + message + tool events. */
    struct stat st;
    CHECK(stat(path, &st) == 0 && st.st_size > 0, "session file created");

    jerry_msg_list_t loaded;
    jerry_msg_list_init(&loaded);
    CHECK(session_load_messages(path, &loaded, err, sizeof(err)) == 0, "session_load_messages");
    CHECK(loaded.count == 5, "reloaded 5 messages");
    if (loaded.count == 5) {
        CHECK(loaded.items[0].role == JERRY_ROLE_SYSTEM, "msg0 system");
        check_str(loaded.items[0].content, "You are a helpful assistant.", "msg0 content");
        CHECK(loaded.items[1].role == JERRY_ROLE_USER, "msg1 user");
        check_str(loaded.items[1].content, "list files", "msg1 content");
        CHECK(loaded.items[2].role == JERRY_ROLE_ASSISTANT, "msg2 assistant");
        check_str(loaded.items[2].reasoning, "need to list", "msg2 reasoning");
        CHECK(loaded.items[2].n_tool_calls == 1, "msg2 has one tool call");
        if (loaded.items[2].n_tool_calls == 1) {
            check_str(loaded.items[2].tool_calls[0].name, "ls", "msg2 tool name");
            check_str(jerry_tool_call_arg(&loaded.items[2].tool_calls[0], "path"), ".", "msg2 tool arg");
        }
        CHECK(loaded.items[3].role == JERRY_ROLE_TOOL, "msg3 tool");
        check_str(loaded.items[3].tool_name, "ls", "msg3 tool name");
        check_str(loaded.items[3].content, "a.txt\nb.txt\n", "msg3 content");
        CHECK(loaded.items[4].role == JERRY_ROLE_ASSISTANT, "msg4 assistant");
        check_str(loaded.items[4].content, "The files are a.txt and b.txt.", "msg4 content");
    }

    /* Reopen the same session path: must append without duplicating meta. */
    session_log_t * log2 = NULL;
    CHECK(session_open(&log2, NULL, path, "/models/test.gguf", err, sizeof(err)) == 0,
          "session reopen");
    if (log2) session_close(log2);
    jerry_msg_list_t loaded2;
    jerry_msg_list_init(&loaded2);
    CHECK(session_load_messages(path, &loaded2, err, sizeof(err)) == 0 && loaded2.count == 5,
          "reload after reopen still 5 messages");
    jerry_msg_list_free(&loaded2);

    jerry_msg_list_free(&loaded);
    jerry_msg_list_free(&msgs);
    unlink(path);
    rmdir(dir);

    if (g_failures == 0) {
        printf("ALL SESSION TESTS PASSED (%d checks)\n", g_checks);
        return 0;
    }
    printf("SESSION TESTS FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
