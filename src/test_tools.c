/* Jerry-3 — unit tests for the agent tools (read/write/edit/bash/todo_write/todo_read + sandbox). */
#include "tools.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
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

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec / 1e9;
}

static void write_file(const char * path, const char * content) {
    FILE * f = fopen(path, "wb");
    if (f) {
        fputs(content, f);
        fclose(f);
    }
}

static char * call_tool(const jerry_tool_t * tools, size_t n, const char * name,
                        const char * a1n, const char * a1v,
                        const char * a2n, const char * a2v, bool * is_error) {
    jerry_tool_arg_t args[2];
    memset(args, 0, sizeof(args));
    size_t n_args = 0;
    if (a1n) {
        args[n_args].name = (char *) a1n;
        args[n_args].value = (char *) a1v;
        n_args++;
    }
    if (a2n) {
        args[n_args].name = (char *) a2n;
        args[n_args].value = (char *) a2v;
        n_args++;
    }
    jerry_tool_call_t call;
    memset(&call, 0, sizeof(call));
    call.name = (char *) name;
    call.args = args;
    call.n_args = n_args;
    return jerry_tools_dispatch(tools, n, &call, is_error);
}

int main(void) {
    char dir_tmpl[] = "test_tools_XXXXXX";
    char * dir = mkdtemp(dir_tmpl);
    if (!dir) {
        fprintf(stderr, "FAIL: mkdtemp failed\n");
        return 1;
    }
    jerry_tools_set_workspace(dir);
    char p[4096];
    snprintf(p, sizeof(p), "%s/a.txt", dir);
    write_file(p, "line1\nline2\nline3\n");
    snprintf(p, sizeof(p), "%s/empty.txt", dir);
    write_file(p, "");
    snprintf(p, sizeof(p), "%s/sub", dir);
    mkdir(p, 0755);
    snprintf(p, sizeof(p), "%s/sub/child.txt", dir);
    write_file(p, "child");

    size_t n_tools = 0;
    const jerry_tool_t * tools = jerry_tools_builtin(&n_tools);
    CHECK(n_tools == 6, "six built-in tools");
    CHECK(jerry_tools_find(tools, n_tools, "todo_read") != NULL, "find todo_read");
    CHECK(jerry_tools_find(tools, n_tools, "ls") == NULL, "ls tool removed");
    CHECK(jerry_tools_find(tools, n_tools, "edit") != NULL, "find edit");
    CHECK(jerry_tools_find(tools, n_tools, "nope") == NULL, "find unknown");

    bool err = false;
    char * r = call_tool(tools, n_tools, "read", "path", "a.txt", NULL, NULL, &err);
    CHECK(!err && r && strcmp(r, "line1\nline2\nline3\n") == 0, "read whole file");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "read", "path", "a.txt", "start_line", "2", &err);
    CHECK(!err && r && strstr(r, "line2") && !strstr(r, "line1"), "read start_line");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "write", "path", "new.txt", "content", "hello\nworld", &err);
    CHECK(!err && r && strstr(r, "wrote 11 bytes"), "write succeeds");
    free(r);
    snprintf(p, sizeof(p), "%s/new.txt", dir);
    FILE * f = fopen(p, "rb");
    char buf[64] = {0};
    if (f) {
        size_t got = fread(buf, 1, sizeof(buf) - 1, f);
        (void) got;
        fclose(f);
    }
    CHECK(strcmp(buf, "hello\nworld") == 0, "write content on disk");

    err = false;
    r = call_tool(tools, n_tools, "read", "path", "../outside.txt", NULL, NULL, &err);
    CHECK(err && r && strstr(r, "escapes"), "read escape rejected");
    free(r);

    /* ---- edit: pi-style exact text replacement ---- */
    {
        snprintf(p, sizeof(p), "%s/edit.txt", dir);
        write_file(p, "alpha\nbeta\ngamma\nbeta\n");

        /* single unique replacement */
        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "edit.txt",
                      "edits", "[{\"oldText\":\"alpha\",\"newText\":\"ALPHA\"}]", &err);
        CHECK(!err && r && strstr(r, "Successfully replaced 1 block"), "edit single");
        free(r);
        char ebuf[256] = {0};
        FILE * ef = fopen(p, "rb");
        if (ef) { size_t got = fread(ebuf, 1, sizeof(ebuf) - 1, ef); (void) got; fclose(ef); }
        CHECK(strcmp(ebuf, "ALPHA\nbeta\ngamma\nbeta\n") == 0, "edit wrote file");

        /* several edits applied in one call (positions from the original) */
        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "edit.txt", "edits",
                      "[{\"oldText\":\"gamma\",\"newText\":\"G\"},"
                      "{\"oldText\":\"ALPHA\",\"newText\":\"A\"}]", &err);
        CHECK(!err && r && strstr(r, "Successfully replaced 2 blocks"), "edit multi");
        free(r);
        memset(ebuf, 0, sizeof(ebuf));
        ef = fopen(p, "rb");
        if (ef) { size_t got = fread(ebuf, 1, sizeof(ebuf) - 1, ef); (void) got; fclose(ef); }
        CHECK(strcmp(ebuf, "A\nbeta\nG\nbeta\n") == 0, "edit multi on disk");

        /* ambiguous oldText: two matches -> error, file untouched */
        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "edit.txt", "edits",
                      "[{\"oldText\":\"beta\",\"newText\":\"BETA\"}]", &err);
        CHECK(err && r && strstr(r, "must be unique"), "edit rejects ambiguous oldText");
        free(r);

        /* oldText not found */
        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "edit.txt", "edits",
                      "[{\"oldText\":\"nope\",\"newText\":\"x\"}]", &err);
        CHECK(err && r && strstr(r, "not found"), "edit rejects missing oldText");
        free(r);

        /* overlapping edits rejected */
        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "edit.txt", "edits",
                      "[{\"oldText\":\"A\\nbeta\",\"newText\":\"x\"},"
                      "{\"oldText\":\"beta\\nG\",\"newText\":\"y\"}]", &err);
        CHECK(err && r && strstr(r, "overlap"), "edit rejects overlapping edits");
        free(r);
        memset(ebuf, 0, sizeof(ebuf));
        ef = fopen(p, "rb");
        if (ef) { size_t got = fread(ebuf, 1, sizeof(ebuf) - 1, ef); (void) got; fclose(ef); }
        CHECK(strcmp(ebuf, "A\nbeta\nG\nbeta\n") == 0, "failed edits leave file untouched");

        /* empty oldText / bad JSON / empty array / missing file */
        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "edit.txt", "edits",
                      "[{\"oldText\":\"\",\"newText\":\"x\"}]", &err);
        CHECK(err && r && strstr(r, "oldText"), "edit rejects empty oldText");
        free(r);

        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "edit.txt", "edits", "not json", &err);
        CHECK(err && r && strstr(r, "invalid edits JSON"), "edit rejects bad JSON");
        free(r);

        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "edit.txt", "edits", "[]", &err);
        CHECK(err && r && strstr(r, "empty"), "edit rejects empty edits array");
        free(r);

        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "missing.txt", "edits",
                      "[{\"oldText\":\"a\",\"newText\":\"b\"}]", &err);
        CHECK(err && r && strstr(r, "cannot read"), "edit rejects missing file");
        free(r);

        /* empty replacement deletes the matched text */
        err = false;
        r = call_tool(tools, n_tools, "edit", "path", "edit.txt", "edits",
                      "[{\"oldText\":\"G\\n\",\"newText\":\"\"}]", &err);
        CHECK(!err && r, "edit accepts empty newText (deletion)");
        free(r);
        memset(ebuf, 0, sizeof(ebuf));
        ef = fopen(p, "rb");
        if (ef) { size_t got = fread(ebuf, 1, sizeof(ebuf) - 1, ef); (void) got; fclose(ef); }
        CHECK(strcmp(ebuf, "A\nbeta\nbeta\n") == 0, "edit deletion on disk");
        char rm_e[4096];
        snprintf(rm_e, sizeof(rm_e), "%s/edit.txt", dir);
        unlink(rm_e);
    }
    err = false;
    r = call_tool(tools, n_tools, "write", "path", "../escape.txt", "content", "x", &err);
    CHECK(err && r && strstr(r, "escapes"), "write escape rejected");
    free(r);

    /* Symlink parent escape (relative write) */
    char linkp[4096];
    snprintf(linkp, sizeof(linkp), "%s/link", dir);
    char outside[] = "test_tools_outside_XXXXXX";
    char * outdir = mkdtemp(outside);
    if (outdir && symlink(outdir, linkp) == 0) {
        err = false;
        r = call_tool(tools, n_tools, "write", "path", "link/evil.txt", "content", "x", &err);
        CHECK(err, "symlink parent escape rejected");
        free(r);
    }

    err = false;
    r = call_tool(tools, n_tools, "bash", "command", "echo hello_bash", NULL, NULL, &err);
    CHECK(!err && r && strstr(r, "hello_bash"), "bash echo");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "bash", "command", "pwd", NULL, NULL, &err);
    CHECK(!err && r && strstr(r, dir), "bash runs in workspace");
    free(r);

    /* CDATA-wrapped args must be unwrapped at dispatch (defense in depth: the
     * native parser path also unwraps, but no producer may hand a tool the
     * literal wrapper -- bash would run sh -c '<![CDATA[...]]>'). Arg values
     * here are string literals, so dispatch must not mutate them in place. */
    err = false;
    r = call_tool(tools, n_tools, "bash", "command",
                  "<![CDATA[cd sub && ls]]>", NULL, NULL, &err);
    CHECK(!err && r && strstr(r, "child.txt"), "bash CDATA command unwrapped");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "bash", "command",
                  "\n  <![CDATA[cd sub && ls]]>\n  ", NULL, NULL, &err);
    CHECK(!err && r && strstr(r, "child.txt"), "bash whitespace+CDATA command unwrapped");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "read", "path", "<![CDATA[a.txt]]>", NULL, NULL, &err);
    CHECK(!err && r && strstr(r, "line1"), "read CDATA path unwrapped");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "write", "path", "cdata.txt",
                  "content", "<![CDATA[\nhello\n]]>", &err);
    CHECK(!err && r && strstr(r, "wrote 7 bytes"), "write CDATA content unwrapped");
    free(r);
    snprintf(p, sizeof(p), "%s/cdata.txt", dir);
    memset(buf, 0, sizeof(buf));
    f = fopen(p, "rb");
    if (f) {
        size_t got = fread(buf, 1, sizeof(buf) - 1, f);
        (void) got;
        fclose(f);
    }
    CHECK(strcmp(buf, "\nhello\n") == 0, "write CDATA inner whitespace exact on disk");
    unlink(p);

    const double t0 = now_s();
    err = false;
    r = call_tool(tools, n_tools, "bash", "command", "sleep 5", "timeout", "1", &err);
    const double dt = now_s() - t0;
    CHECK(err && r && strstr(r, "timeout"), "bash timeout reported");
    CHECK(dt < 3.0, "bash timeout enforced");
    free(r);

    /* Esc = stop everything: a cancelled bash call kills its child promptly. */
    jerry_tools_request_cancel();
    const double tc0 = now_s();
    err = false;
    r = call_tool(tools, n_tools, "bash", "command", "sleep 5", "timeout", "10", &err);
    const double dtc = now_s() - tc0;
    CHECK(err && r && strstr(r, "cancelled") && dtc < 3.0, "bash cancel kills command");
    free(r);
    jerry_tools_clear_cancel();

    err = false;
    r = call_tool(tools, n_tools, "todo_write", "todos",
                  "[{\"content\":\"list files\",\"status\":\"in_progress\","
                  "\"activeForm\":\"Listing files\",\"priority\":\"high\"},"
                  "{\"content\":\"report\",\"status\":\"completed\"}]",
                  NULL, NULL, &err);
    CHECK(!err && r && strstr(r, "todos updated: 2 items") && strstr(r, "list files"), "todo_write");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "todo_read", NULL, NULL, NULL, NULL, &err);
    CHECK(!err && r && strstr(r, "\"status\":\"in_progress\"")
          && strstr(r, "\"status\":\"completed\"")
          && strstr(r, "\"activeForm\":\"Listing files\""), "todo_read returns standard list");
    free(r);

    /* legacy completed:bool still accepted when status is absent */
    err = false;
    r = call_tool(tools, n_tools, "todo_write", "todos",
                  "[{\"content\":\"old shape\",\"completed\":true}]", NULL, NULL, &err);
    CHECK(!err && r && strstr(r, "todos updated: 1 item"), "todo_write legacy completed bool");
    free(r);

    /* at most one in_progress */
    err = false;
    r = call_tool(tools, n_tools, "todo_write", "todos",
                  "[{\"content\":\"a\",\"status\":\"in_progress\"},"
                  "{\"content\":\"b\",\"status\":\"in_progress\"}]", NULL, NULL, &err);
    CHECK(err && r && strstr(r, "at most one"), "todo_write rejects two in_progress");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "todo_write", "todos",
                  "[{\"content\":\"a\",\"status\":\"bogus\"}]", NULL, NULL, &err);
    CHECK(err && r && strstr(r, "expected pending|in_progress|completed"), "todo_write bad status");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "todo_write", "todos", "not json", NULL, NULL, &err);
    CHECK(err && r && strstr(r, "ERROR"), "todo_write bad json rejected");
    free(r);

    err = false;
    r = call_tool(tools, n_tools, "nope", NULL, NULL, NULL, NULL, &err);
    CHECK(err && r && strstr(r, "unknown tool"), "unknown tool rejected");
    free(r);

    /* Cleanup temp workspaces */
    char rm[4096];
    snprintf(rm, sizeof(rm), "%s/a.txt", dir); unlink(rm);
    snprintf(rm, sizeof(rm), "%s/empty.txt", dir); unlink(rm);
    snprintf(rm, sizeof(rm), "%s/new.txt", dir); unlink(rm);
    snprintf(rm, sizeof(rm), "%s/sub/child.txt", dir); unlink(rm);
    snprintf(rm, sizeof(rm), "%s/sub", dir); rmdir(rm);
    snprintf(rm, sizeof(rm), "%s/link", dir); unlink(rm);
    rmdir(dir);
    if (outdir) {
        rmdir(outdir);
    }

    if (g_failures == 0) {
        printf("ALL TOOLS TESTS PASSED (%d checks)\n", g_checks);
        return 0;
    }
    printf("TOOLS TESTS FAILED: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
