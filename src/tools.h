/* Jerry-3 — agent tools (read, write, edit, bash, todo_write, todo_read).
 *
 * Paths: relative paths are resolved inside the working directory (cwd at
 * startup or jerry_tools_set_workspace) and may not escape it; absolute paths
 * are honored as an explicit escape hatch (documented in docs/ARCHITECTURE.md).
 * bash runs via `sh -c` in the working directory with a hard timeout. */
#ifndef JERRY3_TOOLS_H
#define JERRY3_TOOLS_H

#include "chat.h"

#include <stdbool.h>
#include <stddef.h>

typedef char * (*jerry_tool_fn_t)(const jerry_tool_call_t * call, void * ud, bool * is_error);

typedef struct {
    const char * name;
    const char * description;
    const char * parameters_json; /* JSON schema text */
    jerry_tool_fn_t run;
    void * ud;
} jerry_tool_t;

/* Set the working directory used to resolve relative paths (default: process cwd). */
void jerry_tools_set_workspace(const char * dir);

/* Cooperative cancellation of a running tool (Esc = stop everything).
 * request_cancel() is safe from any thread; a running bash call polls it and
 * kills its child promptly, returning an error result. clear_cancel() resets
 * the flag before the next tool call (a new turn). */
void jerry_tools_request_cancel(void);
void jerry_tools_clear_cancel(void);
bool jerry_tools_cancel_requested(void);

/* Built-in v0 tools; the returned array is static. */
const jerry_tool_t * jerry_tools_builtin(size_t * n_out);
const jerry_tool_t * jerry_tools_find(const jerry_tool_t * tools, size_t n_tools,
                                      const char * name);

/* Run one tool call. Always returns a heap-allocated string (caller frees);
 * sets *is_error on tool-level failure (unknown tool, bad args, timeout...). */
char * jerry_tools_dispatch(const jerry_tool_t * tools, size_t n_tools,
                            const jerry_tool_call_t * call, bool * is_error);

/* Pack tool schemas for jerry_chat_render (borrows strings; free only the array). */
jerry_tool_def_t * jerry_tools_defs(const jerry_tool_t * tools, size_t n_tools, size_t * out_n);
void jerry_tools_defs_free(jerry_tool_def_t * defs);

#endif /* JERRY3_TOOLS_H */
