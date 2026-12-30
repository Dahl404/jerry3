/* Jerry-3 — append-only JSONL session log (messages + tool events).
 * Default location: $JERRY3_SESSION_DIR or ~/.jerry3/sessions/. */
#ifndef JERRY3_SESSION_H
#define JERRY3_SESSION_H

#include "chat.h"

#include <stdbool.h>
#include <stddef.h>

typedef struct session_log session_log_t;

/* Open (creating if needed) a session file. dir: base directory (NULL -> default);
 * file_path: optional explicit .jsonl path (overrides dir). Writes a meta line for
 * new files. */
int session_open(session_log_t ** out, const char * dir, const char * file_path,
                 const char * model_path, char * err, size_t err_size);
const char * session_path(const session_log_t * log);
int session_append_message(session_log_t * log, const jerry_msg_t * msg);
int session_append_tool_call(session_log_t * log, const jerry_tool_call_t * call);
int session_append_tool_result(session_log_t * log, const char * name,
                               const char * content, bool is_error);
void session_close(session_log_t * log);

/* Reload the message history (type=system|user|assistant|tool lines) from a session
 * JSONL file. Appends messages to out (caller owns out; init'd by caller). */
int session_load_messages(const char * path, jerry_msg_list_t * out,
                          char * err, size_t err_size);

/* Default session directory (static buffer; $JERRY3_SESSION_DIR or ~/.jerry3/sessions). */
const char * session_default_dir(void);

#endif /* JERRY3_SESSION_H */
