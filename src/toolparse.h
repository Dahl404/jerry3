/* Jerry-3 — MiniCPM5 tool-call parser.
 *
 * The MiniCPM5 chat template declares calls as XML-ish text:
 *   <function name="tool"><param name="p">value</param></function>
 * Multi-line / special values may be wrapped in <![CDATA[...]]>. Reasoning is
 * emitted inside <think>...</think>, which is separated from visible content. */
#ifndef JERRY3_TOOLPARSE_H
#define JERRY3_TOOLPARSE_H

#include "chat.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Split model output into optional reasoning (from <think>...</think>), visible
 * content (tool-call blocks and <tool_call> wrappers removed), and parsed calls.
 * Any output pointer may be NULL. Returns 0 on success (n_calls may be 0),
 * -1 on malformed tool-call markup. Caller frees strings / calls. */
int jerry_toolparse_split(const char * text,
                          char ** out_reasoning, char ** out_content,
                          jerry_tool_call_t ** out_calls, size_t * out_n_calls,
                          char * err, size_t err_size);

/* Parse only the tool calls (ignores reasoning/content separation). */
int jerry_toolparse_parse(const char * text,
                          jerry_tool_call_t ** out_calls, size_t * out_n_calls,
                          char * err, size_t err_size);

/* Clean one tool-argument string value, mirroring parse_params semantics:
 * a <![CDATA[...]]> wrapper (ignoring whitespace around it) is removed with
 * the inner text preserved exactly, so whitespace-significant values stay
 * intact. An unterminated <![CDATA[ opener (truncated generation) is dropped
 * and the rest kept. A value with no wrapper is returned trimmed when
 * trim_if_plain is true, or byte-exact when false. Returns a malloc'd copy
 * (NULL on OOM); value may be NULL (-> empty string).
 *
 * Why this exists outside the parser: the agent's authoritative parse path is
 * the native common_chat_parse (agent.c), whose generated PEG parser has no
 * CDATA concept and returns the wrapper literally inside the argument string;
 * this legacy parser only runs when the native parse fails. The native path
 * (chat_native flatten_arguments) therefore unwraps with trim_if_plain=true
 * (outer whitespace there is markup formatting), and tool dispatch unwraps
 * again defensively with trim_if_plain=false so an already-cleaned,
 * whitespace-significant value is never re-trimmed. */
char * jerry_toolparse_unwrap_value(const char * value, bool trim_if_plain);

#ifdef __cplusplus
}
#endif

#endif /* JERRY3_TOOLPARSE_H */
