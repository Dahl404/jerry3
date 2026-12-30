/* Jerry-3 — chat templating + message/tool-call types.
 *
 * C API over the minimal Jinja engine extracted from
 * vendor/llama.cpp-omni/common/jinja (+ unicode) into src/jinja/.
 * The renderer loads tokenizer.chat_template from the GGUF metadata directly
 * (no llama.h dependency in this module). */
#ifndef JERRY3_CHAT_H
#define JERRY3_CHAT_H

#include <stdbool.h>
#include <stddef.h>

typedef enum {
    JERRY_ROLE_SYSTEM = 0,
    JERRY_ROLE_USER,
    JERRY_ROLE_ASSISTANT,
    JERRY_ROLE_TOOL
} jerry_role_t;

/* One named argument of a tool call (ordered, string value). */
typedef struct {
    char * name;
    char * value;
} jerry_tool_arg_t;

typedef struct {
    char * name;
    jerry_tool_arg_t * args;
    size_t n_args;
} jerry_tool_call_t;

typedef struct {
    jerry_role_t role;
    char * content;                 /* never NULL once owned by a message list */
    char * reasoning;               /* optional; NULL if absent */
    char * tool_call_id;            /* optional; NULL if absent */
    char * tool_name;               /* optional; NULL if absent */
    jerry_tool_call_t * tool_calls; /* optional; NULL if none */
    size_t n_tool_calls;
} jerry_msg_t;

typedef struct {
    jerry_msg_t * items;
    size_t count;
    size_t cap;
} jerry_msg_list_t;

/* A tool definition passed to the template's `tools` array. Strings are borrowed. */
typedef struct {
    const char * name;
    const char * description;
    const char * parameters_json; /* JSON schema text for "parameters" */
} jerry_tool_def_t;

typedef struct jerry_chat_template jerry_chat_template_t;

#ifdef __cplusplus
extern "C" {
#endif

/* ---- tool call / message helpers ---- */
void jerry_tool_args_free(jerry_tool_arg_t * args, size_t n_args);
void jerry_tool_call_free(jerry_tool_call_t * call);
void jerry_tool_calls_free(jerry_tool_call_t * calls, size_t n_calls);
jerry_tool_call_t * jerry_tool_calls_copy(const jerry_tool_call_t * calls, size_t n_calls,
                                         size_t * out_n_calls);
const char * jerry_tool_call_arg(const jerry_tool_call_t * call, const char * name);

const char * jerry_role_name(jerry_role_t role);
bool jerry_role_from_name(const char * name, jerry_role_t * out);

void jerry_msg_free(jerry_msg_t * msg);
void jerry_msg_list_init(jerry_msg_list_t * list);
void jerry_msg_list_free(jerry_msg_list_t * list);

/* Append helpers (all deep-copy their inputs). */
int jerry_msg_list_add_simple(jerry_msg_list_t * list, jerry_role_t role, const char * content);
int jerry_msg_list_add_assistant(jerry_msg_list_t * list, const char * content,
                                 const char * reasoning,
                                 const jerry_tool_call_t * calls, size_t n_calls);
int jerry_msg_list_add_tool(jerry_msg_list_t * list, const char * tool_name, const char * content);
int jerry_msg_list_add_reloaded(jerry_msg_list_t * list, jerry_role_t role, const char * content,
                                const char * reasoning, const char * tool_name,
                                const char * tool_call_id,
                                const jerry_tool_call_t * calls, size_t n_calls);

/* ---- template loading + rendering ---- */

/* Load tokenizer.chat_template (+ bos/eos tokens and add_bos flag) from a GGUF file. */
int jerry_chat_template_load(const char * gguf_path, jerry_chat_template_t ** out,
                             char * err, size_t err_size);
int jerry_chat_template_from_string(const char * src, const char * bos_token,
                                    const char * eos_token, bool add_bos,
                                    jerry_chat_template_t ** out, char * err, size_t err_size);
void jerry_chat_template_free(jerry_chat_template_t * tmpl);
const char * jerry_chat_template_source(const jerry_chat_template_t * tmpl);
const char * jerry_chat_template_bos(const jerry_chat_template_t * tmpl);
const char * jerry_chat_template_eos(const jerry_chat_template_t * tmpl);
bool jerry_chat_template_add_bos(const jerry_chat_template_t * tmpl);

/* Render messages (+ optional tools). enable_thinking: -1 omits the variable,
 * 0 or 1 defines it (templates with `enable_thinking is defined` support it).
 * *out_prompt is malloc'd (caller frees). Returns 0 on success. */
int jerry_chat_render(const jerry_chat_template_t * tmpl,
                      const jerry_msg_t * msgs, size_t n_msgs,
                      const jerry_tool_def_t * tools, size_t n_tools,
                      bool add_generation_prompt, int enable_thinking,
                      char ** out_prompt, char * err, size_t err_size);

#ifdef __cplusplus
}
#endif

#endif /* JERRY3_CHAT_H */
