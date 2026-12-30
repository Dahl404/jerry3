/* Jerry-3 — native llama-server chat/tool path (W15).
 *
 * C facade over the fork's common/ chat machinery (vendor/llama.cpp-omni/common):
 *   common_chat_templates_init / common_chat_templates_apply
 *   -> rendered prompt + GBNF tool grammar + lazy triggers + parser
 *   common_chat_parse
 *   -> assistant content / reasoning_content / tool_calls (schema-valid JSON)
 *
 * All C++/nlohmann details stay in chat_native.cpp. The agent loop uses the
 * same jerry_msg_t / jerry_tool_call_t types as the rest of the harness. */
#ifndef JERRY3_CHAT_NATIVE_H
#define JERRY3_CHAT_NATIVE_H

#include "chat.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct llama_model;
struct jerry_native_templates;
struct jerry_native_params;

/* Compile/load the model's chat template (or an explicit template override)
 * the way llama-server does. Pass model=NULL only with a non-empty
 * template_override (unit tests / GGUF metadata without loading weights). */
struct jerry_native_templates * jerry_native_templates_init(
    const struct llama_model * model,
    const char * template_override,
    const char * bos_token_override,
    const char * eos_token_override,
    char * err, size_t err_size);
void jerry_native_templates_free(struct jerry_native_templates * tmpls);

/* Render the conversation + tools and build the grammar, lazy triggers and
 * parser for the assistant turn. enable_thinking maps to the template's
 * enable_thinking variable. On success *out is owned by the caller. */
int jerry_native_apply(const struct jerry_native_templates * tmpls,
                       const jerry_msg_list_t * messages,
                       const jerry_tool_def_t * tools, size_t n_tools,
                       bool add_generation_prompt, bool enable_thinking,
                       struct jerry_native_params ** out,
                       char * err, size_t err_size);
void jerry_native_params_free(struct jerry_native_params * p);

const char * jerry_native_prompt(const struct jerry_native_params * p);
const char * jerry_native_grammar(const struct jerry_native_params * p);
bool         jerry_native_grammar_lazy(const struct jerry_native_params * p);
const char * jerry_native_generation_prompt(const struct jerry_native_params * p);
bool         jerry_native_supports_thinking(const struct jerry_native_params * p);

/* Trigger patterns/tokens (already translated to the form passed to
 * llama_sampler_init_grammar_lazy_patterns, mirroring common/sampling.cpp). */
size_t       jerry_native_trigger_pattern_count(const struct jerry_native_params * p);
const char * jerry_native_trigger_pattern(const struct jerry_native_params * p, size_t i);
size_t       jerry_native_trigger_token_count(const struct jerry_native_params * p);
int32_t      jerry_native_trigger_token(const struct jerry_native_params * p, size_t i);
size_t       jerry_native_preserved_token_count(const struct jerry_native_params * p);
const char * jerry_native_preserved_token(const struct jerry_native_params * p, size_t i);
size_t       jerry_native_stop_count(const struct jerry_native_params * p);
const char * jerry_native_stop(const struct jerry_native_params * p, size_t i);

/* Authoritative parse of one assistant generation (text is the generated
 * text without the template's generation prompt). Fills out (zeroed first;
 * free with jerry_msg_free) with content, reasoning and tool_calls; tool
 * argument values are flattened to strings (JSON containers are compact JSON).
 * Returns 0 on success, -1 on parse failure (err filled). */
int jerry_native_parse(const struct jerry_native_params * p, const char * text,
                       bool is_partial, jerry_msg_t * out,
                       char * err, size_t err_size);

#ifdef __cplusplus
}
#endif

#endif /* JERRY3_CHAT_NATIVE_H */
