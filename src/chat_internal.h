/* Internal boundary between chat.c (GGUF metadata reader + C message helpers) and
 * chat_shim.cpp (C++ Jinja renderer shim). Not part of the public API. */
#ifndef JERRY3_CHAT_INTERNAL_H
#define JERRY3_CHAT_INTERNAL_H

#include "chat.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char * src;      /* tokenizer.chat_template (owned) */
    char * bos;      /* bos token piece (owned, may be "") */
    char * eos;      /* eos token piece (owned, may be "") */
    bool add_bos;
} jerry_chat_gguf_meta_t;

/* Read what the template renderer needs from GGUF metadata without loading weights.
 * Returns 0 on success; on success caller owns meta->src/bos/eos (free). */
int jerry_chat_gguf_read(const char * gguf_path, jerry_chat_gguf_meta_t * meta,
                         char * err, size_t err_size);
void jerry_chat_gguf_meta_free(jerry_chat_gguf_meta_t * meta);

/* C++ shim (chat_shim.cpp). */
jerry_chat_template_t * jerry_chat_shim_compile(const char * src, const char * bos,
                                                const char * eos, bool add_bos,
                                                char * err, size_t err_size);
void jerry_chat_shim_free(jerry_chat_template_t * tmpl);
const char * jerry_chat_shim_source(const jerry_chat_template_t * tmpl);
const char * jerry_chat_shim_bos(const jerry_chat_template_t * tmpl);
const char * jerry_chat_shim_eos(const jerry_chat_template_t * tmpl);
bool jerry_chat_shim_add_bos(const jerry_chat_template_t * tmpl);
int jerry_chat_shim_render(const jerry_chat_template_t * tmpl,
                           const jerry_msg_t * msgs, size_t n_msgs,
                           const jerry_tool_def_t * tools, size_t n_tools,
                           bool add_generation_prompt, int enable_thinking,
                           char ** out_prompt, char * err, size_t err_size);

#ifdef __cplusplus
}
#endif

#endif /* JERRY3_CHAT_INTERNAL_H */
