/* Jerry-3 — chat template loader (GGUF metadata reader) + C message helpers.
 * The actual Jinja rendering lives in chat_shim.cpp + src/jinja/. */

#include "chat.h"
#include "chat_internal.h"
#include "util.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* tool call / message helpers                                        */
/* ------------------------------------------------------------------ */

void jerry_tool_args_free(jerry_tool_arg_t * args, size_t n_args) {
    if (!args) {
        return;
    }
    for (size_t i = 0; i < n_args; ++i) {
        free(args[i].name);
        free(args[i].value);
    }
    free(args);
}

void jerry_tool_call_free(jerry_tool_call_t * call) {
    if (!call) {
        return;
    }
    free(call->name);
    jerry_tool_args_free(call->args, call->n_args);
    call->name = NULL;
    call->args = NULL;
    call->n_args = 0;
}

void jerry_tool_calls_free(jerry_tool_call_t * calls, size_t n_calls) {
    if (!calls) {
        return;
    }
    for (size_t i = 0; i < n_calls; ++i) {
        jerry_tool_call_free(&calls[i]);
    }
    free(calls);
}

jerry_tool_call_t * jerry_tool_calls_copy(const jerry_tool_call_t * calls, size_t n_calls,
                                         size_t * out_n_calls) {
    if (out_n_calls) {
        *out_n_calls = 0;
    }
    if (!calls || n_calls == 0) {
        return NULL;
    }
    jerry_tool_call_t * out = (jerry_tool_call_t *) calloc(n_calls, sizeof(*out));
    if (!out) {
        return NULL;
    }
    for (size_t i = 0; i < n_calls; ++i) {
        out[i].name = j3_strdup(calls[i].name ? calls[i].name : "");
        if (!out[i].name) {
            goto fail;
        }
        if (calls[i].n_args > 0) {
            out[i].args = (jerry_tool_arg_t *) calloc(calls[i].n_args, sizeof(*out[i].args));
            if (!out[i].args) {
                goto fail;
            }
            for (size_t a = 0; a < calls[i].n_args; ++a) {
                out[i].args[a].name = j3_strdup(calls[i].args[a].name ? calls[i].args[a].name : "");
                out[i].args[a].value = j3_strdup(calls[i].args[a].value ? calls[i].args[a].value : "");
                if (!out[i].args[a].name || !out[i].args[a].value) {
                    out[i].n_args = a + 1;
                    goto fail;
                }
            }
            out[i].n_args = calls[i].n_args;
        }
    }
    if (out_n_calls) {
        *out_n_calls = n_calls;
    }
    return out;

fail:
    for (size_t i = 0; i < n_calls; ++i) {
        jerry_tool_call_free(&out[i]);
    }
    free(out);
    return NULL;
}

const char * jerry_tool_call_arg(const jerry_tool_call_t * call, const char * name) {
    if (!call || !name) {
        return NULL;
    }
    for (size_t i = 0; i < call->n_args; ++i) {
        if (call->args[i].name && strcmp(call->args[i].name, name) == 0) {
            return call->args[i].value;
        }
    }
    return NULL;
}

const char * jerry_role_name(jerry_role_t role) {
    switch (role) {
        case JERRY_ROLE_SYSTEM: return "system";
        case JERRY_ROLE_USER: return "user";
        case JERRY_ROLE_ASSISTANT: return "assistant";
        case JERRY_ROLE_TOOL: return "tool";
    }
    return "user";
}

bool jerry_role_from_name(const char * name, jerry_role_t * out) {
    if (!name || !out) {
        return false;
    }
    if (strcmp(name, "system") == 0) {
        *out = JERRY_ROLE_SYSTEM;
    } else if (strcmp(name, "user") == 0) {
        *out = JERRY_ROLE_USER;
    } else if (strcmp(name, "assistant") == 0) {
        *out = JERRY_ROLE_ASSISTANT;
    } else if (strcmp(name, "tool") == 0) {
        *out = JERRY_ROLE_TOOL;
    } else {
        return false;
    }
    return true;
}

void jerry_msg_free(jerry_msg_t * msg) {
    if (!msg) {
        return;
    }
    free(msg->content);
    free(msg->reasoning);
    free(msg->tool_call_id);
    free(msg->tool_name);
    if (msg->tool_calls) {
        for (size_t i = 0; i < msg->n_tool_calls; ++i) {
            jerry_tool_call_free(&msg->tool_calls[i]);
        }
        free(msg->tool_calls);
    }
    memset(msg, 0, sizeof(*msg));
}

void jerry_msg_list_init(jerry_msg_list_t * list) {
    list->items = NULL;
    list->count = 0;
    list->cap = 0;
}

void jerry_msg_list_free(jerry_msg_list_t * list) {
    if (!list) {
        return;
    }
    for (size_t i = 0; i < list->count; ++i) {
        jerry_msg_free(&list->items[i]);
    }
    free(list->items);
    list->items = NULL;
    list->count = 0;
    list->cap = 0;
}

static int msg_list_push_owned(jerry_msg_list_t * list, jerry_msg_t msg) {
    if (list->count == list->cap) {
        const size_t ncap = list->cap ? list->cap * 2 : 16;
        jerry_msg_t * n = (jerry_msg_t *) realloc(list->items, ncap * sizeof(*n));
        if (!n) {
            return -1;
        }
        list->items = n;
        list->cap = ncap;
    }
    if (!msg.content) {
        msg.content = j3_strdup("");
        if (!msg.content) {
            return -1;
        }
    }
    list->items[list->count++] = msg;
    return 0;
}

int jerry_msg_list_add_reloaded(jerry_msg_list_t * list, jerry_role_t role, const char * content,
                                const char * reasoning, const char * tool_name,
                                const char * tool_call_id,
                                const jerry_tool_call_t * calls, size_t n_calls) {
    jerry_msg_t m;
    memset(&m, 0, sizeof(m));
    m.role = role;
    m.content = j3_strdup(content ? content : "");
    if (reasoning && reasoning[0]) {
        m.reasoning = j3_strdup(reasoning);
    }
    if (tool_name && tool_name[0]) {
        m.tool_name = j3_strdup(tool_name);
    }
    if (tool_call_id && tool_call_id[0]) {
        m.tool_call_id = j3_strdup(tool_call_id);
    }
    if (calls && n_calls > 0) {
        m.tool_calls = jerry_tool_calls_copy(calls, n_calls, &m.n_tool_calls);
        if (!m.tool_calls) {
            goto fail;
        }
    }
    if (!m.content || (reasoning && reasoning[0] && !m.reasoning) ||
        (tool_name && tool_name[0] && !m.tool_name) ||
        (tool_call_id && tool_call_id[0] && !m.tool_call_id)) {
        goto fail;
    }
    if (msg_list_push_owned(list, m) != 0) {
        goto fail;
    }
    return 0;

fail:
    jerry_msg_free(&m);
    return -1;
}

int jerry_msg_list_add_simple(jerry_msg_list_t * list, jerry_role_t role, const char * content) {
    return jerry_msg_list_add_reloaded(list, role, content, NULL, NULL, NULL, NULL, 0);
}

int jerry_msg_list_add_assistant(jerry_msg_list_t * list, const char * content,
                                 const char * reasoning,
                                 const jerry_tool_call_t * calls, size_t n_calls) {
    return jerry_msg_list_add_reloaded(list, JERRY_ROLE_ASSISTANT, content, reasoning,
                                       NULL, NULL, calls, n_calls);
}

int jerry_msg_list_add_tool(jerry_msg_list_t * list, const char * tool_name, const char * content) {
    return jerry_msg_list_add_reloaded(list, JERRY_ROLE_TOOL, content, NULL, tool_name,
                                       NULL, NULL, 0);
}

/* ------------------------------------------------------------------ */
/* GGUF metadata reader (tokenizer.chat_template + bos/eos + add_bos)  */
/* ------------------------------------------------------------------ */

typedef struct {
    FILE * f;
    char * err;
    size_t err_size;
} gguf_rd_t;

static void rd_err(gguf_rd_t * r, const char * msg) {
    if (r->err && r->err_size) {
        snprintf(r->err, r->err_size, "%s", msg);
    }
}

static int rd_bytes(gguf_rd_t * r, void * dst, size_t n) {
    if (fread(dst, 1, n, r->f) != n) {
        rd_err(r, "unexpected end of GGUF file");
        return -1;
    }
    return 0;
}

static int rd_u32(gguf_rd_t * r, uint32_t * out) {
    unsigned char b[4];
    if (rd_bytes(r, b, sizeof(b)) != 0) {
        return -1;
    }
    *out = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) |
           ((uint32_t) b[3] << 24);
    return 0;
}

static int rd_u64(gguf_rd_t * r, uint64_t * out) {
    unsigned char b[8];
    if (rd_bytes(r, b, sizeof(b)) != 0) {
        return -1;
    }
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8) | (uint64_t) b[i];
    }
    *out = v;
    return 0;
}

/* GGUF string: u64 length + raw bytes (not NUL-terminated on disk). */
static int rd_str(gguf_rd_t * r, char ** out, size_t * out_len) {
    uint64_t n = 0;
    if (rd_u64(r, &n) != 0) {
        return -1;
    }
    if (n > (uint64_t) 1 << 30) {
        rd_err(r, "GGUF string too large");
        return -1;
    }
    char * s = (char *) malloc((size_t) n + 1);
    if (!s) {
        rd_err(r, "out of memory reading GGUF string");
        return -1;
    }
    if (n > 0 && rd_bytes(r, s, (size_t) n) != 0) {
        free(s);
        return -1;
    }
    s[n] = '\0';
    if (out) {
        *out = s;
    } else {
        free(s);
    }
    if (out_len) {
        *out_len = (size_t) n;
    }
    return 0;
}

static size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1; /* u8, i8, bool */
        case 2: case 3: return 2;         /* u16, i16 */
        case 4: case 5: case 6: return 4; /* u32, i32, f32 */
        case 10: case 11: case 12: return 8; /* u64, i64, f64 */
        default: return 0;
    }
}

static int skip_elements(gguf_rd_t * r, uint32_t et, uint64_t count, int depth) {
    if (depth > 4) {
        rd_err(r, "GGUF metadata array nesting too deep");
        return -1;
    }
    const size_t sz = scalar_size(et);
    if (sz > 0) {
        if (count > ((uint64_t) 1 << 40)) {
            rd_err(r, "GGUF metadata array too large");
            return -1;
        }
        if (fseeko(r->f, (off_t) (count * sz), SEEK_CUR) != 0) {
            rd_err(r, "cannot seek in GGUF metadata array");
            return -1;
        }
        return 0;
    }
    if (et == 8) { /* string */
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t n = 0;
            if (rd_u64(r, &n) != 0) {
                return -1;
            }
            if (fseeko(r->f, (off_t) n, SEEK_CUR) != 0) {
                rd_err(r, "cannot seek in GGUF string array");
                return -1;
            }
        }
        return 0;
    }
    if (et == 9) { /* nested array (not used by standard metadata, support anyway) */
        for (uint64_t i = 0; i < count; ++i) {
            uint32_t sub_et = 0;
            uint64_t sub_n = 0;
            if (rd_u32(r, &sub_et) != 0 || rd_u64(r, &sub_n) != 0) {
                return -1;
            }
            if (skip_elements(r, sub_et, sub_n, depth + 1) != 0) {
                return -1;
            }
        }
        return 0;
    }
    rd_err(r, "unsupported GGUF metadata array element type");
    return -1;
}

static int read_token_at(gguf_rd_t * r, off_t tokens_off, int64_t id, char ** out) {
    *out = NULL;
    if (tokens_off < 0 || id < 0) {
        return 0;
    }
    if (fseeko(r->f, tokens_off, SEEK_SET) != 0) {
        return -1;
    }
    for (int64_t i = 0; i <= id; ++i) {
        uint64_t n = 0;
        if (rd_u64(r, &n) != 0) {
            return -1;
        }
        if (i == id) {
            if (n > (uint64_t) 1 << 24) {
                rd_err(r, "token string too large");
                return -1;
            }
            char * s = (char *) malloc((size_t) n + 1);
            if (!s) {
                rd_err(r, "out of memory");
                return -1;
            }
            if (n > 0 && rd_bytes(r, s, (size_t) n) != 0) {
                free(s);
                return -1;
            }
            s[n] = '\0';
            *out = s;
            return 0;
        }
        if (fseeko(r->f, (off_t) n, SEEK_CUR) != 0) {
            rd_err(r, "cannot seek in GGUF token list");
            return -1;
        }
    }
    return 0;
}

void jerry_chat_gguf_meta_free(jerry_chat_gguf_meta_t * meta) {
    if (!meta) {
        return;
    }
    free(meta->src);
    free(meta->bos);
    free(meta->eos);
    memset(meta, 0, sizeof(*meta));
}

int jerry_chat_gguf_read(const char * gguf_path, jerry_chat_gguf_meta_t * meta,
                         char * err, size_t err_size) {
    if (err && err_size) {
        err[0] = '\0';
    }
    memset(meta, 0, sizeof(*meta));
    if (!gguf_path || !*gguf_path) {
        if (err && err_size) snprintf(err, err_size, "no GGUF path given");
        return -1;
    }
    FILE * f = fopen(gguf_path, "rb");
    if (!f) {
        if (err && err_size) snprintf(err, err_size, "cannot open '%s': %s", gguf_path, strerror(errno));
        return -1;
    }
    gguf_rd_t r;
    r.f = f;
    r.err = err;
    r.err_size = err_size;

    char magic[4];
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (rd_bytes(&r, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) {
        if (err && err_size) snprintf(err, err_size, "not a GGUF file: %s", gguf_path);
        fclose(f);
        return -1;
    }
    if (rd_u32(&r, &version) != 0 || rd_u64(&r, &n_tensors) != 0 || rd_u64(&r, &n_kv) != 0) {
        fclose(f);
        return -1;
    }
    (void) n_tensors;
    if (version < 2 || version > 3) {
        if (err && err_size) snprintf(err, err_size, "unsupported GGUF version %u", (unsigned) version);
        fclose(f);
        return -1;
    }

    char * tmpl_src = NULL;
    int64_t bos_id = -1, eos_id = -1;
    bool add_bos = false;
    off_t tokens_off = -1;
    uint64_t tokens_count = 0;
    uint32_t tokens_elem_type = 0;

    for (uint64_t kv = 0; kv < n_kv; ++kv) {
        char * key = NULL;
        uint32_t type = 0;
        if (rd_str(&r, &key, NULL) != 0 || rd_u32(&r, &type) != 0) {
            free(key);
            free(tmpl_src);
            fclose(f);
            return -1;
        }
        const bool is_tmpl = strcmp(key, "tokenizer.chat_template") == 0;
        const bool is_bos_id = strcmp(key, "tokenizer.ggml.bos_token_id") == 0;
        const bool is_eos_id = strcmp(key, "tokenizer.ggml.eos_token_id") == 0;
        const bool is_add_bos = strcmp(key, "tokenizer.ggml.add_bos_token") == 0;
        const bool is_tokens = strcmp(key, "tokenizer.ggml.tokens") == 0;

        if (type == 8) { /* string */
            char * s = NULL;
            if (rd_str(&r, &s, NULL) != 0) {
                free(key);
                free(tmpl_src);
                fclose(f);
                return -1;
            }
            if (is_tmpl) {
                free(tmpl_src);
                tmpl_src = s;
            } else {
                free(s);
            }
        } else if (type == 9) { /* array */
            uint32_t et = 0;
            uint64_t count = 0;
            if (rd_u32(&r, &et) != 0 || rd_u64(&r, &count) != 0) {
                free(key);
                free(tmpl_src);
                fclose(f);
                return -1;
            }
            if (is_tokens) {
                tokens_off = ftello(f);
                tokens_elem_type = et;
                tokens_count = count;
                if (et != 8) {
                    tokens_off = -1;
                }
            }
            if (skip_elements(&r, et, count, 0) != 0) {
                free(key);
                free(tmpl_src);
                fclose(f);
                return -1;
            }
        } else {
            const size_t sz = scalar_size(type);
            if (sz == 0) {
                if (err && err_size) snprintf(err, err_size, "unsupported GGUF metadata type %u for key %s",
                                              (unsigned) type, key);
                free(key);
                free(tmpl_src);
                fclose(f);
                return -1;
            }
            unsigned char buf[8];
            if (rd_bytes(&r, buf, sz) != 0) {
                free(key);
                free(tmpl_src);
                fclose(f);
                return -1;
            }
            int64_t iv = 0;
            if (type == 1) {
                iv = (int8_t) buf[0];
            } else if (type == 3) {
                iv = (int16_t) ((uint16_t) buf[0] | ((uint16_t) buf[1] << 8));
            } else if (type == 5) {
                iv = (int32_t) ((uint32_t) buf[0] | ((uint32_t) buf[1] << 8) |
                                ((uint32_t) buf[2] << 16) | ((uint32_t) buf[3] << 24));
            } else if (type == 11) {
                uint64_t u = 0;
                for (int i = 7; i >= 0; --i) u = (u << 8) | buf[i];
                iv = (int64_t) u;
            } else if (type == 7 || type == 0) {
                iv = buf[0];
            } else if (type == 4) {
                iv = (int64_t) ((uint32_t) buf[0] | ((uint32_t) buf[1] << 8) |
                                ((uint32_t) buf[2] << 16) | ((uint32_t) buf[3] << 24));
            } else if (type == 10) {
                uint64_t u = 0;
                for (int i = 7; i >= 0; --i) u = (u << 8) | buf[i];
                iv = (int64_t) u;
            }
            if (is_bos_id) {
                bos_id = iv;
            } else if (is_eos_id) {
                eos_id = iv;
            } else if (is_add_bos) {
                add_bos = iv != 0;
            }
        }
        free(key);
    }

    if (!tmpl_src) {
        if (err && err_size) snprintf(err, err_size, "GGUF has no tokenizer.chat_template: %s", gguf_path);
        fclose(f);
        return -1;
    }

    char * bos = NULL;
    char * eos = NULL;
    if (tokens_off >= 0 && tokens_elem_type == 8) {
        if (bos_id >= 0 && (uint64_t) bos_id < tokens_count) {
            if (read_token_at(&r, tokens_off, bos_id, &bos) != 0) {
                free(tmpl_src);
                fclose(f);
                return -1;
            }
        }
        if (eos_id >= 0 && (uint64_t) eos_id < tokens_count) {
            if (read_token_at(&r, tokens_off, eos_id, &eos) != 0) {
                free(bos);
                free(tmpl_src);
                fclose(f);
                return -1;
            }
        }
    }
    fclose(f);

    meta->src = tmpl_src;
    meta->bos = bos ? bos : j3_strdup("");
    meta->eos = eos ? eos : j3_strdup("");
    meta->add_bos = add_bos;
    if (!meta->bos || !meta->eos) {
        jerry_chat_gguf_meta_free(meta);
        if (err && err_size) snprintf(err, err_size, "out of memory");
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* public template API (thin wrappers over the C++ shim)               */
/* ------------------------------------------------------------------ */

int jerry_chat_template_load(const char * gguf_path, jerry_chat_template_t ** out,
                             char * err, size_t err_size) {
    if (out) {
        *out = NULL;
    }
    if (!out) {
        if (err && err_size) snprintf(err, err_size, "null output pointer");
        return 1;
    }
    if (err && err_size) {
        err[0] = '\0';
    }
    jerry_chat_gguf_meta_t meta;
    if (jerry_chat_gguf_read(gguf_path, &meta, err, err_size) != 0) {
        return 1;
    }
    jerry_chat_template_t * tmpl = jerry_chat_shim_compile(meta.src, meta.bos, meta.eos,
                                                           meta.add_bos, err, err_size);
    jerry_chat_gguf_meta_free(&meta);
    if (!tmpl) {
        return 1;
    }
    *out = tmpl;
    return 0;
}

int jerry_chat_template_from_string(const char * src, const char * bos_token,
                                    const char * eos_token, bool add_bos,
                                    jerry_chat_template_t ** out, char * err, size_t err_size) {
    if (out) {
        *out = NULL;
    }
    if (!out || !src) {
        if (err && err_size) snprintf(err, err_size, "invalid template arguments");
        return 1;
    }
    if (err && err_size) {
        err[0] = '\0';
    }
    jerry_chat_template_t * tmpl = jerry_chat_shim_compile(src, bos_token ? bos_token : "",
                                                           eos_token ? eos_token : "",
                                                           add_bos, err, err_size);
    if (!tmpl) {
        return 1;
    }
    *out = tmpl;
    return 0;
}

void jerry_chat_template_free(jerry_chat_template_t * tmpl) {
    jerry_chat_shim_free(tmpl);
}

const char * jerry_chat_template_source(const jerry_chat_template_t * tmpl) {
    return jerry_chat_shim_source(tmpl);
}

const char * jerry_chat_template_bos(const jerry_chat_template_t * tmpl) {
    return jerry_chat_shim_bos(tmpl);
}

const char * jerry_chat_template_eos(const jerry_chat_template_t * tmpl) {
    return jerry_chat_shim_eos(tmpl);
}

bool jerry_chat_template_add_bos(const jerry_chat_template_t * tmpl) {
    return jerry_chat_shim_add_bos(tmpl);
}

int jerry_chat_render(const jerry_chat_template_t * tmpl,
                      const jerry_msg_t * msgs, size_t n_msgs,
                      const jerry_tool_def_t * tools, size_t n_tools,
                      bool add_generation_prompt, int enable_thinking,
                      char ** out_prompt, char * err, size_t err_size) {
    return jerry_chat_shim_render(tmpl, msgs, n_msgs, tools, n_tools,
                                  add_generation_prompt, enable_thinking,
                                  out_prompt, err, err_size);
}
