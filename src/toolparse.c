#include "toolparse.h"
#include "util.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void tp_err(char * err, size_t err_size, const char * msg) {
    if (err && err_size) {
        snprintf(err, err_size, "%s", msg);
    }
}

static int is_ws_c(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

static size_t find_lit(const char * s, size_t len, size_t start, const char * needle) {
    const size_t nl = strlen(needle);
    if (nl == 0 || start > len || len - start < nl) {
        return (size_t) -1;
    }
    for (size_t i = start; i + nl <= len; ++i) {
        if (s[i] == needle[0] && memcmp(s + i, needle, nl) == 0) {
            return i;
        }
    }
    return (size_t) -1;
}

/* Find "<tagname" with a valid boundary (whitespace, '>' or '/'). */
static int find_tag(const char * s, size_t len, size_t start, const char * tag,
                    size_t * out_pos) {
    const size_t tl = strlen(tag);
    if (start >= len) {
        return 0;
    }
    for (size_t i = start; i + 1 + tl <= len; ++i) {
        if (s[i] != '<') {
            continue;
        }
        if (memcmp(s + i + 1, tag, tl) != 0) {
            continue;
        }
        const size_t after = i + 1 + tl;
        if (after >= len) {
            return 0;
        }
        const char c = s[after];
        if (is_ws_c(c) || c == '>' || c == '/') {
            *out_pos = i;
            return 1;
        }
    }
    return 0;
}

/* Parse an opening tag at pos. Returns:
 *   0  ok (out_content_start = after '>', out_name = value of name="" if present)
 *  -1  not this tag
 *  -2  malformed (no closing '>')
 * out_name is heap-allocated when found; caller frees. */
static int parse_open_tag(const char * s, size_t len, size_t pos, const char * tag,
                          size_t * out_content_start, size_t * out_after,
                          char ** out_name) {
    *out_name = NULL;
    const size_t tl = strlen(tag);
    if (pos + 1 + tl > len || s[pos] != '<' || memcmp(s + pos + 1, tag, tl) != 0) {
        return -1;
    }
    size_t i = pos + 1 + tl;
    if (i >= len || !(is_ws_c(s[i]) || s[i] == '>' || s[i] == '/')) {
        return -1;
    }
    size_t j = i;
    char quote = 0;
    while (j < len) {
        const char ch = s[j];
        if (quote) {
            if (ch == quote) {
                quote = 0;
            }
        } else if (ch == '"' || ch == '\'') {
            quote = ch;
        } else if (ch == '>') {
            break;
        }
        j++;
    }
    if (j >= len) {
        return -2;
    }

    size_t k = i;
    while (k < j) {
        while (k < j && is_ws_c(s[k])) k++;
        if (k >= j || s[k] == '/') break;
        const size_t an_start = k;
        while (k < j && !is_ws_c(s[k]) && s[k] != '=' && s[k] != '>' && s[k] != '/') k++;
        const size_t an_len = k - an_start;
        while (k < j && is_ws_c(s[k])) k++;
        if (k < j && s[k] == '=') {
            k++;
            while (k < j && is_ws_c(s[k])) k++;
            size_t vs = k, ve = k;
            if (k < j && (s[k] == '"' || s[k] == '\'')) {
                const char q = s[k++];
                vs = k;
                while (k < j && s[k] != q) k++;
                ve = k;
                if (k < j) k++;
            } else {
                vs = k;
                while (k < j && !is_ws_c(s[k])) k++;
                ve = k;
            }
            if (an_len == 4 && memcmp(s + an_start, "name", 4) == 0) {
                free(*out_name);
                *out_name = j3_strndup(s + vs, ve - vs);
                if (!*out_name) {
                    return -2;
                }
            }
        }
    }
    *out_content_start = j + 1;
    *out_after = j + 1;
    return 0;
}

static int call_add_arg(jerry_tool_call_t * call, char * name, char * value) {
    if (!name || !value) {
        free(name);
        free(value);
        return -1;
    }
    jerry_tool_arg_t * na = (jerry_tool_arg_t *) realloc(call->args,
                                                         (call->n_args + 1) * sizeof(*na));
    if (!na) {
        free(name);
        free(value);
        return -1;
    }
    call->args = na;
    call->args[call->n_args].name = name;
    call->args[call->n_args].value = value;
    call->n_args++;
    return 0;
}

static int parse_params(const char * s, size_t start, size_t end,
                        jerry_tool_call_t * call, char * err, size_t err_size) {
    size_t pos = start;
    for (;;) {
        size_t tp = 0;
        if (!find_tag(s, end, pos, "param", &tp)) {
            break;
        }
        size_t cstart = 0, after = 0;
        char * pname = NULL;
        const int rc = parse_open_tag(s, end, tp, "param", &cstart, &after, &pname);
        if (rc == -2) {
            tp_err(err, err_size, "malformed <param> tag");
            return -1;
        }
        if (rc == -1 && !pname) {
            pos = tp + 6;
            continue;
        }
        if (!pname) {
            tp_err(err, err_size, "<param> tag is missing name=\"...\"");
            return -1;
        }
        size_t value_start = cstart;
        while (value_start < end && (s[value_start] == ' ' || s[value_start] == '\t' ||
               s[value_start] == '\n' || s[value_start] == '\r')) value_start++;
        size_t value_end = end;
        size_t next_pos = end;
        char * value = NULL;

        if (value_start + 9 <= end && memcmp(s + value_start, "<![CDATA[", 9) == 0) {
            const size_t cd_start = value_start + 9;
            const size_t cd_end = find_lit(s, end, cd_start, "]]>");
            if (cd_end == (size_t) -1) {
                value_end = end;
                next_pos = end;
            } else {
                value_end = cd_end;
                next_pos = cd_end + 3;
                const size_t pc = find_lit(s, end, next_pos, "</param>");
                if (pc != (size_t) -1) {
                    next_pos = pc + 8;
                }
            }
            value = j3_strndup(s + cd_start, value_end - cd_start);
            if (!value) {
                free(pname);
                tp_err(err, err_size, "out of memory");
                return -1;
            }
        } else {
            const size_t pc = find_lit(s, end, value_start, "</param>");
            if (pc != (size_t) -1) {
                value_end = pc;
                next_pos = pc + 8;
            } else {
                size_t np = 0;
                if (find_tag(s, end, value_start, "param", &np)) {
                    value_end = np;
                    next_pos = np;
                } else {
                    value_end = end;
                    next_pos = end;
                }
            }
            value = j3_strndup(s + value_start, value_end - value_start);
            if (!value) {
                free(pname);
                tp_err(err, err_size, "out of memory");
                return -1;
            }
            j3_trim(value);
        }

        if (call_add_arg(call, pname, value) != 0) {
            tp_err(err, err_size, "out of memory");
            return -1;
        }
        if (next_pos <= pos) {
            next_pos = after;
        }
        pos = next_pos;
    }
    return 0;
}

static void strip_literal(j3_buf_t * b, const char * lit) {
    if (!b->data) {
        return;
    }
    const size_t nl = strlen(lit);
    size_t w = 0;
    for (size_t r = 0; r < b->len;) {
        if (r + nl <= b->len && memcmp(b->data + r, lit, nl) == 0) {
            r += nl;
            continue;
        }
        b->data[w++] = b->data[r++];
    }
    b->len = w;
    b->data[w] = '\0';
}

/* Parse all <function ...> blocks in s[0..len). If content_out is non-NULL,
 * the text outside call blocks (with <tool_call> wrappers removed) is appended. */
static int parse_region(const char * s, size_t len, j3_buf_t * content_out,
                        jerry_tool_call_t ** out_calls, size_t * out_n_calls,
                        char * err, size_t err_size) {
    jerry_tool_call_t * calls = NULL;
    size_t n_calls = 0;
    size_t cap_calls = 0;
    size_t pos = 0;
    size_t last = 0;

    for (;;) {
        size_t fp = 0;
        if (!find_tag(s, len, pos, "function", &fp)) {
            break;
        }
        if (content_out && fp > last) {
            if (j3_buf_append(content_out, s + last, fp - last) != 0) {
                tp_err(err, err_size, "out of memory");
                goto fail;
            }
        }
        size_t cstart = 0, after = 0;
        char * fname = NULL;
        const int rc = parse_open_tag(s, len, fp, "function", &cstart, &after, &fname);
        if (rc == -2) {
            tp_err(err, err_size, "malformed <function> tag");
            free(fname);
            goto fail;
        }
        if (rc == -1) {
            pos = fp + 9;
            continue;
        }
        if (!fname) {
            tp_err(err, err_size, "<function> tag is missing name=\"...\"");
            goto fail;
        }
        const size_t region_start = after;

        size_t next_fp = 0;
        const int has_next = find_tag(s, len, region_start, "function", &next_fp);
        const size_t close_pos = find_lit(s, len, region_start, "</function>");
        size_t block_end = len;
        size_t after_block = len;
        if (close_pos != (size_t) -1 && (!has_next || close_pos < next_fp)) {
            block_end = close_pos;
            after_block = close_pos + 11; /* strlen("</function>") */
        } else if (has_next) {
            block_end = next_fp;
            after_block = next_fp;
        }

        jerry_tool_call_t call;
        memset(&call, 0, sizeof(call));
        call.name = fname;
        fname = NULL;
        if (parse_params(s, region_start, block_end, &call, err, err_size) != 0) {
            jerry_tool_call_free(&call);
            goto fail;
        }
        if (n_calls == cap_calls) {
            const size_t ncap = cap_calls ? cap_calls * 2 : 4;
            jerry_tool_call_t * nc = (jerry_tool_call_t *) realloc(calls, ncap * sizeof(*nc));
            if (!nc) {
                jerry_tool_call_free(&call);
                tp_err(err, err_size, "out of memory");
                goto fail;
            }
            calls = nc;
            cap_calls = ncap;
        }
        calls[n_calls++] = call;
        pos = after_block;
        last = after_block;
    }

    if (content_out) {
        if (len > last && j3_buf_append(content_out, s + last, len - last) != 0) {
            tp_err(err, err_size, "out of memory");
            goto fail;
        }
        strip_literal(content_out, "<tool_call>");
        strip_literal(content_out, "</tool_call>");
        if (!content_out->data) {
            if (j3_buf_append(content_out, "", 0) != 0) {
                tp_err(err, err_size, "out of memory");
                goto fail;
            }
        }
        j3_trim(content_out->data);
        content_out->len = strlen(content_out->data);
    }

    if (out_calls) {
        *out_calls = calls;
    } else {
        jerry_tool_calls_free(calls, n_calls);
    }
    if (out_n_calls) {
        *out_n_calls = n_calls;
    }
    return 0;

fail:
    jerry_tool_calls_free(calls, n_calls);
    return -1;
}

int jerry_toolparse_split(const char * text,
                          char ** out_reasoning, char ** out_content,
                          jerry_tool_call_t ** out_calls, size_t * out_n_calls,
                          char * err, size_t err_size) {
    if (out_reasoning) *out_reasoning = NULL;
    if (out_content) *out_content = NULL;
    if (out_calls) *out_calls = NULL;
    if (out_n_calls) *out_n_calls = 0;
    if (err && err_size) err[0] = '\0';
    if (!text) {
        text = "";
    }
    const size_t len = strlen(text);

    size_t cstart = 0;
    char * reasoning = NULL;
    const size_t tstart = find_lit(text, len, 0, "<think>");
    if (tstart != (size_t) -1) {
        const size_t r0 = tstart + 7;
        const size_t tend = find_lit(text, len, r0, "</think>");
        if (tend != (size_t) -1) {
            reasoning = j3_strndup(text + r0, tend - r0);
            cstart = tend + 8;
        } else {
            reasoning = j3_strndup(text + r0, len - r0);
            cstart = len;
        }
    } else {
        const size_t tend = find_lit(text, len, 0, "</think>");
        if (tend != (size_t) -1) {
            reasoning = j3_strndup(text, tend);
            cstart = tend + 8;
        }
    }
    if (reasoning) {
        j3_trim(reasoning);
        if (!reasoning[0]) {
            free(reasoning);
            reasoning = NULL;
        }
    }

    j3_buf_t content;
    j3_buf_init(&content);
    jerry_tool_call_t * calls = NULL;
    size_t n_calls = 0;
    if (parse_region(text + cstart, len - cstart, out_content ? &content : NULL,
                     &calls, &n_calls, err, err_size) != 0) {
        free(reasoning);
        j3_buf_free(&content);
        return -1;
    }

    if (out_reasoning) {
        *out_reasoning = reasoning;
    } else {
        free(reasoning);
    }
    if (out_content) {
        if (!content.data) {
            content.data = j3_strdup("");
            content.len = 0;
        }
        *out_content = content.data;
    } else {
        j3_buf_free(&content);
    }
    if (out_calls) {
        *out_calls = calls;
    } else {
        jerry_tool_calls_free(calls, n_calls);
    }
    if (out_n_calls) {
        *out_n_calls = n_calls;
    }
    return 0;
}

int jerry_toolparse_parse(const char * text,
                          jerry_tool_call_t ** out_calls, size_t * out_n_calls,
                          char * err, size_t err_size) {
    char * reasoning = NULL;
    char * content = NULL;
    const int rc = jerry_toolparse_split(text, &reasoning, &content, out_calls, out_n_calls,
                                         err, err_size);
    free(reasoning);
    free(content);
    return rc;
}

char * jerry_toolparse_unwrap_value(const char * value, bool trim_if_plain) {
    if (!value) {
        value = "";
    }
    size_t start = 0;
    size_t end = strlen(value);
    while (start < end && is_ws_c(value[start])) {
        start++;
    }
    while (end > start && is_ws_c(value[end - 1])) {
        end--;
    }
    static const char open[] = "<![CDATA[";
    static const char close[] = "]]>";
    const size_t open_len = sizeof(open) - 1;
    const size_t close_len = sizeof(close) - 1;
    if (end - start >= open_len && memcmp(value + start, open, open_len) == 0) {
        const size_t inner_start = start + open_len;
        size_t inner_end = end;
        if (end - inner_start >= close_len &&
            memcmp(value + end - close_len, close, close_len) == 0) {
            inner_end = end - close_len;
        }
        /* Unterminated wrapper: keep everything after the opener, as
         * parse_params does when no ]]> is found. Inner text is exact. */
        return j3_strndup(value + inner_start, inner_end - inner_start);
    }
    if (!trim_if_plain) {
        return j3_strdup(value);
    }
    return j3_strndup(value + start, end - start);
}
