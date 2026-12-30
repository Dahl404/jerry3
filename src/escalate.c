/* Jerry-3 — CLS escalation exact-excerpt helpers (W29).
 *
 * See src/escalate.h for the contract. Pure text/file helpers (no model, no
 * memory_t): the agent calls them on needs_exact to re-read the exact source
 * of an evicted symbol and inject a bounded excerpt. */
#include "escalate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* First occurrence of sym[0..sl) inside text[0..len) (len-bounded; text need
 * not be NUL-terminated at len). */
static const char *escalate_find(const char *text, size_t len,
                                 const char *sym, size_t sl) {
    if (!sym || sl == 0 || sl > len) {
        return NULL;
    }
    for (size_t i = 0; i + sl <= len; ++i) {
        if (text[i] == sym[0] && memcmp(text + i, sym, sl) == 0) {
            return text + i;
        }
    }
    return NULL;
}

int escalate_extract_excerpt(const char *text, size_t len,
                             const char *const *symbols, size_t num_symbols,
                             char *out, size_t out_cap,
                             char *out_sym, size_t out_sym_cap) {
    if (out_sym && out_sym_cap) {
        out_sym[0] = '\0';
    }
    if (!text || len == 0 || !symbols || num_symbols == 0 || !out || out_cap < 2) {
        return -1;
    }
    size_t cap = out_cap - 1u;
    if (cap > ESCALATE_EXCERPT_MAX) {
        cap = ESCALATE_EXCERPT_MAX;
    }

    const char *hit = NULL;
    const char *hit_sym = NULL;
    size_t hit_len = 0;
    const size_t n_syms = num_symbols < ESCALATE_MAX_SYMBOLS ? num_symbols
                                                             : ESCALATE_MAX_SYMBOLS;
    for (size_t s = 0; s < n_syms; ++s) {
        const char *sym = symbols[s];
        if (!sym || !*sym) {
            continue;
        }
        const size_t sl = strlen(sym);
        const char *p = escalate_find(text, len, sym, sl);
        if (p) {
            hit = p;
            hit_sym = sym;
            hit_len = sl;
            break;
        }
    }
    if (!hit) {
        return -1;
    }

    const size_t pos = (size_t)(hit - text);
    /* Containing line (line_start..line_end, trailing newline included if any). */
    size_t line_start = pos;
    while (line_start > 0 && text[line_start - 1u] != '\n') {
        --line_start;
    }
    size_t line_end = pos + hit_len;
    while (line_end < len && text[line_end] != '\n') {
        ++line_end;
    }
    if (line_end < len) {
        ++line_end;
    }

    /* Context before: up to ESCALATE_CONTEXT_CHARS, snapped to a line start. */
    size_t start = line_start > ESCALATE_CONTEXT_CHARS ? line_start - ESCALATE_CONTEXT_CHARS : 0;
    if (start > 0) {
        const char *nl = (const char *)memchr(text + start, '\n', line_start - start);
        if (nl) {
            start = (size_t)(nl - text) + 1u;
        } else {
            start = line_start;
        }
    }
    /* Context after: up to ESCALATE_CONTEXT_CHARS, trimmed back to a line end. */
    size_t end = line_end + ESCALATE_CONTEXT_CHARS;
    if (end > len) {
        end = len;
    }
    if (end < len) {
        size_t e = end;
        while (e > line_end && text[e - 1u] != '\n') {
            --e;
        }
        if (e > line_end) {
            end = e;
        }
    }

    /* Enforce the cap: keep the containing line, trim/split the context around
     * it; if the line alone exceeds the cap, center a window on the symbol. */
    if (end - start > cap) {
        const size_t line_len = line_end - line_start;
        if (line_len >= cap) {
            const size_t before = hit_len < cap ? (cap - hit_len) / 2u : 0u;
            start = pos > before ? pos - before : 0;
            end = start + cap;
            if (end > len) {
                end = len;
                start = end > cap ? end - cap : 0;
            }
        } else {
            const size_t budget = cap - line_len;
            const size_t avail_before = line_start - start;
            const size_t avail_after = end - line_end;
            size_t before = budget / 2u;
            if (before > avail_before) {
                before = avail_before;
            }
            size_t after = budget - before;
            if (after > avail_after) {
                after = avail_after;
                before = budget - after;
                if (before > avail_before) {
                    before = avail_before;
                }
            }
            start = line_start - before;
            end = line_end + after;
        }
    }

    size_t n = end > start ? end - start : 0;
    if (n == 0 || n > cap) {
        return -1;
    }
    memcpy(out, text + start, n);
    while (n > 0 && (out[n - 1u] == '\n' || out[n - 1u] == '\r' || out[n - 1u] == ' ')) {
        --n;
    }
    out[n] = '\0';
    if (out_sym && out_sym_cap) {
        snprintf(out_sym, out_sym_cap, "%s", hit_sym);
    }
    return (int)n;
}

int escalate_extract_from_file(const char *path,
                               const char *const *symbols, size_t num_symbols,
                               size_t max_bytes,
                               char *out, size_t out_cap,
                               char *out_sym, size_t out_sym_cap) {
    if (out_sym && out_sym_cap) {
        out_sym[0] = '\0';
    }
    if (!path || !*path || !out || out_cap == 0) {
        return -1;
    }
    if (max_bytes == 0 || max_bytes > ESCALATE_FILE_MAX_BYTES) {
        max_bytes = ESCALATE_FILE_MAX_BYTES;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        return -1;
    }
    char *buf = (char *)malloc(max_bytes + 1u);
    if (!buf) {
        fclose(f);
        return -1;
    }
    const size_t n = fread(buf, 1, max_bytes, f);
    fclose(f);
    if (n == 0) {
        free(buf);
        return -1;
    }
    buf[n] = '\0';
    const int rc = escalate_extract_excerpt(buf, n, symbols, num_symbols,
                                            out, out_cap, out_sym, out_sym_cap);
    free(buf);
    return rc;
}
