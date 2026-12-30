/* Jerry-3 — CLS escalation exact-excerpt helpers (W29).
 *
 * When memory_query() reports needs_exact (the queried symbol was evicted or
 * memory capacity was exceeded), the agent must not answer from partial
 * memory: it re-reads the exact source and injects a bounded excerpt into the
 * prompt (docs/ARCHITECTURE.md). These
 * helpers are model-free and operate on plain text buffers: locate a target
 * symbol and cut a bounded excerpt around it. */
#ifndef JERRY3_ESCALATE_H
#define JERRY3_ESCALATE_H

#include <stddef.h>

#define ESCALATE_MAX_SYMBOLS 16u
#define ESCALATE_SYMBOL_MAX 128u
#define ESCALATE_EXCERPT_MAX 1024u              /* hard cap on excerpt bytes      */
#define ESCALATE_CONTEXT_CHARS 300u             /* context chars around the line  */
#define ESCALATE_FILE_MAX_BYTES (512u * 1024u)  /* per-file re-read bound         */

/* Extract a bounded exact excerpt around the first occurrence of any target
 * symbol (symbols are tried in priority order; the first one present in the
 * text wins). The excerpt is the containing line plus up to
 * ESCALATE_CONTEXT_CHARS of context before it (snapped forward to the next
 * line start) and after it (trimmed back to a line end), capped at
 * min(out_cap - 1, ESCALATE_EXCERPT_MAX) bytes. A containing line longer than
 * the cap yields a window centered on the symbol. out is NUL-terminated;
 * out_sym (optional) receives the matched symbol.
 * Returns the excerpt length (>= 0) or -1 when no target symbol is found or
 * the output buffer is too small (< 2 bytes). */
int escalate_extract_excerpt(const char *text, size_t len,
                             const char *const *symbols, size_t num_symbols,
                             char *out, size_t out_cap,
                             char *out_sym, size_t out_sym_cap);

/* Re-open path from disk, read at most max_bytes (0 -> ESCALATE_FILE_MAX_BYTES)
 * and extract an excerpt with escalate_extract_excerpt(). Returns the excerpt
 * length (>= 0), or -1 when the file cannot be opened/read or the prefix read
 * contains no target symbol. */
int escalate_extract_from_file(const char *path,
                               const char *const *symbols, size_t num_symbols,
                               size_t max_bytes,
                               char *out, size_t out_cap,
                               char *out_sym, size_t out_sym_cap);

#endif /* JERRY3_ESCALATE_H */
