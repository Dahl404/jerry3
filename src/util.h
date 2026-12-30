/* Jerry-3 — small shared C helpers (growable strings + strdup). */
#ifndef JERRY3_UTIL_H
#define JERRY3_UTIL_H

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>

typedef struct {
    char * data;
    size_t len;
    size_t cap;
} j3_buf_t;

void j3_buf_init(j3_buf_t * b);
void j3_buf_free(j3_buf_t * b);
int  j3_buf_append(j3_buf_t * b, const char * data, size_t len);
int  j3_buf_append_str(j3_buf_t * b, const char * s);
int  j3_buf_appendf(j3_buf_t * b, const char * fmt, ...);
int  j3_buf_append_char(j3_buf_t * b, char c);

char * j3_strdup(const char * s);
char * j3_strndup(const char * s, size_t n);

/* Strip leading/trailing ASCII whitespace in place; returns s. */
char * j3_trim(char * s);

/* Directory containing the running executable (no trailing slash); false on failure. */
bool j3_exe_dir(char * out, size_t out_size);

/* Resolve an asset directory (W16): explicit override > $env_var > <exe_dir>/assets/<subdir>
 * > ./assets/<subdir>. The override and env value are used verbatim (no existence check);
 * the exe/cwd fallbacks pick the first that is a directory. Returns 0 when a directory
 * exists, -1 otherwise (out still receives the primary default path). */
int j3_assets_dir_resolve(const char * override, const char * env_var, const char * subdir,
                          char * out, size_t out_size);

#endif /* JERRY3_UTIL_H */
