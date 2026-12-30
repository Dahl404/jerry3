#include "tools.h"
#include "json_util.h"
#include "toolparse.h"
#include "util.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define TOOL_OUTPUT_CAP 32768
#define BASH_DEFAULT_TIMEOUT_S 10
#define BASH_MAX_TIMEOUT_S 120
#define TODO_MAX_ITEMS 64
#define EDIT_MAX_FILE_BYTES (4u * 1024u * 1024u)

static char g_ws[PATH_MAX];
static char g_ws_real[PATH_MAX];
static bool g_ws_ready = false;
/* Esc = stop everything: set from the UI thread, polled by a running bash
 * call. Always cleared before the next turn's tools run. */
static atomic_bool g_cancel_requested;

void jerry_tools_request_cancel(void) {
    atomic_store(&g_cancel_requested, true);
}
void jerry_tools_clear_cancel(void) {
    atomic_store(&g_cancel_requested, false);
}
bool jerry_tools_cancel_requested(void) {
    return atomic_load(&g_cancel_requested);
}

void jerry_tools_set_workspace(const char * dir) {
    g_ws_ready = false;
    if (!dir || !*dir) {
        return;
    }
    snprintf(g_ws, sizeof(g_ws), "%s", dir);
    if (realpath(g_ws, g_ws_real)) {
        g_ws_ready = true;
    }
}

static int ensure_workspace(void) {
    if (g_ws_ready && g_ws_real[0]) {
        return 0;
    }
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof(cwd))) {
        return -1;
    }
    snprintf(g_ws, sizeof(g_ws), "%s", cwd);
    if (!realpath(g_ws, g_ws_real)) {
        snprintf(g_ws_real, sizeof(g_ws_real), "%s", cwd);
    }
    g_ws_ready = true;
    return 0;
}

static bool within_root(const char * root, const char * path) {
    const size_t rlen = strlen(root);
    if (rlen == 0) {
        return false;
    }
    if (strcmp(root, path) == 0) {
        return true;
    }
    if (rlen == 1 && root[0] == '/') {
        return path[0] == '/';
    }
    return strncmp(root, path, rlen) == 0 && path[rlen] == '/';
}

/* Lexically normalize a relative path; rejects escapes above the workspace. */
static int normalize_relative(const char * path, char * out, size_t out_size) {
    char norm[PATH_MAX];
    size_t nlen = 0;
    norm[0] = '\0';
    const char * p = path;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char * seg = p;
        while (*p && *p != '/') p++;
        const size_t sl = (size_t) (p - seg);
        if (sl == 1 && seg[0] == '.') {
            continue;
        }
        if (sl == 2 && seg[0] == '.' && seg[1] == '.') {
            if (nlen == 0) {
                return -1;
            }
            while (nlen > 0 && norm[nlen - 1] != '/') nlen--;
            if (nlen > 0) nlen--;
            norm[nlen] = '\0';
            continue;
        }
        if (nlen + 1 + sl >= sizeof(norm)) {
            return -1;
        }
        if (nlen > 0) {
            norm[nlen++] = '/';
        }
        memcpy(norm + nlen, seg, sl);
        nlen += sl;
        norm[nlen] = '\0';
    }
    if (nlen == 0) {
        snprintf(out, out_size, ".");
    } else {
        snprintf(out, out_size, "%s", norm);
    }
    return 0;
}

/* Resolve a tool path. Relative paths are confined to the workspace (symlink
 * escapes rejected); absolute paths are taken as-is (documented escape hatch). */
static int resolve_path(const char * path, bool is_write, char ** out,
                        char * err, size_t err_size) {
    *out = NULL;
    if (ensure_workspace() != 0) {
        snprintf(err, err_size, "cannot determine working directory: %s", strerror(errno));
        return -1;
    }
    if (!path || !*path) {
        snprintf(err, err_size, "missing path");
        return -1;
    }
    if (path[0] == '/') {
        *out = j3_strdup(path);
        if (!*out) {
            snprintf(err, err_size, "out of memory");
            return -1;
        }
        return 0;
    }
    if (path[0] == '~') {
        snprintf(err, err_size, "tilde paths are not expanded; use a relative or absolute path");
        return -1;
    }
    char norm[PATH_MAX];
    if (normalize_relative(path, norm, sizeof(norm)) != 0) {
        snprintf(err, err_size, "path '%s' escapes the working directory", path);
        return -1;
    }

    char full[PATH_MAX * 2];
    if (strcmp(norm, ".") == 0) {
        snprintf(full, sizeof(full), "%s", g_ws_real);
    } else {
        snprintf(full, sizeof(full), "%s/%s", g_ws_real, norm);
    }

    if (is_write) {
        if (strcmp(norm, ".") == 0) {
            snprintf(err, err_size, "path is a directory");
            return -1;
        }
        struct stat st;
        if (lstat(full, &st) == 0) {
            if (S_ISLNK(st.st_mode)) {
                snprintf(err, err_size, "refusing to write through symlink '%s'", path);
                return -1;
            }
            char resolved[PATH_MAX];
            if (!realpath(full, resolved)) {
                snprintf(err, err_size, "cannot resolve '%s': %s", path, strerror(errno));
                return -1;
            }
            if (!within_root(g_ws_real, resolved)) {
                snprintf(err, err_size, "path '%s' escapes the working directory", path);
                return -1;
            }
            *out = j3_strdup(resolved);
            if (!*out) {
                snprintf(err, err_size, "out of memory");
                return -1;
            }
            return 0;
        }
        /* Target does not exist yet: validate existing parent directory. */
        char dirnorm[PATH_MAX];
        char base[PATH_MAX];
        snprintf(dirnorm, sizeof(dirnorm), "%s", norm);
        char * slash = strrchr(dirnorm, '/');
        if (slash) {
            *slash = '\0';
            snprintf(base, sizeof(base), "%s", slash + 1);
        } else {
            snprintf(base, sizeof(base), "%s", dirnorm);
            dirnorm[0] = '.';
            dirnorm[1] = '\0';
        }
        char parent[PATH_MAX * 2];
        if (strcmp(dirnorm, ".") == 0) {
            snprintf(parent, sizeof(parent), "%s", g_ws_real);
        } else {
            snprintf(parent, sizeof(parent), "%s/%s", g_ws_real, dirnorm);
        }
        char pres[PATH_MAX];
        if (!realpath(parent, pres)) {
            snprintf(err, err_size, "parent directory for '%s' does not exist", path);
            return -1;
        }
        if (!within_root(g_ws_real, pres)) {
            snprintf(err, err_size, "path '%s' escapes the working directory", path);
            return -1;
        }
        char full2[PATH_MAX * 2];
        snprintf(full2, sizeof(full2), "%s/%s", pres, base);
        *out = j3_strdup(full2);
        if (!*out) {
            snprintf(err, err_size, "out of memory");
            return -1;
        }
        return 0;
    }

    char resolved[PATH_MAX];
    if (realpath(full, resolved)) {
        if (!within_root(g_ws_real, resolved)) {
            snprintf(err, err_size, "path '%s' escapes the working directory", path);
            return -1;
        }
        *out = j3_strdup(resolved);
        if (!*out) {
            snprintf(err, err_size, "out of memory");
            return -1;
        }
        return 0;
    }
    /* Nonexistent target: validate parent so error reporting stays sandboxed. */
    char dirnorm[PATH_MAX];
    snprintf(dirnorm, sizeof(dirnorm), "%s", norm);
    char * slash = strrchr(dirnorm, '/');
    if (slash) {
        *slash = '\0';
    } else {
        dirnorm[0] = '.';
        dirnorm[1] = '\0';
    }
    char parent[PATH_MAX * 2];
    if (strcmp(dirnorm, ".") == 0) {
        snprintf(parent, sizeof(parent), "%s", g_ws_real);
    } else {
        snprintf(parent, sizeof(parent), "%s/%s", g_ws_real, dirnorm);
    }
    char pres[PATH_MAX];
    if (realpath(parent, pres) && !within_root(g_ws_real, pres)) {
        snprintf(err, err_size, "path '%s' escapes the working directory", path);
        return -1;
    }
    *out = j3_strdup(full);
    if (!*out) {
        snprintf(err, err_size, "out of memory");
        return -1;
    }
    return 0;
}

static char * err_result(bool * is_error, const char * fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (is_error) {
        *is_error = true;
    }
    j3_buf_t b;
    j3_buf_init(&b);
    j3_buf_append_str(&b, "ERROR: ");
    j3_buf_append_str(&b, buf);
    return b.data ? b.data : j3_strdup("ERROR:");
}

/* --------------------------- read --------------------------- */

static char * tool_read(const jerry_tool_call_t * call, void * ud, bool * is_error) {
    (void) ud;
    const char * path = jerry_tool_call_arg(call, "path");
    if (!path || !*path) {
        return err_result(is_error, "read: missing path");
    }
    long start_line = 1;
    long max_lines = 200;
    const char * sl = jerry_tool_call_arg(call, "start_line");
    if (sl && *sl) start_line = strtol(sl, NULL, 10);
    const char * ml = jerry_tool_call_arg(call, "max_lines");
    if (ml && *ml) max_lines = strtol(ml, NULL, 10);
    if (start_line < 1) start_line = 1;
    if (max_lines < 1) max_lines = 1;
    if (max_lines > 2000) max_lines = 2000;

    char err[512];
    char * resolved = NULL;
    if (resolve_path(path, false, &resolved, err, sizeof(err)) != 0) {
        return err_result(is_error, "read: %s", err);
    }
    FILE * f = fopen(resolved, "r");
    free(resolved);
    if (!f) {
        return err_result(is_error, "read: cannot open '%s': %s", path, strerror(errno));
    }
    j3_buf_t out;
    j3_buf_init(&out);
    char * line = NULL;
    size_t cap = 0;
    ssize_t nread;
    long lineno = 0;
    long taken = 0;
    bool truncated = false;
    while ((nread = getline(&line, &cap, f)) != -1) {
        lineno++;
        if (lineno < start_line) {
            continue;
        }
        if (taken >= max_lines) {
            truncated = true;
            break;
        }
        if (out.len + (size_t) nread > TOOL_OUTPUT_CAP) {
            truncated = true;
            break;
        }
        j3_buf_append(&out, line, (size_t) nread);
        taken++;
    }
    free(line);
    fclose(f);
    if (truncated) {
        j3_buf_append_str(&out, "\n...[read truncated]\n");
    }
    if (!out.data) {
        return j3_strdup("");
    }
    return out.data;
}

/* --------------------------- write --------------------------- */

static char * tool_write(const jerry_tool_call_t * call, void * ud, bool * is_error) {
    (void) ud;
    const char * path = jerry_tool_call_arg(call, "path");
    if (!path || !*path) {
        return err_result(is_error, "write: missing path");
    }
    const char * content = jerry_tool_call_arg(call, "content");
    if (!content) {
        return err_result(is_error, "write: missing content");
    }
    char err[512];
    char * resolved = NULL;
    if (resolve_path(path, true, &resolved, err, sizeof(err)) != 0) {
        return err_result(is_error, "write: %s", err);
    }
    int flags = O_WRONLY | O_CREAT | O_TRUNC;
    if (path[0] != '/') {
        flags |= O_NOFOLLOW;
    }
    const int fd = open(resolved, flags, 0644);
    free(resolved);
    if (fd < 0) {
        return err_result(is_error, "write: cannot open '%s': %s", path, strerror(errno));
    }
    const size_t len = strlen(content);
    size_t written = 0;
    while (written < len) {
        const ssize_t w = write(fd, content + written, len - written);
        if (w < 0) {
            if (errno == EINTR) continue;
            const int e = errno;
            close(fd);
            return err_result(is_error, "write: '%s': %s", path, strerror(e));
        }
        written += (size_t) w;
    }
    if (close(fd) != 0) {
        return err_result(is_error, "write: close '%s': %s", path, strerror(errno));
    }
    j3_buf_t out;
    j3_buf_init(&out);
    j3_buf_appendf(&out, "wrote %zu bytes to %s", len, path);
    return out.data ? out.data : j3_strdup("");
}

/* --------------------------- edit --------------------------- */

/* First occurrence of needle in hay (bytes, hay_len bytes), or NULL. */
static const char * find_bytes(const char * hay, size_t hay_len,
                               const char * needle, size_t needle_len) {
    if (!hay || !needle || needle_len == 0 || hay_len < needle_len) {
        return NULL;
    }
    const size_t last = hay_len - needle_len;
    for (size_t i = 0; i <= last; i++) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, needle_len) == 0) {
            return hay + i;
        }
    }
    return NULL;
}

/* Write `data` (len bytes) to `resolved` in place, truncating. Shared by edit. */
static int write_all_file(const char * resolved, const char * data, size_t len,
                          char * err, size_t err_size) {
    const int fd = open(resolved, O_WRONLY | O_TRUNC);
    if (fd < 0) {
        snprintf(err, err_size, "cannot open: %s", strerror(errno));
        return -1;
    }
    size_t written = 0;
    while (written < len) {
        const ssize_t w = write(fd, data + written, len - written);
        if (w < 0) {
            if (errno == EINTR) continue;
            snprintf(err, err_size, "write failed: %s", strerror(errno));
            close(fd);
            return -1;
        }
        written += (size_t) w;
    }
    if (close(fd) != 0) {
        snprintf(err, err_size, "close failed: %s", strerror(errno));
        return -1;
    }
    return 0;
}

/* Read a whole file into a malloc'd NUL-terminated buffer (bounded). */
static char * read_whole_file(const char * resolved, size_t * out_len,
                              char * err, size_t err_size) {
    struct stat st;
    if (stat(resolved, &st) != 0) {
        snprintf(err, err_size, "%s", strerror(errno));
        return NULL;
    }
    if (!S_ISREG(st.st_mode)) {
        snprintf(err, err_size, "not a regular file");
        return NULL;
    }
    FILE * f = fopen(resolved, "rb");
    if (!f) {
        snprintf(err, err_size, "%s", strerror(errno));
        return NULL;
    }
    size_t cap = st.st_size > 0 ? (size_t) st.st_size + 1 : 1024;
    char * buf = (char *) malloc(cap);
    if (!buf) {
        fclose(f);
        snprintf(err, err_size, "out of memory");
        return NULL;
    }
    size_t len = 0;
    for (;;) {
        if (len + 1 >= cap) {
            if (cap > EDIT_MAX_FILE_BYTES) {
                snprintf(err, err_size, "file too large (max %u bytes)",
                         (unsigned) EDIT_MAX_FILE_BYTES);
                free(buf);
                fclose(f);
                return NULL;
            }
            const size_t ncap = cap * 2;
            char * nb = (char *) realloc(buf, ncap);
            if (!nb) {
                snprintf(err, err_size, "out of memory");
                free(buf);
                fclose(f);
                return NULL;
            }
            buf = nb;
            cap = ncap;
        }
        const size_t got = fread(buf + len, 1, cap - len - 1, f);
        if (got == 0) {
            if (ferror(f)) {
                snprintf(err, err_size, "read failed: %s", strerror(errno));
                free(buf);
                fclose(f);
                return NULL;
            }
            break;
        }
        len += got;
        if (len > EDIT_MAX_FILE_BYTES) {
            snprintf(err, err_size, "file too large (max %u bytes)",
                     (unsigned) EDIT_MAX_FILE_BYTES);
            free(buf);
            fclose(f);
            return NULL;
        }
    }
    fclose(f);
    buf[len] = 0;
    if (out_len) *out_len = len;
    return buf;
}

/* Count non-overlapping occurrences of needle in haystack. */
static size_t count_occurrences(const char * hay, size_t hay_len,
                                const char * needle, size_t needle_len) {
    size_t n = 0;
    if (needle_len == 0 || hay_len < needle_len) return 0;
    const char * p = hay;
    const char * end = hay + hay_len;
    while (p && (size_t) (end - p) >= needle_len) {
        const char * hit = find_bytes(p, (size_t) (end - p), needle, needle_len);
        if (!hit) break;
        n++;
        p = hit + needle_len;
    }
    return n;
}

typedef struct {
    size_t pos;
    size_t old_len;
    const char * new_text;
    size_t new_len;
} edit_span_t;

static int edit_span_cmp(const void * a, const void * b) {
    const edit_span_t * ea = (const edit_span_t *) a;
    const edit_span_t * eb = (const edit_span_t *) b;
    return (ea->pos > eb->pos) - (ea->pos < eb->pos);
}

/* Exact text replacement, pi-style: `edits` is a JSON array of
 * {oldText, newText}. Every oldText must match exactly once in the ORIGINAL
 * file and the matches must not overlap; all edits are applied together and
 * the file is written once. Any validation failure leaves the file untouched. */
static char * tool_edit(const jerry_tool_call_t * call, void * ud, bool * is_error) {
    (void) ud;
    const char * path = jerry_tool_call_arg(call, "path");
    if (!path || !*path) {
        return err_result(is_error, "edit: missing path");
    }
    const char * edits_s = jerry_tool_call_arg(call, "edits");
    if (!edits_s || !*edits_s) {
        return err_result(is_error, "edit: missing edits (JSON array of {oldText, newText})");
    }
    char perr[256];
    perr[0] = '\0';
    j3_json_val_t * arr = j3_json_parse(edits_s, perr, sizeof(perr));
    if (!arr) {
        return err_result(is_error, "edit: invalid edits JSON: %s", perr);
    }
    if (arr->kind != J3_JSON_ARRAY) {
        j3_json_free(arr);
        return err_result(is_error, "edit: edits must be a JSON array");
    }
    const size_t n_edits = j3_json_len(arr);
    if (n_edits == 0) {
        j3_json_free(arr);
        return err_result(is_error, "edit: edits is empty");
    }

    char err[512];
    err[0] = '\0';
    char * resolved = NULL;
    if (resolve_path(path, true, &resolved, err, sizeof(err)) != 0) {
        j3_json_free(arr);
        return err_result(is_error, "edit: %s", err);
    }
    size_t file_len = 0;
    char * file = read_whole_file(resolved, &file_len, err, sizeof(err));
    if (!file) {
        free(resolved);
        j3_json_free(arr);
        return err_result(is_error, "edit: cannot read '%s': %s", path, err);
    }

    edit_span_t * spans = (edit_span_t *) calloc(n_edits, sizeof(*spans));
    if (!spans) {
        free(file);
        free(resolved);
        j3_json_free(arr);
        return err_result(is_error, "edit: out of memory");
    }

    const char * fail = NULL;
    char fail_buf[256];
    fail_buf[0] = '\0';
    for (size_t i = 0; i < n_edits; i++) {
        const j3_json_val_t * item = j3_json_at(arr, i);
        if (!item || item->kind != J3_JSON_OBJECT) {
            snprintf(fail_buf, sizeof(fail_buf), "edit %zu is not an object", i);
            fail = fail_buf;
            break;
        }
        const char * old_text = j3_json_str(j3_json_obj_get(item, "oldText"));
        const char * new_text = j3_json_str(j3_json_obj_get(item, "newText"));
        if (!old_text || !*old_text) {
            snprintf(fail_buf, sizeof(fail_buf), "edit %zu: oldText must be a non-empty string", i);
            fail = fail_buf;
            break;
        }
        if (!new_text) {
            snprintf(fail_buf, sizeof(fail_buf), "edit %zu: missing newText", i);
            fail = fail_buf;
            break;
        }
        const size_t olen = strlen(old_text);
        const size_t hits = count_occurrences(file, file_len, old_text, olen);
        if (hits == 0) {
            snprintf(fail_buf, sizeof(fail_buf),
                     "edit %zu: oldText not found in %s", i, path);
            fail = fail_buf;
            break;
        }
        if (hits > 1) {
            snprintf(fail_buf, sizeof(fail_buf),
                     "edit %zu: oldText matched %zu times in %s (must be unique)",
                     i, hits, path);
            fail = fail_buf;
            break;
        }
        const char * hit = find_bytes(file, file_len, old_text, olen);
        spans[i].pos = (size_t) (hit - file);
        spans[i].old_len = olen;
        spans[i].new_text = new_text;   /* borrowed from arr (alive until written) */
        spans[i].new_len = strlen(new_text);
    }
    (void) fail;
    if (fail) {
        free(spans);
        free(file);
        free(resolved);
        j3_json_free(arr);
        return err_result(is_error, "edit: %s", fail_buf);
    }

    /* Non-overlap: after sorting by position, each edit must start at or after
     * the end of the previous one in the ORIGINAL file. */
    if (n_edits > 1) {
        qsort(spans, n_edits, sizeof(*spans), edit_span_cmp);
        for (size_t i = 1; i < n_edits; i++) {
            if (spans[i].pos < spans[i - 1].pos + spans[i - 1].old_len) {
                free(spans);
                free(file);
                free(resolved);
                j3_json_free(arr);
                return err_result(is_error,
                    "edit: edits overlap in %s (merge overlapping changes into one edit)", path);
            }
        }
    }

    j3_buf_t out;
    j3_buf_init(&out);
    size_t cursor = 0;
    for (size_t i = 0; i < n_edits; i++) {
        if (spans[i].pos > cursor &&
            j3_buf_append(&out, file + cursor, spans[i].pos - cursor) != 0) {
            j3_buf_free(&out);
            free(spans);
            free(file);
            free(resolved);
            j3_json_free(arr);
            return err_result(is_error, "edit: out of memory");
        }
        if (spans[i].new_len > 0 &&
            j3_buf_append(&out, spans[i].new_text, spans[i].new_len) != 0) {
            j3_buf_free(&out);
            free(spans);
            free(file);
            free(resolved);
            j3_json_free(arr);
            return err_result(is_error, "edit: out of memory");
        }
        cursor = spans[i].pos + spans[i].old_len;
    }
    if (cursor < file_len && j3_buf_append(&out, file + cursor, file_len - cursor) != 0) {
        j3_buf_free(&out);
        free(spans);
        free(file);
        free(resolved);
        j3_json_free(arr);
        return err_result(is_error, "edit: out of memory");
    }

    if (write_all_file(resolved, out.data ? out.data : "", out.len, err, sizeof(err)) != 0) {
        j3_buf_free(&out);
        free(spans);
        free(file);
        free(resolved);
        j3_json_free(arr);
        return err_result(is_error, "edit: '%s': %s", path, err);
    }

    j3_buf_free(&out);
    free(spans);
    free(file);
    free(resolved);
    j3_json_free(arr);

    j3_buf_t res;
    j3_buf_init(&res);
    j3_buf_appendf(&res, "Successfully replaced %zu block%s in %s",
                   n_edits, n_edits == 1 ? "" : "s", path);
    return res.data ? res.data : j3_strdup("");
}

/* --------------------------- bash --------------------------- */

static long long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static char * tool_bash(const jerry_tool_call_t * call, void * ud, bool * is_error) {
    (void) ud;
    const char * command = jerry_tool_call_arg(call, "command");
    if (!command || !*command) {
        return err_result(is_error, "bash: missing command");
    }
    long timeout_s = BASH_DEFAULT_TIMEOUT_S;
    const char * ts = jerry_tool_call_arg(call, "timeout");
    if (ts && *ts) {
        char * end = NULL;
        const long v = strtol(ts, &end, 10);
        if (end && end != ts) {
            timeout_s = v;
        }
    }
    if (timeout_s < 1) timeout_s = 1;
    if (timeout_s > BASH_MAX_TIMEOUT_S) timeout_s = BASH_MAX_TIMEOUT_S;

    if (ensure_workspace() != 0) {
        return err_result(is_error, "bash: cannot determine working directory");
    }

    int pfd[2];
    if (pipe(pfd) != 0) {
        return err_result(is_error, "bash: pipe failed: %s", strerror(errno));
    }
    const pid_t pid = fork();
    if (pid < 0) {
        close(pfd[0]);
        close(pfd[1]);
        return err_result(is_error, "bash: fork failed: %s", strerror(errno));
    }
    if (pid == 0) {
        setsid();
        const int devnull = open("/dev/null", O_RDONLY);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            close(devnull);
        }
        dup2(pfd[1], STDOUT_FILENO);
        dup2(pfd[1], STDERR_FILENO);
        close(pfd[0]);
        close(pfd[1]);
        if (chdir(g_ws_real) != 0) {
            _exit(126);
        }
        execlp("sh", "sh", "-c", command, (char *) NULL);
        _exit(127);
    }

    close(pfd[1]);
    const long long deadline = now_ms() + timeout_s * 1000;
    j3_buf_t out;
    j3_buf_init(&out);
    bool timed_out = false;
    bool cancelled = false;
    bool truncated = false;
    char chunk[4096];
    for (;;) {
        if (atomic_load(&g_cancel_requested)) {
            /* Esc = stop everything: do not wait out a long command. */
            cancelled = true;
            break;
        }
        const long long now = now_ms();
        if (now >= deadline) {
            timed_out = true;
            break;
        }
        const int wait_ms = (int) ((deadline - now) > 100 ? 100 : (deadline - now));
        struct pollfd p;
        p.fd = pfd[0];
        p.events = POLLIN;
        p.revents = 0;
        const int pr = poll(&p, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) {
            continue;
        }
        if (p.revents & (POLLIN | POLLHUP)) {
            const ssize_t r = read(pfd[0], chunk, sizeof(chunk));
            if (r <= 0) {
                break;
            }
            if (out.len < TOOL_OUTPUT_CAP) {
                size_t take = (size_t) r;
                if (out.len + take > TOOL_OUTPUT_CAP) {
                    take = TOOL_OUTPUT_CAP - out.len;
                    truncated = true;
                }
                j3_buf_append(&out, chunk, take);
            } else {
                truncated = true;
            }
        }
    }
    close(pfd[0]);

    int status = 0;
    bool reaped = false;
    if (timed_out || cancelled) {
        kill(-pid, SIGKILL);
        kill(pid, SIGKILL);
        waitpid(pid, &status, 0);
        reaped = true;
    } else {
        /* child should exit after closing stdout; wait with a short grace period */
        const long long grace_deadline = now_ms() + 500;
        for (;;) {
            const pid_t w = waitpid(pid, &status, WNOHANG);
            if (w == pid) {
                reaped = true;
                break;
            }
            if (w < 0) {
                reaped = true;
                break;
            }
            if (now_ms() >= grace_deadline) {
                timed_out = true;
                kill(-pid, SIGKILL);
                kill(pid, SIGKILL);
                waitpid(pid, &status, 0);
                reaped = true;
                break;
            }
            struct timespec nap = { 0, 10 * 1000 * 1000 };
            nanosleep(&nap, NULL);
        }
    }

    if (truncated) {
        j3_buf_append_str(&out, "\n...[bash output truncated]\n");
    }
    if (timed_out) {
        if (is_error) *is_error = true;
        j3_buf_appendf(&out, "\n[bash: timeout after %lds; killed]\n", timeout_s);
    } else if (cancelled) {
        if (is_error) *is_error = true;
        j3_buf_append_str(&out, "\n[bash: cancelled by user; killed]\n");
    } else if (reaped && WIFEXITED(status) && WEXITSTATUS(status) != 0) {
        if (is_error) *is_error = true;
        j3_buf_appendf(&out, "\n[bash: exit code %d]\n", WEXITSTATUS(status));
    } else if (reaped && WIFSIGNALED(status)) {
        if (is_error) *is_error = true;
        j3_buf_appendf(&out, "\n[bash: killed by signal %d]\n", WTERMSIG(status));
    }
    if (!out.data) {
        return j3_strdup("");
    }
    return out.data;
}

/* --------------------------- todo tools --------------------------- */
/* TodoWrite / TodoRead, in the de-facto standard shape:
 *   [{ "content": str,
 *      "status": "pending"|"in_progress"|"completed",
 *      "activeForm": str? }]
 * Every write replaces the whole list, so the list is always exactly what the
 * last call said; completing an item is just writing it back with
 * status "completed". `priority` (low|medium|high) is a local extension used
 * by the UI's todo board, and the legacy `completed` boolean is still accepted
 * when `status` is absent. */

typedef enum { TODO_PENDING = 0, TODO_IN_PROGRESS, TODO_COMPLETED } todo_status_t;

typedef struct {
    char * content;
    char * priority;
    char * active_form;
    todo_status_t status;
} todo_item_t;

static todo_item_t g_todos[TODO_MAX_ITEMS];
static size_t g_n_todos = 0;

static const char * todo_status_name(todo_status_t st) {
    switch (st) {
        case TODO_IN_PROGRESS: return "in_progress";
        case TODO_COMPLETED:   return "completed";
        default:               return "pending";
    }
}

/* "pending"|"in_progress"|"completed" -> status; -1 when unknown. */
static int todo_status_parse(const char * s) {
    if (!s || !*s) return -1;
    if (strcmp(s, "pending") == 0) return TODO_PENDING;
    if (strcmp(s, "in_progress") == 0) return TODO_IN_PROGRESS;
    if (strcmp(s, "completed") == 0) return TODO_COMPLETED;
    return -1;
}

static void todos_clear(void) {
    for (size_t i = 0; i < g_n_todos; ++i) {
        free(g_todos[i].content);
        free(g_todos[i].priority);
        free(g_todos[i].active_form);
    }
    g_n_todos = 0;
}

static void jbuf_json_string(j3_buf_t * b, const char * s) {
    j3_buf_append_char(b, '"');
    for (const char * p = s ? s : ""; *p; ++p) {
        const unsigned char c = (unsigned char) *p;
        switch (c) {
            case '"':  j3_buf_append_str(b, "\\\""); break;
            case '\\': j3_buf_append_str(b, "\\\\"); break;
            case '\n': j3_buf_append_str(b, "\\n"); break;
            case '\r': j3_buf_append_str(b, "\\r"); break;
            case '\t': j3_buf_append_str(b, "\\t"); break;
            default:
                if (c < 0x20) j3_buf_appendf(b, "\\u%04x", (unsigned) c);
                else j3_buf_append_char(b, (char) c);
                break;
        }
    }
    j3_buf_append_char(b, '"');
}

/* The current list as the standard JSON array (what todo_read returns). */
static char * todos_to_json(void) {
    j3_buf_t b;
    j3_buf_init(&b);
    j3_buf_append_char(&b, '[');
    for (size_t i = 0; i < g_n_todos; ++i) {
        if (i) j3_buf_append_char(&b, ',');
        j3_buf_append_str(&b, "{\"content\":");
        jbuf_json_string(&b, g_todos[i].content);
        j3_buf_append_str(&b, ",\"status\":");
        jbuf_json_string(&b, todo_status_name(g_todos[i].status));
        j3_buf_append_str(&b, ",\"priority\":");
        jbuf_json_string(&b, g_todos[i].priority ? g_todos[i].priority : "medium");
        if (g_todos[i].active_form && *g_todos[i].active_form) {
            j3_buf_append_str(&b, ",\"activeForm\":");
            jbuf_json_string(&b, g_todos[i].active_form);
        }
        j3_buf_append_char(&b, '}');
    }
    j3_buf_append_char(&b, ']');
    return b.data ? b.data : j3_strdup("[]");
}

static char * tool_todo_write(const jerry_tool_call_t * call, void * ud, bool * is_error) {
    (void) ud;
    const char * todos_s = jerry_tool_call_arg(call, "todos");
    if (!todos_s) {
        return err_result(is_error, "todo_write: missing todos (JSON array)");
    }
    char perr[256];
    perr[0] = '\0';
    j3_json_val_t * arr = j3_json_parse(todos_s, perr, sizeof(perr));
    if (!arr) {
        return err_result(is_error, "todo_write: invalid JSON: %s", perr);
    }
    if (arr->kind != J3_JSON_ARRAY) {
        j3_json_free(arr);
        return err_result(is_error, "todo_write: todos must be a JSON array");
    }
    const size_t n = j3_json_len(arr);
    if (n > TODO_MAX_ITEMS) {
        j3_json_free(arr);
        return err_result(is_error, "todo_write: too many todos (max %d)", TODO_MAX_ITEMS);
    }
    /* Validate all first so a bad entry leaves the previous list intact. */
    int n_active = 0;
    for (size_t i = 0; i < n; ++i) {
        const j3_json_val_t * item = j3_json_at(arr, i);
        if (!item || item->kind != J3_JSON_OBJECT) {
            j3_json_free(arr);
            return err_result(is_error, "todo_write: todo %zu is not an object", i);
        }
        const char * content = j3_json_str(j3_json_obj_get(item, "content"));
        if (!content || !*content) {
            j3_json_free(arr);
            return err_result(is_error, "todo_write: todo %zu has no content", i);
        }
        const char * st = j3_json_str(j3_json_obj_get(item, "status"));
        if (st && *st && todo_status_parse(st) < 0) {
            j3_json_free(arr);
            return err_result(is_error,
                "todo_write: todo %zu has status '%s' (expected pending|in_progress|completed)",
                i, st);
        }
        const int parsed = (st && *st) ? todo_status_parse(st)
                         : (j3_json_bool(j3_json_obj_get(item, "completed"), false)
                                ? TODO_COMPLETED : TODO_PENDING);
        if (parsed == TODO_IN_PROGRESS) n_active++;
    }
    if (n_active > 1) {
        j3_json_free(arr);
        return err_result(is_error,
            "todo_write: %d items are in_progress; keep at most one", n_active);
    }
    todos_clear();
    for (size_t i = 0; i < n; ++i) {
        const j3_json_val_t * item = j3_json_at(arr, i);
        const char * content = j3_json_str(j3_json_obj_get(item, "content"));
        const char * prio = j3_json_str(j3_json_obj_get(item, "priority"));
        const char * active = j3_json_str(j3_json_obj_get(item, "activeForm"));
        const char * st = j3_json_str(j3_json_obj_get(item, "status"));
        const int parsed = (st && *st) ? todo_status_parse(st)
                         : (j3_json_bool(j3_json_obj_get(item, "completed"), false)
                                ? TODO_COMPLETED : TODO_PENDING);
        g_todos[i].content = j3_strdup(content);
        g_todos[i].priority = j3_strdup((prio && *prio) ? prio : "medium");
        g_todos[i].active_form = j3_strdup((active && *active) ? active : "");
        g_todos[i].status = (todo_status_t) parsed;
        g_n_todos = i + 1;
    }
    j3_json_free(arr);

    j3_buf_t out;
    j3_buf_init(&out);
    j3_buf_appendf(&out, "todos updated: %zu item%s\n", g_n_todos, g_n_todos == 1 ? "" : "s");
    for (size_t i = 0; i < g_n_todos; ++i) {
        const char * mark = g_todos[i].status == TODO_COMPLETED ? "x"
                          : g_todos[i].status == TODO_IN_PROGRESS ? ">" : " ";
        j3_buf_appendf(&out, "%zu. [%s] %s (%s, priority: %s)\n", i + 1, mark,
                       g_todos[i].content, todo_status_name(g_todos[i].status),
                       g_todos[i].priority ? g_todos[i].priority : "medium");
    }
    return out.data ? out.data : j3_strdup("");
}

static char * tool_todo_read(const jerry_tool_call_t * call, void * ud, bool * is_error) {
    (void) ud; (void) is_error;
    (void) call;
    return todos_to_json();
}

/* --------------------------- schemas --------------------------- */

static const char READ_SCHEMA[] =
    "{\"type\":\"object\",\"properties\":{"
    "\"path\":{\"type\":\"string\",\"description\":\"File to read (required)\"},"
    "\"start_line\":{\"type\":\"integer\",\"description\":\"1-based first line (default 1)\"},"
    "\"max_lines\":{\"type\":\"integer\",\"description\":\"Maximum lines to return (default 200)\"}"
    "},\"required\":[\"path\"]}";

static const char WRITE_SCHEMA[] =
    "{\"type\":\"object\",\"properties\":{"
    "\"path\":{\"type\":\"string\",\"description\":\"File to write (required)\"},"
    "\"content\":{\"type\":\"string\",\"description\":\"Full file content\"}"
    "},\"required\":[\"path\",\"content\"]}";

static const char EDIT_SCHEMA[] =
    "{\"type\":\"object\",\"properties\":{"
    "\"path\":{\"type\":\"string\",\"description\":\"File to edit (required)\"},"
    "\"edits\":{\"type\":\"array\",\"description\":\"Exact text replacements applied together; every oldText must match a unique, non-overlapping region of the original file\",\"items\":{\"type\":\"object\",\"properties\":{"
    "\"oldText\":{\"type\":\"string\",\"description\":\"Exact text to replace (must be unique in the file)\"},"
    "\"newText\":{\"type\":\"string\",\"description\":\"Replacement text\"}"
    "},\"required\":[\"oldText\",\"newText\"]}}"
    "},\"required\":[\"path\",\"edits\"]}";

static const char BASH_SCHEMA[] =
    "{\"type\":\"object\",\"properties\":{"
    "\"command\":{\"type\":\"string\",\"description\":\"Shell command to run in the working directory (required)\"},"
    "\"timeout\":{\"type\":\"integer\",\"description\":\"Timeout in seconds, default 10, max 120\"}"
    "},\"required\":[\"command\"]}";

static const char TODO_SCHEMA[] =
    "{\"type\":\"object\",\"properties\":{"
    "\"todos\":{\"type\":\"array\",\"description\":\"The complete todo list; replaces the previous one\",\"items\":{\"type\":\"object\",\"properties\":{"
    "\"content\":{\"type\":\"string\",\"minLength\":1,\"description\":\"Task description\"},"
    "\"status\":{\"type\":\"string\",\"enum\":[\"pending\",\"in_progress\",\"completed\"],\"description\":\"Current status of the task\"},"
    "\"activeForm\":{\"type\":\"string\",\"description\":\"Present-continuous label shown while the task is in progress, e.g. 'Running tests'\"},"
    "\"priority\":{\"type\":\"string\",\"enum\":[\"low\",\"medium\",\"high\"]}"
    "},\"required\":[\"content\",\"status\"]}}"
    "},\"required\":[\"todos\"]}";

static const char TODO_READ_SCHEMA[] =
    "{\"type\":\"object\",\"properties\":{}}";

static const jerry_tool_t g_builtin_tools[] = {
    { "read", "Read a text file (optionally a line range).", READ_SCHEMA, tool_read, NULL },
    { "write", "Create or overwrite a file with the given content.", WRITE_SCHEMA, tool_write, NULL },
    { "edit", "Edit a single file using exact text replacement. Every edits[].oldText must match a unique, non-overlapping region of the original file (it must not include large unchanged regions just to connect distant changes, and if two changes touch the same block, merge them into one edit). Fails without touching the file if any oldText is missing, ambiguous or overlapping. Prefer this over rewriting a whole file with write.", EDIT_SCHEMA, tool_edit, NULL },
    { "bash", "Run a shell command in the working directory; stdout+stderr are returned; hard timeout (default 10s).", BASH_SCHEMA, tool_bash, NULL },
    { "todo_write", "Replace the current todo list. Pass the full list every time: it replaces the previous one. Each item is {content, status} with status one of pending, in_progress, completed, plus optional activeForm (present-continuous label, e.g. \"Running tests\") and optional priority (low|medium|high). Keep at most one item in_progress: mark a step in_progress right before you start it, and completed as soon as it is done.", TODO_SCHEMA, tool_todo_write, NULL },
    { "todo_read", "Read the current todo list (returns the same JSON array todo_write takes).", TODO_READ_SCHEMA, tool_todo_read, NULL },
};

const jerry_tool_t * jerry_tools_builtin(size_t * n_out) {
    if (n_out) {
        *n_out = sizeof(g_builtin_tools) / sizeof(g_builtin_tools[0]);
    }
    return g_builtin_tools;
}

const jerry_tool_t * jerry_tools_find(const jerry_tool_t * tools, size_t n_tools,
                                      const char * name) {
    if (!tools || !name) {
        return NULL;
    }
    for (size_t i = 0; i < n_tools; ++i) {
        if (tools[i].name && strcmp(tools[i].name, name) == 0) {
            return &tools[i];
        }
    }
    return NULL;
}

char * jerry_tools_dispatch(const jerry_tool_t * tools, size_t n_tools,
                            const jerry_tool_call_t * call, bool * is_error) {
    if (is_error) {
        *is_error = false;
    }
    if (!call || !call->name) {
        return err_result(is_error, "bad tool call");
    }
    const jerry_tool_t * t = jerry_tools_find(tools, n_tools, call->name);
    if (!t || !t->run) {
        return err_result(is_error, "unknown tool '%s'", call->name);
    }
    /* Defensive CDATA unwrap of every string arg, whatever
     * produced the call (native parse, legacy parse, session reload, a
     * future producer): a <![CDATA[...]]> wrapper must never reach a tool,
     * above all tool_bash's sh -c. The caller's call is const and its arg
     * strings may be literals, so dispatch runs on a cleaned deep copy. */
    jerry_tool_call_t clean;
    memset(&clean, 0, sizeof(clean));
    clean.name = call->name; /* borrowed; not freed below */
    if (call->n_args > 0) {
        clean.args = (jerry_tool_arg_t *) calloc(call->n_args, sizeof(*clean.args));
        if (!clean.args) {
            return err_result(is_error, "out of memory dispatching tool '%s'", call->name);
        }
        clean.n_args = call->n_args;
        for (size_t i = 0; i < call->n_args; ++i) {
            clean.args[i].name = call->args[i].name; /* borrowed */
            /* trim_if_plain=false: only a still-present wrapper is removed;
             * an already-cleaned whitespace-significant value (e.g. CDATA
             * inner text for write) must pass through byte-exact. */
            clean.args[i].value = jerry_toolparse_unwrap_value(call->args[i].value, false);
            if (!clean.args[i].value) {
                for (size_t j = 0; j < i; ++j) {
                    free(clean.args[j].value);
                }
                free(clean.args);
                return err_result(is_error, "out of memory dispatching tool '%s'", call->name);
            }
        }
    }
    char * r = t->run(&clean, t->ud, is_error);
    for (size_t i = 0; i < clean.n_args; ++i) {
        free(clean.args[i].value);
    }
    free(clean.args);
    if (!r) {
        return err_result(is_error, "tool '%s' returned no result", call->name);
    }
    return r;
}

jerry_tool_def_t * jerry_tools_defs(const jerry_tool_t * tools, size_t n_tools, size_t * out_n) {
    if (out_n) *out_n = 0;
    if (!tools || n_tools == 0) {
        return NULL;
    }
    jerry_tool_def_t * defs = (jerry_tool_def_t *) calloc(n_tools, sizeof(*defs));
    if (!defs) {
        return NULL;
    }
    for (size_t i = 0; i < n_tools; ++i) {
        defs[i].name = tools[i].name;
        defs[i].description = tools[i].description;
        defs[i].parameters_json = tools[i].parameters_json;
    }
    if (out_n) *out_n = n_tools;
    return defs;
}

void jerry_tools_defs_free(jerry_tool_def_t * defs) {
    free(defs);
}
