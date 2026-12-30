#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

void j3_buf_init(j3_buf_t * b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

void j3_buf_free(j3_buf_t * b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static int j3_buf_reserve(j3_buf_t * b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) {
        return 0;
    }
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + extra + 1) {
        cap *= 2;
    }
    char * p = (char *) realloc(b->data, cap);
    if (!p) {
        return -1;
    }
    b->data = p;
    b->cap = cap;
    return 0;
}

int j3_buf_append(j3_buf_t * b, const char * data, size_t len) {
    if (j3_buf_reserve(b, len) != 0) {
        return -1;
    }
    if (len > 0) {
        memcpy(b->data + b->len, data, len);
    }
    b->len += len;
    b->data[b->len] = '\0';
    return 0;
}

int j3_buf_append_str(j3_buf_t * b, const char * s) {
    return j3_buf_append(b, s ? s : "", s ? strlen(s) : 0);
}

int j3_buf_append_char(j3_buf_t * b, char c) {
    return j3_buf_append(b, &c, 1);
}

int j3_buf_appendf(j3_buf_t * b, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return -1;
    }
    if (j3_buf_reserve(b, (size_t) n) != 0) {
        va_end(ap2);
        return -1;
    }
    vsnprintf(b->data + b->len, (size_t) n + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t) n;
    return 0;
}

char * j3_strdup(const char * s) {
    if (!s) {
        return NULL;
    }
    const size_t n = strlen(s);
    char * p = (char *) malloc(n + 1);
    if (!p) {
        return NULL;
    }
    memcpy(p, s, n + 1);
    return p;
}

char * j3_strndup(const char * s, size_t n) {
    char * p = (char *) malloc(n + 1);
    if (!p) {
        return NULL;
    }
    memcpy(p, s, n);
    p[n] = '\0';
    return p;
}

char * j3_trim(char * s) {
    if (!s) {
        return NULL;
    }
    size_t start = 0;
    while (s[start] == ' ' || s[start] == '\t' || s[start] == '\n' || s[start] == '\r') {
        start++;
    }
    size_t end = strlen(s);
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\n' || s[end - 1] == '\r')) {
        end--;
    }
    if (start > 0) {
        memmove(s, s + start, end - start);
    }
    s[end - start] = '\0';
    return s;
}

bool j3_exe_dir(char * out, size_t out_size) {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0 || (size_t) n >= sizeof(buf)) {
        return false;
    }
    buf[n] = '\0';
    char * slash = strrchr(buf, '/');
    if (!slash) {
        return false;
    }
    *slash = '\0';
    if (strlen(buf) + 1 > out_size) {
        return false;
    }
    strcpy(out, buf);
    return true;
}

static bool dir_exists(const char * path) {
    struct stat st;
    return path && *path && stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

int j3_assets_dir_resolve(const char * override, const char * env_var, const char * subdir,
                          char * out, size_t out_size) {
    if (!out || out_size == 0) {
        return -1;
    }
    out[0] = '\0';
    if (override && *override) {
        snprintf(out, out_size, "%s", override);
        return dir_exists(out) ? 0 : -1;
    }
    const char * env = env_var ? getenv(env_var) : NULL;
    if (env && *env) {
        snprintf(out, out_size, "%s", env);
        return dir_exists(out) ? 0 : -1;
    }
    char exe[4096];
    char cand[4096];
    bool have_default = false;
    if (j3_exe_dir(exe, sizeof(exe))) {
        snprintf(cand, sizeof(cand), "%s/assets/%s", exe, subdir);
        snprintf(out, out_size, "%s", cand);
        have_default = true;
        if (dir_exists(cand)) {
            return 0;
        }
    }
    snprintf(cand, sizeof(cand), "./assets/%s", subdir);
    if (dir_exists(cand)) {
        snprintf(out, out_size, "%s", cand);
        return 0;
    }
    if (!have_default) {
        snprintf(out, out_size, "%s", cand);
    }
    return -1;
}
