#include "session.h"
#include "json_util.h"
#include "util.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

struct session_log {
    FILE * f;
    char path[PATH_MAX];
};

static void sess_err(char * err, size_t err_size, const char * msg) {
    if (err && err_size) {
        snprintf(err, err_size, "%s", msg);
    }
}

static void expand_home(const char * in, char * out, size_t out_size) {
    if (in && in[0] == '~' && (in[1] == '/' || in[1] == '\0')) {
        const char * home = getenv("HOME");
        if (home && *home) {
            snprintf(out, out_size, "%s%s", home, in + 1);
            return;
        }
    }
    snprintf(out, out_size, "%s", in ? in : "");
}

static int mkdir_p(const char * path) {
    char tmp[PATH_MAX];
    if (!path || !*path) {
        return -1;
    }
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    while (len > 1 && tmp[len - 1] == '/') {
        tmp[--len] = '\0';
    }
    for (char * p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
        return -1;
    }
    struct stat st;
    if (stat(tmp, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return -1;
    }
    return 0;
}

const char * session_default_dir(void) {
    static char buf[PATH_MAX];
    const char * env = getenv("JERRY3_SESSION_DIR");
    if (env && *env) {
        expand_home(env, buf, sizeof(buf));
        return buf;
    }
    const char * home = getenv("HOME");
    if (home && *home) {
        snprintf(buf, sizeof(buf), "%s/.jerry3/sessions", home);
    } else {
        snprintf(buf, sizeof(buf), "./sessions");
    }
    return buf;
}

static void iso_time_now(char * buf, size_t size) {
    time_t t = time(NULL);
    struct tm tmv;
    gmtime_r(&t, &tmv);
    strftime(buf, size, "%Y-%m-%dT%H:%M:%SZ", &tmv);
}

static void write_args_object(FILE * f, const jerry_tool_call_t * call) {
    fputc('{', f);
    for (size_t i = 0; i < call->n_args; ++i) {
        if (i) fputc(',', f);
        j3_json_write_string(f, call->args[i].name ? call->args[i].name : "");
        fputc(':', f);
        j3_json_write_string(f, call->args[i].value ? call->args[i].value : "");
    }
    fputc('}', f);
}

int session_open(session_log_t ** out, const char * dir, const char * file_path,
                 const char * model_path, char * err, size_t err_size) {
    if (out) *out = NULL;
    if (err && err_size) err[0] = '\0';
    if (!out) {
        sess_err(err, err_size, "null output pointer");
        return -1;
    }
    char path[PATH_MAX];
    if (file_path && *file_path) {
        expand_home(file_path, path, sizeof(path));
        char parent[PATH_MAX];
        snprintf(parent, sizeof(parent), "%s", path);
        char * slash = strrchr(parent, '/');
        if (slash) {
            *slash = '\0';
            if (parent[0] && mkdir_p(parent) != 0) {
                if (err && err_size) {
                    snprintf(err, err_size, "cannot create session directory '%s': %s",
                             parent, strerror(errno));
                }
                return -1;
            }
        }
    } else {
        char dirbuf[PATH_MAX];
        const char * d = (dir && *dir) ? dir : session_default_dir();
        expand_home(d, dirbuf, sizeof(dirbuf));
        if (mkdir_p(dirbuf) != 0) {
            if (err && err_size) {
                snprintf(err, err_size, "cannot create session directory '%s': %s",
                         dirbuf, strerror(errno));
            }
            return -1;
        }
        char ts[32];
        time_t t = time(NULL);
        struct tm tmv;
        localtime_r(&t, &tmv);
        strftime(ts, sizeof(ts), "%Y%m%d-%H%M%S", &tmv);
        snprintf(path, sizeof(path), "%s/session-%s-%ld.jsonl", dirbuf, ts, (long) getpid());
    }

    bool needs_meta = true;
    struct stat st;
    if (stat(path, &st) == 0 && st.st_size > 0) {
        needs_meta = false;
    }
    FILE * f = fopen(path, "a");
    if (!f) {
        if (err && err_size) {
            snprintf(err, err_size, "cannot open session file '%s': %s", path, strerror(errno));
        }
        return -1;
    }
    session_log_t * log = (session_log_t *) calloc(1, sizeof(*log));
    if (!log) {
        fclose(f);
        sess_err(err, err_size, "out of memory");
        return -1;
    }
    log->f = f;
    snprintf(log->path, sizeof(log->path), "%s", path);

    if (needs_meta) {
        char ts[32];
        iso_time_now(ts, sizeof(ts));
        fputs("{\"type\":\"meta\",\"version\":1,\"created\":", f);
        j3_json_write_string(f, ts);
        fputs(",\"model\":", f);
        j3_json_write_string(f, model_path ? model_path : "");
        fputs(",\"session\":", f);
        j3_json_write_string(f, path);
        fputs("}\n", f);
        if (fflush(f) != 0) {
            if (err && err_size) snprintf(err, err_size, "session write failed: %s", strerror(errno));
            session_close(log);
            return -1;
        }
    }
    *out = log;
    return 0;
}

const char * session_path(const session_log_t * log) {
    return log ? log->path : "";
}

static int session_finish_line(FILE * f) {
    fputc('\n', f);
    return fflush(f) == 0 ? 0 : -1;
}

int session_append_message(session_log_t * log, const jerry_msg_t * msg) {
    if (!log || !log->f || !msg) {
        return -1;
    }
    char ts[32];
    iso_time_now(ts, sizeof(ts));
    fputs("{\"type\":", log->f);
    j3_json_write_string(log->f, jerry_role_name(msg->role));
    fputs(",\"ts\":", log->f);
    j3_json_write_string(log->f, ts);
    fputs(",\"content\":", log->f);
    j3_json_write_string(log->f, msg->content ? msg->content : "");
    if (msg->reasoning && msg->reasoning[0]) {
        fputs(",\"reasoning\":", log->f);
        j3_json_write_string(log->f, msg->reasoning);
    }
    if (msg->tool_name && msg->tool_name[0]) {
        fputs(",\"name\":", log->f);
        j3_json_write_string(log->f, msg->tool_name);
    }
    if (msg->tool_call_id && msg->tool_call_id[0]) {
        fputs(",\"tool_call_id\":", log->f);
        j3_json_write_string(log->f, msg->tool_call_id);
    }
    if (msg->n_tool_calls > 0) {
        fputs(",\"tool_calls\":[", log->f);
        for (size_t i = 0; i < msg->n_tool_calls; ++i) {
            if (i) fputc(',', log->f);
            fputs("{\"name\":", log->f);
            j3_json_write_string(log->f, msg->tool_calls[i].name ? msg->tool_calls[i].name : "");
            fputs(",\"arguments\":", log->f);
            write_args_object(log->f, &msg->tool_calls[i]);
            fputc('}', log->f);
        }
        fputc(']', log->f);
    }
    fputc('}', log->f);
    return session_finish_line(log->f);
}

int session_append_tool_call(session_log_t * log, const jerry_tool_call_t * call) {
    if (!log || !log->f || !call) {
        return -1;
    }
    char ts[32];
    iso_time_now(ts, sizeof(ts));
    fputs("{\"type\":\"tool_call\",\"ts\":", log->f);
    j3_json_write_string(log->f, ts);
    fputs(",\"name\":", log->f);
    j3_json_write_string(log->f, call->name ? call->name : "");
    fputs(",\"arguments\":", log->f);
    write_args_object(log->f, call);
    fputc('}', log->f);
    return session_finish_line(log->f);
}

int session_append_tool_result(session_log_t * log, const char * name,
                               const char * content, bool is_error) {
    if (!log || !log->f) {
        return -1;
    }
    char ts[32];
    iso_time_now(ts, sizeof(ts));
    fputs("{\"type\":\"tool_result\",\"ts\":", log->f);
    j3_json_write_string(log->f, ts);
    fputs(",\"name\":", log->f);
    j3_json_write_string(log->f, name ? name : "");
    fprintf(log->f, ",\"error\":%s,\"content\":", is_error ? "true" : "false");
    j3_json_write_string(log->f, content ? content : "");
    fputc('}', log->f);
    return session_finish_line(log->f);
}

void session_close(session_log_t * log) {
    if (!log) {
        return;
    }
    if (log->f) {
        fclose(log->f);
    }
    free(log);
}

static char * scalar_to_text(const j3_json_val_t * v) {
    if (!v) {
        return j3_strdup("");
    }
    switch (v->kind) {
        case J3_JSON_STRING:
            return j3_strdup(v->u.string);
        case J3_JSON_BOOL:
            return j3_strdup(v->u.boolean ? "true" : "false");
        case J3_JSON_NUMBER: {
            char buf[64];
            if (v->u.number == (double) (long long) v->u.number) {
                snprintf(buf, sizeof(buf), "%lld", (long long) v->u.number);
            } else {
                snprintf(buf, sizeof(buf), "%g", v->u.number);
            }
            return j3_strdup(buf);
        }
        default:
            return j3_strdup("");
    }
}

static int parse_session_line(const j3_json_val_t * obj, jerry_msg_list_t * out,
                              char * err, size_t err_size, int line_no) {
    const char * type = j3_json_str(j3_json_obj_get(obj, "type"));
    if (!type) {
        if (err && err_size) snprintf(err, err_size, "line %d: missing type", line_no);
        return -1;
    }
    jerry_role_t role;
    if (!jerry_role_from_name(type, &role)) {
        return 0; /* meta / tool_call / tool_result / forward-compatible events */
    }
    const char * content = j3_json_str(j3_json_obj_get(obj, "content"));
    const char * reasoning = j3_json_str(j3_json_obj_get(obj, "reasoning"));
    const char * name = j3_json_str(j3_json_obj_get(obj, "name"));
    const char * tool_call_id = j3_json_str(j3_json_obj_get(obj, "tool_call_id"));

    jerry_tool_call_t * calls = NULL;
    size_t n_calls = 0;
    const j3_json_val_t * jcalls = j3_json_obj_get(obj, "tool_calls");
    if (jcalls && jcalls->kind == J3_JSON_ARRAY && j3_json_len(jcalls) > 0) {
        calls = (jerry_tool_call_t *) calloc(j3_json_len(jcalls), sizeof(*calls));
        if (!calls) {
            sess_err(err, err_size, "out of memory");
            return -1;
        }
        for (size_t i = 0; i < j3_json_len(jcalls); ++i) {
            const j3_json_val_t * tco = j3_json_at(jcalls, i);
            if (!tco || tco->kind != J3_JSON_OBJECT) {
                goto bad_calls;
            }
            const j3_json_val_t * fn = j3_json_obj_get(tco, "function");
            if (!fn || fn->kind != J3_JSON_OBJECT) {
                fn = tco;
            }
            const char * cn = j3_json_str(j3_json_obj_get(fn, "name"));
            if (!cn) {
                goto bad_calls;
            }
            calls[n_calls].name = j3_strdup(cn);
            if (!calls[n_calls].name) {
                goto bad_calls;
            }
            const j3_json_val_t * args = j3_json_obj_get(fn, "arguments");
            if (args && args->kind == J3_JSON_OBJECT) {
                const size_t nargs = j3_json_len(args);
                if (nargs > 0) {
                    calls[n_calls].args = (jerry_tool_arg_t *) calloc(nargs, sizeof(*calls[n_calls].args));
                    if (!calls[n_calls].args) {
                        goto bad_calls;
                    }
                    for (size_t a = 0; a < nargs; ++a) {
                        calls[n_calls].args[a].name = j3_strdup(args->u.object.keys[a]);
                        calls[n_calls].args[a].value = scalar_to_text(args->u.object.vals[a]);
                        calls[n_calls].n_args = a + 1;
                        if (!calls[n_calls].args[a].name || !calls[n_calls].args[a].value) {
                            goto bad_calls;
                        }
                    }
                }
            }
            n_calls++;
        }
    }
    if (jerry_msg_list_add_reloaded(out, role, content ? content : "", reasoning, name,
                                    tool_call_id, calls, n_calls) != 0) {
        sess_err(err, err_size, "out of memory");
        jerry_tool_calls_free(calls, n_calls);
        return -1;
    }
    jerry_tool_calls_free(calls, n_calls);
    return 0;

bad_calls:
    jerry_tool_calls_free(calls, n_calls + 1);
    if (err && err_size) snprintf(err, err_size, "line %d: malformed tool_calls", line_no);
    return -1;
}

int session_load_messages(const char * path, jerry_msg_list_t * out,
                          char * err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    if (!path || !out) {
        sess_err(err, err_size, "invalid session load arguments");
        return -1;
    }
    FILE * f = fopen(path, "r");
    if (!f) {
        if (err && err_size) {
            snprintf(err, err_size, "cannot open session file '%s': %s", path, strerror(errno));
        }
        return -1;
    }
    char * line = NULL;
    size_t cap = 0;
    ssize_t nread;
    int line_no = 0;
    int rc = 0;
    while ((nread = getline(&line, &cap, f)) != -1) {
        line_no++;
        while (nread > 0 && (line[nread - 1] == '\n' || line[nread - 1] == '\r')) {
            line[--nread] = '\0';
        }
        const char * p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (!*p) {
            continue;
        }
        char perr[256];
        perr[0] = '\0';
        j3_json_val_t * obj = j3_json_parse(p, perr, sizeof(perr));
        if (!obj) {
            if (err && err_size) snprintf(err, err_size, "session line %d: %s", line_no, perr);
            rc = -1;
            break;
        }
        if (obj->kind != J3_JSON_OBJECT) {
            if (err && err_size) snprintf(err, err_size, "session line %d: not an object", line_no);
            j3_json_free(obj);
            rc = -1;
            break;
        }
        if (parse_session_line(obj, out, err, err_size, line_no) != 0) {
            j3_json_free(obj);
            rc = -1;
            break;
        }
        j3_json_free(obj);
    }
    free(line);
    fclose(f);
    return rc;
}
