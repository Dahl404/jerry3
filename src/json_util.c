#include "json_util.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char * p;
    const char * end;
    char * err;
    size_t err_size;
    int depth;
} parser_t;

static void set_err(parser_t * ps, const char * fmt, ...) {
    if (!ps->err || ps->err_size == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ps->err, ps->err_size, fmt, ap);
    va_end(ap);
}

static void skip_ws(parser_t * ps) {
    while (ps->p < ps->end) {
        const char c = *ps->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            ps->p++;
        } else {
            break;
        }
    }
}

static j3_json_val_t * new_val(j3_json_kind_t kind) {
    j3_json_val_t * v = (j3_json_val_t *) calloc(1, sizeof(*v));
    if (v) {
        v->kind = kind;
    }
    return v;
}

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int append_utf8(char ** buf, size_t * len, size_t * cap, unsigned int cp) {
    char tmp[4];
    size_t n = 0;
    if (cp <= 0x7F) {
        tmp[0] = (char) cp;
        n = 1;
    } else if (cp <= 0x7FF) {
        tmp[0] = (char) (0xC0 | (cp >> 6));
        tmp[1] = (char) (0x80 | (cp & 0x3F));
        n = 2;
    } else if (cp <= 0xFFFF) {
        tmp[0] = (char) (0xE0 | (cp >> 12));
        tmp[1] = (char) (0x80 | ((cp >> 6) & 0x3F));
        tmp[2] = (char) (0x80 | (cp & 0x3F));
        n = 3;
    } else {
        tmp[0] = (char) (0xF0 | (cp >> 18));
        tmp[1] = (char) (0x80 | ((cp >> 12) & 0x3F));
        tmp[2] = (char) (0x80 | ((cp >> 6) & 0x3F));
        tmp[3] = (char) (0x80 | (cp & 0x3F));
        n = 4;
    }
    if (*len + n + 1 > *cap) {
        size_t nc = *cap ? *cap : 32;
        while (nc < *len + n + 1) {
            nc *= 2;
        }
        char * np = (char *) realloc(*buf, nc);
        if (!np) {
            return -1;
        }
        *buf = np;
        *cap = nc;
    }
    memcpy(*buf + *len, tmp, n);
    *len += n;
    (*buf)[*len] = '\0';
    return 0;
}

static char * parse_string_raw(parser_t * ps) {
    if (ps->p >= ps->end || *ps->p != '"') {
        set_err(ps, "expected string");
        return NULL;
    }
    ps->p++;
    char * buf = NULL;
    size_t len = 0;
    size_t cap = 0;
    while (ps->p < ps->end) {
        const unsigned char c = (unsigned char) *ps->p++;
        if (c == '"') {
            if (!buf) {
                buf = (char *) malloc(1);
                if (buf) {
                    buf[0] = '\0';
                }
            }
            return buf;
        }
        if (c == '\\') {
            if (ps->p >= ps->end) {
                set_err(ps, "unterminated escape");
                free(buf);
                return NULL;
            }
            const char e = *ps->p++;
            char simple = 0;
            switch (e) {
                case '"': simple = '"'; break;
                case '\\': simple = '\\'; break;
                case '/': simple = '/'; break;
                case 'b': simple = '\b'; break;
                case 'f': simple = '\f'; break;
                case 'n': simple = '\n'; break;
                case 'r': simple = '\r'; break;
                case 't': simple = '\t'; break;
                case 'u': {
                    if (ps->p + 4 > ps->end) {
                        set_err(ps, "truncated \\u escape");
                        free(buf);
                        return NULL;
                    }
                    unsigned int cp = 0;
                    for (int i = 0; i < 4; ++i) {
                        const int d = hex_digit(ps->p[i]);
                        if (d < 0) {
                            set_err(ps, "invalid \\u escape");
                            free(buf);
                            return NULL;
                        }
                        cp = (cp << 4) | (unsigned int) d;
                    }
                    ps->p += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && ps->p + 6 <= ps->end &&
                        ps->p[0] == '\\' && ps->p[1] == 'u') {
                        unsigned int lo = 0;
                        int ok = 1;
                        for (int i = 0; i < 4; ++i) {
                            const int d = hex_digit(ps->p[2 + i]);
                            if (d < 0) {
                                ok = 0;
                                break;
                            }
                            lo = (lo << 4) | (unsigned int) d;
                        }
                        if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                            ps->p += 6;
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        }
                    }
                    if (append_utf8(&buf, &len, &cap, cp) != 0) {
                        set_err(ps, "out of memory");
                        free(buf);
                        return NULL;
                    }
                    continue;
                }
                default:
                    set_err(ps, "invalid escape \\%c", e);
                    free(buf);
                    return NULL;
            }
            if (len + 2 > cap) {
                size_t nc = cap ? cap * 2 : 32;
                char * np = (char *) realloc(buf, nc);
                if (!np) {
                    set_err(ps, "out of memory");
                    free(buf);
                    return NULL;
                }
                buf = np;
                cap = nc;
            }
            buf[len++] = simple;
            buf[len] = '\0';
        } else {
            if (c < 0x20) {
                set_err(ps, "control character in string");
                free(buf);
                return NULL;
            }
            if (len + 2 > cap) {
                size_t nc = cap ? cap * 2 : 32;
                char * np = (char *) realloc(buf, nc);
                if (!np) {
                    set_err(ps, "out of memory");
                    free(buf);
                    return NULL;
                }
                buf = np;
                cap = nc;
            }
            buf[len++] = (char) c;
            buf[len] = '\0';
        }
    }
    set_err(ps, "unterminated string");
    free(buf);
    return NULL;
}

static j3_json_val_t * parse_value(parser_t * ps);

static j3_json_val_t * parse_number(parser_t * ps) {
    const char * start = ps->p;
    if (ps->p < ps->end && (*ps->p == '-' || *ps->p == '+')) {
        ps->p++;
    }
    while (ps->p < ps->end && (isdigit((unsigned char) *ps->p) || *ps->p == '.' ||
                               *ps->p == 'e' || *ps->p == 'E' || *ps->p == '+' || *ps->p == '-')) {
        ps->p++;
    }
    if (ps->p == start) {
        set_err(ps, "invalid number");
        return NULL;
    }
    char tmp[128];
    const size_t n = (size_t) (ps->p - start);
    if (n >= sizeof(tmp)) {
        set_err(ps, "number too long");
        return NULL;
    }
    memcpy(tmp, start, n);
    tmp[n] = '\0';
    char * endp = NULL;
    const double d = strtod(tmp, &endp);
    if (!endp || *endp != '\0') {
        set_err(ps, "invalid number '%s'", tmp);
        return NULL;
    }
    j3_json_val_t * v = new_val(J3_JSON_NUMBER);
    if (v) {
        v->u.number = d;
    }
    return v;
}

static j3_json_val_t * parse_array(parser_t * ps) {
    ps->p++; /* '[' */
    if (++ps->depth > 64) {
        set_err(ps, "nesting too deep");
        return NULL;
    }
    j3_json_val_t * arr = new_val(J3_JSON_ARRAY);
    if (!arr) {
        set_err(ps, "out of memory");
        return NULL;
    }
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == ']') {
        ps->p++;
        ps->depth--;
        return arr;
    }
    for (;;) {
        skip_ws(ps);
        j3_json_val_t * item = parse_value(ps);
        if (!item) {
            j3_json_free(arr);
            return NULL;
        }
        j3_json_val_t ** ni = (j3_json_val_t **) realloc(arr->u.array.items,
                                                         (arr->u.array.count + 1) * sizeof(*ni));
        if (!ni) {
            j3_json_free(item);
            j3_json_free(arr);
            set_err(ps, "out of memory");
            return NULL;
        }
        arr->u.array.items = ni;
        arr->u.array.items[arr->u.array.count++] = item;
        skip_ws(ps);
        if (ps->p < ps->end && *ps->p == ',') {
            ps->p++;
            continue;
        }
        if (ps->p < ps->end && *ps->p == ']') {
            ps->p++;
            ps->depth--;
            return arr;
        }
        set_err(ps, "expected ',' or ']' in array");
        j3_json_free(arr);
        return NULL;
    }
}

static j3_json_val_t * parse_object(parser_t * ps) {
    ps->p++; /* '{' */
    if (++ps->depth > 64) {
        set_err(ps, "nesting too deep");
        return NULL;
    }
    j3_json_val_t * obj = new_val(J3_JSON_OBJECT);
    if (!obj) {
        set_err(ps, "out of memory");
        return NULL;
    }
    skip_ws(ps);
    if (ps->p < ps->end && *ps->p == '}') {
        ps->p++;
        ps->depth--;
        return obj;
    }
    for (;;) {
        skip_ws(ps);
        char * key = parse_string_raw(ps);
        if (!key) {
            j3_json_free(obj);
            return NULL;
        }
        skip_ws(ps);
        if (ps->p >= ps->end || *ps->p != ':') {
            set_err(ps, "expected ':' in object");
            free(key);
            j3_json_free(obj);
            return NULL;
        }
        ps->p++;
        skip_ws(ps);
        j3_json_val_t * val = parse_value(ps);
        if (!val) {
            free(key);
            j3_json_free(obj);
            return NULL;
        }
        char ** nk = (char **) realloc(obj->u.object.keys, (obj->u.object.count + 1) * sizeof(*nk));
        if (!nk) {
            free(key);
            j3_json_free(val);
            j3_json_free(obj);
            set_err(ps, "out of memory");
            return NULL;
        }
        obj->u.object.keys = nk;
        j3_json_val_t ** nv = (j3_json_val_t **) realloc(obj->u.object.vals,
                                                         (obj->u.object.count + 1) * sizeof(*nv));
        if (!nv) {
            free(key);
            j3_json_free(val);
            j3_json_free(obj);
            set_err(ps, "out of memory");
            return NULL;
        }
        obj->u.object.vals = nv;
        obj->u.object.keys[obj->u.object.count] = key;
        obj->u.object.vals[obj->u.object.count] = val;
        obj->u.object.count++;
        skip_ws(ps);
        if (ps->p < ps->end && *ps->p == ',') {
            ps->p++;
            continue;
        }
        if (ps->p < ps->end && *ps->p == '}') {
            ps->p++;
            ps->depth--;
            return obj;
        }
        set_err(ps, "expected ',' or '}' in object");
        j3_json_free(obj);
        return NULL;
    }
}

static j3_json_val_t * parse_value(parser_t * ps) {
    skip_ws(ps);
    if (ps->p >= ps->end) {
        set_err(ps, "unexpected end of input");
        return NULL;
    }
    const char c = *ps->p;
    if (c == '{') return parse_object(ps);
    if (c == '[') return parse_array(ps);
    if (c == '"') {
        char * s = parse_string_raw(ps);
        if (!s) return NULL;
        j3_json_val_t * v = new_val(J3_JSON_STRING);
        if (!v) {
            free(s);
            set_err(ps, "out of memory");
            return NULL;
        }
        v->u.string = s;
        return v;
    }
    if (c == 't' && ps->end - ps->p >= 4 && memcmp(ps->p, "true", 4) == 0) {
        ps->p += 4;
        j3_json_val_t * v = new_val(J3_JSON_BOOL);
        if (v) v->u.boolean = true;
        return v;
    }
    if (c == 'f' && ps->end - ps->p >= 5 && memcmp(ps->p, "false", 5) == 0) {
        ps->p += 5;
        j3_json_val_t * v = new_val(J3_JSON_BOOL);
        if (v) v->u.boolean = false;
        return v;
    }
    if (c == 'n' && ps->end - ps->p >= 4 && memcmp(ps->p, "null", 4) == 0) {
        ps->p += 4;
        return new_val(J3_JSON_NULL);
    }
    if (c == '-' || c == '+' || isdigit((unsigned char) c)) {
        return parse_number(ps);
    }
    set_err(ps, "unexpected character '%c'", c);
    return NULL;
}

j3_json_val_t * j3_json_parse(const char * text, char * err, size_t err_size) {
    if (err && err_size) {
        err[0] = '\0';
    }
    if (!text) {
        if (err && err_size) snprintf(err, err_size, "null input");
        return NULL;
    }
    parser_t ps;
    ps.p = text;
    ps.end = text + strlen(text);
    ps.err = err;
    ps.err_size = err_size;
    ps.depth = 0;
    j3_json_val_t * v = parse_value(&ps);
    if (!v) {
        return NULL;
    }
    skip_ws(&ps);
    if (ps.p != ps.end) {
        set_err(&ps, "trailing data after JSON value");
        j3_json_free(v);
        return NULL;
    }
    return v;
}

void j3_json_free(j3_json_val_t * v) {
    if (!v) {
        return;
    }
    switch (v->kind) {
        case J3_JSON_STRING:
            free(v->u.string);
            break;
        case J3_JSON_ARRAY:
            for (size_t i = 0; i < v->u.array.count; ++i) {
                j3_json_free(v->u.array.items[i]);
            }
            free(v->u.array.items);
            break;
        case J3_JSON_OBJECT:
            for (size_t i = 0; i < v->u.object.count; ++i) {
                free(v->u.object.keys[i]);
                j3_json_free(v->u.object.vals[i]);
            }
            free(v->u.object.keys);
            free(v->u.object.vals);
            break;
        default:
            break;
    }
    free(v);
}

const j3_json_val_t * j3_json_obj_get(const j3_json_val_t * obj, const char * key) {
    if (!obj || obj->kind != J3_JSON_OBJECT || !key) {
        return NULL;
    }
    for (size_t i = 0; i < obj->u.object.count; ++i) {
        if (strcmp(obj->u.object.keys[i], key) == 0) {
            return obj->u.object.vals[i];
        }
    }
    return NULL;
}

const char * j3_json_str(const j3_json_val_t * v) {
    return (v && v->kind == J3_JSON_STRING) ? v->u.string : NULL;
}

bool j3_json_bool(const j3_json_val_t * v, bool def) {
    if (v && v->kind == J3_JSON_BOOL) {
        return v->u.boolean;
    }
    if (v && v->kind == J3_JSON_NUMBER) {
        return v->u.number != 0.0;
    }
    return def;
}

double j3_json_number(const j3_json_val_t * v, double def) {
    if (v && v->kind == J3_JSON_NUMBER) {
        return v->u.number;
    }
    return def;
}

long j3_json_int(const j3_json_val_t * v, long def) {
    if (v && v->kind == J3_JSON_NUMBER) {
        return (long) v->u.number;
    }
    if (v && v->kind == J3_JSON_STRING) {
        char * end = NULL;
        const long x = strtol(v->u.string, &end, 10);
        if (end && *end == '\0' && end != v->u.string) {
            return x;
        }
    }
    return def;
}

size_t j3_json_len(const j3_json_val_t * v) {
    if (!v) {
        return 0;
    }
    if (v->kind == J3_JSON_ARRAY) {
        return v->u.array.count;
    }
    if (v->kind == J3_JSON_OBJECT) {
        return v->u.object.count;
    }
    return 0;
}

const j3_json_val_t * j3_json_at(const j3_json_val_t * v, size_t i) {
    if (v && v->kind == J3_JSON_ARRAY && i < v->u.array.count) {
        return v->u.array.items[i];
    }
    return NULL;
}

void j3_json_write_string(FILE * f, const char * s) {
    fputc('"', f);
    if (s) {
        for (const unsigned char * p = (const unsigned char *) s; *p; ++p) {
            const unsigned char c = *p;
            switch (c) {
                case '"': fputs("\\\"", f); break;
                case '\\': fputs("\\\\", f); break;
                case '\b': fputs("\\b", f); break;
                case '\f': fputs("\\f", f); break;
                case '\n': fputs("\\n", f); break;
                case '\r': fputs("\\r", f); break;
                case '\t': fputs("\\t", f); break;
                default:
                    if (c < 0x20) {
                        fprintf(f, "\\u%04x", (unsigned int) c);
                    } else {
                        fputc(c, f);
                    }
                    break;
            }
        }
    }
    fputc('"', f);
}
