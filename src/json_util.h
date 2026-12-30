/* Jerry-3 — minimal JSON reader/writer helpers for C modules (session reload,
 * todo_write validation). Only what the harness needs; no external dependency. */
#ifndef JERRY3_JSON_UTIL_H
#define JERRY3_JSON_UTIL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

typedef enum {
    J3_JSON_NULL = 0,
    J3_JSON_BOOL,
    J3_JSON_NUMBER,
    J3_JSON_STRING,
    J3_JSON_ARRAY,
    J3_JSON_OBJECT
} j3_json_kind_t;

typedef struct j3_json_val j3_json_val_t;

struct j3_json_val {
    j3_json_kind_t kind;
    union {
        bool boolean;
        double number;
        char * string;
        struct {
            j3_json_val_t ** items;
            size_t count;
        } array;
        struct {
            char ** keys;
            j3_json_val_t ** vals;
            size_t count;
        } object;
    } u;
};

/* Parse a complete JSON document. Returns NULL on error (err gets a message). */
j3_json_val_t * j3_json_parse(const char * text, char * err, size_t err_size);
void j3_json_free(j3_json_val_t * v);

const j3_json_val_t * j3_json_obj_get(const j3_json_val_t * obj, const char * key);
const char * j3_json_str(const j3_json_val_t * v);
bool j3_json_bool(const j3_json_val_t * v, bool def);
double j3_json_number(const j3_json_val_t * v, double def);
long j3_json_int(const j3_json_val_t * v, long def);
size_t j3_json_len(const j3_json_val_t * v);
const j3_json_val_t * j3_json_at(const j3_json_val_t * v, size_t i);

/* Write a JSON-quoted string (including the surrounding quotes). */
void j3_json_write_string(FILE * f, const char * s);

#endif /* JERRY3_JSON_UTIL_H */
