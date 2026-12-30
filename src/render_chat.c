/* Jerry-3 — batch chat-prompt renderer (W12 role-prompt extraction helper).
 *
 * Renders (system, user) message pairs through the model's own chat template
 * (same renderer + BOS rule as the agent runtime) and writes one escaped prompt
 * per line, ready for `jerry3 --capture-prompts`.
 *
 * Usage:
 *   render_chat <model.gguf> <in.jsonl> <out.txt> [--no-think]
 *
 * Input: one JSON object per line, {"system": "...", "user": "..."}; an empty or
 * missing "system" omits the system message. Output: one prompt per line with
 * `\\`, newline and tab backslash-escaped (decoded by --capture-prompts).
 * Without --no-think the template's enable_thinking variable is true (the agent
 * CLI default). The template's leading bos_token is stripped when the model's
 * add_bos flag is set, matching the runtime's llama_tokenize(add_special=true). */
#include "chat.h"
#include "json_util.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void write_escaped(FILE * f, const char * s) {
    for (const char * p = s; *p != '\0'; ++p) {
        switch (*p) {
            case '\\': fputs("\\\\", f); break;
            case '\n': fputs("\\n", f); break;
            case '\t': fputs("\\t", f); break;
            case '\r': break;
            default: fputc(*p, f); break;
        }
    }
    fputc('\n', f);
}

int main(int argc, char ** argv) {
    const char * gguf = NULL;
    const char * in_path = NULL;
    const char * out_path = NULL;
    bool enable_thinking = true;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--no-think") == 0) {
            enable_thinking = false;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "render_chat: unknown option '%s'\n", argv[i]);
            return 2;
        } else if (!gguf) {
            gguf = argv[i];
        } else if (!in_path) {
            in_path = argv[i];
        } else if (!out_path) {
            out_path = argv[i];
        } else {
            fprintf(stderr, "render_chat: too many arguments\n");
            return 2;
        }
    }
    if (!gguf || !in_path || !out_path) {
        fprintf(stderr,
                "usage: render_chat <model.gguf> <in.jsonl> <out.txt> [--no-think]\n");
        return 2;
    }

    char err[512];
    err[0] = '\0';
    jerry_chat_template_t * tmpl = NULL;
    if (jerry_chat_template_load(gguf, &tmpl, err, sizeof(err)) != 0) {
        fprintf(stderr, "render_chat: cannot load chat template: %s\n", err);
        return 1;
    }
    FILE * in = fopen(in_path, "rb");
    if (!in) {
        perror("render_chat: open input");
        jerry_chat_template_free(tmpl);
        return 1;
    }
    FILE * out = fopen(out_path, "wb");
    if (!out) {
        perror("render_chat: open output");
        fclose(in);
        jerry_chat_template_free(tmpl);
        return 1;
    }

    const char * bos = jerry_chat_template_bos(tmpl);
    const size_t bos_len = bos ? strlen(bos) : 0;
    const bool strip_bos = jerry_chat_template_add_bos(tmpl) && bos_len > 0;

    char * line = NULL;
    size_t linecap = 0;
    ssize_t len = 0;
    int n_ok = 0, n_bad = 0;
    while ((len = getline(&line, &linecap, in)) != -1) {
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0) {
            continue;
        }
        j3_json_val_t * v = j3_json_parse(line, err, sizeof(err));
        if (!v || v->kind != J3_JSON_OBJECT) {
            fprintf(stderr, "render_chat: bad JSON record %d: %s\n", n_ok + n_bad + 1,
                    v ? "not an object" : err);
            j3_json_free(v);
            ++n_bad;
            continue;
        }
        const j3_json_val_t * sys_v = j3_json_obj_get(v, "system");
        const j3_json_val_t * usr_v = j3_json_obj_get(v, "user");
        const char * sys = j3_json_str(sys_v);
        const char * usr = j3_json_str(usr_v);
        if (!sys) {
            sys = "";
        }
        if (!usr) {
            fprintf(stderr, "render_chat: record %d has no \"user\" string\n", n_ok + n_bad + 1);
            j3_json_free(v);
            ++n_bad;
            continue;
        }

        jerry_msg_list_t msgs;
        jerry_msg_list_init(&msgs);
        char * prompt = NULL;
        int rc = -1;
        if (sys[0] != '\0') {
            rc = jerry_msg_list_add_simple(&msgs, JERRY_ROLE_SYSTEM, sys);
        } else {
            rc = 0;
        }
        if (rc == 0) {
            rc = jerry_msg_list_add_simple(&msgs, JERRY_ROLE_USER, usr);
        }
        if (rc == 0) {
            rc = jerry_chat_render(tmpl, msgs.items, msgs.count, NULL, 0,
                                   /* add_generation_prompt */ true,
                                   enable_thinking ? 1 : 0,
                                   &prompt, err, sizeof(err));
        }
        if (rc == 0 && prompt) {
            const char * to_write = prompt;
            if (strip_bos && strncmp(prompt, bos, bos_len) == 0) {
                to_write = prompt + bos_len;
            }
            write_escaped(out, to_write);
            ++n_ok;
        } else {
            fprintf(stderr, "render_chat: render failed on record %d: %s\n",
                    n_ok + n_bad + 1, err);
            ++n_bad;
        }
        free(prompt);
        jerry_msg_list_free(&msgs);
        j3_json_free(v);
    }
    free(line);
    fclose(in);
    if (fclose(out) != 0) {
        perror("render_chat: close output");
        jerry_chat_template_free(tmpl);
        return 1;
    }
    jerry_chat_template_free(tmpl);
    fprintf(stderr, "render_chat: rendered=%d failed=%d -> %s\n", n_ok, n_bad, out_path);
    return (n_bad == 0 && n_ok > 0) ? 0 : 1;
}
