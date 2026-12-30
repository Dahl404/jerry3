/* Jerry-3 — C++ bridge to the fork's native llama-server chat machinery (W15).
 *
 * Uses vendored common/chat.h as-is:
 *   common_chat_templates_init / common_chat_templates_apply
 *   -> prompt, GBNF grammar, grammar_lazy, grammar_triggers, additional_stops,
 *      serialized PEG parser
 *   common_chat_parse
 *   -> common_chat_msg (content / reasoning_content / tool_calls)
 *
 * All C++/nlohmann types are contained here; the public boundary is
 * chat_native.h (C, also usable from agent.c). */

#include "chat_native.h"
#include "toolparse.h"

#include "../vendor/llama.cpp-omni/common/chat.h"
#include "../vendor/llama.cpp-omni/common/common.h"

#include <nlohmann/json.hpp>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;

struct jerry_native_templates {
    common_chat_templates_ptr tmpls;
    bool parallel_tool_calls = false;
};

struct jerry_native_params {
    common_chat_params cp;
    common_chat_parser_params pp;
    std::vector<std::string> trigger_patterns;
    std::vector<int32_t> trigger_tokens;
    std::vector<std::string> additional_stops;
    std::vector<std::string> preserved_tokens;
};

static void set_err(char * err, size_t err_size, const std::string & msg) {
    if (err && err_size > 0) {
        snprintf(err, err_size, "%s", msg.c_str());
    }
}

static char * dup_cstr(const std::string & s) {
    char * p = (char *) malloc(s.size() + 1);
    if (p) {
        memcpy(p, s.data(), s.size());
        p[s.size()] = '\0';
    }
    return p;
}

/* jerry_msg_t -> common_chat_msg (history side; mirrors chat_shim.cpp argument
 * handling so prompts render the same as the W10 verified template path). */
static common_chat_msg to_common_msg(const jerry_msg_t & msg) {
    common_chat_msg m;
    m.role = jerry_role_name(msg.role);
    m.content = msg.content ? msg.content : "";
    if (msg.reasoning && msg.reasoning[0]) {
        m.reasoning_content = msg.reasoning;
    }
    if (msg.tool_name && msg.tool_name[0]) {
        m.tool_name = msg.tool_name;
    }
    if (msg.tool_call_id && msg.tool_call_id[0]) {
        m.tool_call_id = msg.tool_call_id;
    }
    for (size_t i = 0; i < msg.n_tool_calls; ++i) {
        const jerry_tool_call_t & call = msg.tool_calls[i];
        json args_obj = json::object();
        for (size_t a = 0; a < call.n_args; ++a) {
            const jerry_tool_arg_t & arg = call.args[a];
            args_obj[arg.name ? arg.name : ""] = arg.value ? arg.value : "";
        }
        common_chat_tool_call tc;
        tc.name = call.name ? call.name : "";
        tc.arguments = args_obj.dump();
        m.tool_calls.push_back(std::move(tc));
    }
    return m;
}

/* Flatten a parsed tool-call arguments JSON object into jerry_tool_arg_t[]
 * (the representation tools.c dispatches on): strings stay raw, JSON
 * containers/scalars become compact JSON text (todo_write expects the array
 * JSON as the value of "todos"). */
static int flatten_arguments(const std::string & arguments, jerry_tool_arg_t ** out_args,
                             size_t * out_n, char * err, size_t err_size) {
    *out_args = NULL;
    *out_n = 0;
    json args = json::object();
    if (!arguments.empty()) {
        try {
            args = json::parse(arguments);
        } catch (const std::exception & e) {
            set_err(err, err_size, std::string("tool arguments are not valid JSON: ") + e.what());
            return -1;
        }
    }
    if (!args.is_object()) {
        set_err(err, err_size, "tool arguments are not a JSON object");
        return -1;
    }
    const size_t n = args.size();
    if (n == 0) {
        return 0;
    }
    jerry_tool_arg_t * arr = (jerry_tool_arg_t *) calloc(n, sizeof(*arr));
    if (!arr) {
        set_err(err, err_size, "out of memory for tool arguments");
        return -1;
    }
    size_t idx = 0;
    for (auto it = args.begin(); it != args.end(); ++it, ++idx) {
        const std::string name = it.key();
        arr[idx].name = dup_cstr(name);
        if (it.value().is_string()) {
            /* common_chat_parse's generated PEG parser has no CDATA concept:
             * a <param> body of <![CDATA[...]]> arrives here literally inside
             * the JSON string (this is the agent's authoritative parse path;
             * the legacy toolparse that unwraps CDATA only runs on native
             * parse failure). Unwrap + trim here so no tool ever sees the
             * wrapper. Non-string values (arrays/objects/scalars) are dumped
             * JSON and left untouched. */
            const std::string raw = it.value().get<std::string>();
            arr[idx].value = jerry_toolparse_unwrap_value(raw.c_str(), true);
        } else {
            arr[idx].value = dup_cstr(it.value().dump());
        }
        if (!arr[idx].name || !arr[idx].value) {
            jerry_tool_args_free(arr, n);
            set_err(err, err_size, "out of memory for tool arguments");
            return -1;
        }
    }
    *out_args = arr;
    *out_n = n;
    return 0;
}

static int fill_jerry_msg(const common_chat_msg & m, jerry_msg_t * out,
                          char * err, size_t err_size) {
    memset(out, 0, sizeof(*out));
    out->role = JERRY_ROLE_ASSISTANT;

    out->content = dup_cstr(m.content);
    if (!out->content) {
        set_err(err, err_size, "out of memory");
        return -1;
    }
    if (!m.reasoning_content.empty()) {
        out->reasoning = dup_cstr(m.reasoning_content);
        if (!out->reasoning) {
            jerry_msg_free(out);
            set_err(err, err_size, "out of memory");
            return -1;
        }
    }

    const size_t n_calls = m.tool_calls.size();
    if (n_calls == 0) {
        return 0;
    }
    jerry_tool_call_t * calls = (jerry_tool_call_t *) calloc(n_calls, sizeof(*calls));
    if (!calls) {
        jerry_msg_free(out);
        set_err(err, err_size, "out of memory");
        return -1;
    }
    out->tool_calls = calls;
    out->n_tool_calls = n_calls;
    for (size_t i = 0; i < n_calls; ++i) {
        const common_chat_tool_call & tc = m.tool_calls[i];
        calls[i].name = dup_cstr(tc.name);
        if (!calls[i].name ||
            flatten_arguments(tc.arguments, &calls[i].args, &calls[i].n_args,
                              err, err_size) != 0) {
            if (!calls[i].name) {
                set_err(err, err_size, "out of memory");
            }
            jerry_msg_free(out);
            return -1;
        }
    }
    return 0;
}

extern "C" struct jerry_native_templates * jerry_native_templates_init(
        const struct llama_model * model,
        const char * template_override,
        const char * bos_token_override,
        const char * eos_token_override,
        char * err, size_t err_size) {
    if (err && err_size) {
        err[0] = '\0';
    }
    try {
        jerry_native_templates * t = new jerry_native_templates();
        try {
            t->tmpls = common_chat_templates_init(
                model,
                template_override ? template_override : "",
                bos_token_override ? bos_token_override : "",
                eos_token_override ? eos_token_override : "");
            const auto caps = common_chat_templates_get_caps(t->tmpls.get());
            auto it = caps.find("supports_parallel_tool_calls");
            t->parallel_tool_calls = it != caps.end() && it->second;
        } catch (...) {
            delete t;
            throw;
        }
        return t;
    } catch (const std::exception & e) {
        set_err(err, err_size, std::string("chat template init failed: ") + e.what());
        return NULL;
    } catch (...) {
        set_err(err, err_size, "chat template init failed: unknown exception");
        return NULL;
    }
}

extern "C" void jerry_native_templates_free(struct jerry_native_templates * tmpls) {
    delete tmpls;
}

extern "C" int jerry_native_apply(
        const struct jerry_native_templates * tmpls,
        const jerry_msg_list_t * messages,
        const jerry_tool_def_t * tools, size_t n_tools,
        bool add_generation_prompt, bool enable_thinking,
        struct jerry_native_params ** out,
        char * err, size_t err_size) {
    if (out) {
        *out = NULL;
    }
    if (err && err_size) {
        err[0] = '\0';
    }
    if (!tmpls || !tmpls->tmpls || !messages || !out) {
        set_err(err, err_size, "invalid native chat apply arguments");
        return -1;
    }
    try {
        common_chat_templates_inputs inputs;
        inputs.messages.reserve(messages->count);
        for (size_t i = 0; i < messages->count; ++i) {
            inputs.messages.push_back(to_common_msg(messages->items[i]));
        }
        inputs.tools.reserve(n_tools);
        for (size_t i = 0; i < n_tools; ++i) {
            const jerry_tool_def_t & td = tools[i];
            common_chat_tool ct;
            ct.name = td.name ? td.name : "";
            ct.description = td.description ? td.description : "";
            ct.parameters = (td.parameters_json && td.parameters_json[0])
                ? td.parameters_json : "{}";
            inputs.tools.push_back(std::move(ct));
        }
        inputs.add_generation_prompt = add_generation_prompt;
        inputs.enable_thinking = enable_thinking;
        inputs.use_jinja = true;
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
        inputs.parallel_tool_calls = tmpls->parallel_tool_calls;
        inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

        jerry_native_params * p = new jerry_native_params();
        try {
            p->cp = common_chat_templates_apply(tmpls->tmpls.get(), inputs);
            p->pp = common_chat_parser_params(p->cp);
            p->pp.parser.load(p->cp.parser);
            p->pp.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
            p->pp.parse_tool_calls = true;

            /* Mirror common/sampling.cpp trigger translation. */
            for (const common_grammar_trigger & trig : p->cp.grammar_triggers) {
                switch (trig.type) {
                    case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                        p->trigger_tokens.push_back((int32_t) trig.token);
                        break;
                    case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                        p->trigger_patterns.push_back(regex_escape(trig.value));
                        break;
                    case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                        p->trigger_patterns.push_back(trig.value);
                        break;
                    case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: {
                        std::string anchored = "^$";
                        if (!trig.value.empty()) {
                            anchored = (trig.value.front() != '^' ? "^" : "")
                                     + trig.value
                                     + (trig.value.back() != '$' ? "$" : "");
                        }
                        p->trigger_patterns.push_back(std::move(anchored));
                        break;
                    }
                    default:
                        break;
                }
            }
            p->additional_stops = p->cp.additional_stops;
            p->preserved_tokens = p->cp.preserved_tokens;
        } catch (...) {
            delete p;
            throw;
        }
        *out = p;
        return 0;
    } catch (const std::exception & e) {
        set_err(err, err_size, std::string("chat template apply failed: ") + e.what());
        return -1;
    } catch (...) {
        set_err(err, err_size, "chat template apply failed: unknown exception");
        return -1;
    }
}

extern "C" void jerry_native_params_free(struct jerry_native_params * p) {
    delete p;
}

extern "C" const char * jerry_native_prompt(const struct jerry_native_params * p) {
    return p ? p->cp.prompt.c_str() : "";
}

extern "C" const char * jerry_native_grammar(const struct jerry_native_params * p) {
    return p ? p->cp.grammar.c_str() : "";
}

extern "C" bool jerry_native_grammar_lazy(const struct jerry_native_params * p) {
    return p ? p->cp.grammar_lazy : false;
}

extern "C" const char * jerry_native_generation_prompt(const struct jerry_native_params * p) {
    return p ? p->cp.generation_prompt.c_str() : "";
}

extern "C" bool jerry_native_supports_thinking(const struct jerry_native_params * p) {
    return p ? p->cp.supports_thinking : false;
}

extern "C" size_t jerry_native_trigger_pattern_count(const struct jerry_native_params * p) {
    return p ? p->trigger_patterns.size() : 0;
}

extern "C" const char * jerry_native_trigger_pattern(const struct jerry_native_params * p, size_t i) {
    return (p && i < p->trigger_patterns.size()) ? p->trigger_patterns[i].c_str() : "";
}

extern "C" size_t jerry_native_trigger_token_count(const struct jerry_native_params * p) {
    return p ? p->trigger_tokens.size() : 0;
}

extern "C" int32_t jerry_native_trigger_token(const struct jerry_native_params * p, size_t i) {
    return (p && i < p->trigger_tokens.size()) ? p->trigger_tokens[i] : 0;
}

extern "C" size_t jerry_native_preserved_token_count(const struct jerry_native_params * p) {
    return p ? p->preserved_tokens.size() : 0;
}

extern "C" const char * jerry_native_preserved_token(const struct jerry_native_params * p, size_t i) {
    return (p && i < p->preserved_tokens.size()) ? p->preserved_tokens[i].c_str() : "";
}

extern "C" size_t jerry_native_stop_count(const struct jerry_native_params * p) {
    return p ? p->additional_stops.size() : 0;
}

extern "C" const char * jerry_native_stop(const struct jerry_native_params * p, size_t i) {
    return (p && i < p->additional_stops.size()) ? p->additional_stops[i].c_str() : "";
}

extern "C" int jerry_native_parse(const struct jerry_native_params * p, const char * text,
                                  bool is_partial, jerry_msg_t * out,
                                  char * err, size_t err_size) {
    if (err && err_size) {
        err[0] = '\0';
    }
    if (out) {
        memset(out, 0, sizeof(*out));
    }
    if (!p || !text || !out) {
        set_err(err, err_size, "invalid native chat parse arguments");
        return -1;
    }
    try {
        const common_chat_msg m = common_chat_parse(text, is_partial, p->pp);
        return fill_jerry_msg(m, out, err, err_size);
    } catch (const std::exception & e) {
        set_err(err, err_size, e.what());
        return -1;
    } catch (...) {
        set_err(err, err_size, "native chat parse failed: unknown exception");
        return -1;
    }
}
