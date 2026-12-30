/* Jerry-3 — C++ shim over the extracted Jinja engine (src/jinja/, from
 * vendor/llama.cpp-omni/common/jinja @ ae64ecf). Keeps all C++/nlohmann
 * details contained; chat.c is the C-facing module. */

#include "chat.h"
#include "chat_internal.h"

#include <nlohmann/json.hpp>

#include "jinja/caps.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"

#include <cstring>
#include <exception>
#include <new>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

struct jerry_chat_template {
    jinja::program prog;
    std::string src;
    std::string bos;
    std::string eos;
    bool add_bos = false;
    jinja::caps caps;
};

static void shim_set_err(char * err, size_t err_size, const std::string & msg) {
    if (err && err_size > 0) {
        snprintf(err, err_size, "%s", msg.c_str());
    }
}

static std::string role_to_string(jerry_role_t role) {
    switch (role) {
        case JERRY_ROLE_SYSTEM: return "system";
        case JERRY_ROLE_USER: return "user";
        case JERRY_ROLE_ASSISTANT: return "assistant";
        case JERRY_ROLE_TOOL: return "tool";
    }
    return "user";
}

/* Mirrors llama.cpp's common_chat_templates_apply_jinja workarounds that apply to
 * the message JSON before it enters the template. */
static void apply_message_workarounds(json & messages, const jinja::caps & caps) {
    // map developer -> system (we never emit developer, kept for parity)
    for (auto & m : messages) {
        if (m.contains("role") && m["role"] == "developer") {
            m["role"] = "system";
        }
    }
    if (!caps.supports_system_role && messages.is_array() && !messages.empty()) {
        if (messages[0].value("role", "") == "system") {
            if (messages.size() > 1) {
                std::string sys = messages[0].value("content", std::string());
                std::string next = messages[1].value("content", std::string());
                messages[1]["content"] = sys + "\n" + next;
                messages.erase(messages.begin());
            } else {
                messages.erase(messages.begin());
            }
        }
    }
}

extern "C" jerry_chat_template_t * jerry_chat_shim_compile(const char * src, const char * bos,
                                                           const char * eos, bool add_bos,
                                                           char * err, size_t err_size) {
    if (!src) {
        shim_set_err(err, err_size, "null template source");
        return nullptr;
    }
    try {
        jerry_chat_template_t * t = new jerry_chat_template();
        t->src = src;
        t->bos = bos ? bos : "";
        t->eos = eos ? eos : "";
        t->add_bos = add_bos;
        jinja::lexer lexer;
        auto lexer_res = lexer.tokenize(t->src);
        t->prog = jinja::parse_from_tokens(lexer_res);
        t->caps = jinja::caps_get(t->prog);
        return t;
    } catch (const std::exception & e) {
        shim_set_err(err, err_size, e.what());
        return nullptr;
    } catch (...) {
        shim_set_err(err, err_size, "unknown exception while compiling chat template");
        return nullptr;
    }
}

extern "C" void jerry_chat_shim_free(jerry_chat_template_t * tmpl) {
    delete tmpl;
}

extern "C" const char * jerry_chat_shim_source(const jerry_chat_template_t * tmpl) {
    return tmpl ? tmpl->src.c_str() : "";
}

extern "C" const char * jerry_chat_shim_bos(const jerry_chat_template_t * tmpl) {
    return tmpl ? tmpl->bos.c_str() : "";
}

extern "C" const char * jerry_chat_shim_eos(const jerry_chat_template_t * tmpl) {
    return tmpl ? tmpl->eos.c_str() : "";
}

extern "C" bool jerry_chat_shim_add_bos(const jerry_chat_template_t * tmpl) {
    return tmpl ? tmpl->add_bos : false;
}

extern "C" int jerry_chat_shim_render(const jerry_chat_template_t * tmpl,
                                      const jerry_msg_t * msgs, size_t n_msgs,
                                      const jerry_tool_def_t * tools, size_t n_tools,
                                      bool add_generation_prompt, int enable_thinking,
                                      char ** out_prompt, char * err, size_t err_size) {
    if (out_prompt) {
        *out_prompt = nullptr;
    }
    if (!tmpl || !out_prompt) {
        shim_set_err(err, err_size, "invalid chat render arguments");
        return 1;
    }
    try {
        json messages = json::array();
        for (size_t i = 0; i < n_msgs; ++i) {
            const jerry_msg_t & m = msgs[i];
            json jm = json::object();
            jm["role"] = role_to_string(m.role);
            jm["content"] = m.content ? m.content : "";
            if (m.reasoning && m.reasoning[0]) {
                jm["reasoning_content"] = m.reasoning;
            }
            if (m.tool_name && m.tool_name[0]) {
                jm["name"] = m.tool_name;
            }
            if (m.tool_call_id && m.tool_call_id[0]) {
                jm["tool_call_id"] = m.tool_call_id;
            }
            if (m.n_tool_calls > 0) {
                json jtc = json::array();
                for (size_t c = 0; c < m.n_tool_calls; ++c) {
                    const jerry_tool_call_t & call = m.tool_calls[c];
                    json args_obj = json::object();
                    for (size_t a = 0; a < call.n_args; ++a) {
                        const jerry_tool_arg_t & arg = call.args[a];
                        args_obj[arg.name ? arg.name : ""] = arg.value ? arg.value : "";
                    }
                    json fn = json::object();
                    fn["name"] = call.name ? call.name : "";
                    if (tmpl->caps.supports_object_arguments) {
                        fn["arguments"] = args_obj;
                    } else {
                        fn["arguments"] = args_obj.dump();
                    }
                    jtc.push_back({
                        {"type", "function"},
                        {"function", fn},
                    });
                }
                jm["tool_calls"] = jtc;
            }
            messages.push_back(jm);
        }

        apply_message_workarounds(messages, tmpl->caps);

        json inp = json::object();
        inp["messages"] = messages;
        inp["bos_token"] = tmpl->bos;
        inp["eos_token"] = tmpl->eos;
        if (enable_thinking >= 0) {
            inp["enable_thinking"] = (enable_thinking != 0);
        }
        if (n_tools > 0 && tools) {
            json jtools = json::array();
            for (size_t i = 0; i < n_tools; ++i) {
                const jerry_tool_def_t & td = tools[i];
                json params = json::object();
                if (td.parameters_json && td.parameters_json[0]) {
                    params = json::parse(td.parameters_json);
                }
                jtools.push_back({
                    {"type", "function"},
                    {"function", {
                        {"name", td.name ? td.name : ""},
                        {"description", td.description ? td.description : ""},
                        {"parameters", params},
                    }},
                });
            }
            inp["tools"] = jtools;
        }
        if (add_generation_prompt) {
            inp["add_generation_prompt"] = true;
        }

        jinja::context ctx(tmpl->src);
        jinja::global_from_json(ctx, inp, /* mark_input */ true);
        jinja::runtime rt(ctx);
        const jinja::value results = rt.execute(tmpl->prog);
        auto parts = jinja::runtime::gather_string_parts(results);
        const std::string out = parts->as_string().str();

        char * buf = (char *) malloc(out.size() + 1);
        if (!buf) {
            shim_set_err(err, err_size, "out of memory");
            return 1;
        }
        memcpy(buf, out.data(), out.size());
        buf[out.size()] = '\0';
        *out_prompt = buf;
        return 0;
    } catch (const std::exception & e) {
        shim_set_err(err, err_size, e.what());
        return 1;
    } catch (...) {
        shim_set_err(err, err_size, "unknown exception while rendering chat template");
        return 1;
    }
}
