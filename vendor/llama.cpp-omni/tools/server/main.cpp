#include "common.h"
#include "arg.h"
#include "log.h"
#include "llama.h"
#include "server-context.h"
#include "server-http.h"
#ifdef LLAMA_SERVER_HAS_CLSV2
#include "clsv2.h"
#endif

#include <atomic>
#include <csignal>
#include <functional>
#include <unistd.h>

// Minimal OpenAI-compatible HTTP server for local use (e.g. pi agent provider).
// Uses the maintained server_context + server_routes + server_http_context from this
// fork; the old monolithic tools/server/server.cpp was abandoned and no longer compiles
// (it references a pre-DSpark common_params API).

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

static void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        _exit(1);
    }
    shutdown_handler(signal);
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    common_init();

    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INF("system info: %s\n", common_params_get_system_info(params).c_str());

    server_context      ctx_server;
    server_http_context ctx_http;

    if (!ctx_server.load_model(params)) {
        LOG_ERR("%s: model loading failed\n", __func__);
        llama_backend_free();
        return 1;
    }

    if (!ctx_http.init(params)) {
        LOG_ERR("%s: http init failed\n", __func__);
        llama_backend_free();
        return 1;
    }

    server_routes routes(params, ctx_server);
    routes.update_meta(ctx_server);

    // API routes (OpenAI-compatible subset + llama.cpp extras)
    ctx_http.get ("/health",              routes.get_health);
    ctx_http.get ("/v1/health",           routes.get_health);
    ctx_http.get ("/metrics",             routes.get_metrics);
    ctx_http.get ("/props",               routes.get_props);
    ctx_http.post("/props",               routes.post_props);
    ctx_http.post("/completion",          routes.post_completions);
    ctx_http.post("/completions",         routes.post_completions);
    ctx_http.post("/v1/completions",      routes.post_completions_oai);
    ctx_http.post("/chat/completions",    routes.post_chat_completions);
    ctx_http.post("/v1/chat/completions", routes.post_chat_completions);
    ctx_http.post("/infill",              routes.post_infill);
    ctx_http.post("/embedding",           routes.post_embeddings);
    ctx_http.post("/embeddings",          routes.post_embeddings);
    ctx_http.post("/v1/embeddings",       routes.post_embeddings_oai);
    ctx_http.post("/rerank",              routes.post_rerank);
    ctx_http.post("/reranking",           routes.post_rerank);
    ctx_http.post("/v1/rerank",           routes.post_rerank);
    ctx_http.post("/v1/reranking",        routes.post_rerank);
    ctx_http.post("/tokenize",            routes.post_tokenize);
    ctx_http.post("/detokenize",          routes.post_detokenize);
    ctx_http.post("/apply-template",      routes.post_apply_template);
    ctx_http.get ("/lora-adapters",       routes.get_lora_adapters);
    ctx_http.post("/lora-adapters",       routes.post_lora_adapters);
    ctx_http.get ("/slots",               routes.get_slots);
    ctx_http.post("/slots/:id_slot",      routes.post_slots);
    ctx_http.get ("/models",              routes.get_models);
    ctx_http.get ("/v1/models",           routes.get_models);
    ctx_http.get ("/api/tags",            routes.get_models);
#ifdef LLAMA_SERVER_HAS_CLSV2
    ctx_http.get ("/clsv2/status", [](const server_http_req &) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "application/json; charset=utf-8";
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "{\"status\":\"ready\",\"clsv2_version\":\"%d.%d.%d\",\"default_budget_bytes\":%u}",
                 CLSV2_VERSION_MAJOR, CLSV2_VERSION_MINOR, CLSV2_VERSION_PATCH,
                 (unsigned)CLSV2_DEFAULT_BUDGET_BYTES);
        res->data = buf;
        return res;
    });
#endif

    if (!ctx_http.start()) {
        LOG_ERR("%s: http server start failed\n", __func__);
        ctx_server.terminate();
        llama_backend_free();
        return 1;
    }

    ctx_http.is_ready.store(true);
    LOG_INF("%s: server listening on %s\n", __func__, ctx_http.listening_address.c_str());

    shutdown_handler = [&](int) {
        ctx_server.terminate();
        ctx_http.stop();
    };

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
    struct sigaction sa;
    sa.sa_handler = signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
#endif

    // blocks until terminate()
    ctx_server.start_loop();

    ctx_http.stop();
    llama_backend_free();
    return 0;
}
