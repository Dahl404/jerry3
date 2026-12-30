/* Jerry-3 — CLS memory host module tests (W14, phase 1; no model needed).
 *
 * Exercises memory_open/config from GGUF-style geometry, ingest -> query span
 * retrieval, incremental update, chunked prefill, persistence + isolation,
 * CAPACITY_EXCEEDED escalation, and the pluggable tokenizer seam.
 */
#include "memory.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_failures = 0;
static int g_checks = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { \
        g_failures++; \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

/* Deterministic long prose document (~ nlines*95 B) with planted document IDs
 * and a constraint clause. Avoids code-looking lines so the SiteTable document
 * extractor runs. */
static void build_doc(j3_buf_t *b, int with_orion, int with_vega, int with_constraint,
                      int nlines) {
    j3_buf_init(b);
    j3_buf_append_str(b, "ZZFILLERBEGINZZ audit log entry one routine operation completed.\n");
    for (int i = 0; i < nlines; ++i) {
        if (i == nlines / 3 && with_orion) {
            j3_buf_append_str(b, "CRITICAL RECORD: ORION-7491-ZETA noted for review\n");
        }
        if (i == (2 * nlines) / 3 && with_vega) {
            j3_buf_append_str(b, "CRITICAL RECORD: VEGA-9Q2-KILO noted for review\n");
        }
        if (i == nlines / 2 && with_constraint) {
            j3_buf_append_str(b, "The provider shall not exceed 5000 USD per month.\n");
        }
        j3_buf_appendf(b,
            "routine filler line %02d describes a normal day of ordinary tasks and quiet notes.\n",
            i);
    }
    j3_buf_append_str(b, "ZZFILLERENDZZ end of audit log entry.\n");
}

static void default_cfg(memory_config_t *cfg, uint32_t layers, uint32_t d_model,
                        uint32_t ctx_tokens) {
    memory_geometry_t geom;
    geom.vocab_size = 256u;
    geom.num_layers = layers;
    geom.d_model = d_model;
    geom.context_tokens = ctx_tokens;
    memory_config_default(cfg, &geom);
}

static void test_config_and_empty_query(void) {
    int f0 = g_failures;
    memory_geometry_t geom = {256u, 2u, 64u, 4096u};
    memory_config_t cfg;
    memory_config_default(&cfg, &geom);
    /* W34: reference CLS-v2 budget = fixed 32 MiB independent of n_ctx. */
    CHECK(cfg.budget_bytes == (uint64_t) CLSV2_DEFAULT_BUDGET_BYTES,
          "budget = fixed CLS default 32 MiB (independent of context)");
    CHECK(cfg.max_context_tokens == 4096u, "retrieval cap = 4096 hippocampus tokens (JERRY3_HIPPO_TOKENS)");
    CHECK(cfg.ingest_chunk_bytes == 4096u, "default ingest chunk");
    CHECK(cfg.ttt_steps == 0, "default engine TTT off (per-layer TTT via GPU-TTT)");
    CHECK(cfg.targets == NULL && cfg.num_targets == 0, "default targets unset (geometry fallback)");
    CHECK(cfg.budget_bytes == memory_budget_for_geometry(&geom), "budget helper matches");
    memory_geometry_t big = {256u, 32u, 2048u, 131072u};
    CHECK(memory_budget_for_geometry(&big) == CLSV2_DEFAULT_BUDGET_BYTES,
          "budget independent of a 128K context (still 32 MiB)");
    memory_geometry_t tiny = {256u, 1u, 64u, 16u};
    CHECK(memory_budget_for_geometry(&tiny) == CLSV2_DEFAULT_BUDGET_BYTES,
          "budget independent of a tiny context (still 32 MiB)");

    char err[256];
    memory_t *mem = NULL;
    CHECK(memory_open(&cfg, &mem, err, sizeof(err)) == 0, "memory_open default config");
    if (!mem) return;
    memory_status_t st;
    memory_status(mem, &st);
    CHECK(st.vocab_size == 256u, "byte-mode effective vocab 256");
    CHECK(st.tokenizer_vocab == 256u, "geometry vocab recorded");
    CHECK(st.num_layers == 2u && st.d_model == 64u, "geometry recorded");
    CHECK(st.context_tokens == 4096u, "context window recorded");
    CHECK(st.budget_bytes == cfg.budget_bytes, "status budget");
    CHECK(st.ttt_steps == 0u, "status TTT steps = 0 (engine TTT off)");
    CHECK(st.neocortex_targets == 4u, "2 default LoRA targets per layer");
    CHECK(!st.has_register && st.register_bytes == 0, "empty memory has no register");

    memory_context_t ctx;
    CHECK(memory_query(mem, "anything", &ctx) == -1, "query before ingest fails");
    CHECK(memory_last_error(mem)[0] != '\0', "last_error set");
    memory_close(mem);

    memory_config_t bad;
    default_cfg(&bad, 1u, 32u, 1024u);
    memory_geometry_t gsmall = {16u, 1u, 32u, 1024u};
    bad.geometry = gsmall;
    mem = NULL;
    CHECK(memory_open(&bad, &mem, err, sizeof(err)) == -1, "byte tokenizer needs vocab >= 256");
    CHECK(mem == NULL, "failed open leaves out NULL");

    /* W26: memory_config_t.ttt_steps plumbing (0 = off, 1..8 explicit). */
    memory_config_t tcfg;
    default_cfg(&tcfg, 1u, 32u, 4096u);
    tcfg.ttt_steps = 0;
    mem = NULL;
    CHECK(memory_open(&tcfg, &mem, err, sizeof(err)) == 0, "memory_open ttt_steps=0");
    if (mem) {
        memory_status(mem, &st);
        CHECK(st.ttt_steps == 0u, "ttt_steps=0 disables CLS Stage-2 TTT");
        memory_close(mem);
    }
    tcfg.ttt_steps = 3;
    mem = NULL;
    CHECK(memory_open(&tcfg, &mem, err, sizeof(err)) == 0, "memory_open ttt_steps=3");
    if (mem) {
        memory_status(mem, &st);
        CHECK(st.ttt_steps == 3u, "ttt_steps=3 applied");
        memory_close(mem);
    }
    tcfg.ttt_steps = 99;
    mem = NULL;
    CHECK(memory_open(&tcfg, &mem, err, sizeof(err)) == 0, "memory_open ttt_steps=99");
    if (mem) {
        memory_status(mem, &st);
        CHECK(st.ttt_steps == 8u, "ttt_steps clamped to 8");
        memory_close(mem);
    }

    /* W29: explicit budget_bytes above the CLS default is clamped (env override path). */
    memory_config_t bcfg;
    default_cfg(&bcfg, 1u, 32u, 4096u);
    bcfg.budget_bytes = (uint64_t)CLSV2_DEFAULT_BUDGET_BYTES * 2u;
    mem = NULL;
    CHECK(memory_open(&bcfg, &mem, err, sizeof(err)) == 0, "memory_open huge budget");
    if (mem) {
        memory_status(mem, &st);
        CHECK(st.budget_bytes == (uint64_t)CLSV2_DEFAULT_BUDGET_BYTES,
              "budget_bytes clamped to CLS default 32 MiB");
        memory_close(mem);
    }
    bcfg.budget_bytes = 4096u;
    mem = NULL;
    CHECK(memory_open(&bcfg, &mem, err, sizeof(err)) == 0, "memory_open small budget");
    if (mem) {
        memory_status(mem, &st);
        CHECK(st.budget_bytes == 4096u, "explicit small budget honoured (env override path)");
        memory_close(mem);
    }

    if (g_failures == f0) printf("[PASS] test_config_and_empty_query\n");
    else printf("[FAIL] test_config_and_empty_query\n");
}

static void test_ingest_query_span(void) {
    int f0 = g_failures;
    memory_config_t cfg;
    default_cfg(&cfg, 1u, 64u, 4096u);
    cfg.budget_bytes = 8192u; /* hi budget 819 -> capacity (819-148)/1 = 671 tokens */
    cfg.repo_id = "jerry3/test";
    cfg.ingest_chunk_bytes = 4096u; /* whole doc in one prefill */
    char err[256];
    memory_t *mem = NULL;
    CHECK(memory_open(&cfg, &mem, err, sizeof(err)) == 0, "memory_open");
    if (!mem) return;

    j3_buf_t doc;
    build_doc(&doc, 1, 0, 1, 32);
    /* role prefix "user: " adds 6 bytes; doc ends with '\n' so no extra newline */
    size_t expect_tokens = doc.len + 6u;
    CHECK(memory_ingest(mem, "user", doc.data) == 0, "memory_ingest");

    memory_status_t st;
    memory_status(mem, &st);
    CHECK(st.has_register, "register created");
    CHECK(st.ingest_calls == 1u, "ingest call counted");
    CHECK(st.chunks_applied == 1u, "single chunk prefill");
    CHECK(st.ingest_tokens == expect_tokens, "all bytes tokenized (byte tokenizer)");
    CHECK(st.register_bytes > 0 && st.register_bytes <= cfg.budget_bytes, "register O(1) within budget");
    CHECK(st.register_bytes == st.neocortex_bytes + st.hippocampus_bytes, "register = neo + hip");
    CHECK(st.hippocampus_bytes <= cfg.budget_bytes / 10u, "hippocampus <= 10% budget");
    CHECK(st.hippocampus_capacity == 671u, "hippocampus capacity from budget (byte width 1)");
    CHECK(st.hippocampus_tokens > 0 && st.hippocampus_tokens <= st.hippocampus_capacity,
          "hippocampus token count bounded");
    CHECK(st.retained_spans >= 1u, "salient plugin spans retained");
    CHECK(st.evicted_spans >= 1u, "long doc evicted some spans (selection non-trivial)");

    memory_context_t ctx;
    CHECK(memory_query(mem, "What does the record say about ORION-7491-ZETA?", &ctx) == 0,
          "memory_query");
    if (ctx.text) {
        CHECK(strstr(ctx.text, "ORION-7491-ZETA") != NULL, "retrieved context contains expected span");
        CHECK(strstr(ctx.text, "CRITICAL RECORD") != NULL, "span text includes record line");
        CHECK(strstr(ctx.text, "ZZFILLERENDZZ") != NULL, "recency tail retained");
        CHECK(strstr(ctx.text, "ZZFILLERBEGINZZ") == NULL, "early filler evicted (bounded memory)");
        CHECK(ctx.bytes == ctx.tokens, "byte tokenizer decode length");
        CHECK(ctx.bytes < doc.len, "retrieved context smaller than full document");
        CHECK(ctx.tokens == st.hippocampus_tokens, "returns whole hippocampus (under context cap)");
        CHECK(!ctx.truncated, "not truncated under max_context_tokens");
        CHECK(ctx.spill.status == CLSV2_SPILL_WITHIN_CAPACITY, "spill within capacity");
        CHECK(!ctx.needs_exact, "no escalation needed");
        CHECK(!ctx.spill.evicted_symbol_hit, "ORION not an evicted symbol");
    }
    memory_context_free(&ctx);

    /* Constraint span also retained and retrievable. */
    CHECK(memory_query(mem, "Does the provider exceed 5000 USD per month?", &ctx) == 0,
          "query constraint");
    if (ctx.text) {
        CHECK(strstr(ctx.text, "5000 USD") != NULL, "constraint span retained");
    }
    memory_context_free(&ctx);

    memory_status(mem, &st);
    CHECK(st.query_calls == 2u, "query call count");
    CHECK(st.session_materialized, "session materialized once");
    CHECK(st.has_last_spill && st.last_spill_status == (uint32_t)CLSV2_SPILL_WITHIN_CAPACITY,
          "status records last spill");

    /* Incremental update: critical diff merges into base; anchors preserved. */
    CHECK(memory_update(mem, "CRITICAL RECORD: VEGA-9Q2-KILO noted for review\n") == 0,
          "memory_update critical");
    memory_status(mem, &st);
    CHECK(st.update_calls == 1u, "update call counted");
    CHECK(st.chunks_applied == 2u, "update applied as incremental chunk");
    CHECK(st.register_bytes <= cfg.budget_bytes, "register bounded after update");
    CHECK(!st.session_materialized, "session invalidated by update");

    CHECK(memory_query(mem, "where is ORION-7491-ZETA?", &ctx) == 0, "query ORION after update");
    if (ctx.text) {
        CHECK(strstr(ctx.text, "ORION-7491-ZETA") != NULL, "base anchor ORION preserved across update");
        CHECK(strstr(ctx.text, "VEGA-9Q2-KILO") != NULL, "critical diff span merged");
    }
    memory_context_free(&ctx);

    /* Non-critical boilerplate diff must not evict anchors. */
    const char * boring = "tool: routine build output: all targets compiled with no warnings at all.\n";
    CHECK(memory_ingest_text(mem, boring) == 0, "memory_ingest_text");
    memory_status(mem, &st);
    CHECK(st.ingest_calls == 2u && st.update_calls == 1u, "ingest_text counted as ingest");
    CHECK(st.register_bytes <= cfg.budget_bytes, "register bounded after boilerplate");
    CHECK(memory_query(mem, "ORION-7491-ZETA or VEGA-9Q2-KILO?", &ctx) == 0, "query after boring diff");
    if (ctx.text) {
        CHECK(strstr(ctx.text, "ORION-7491-ZETA") != NULL, "anchor survives boilerplate diff");
        CHECK(strstr(ctx.text, "VEGA-9Q2-KILO") != NULL, "VEGA survives boilerplate diff");
    }
    memory_context_free(&ctx);

    j3_buf_free(&doc);
    memory_close(mem);
    if (g_failures == f0)
        printf("[PASS] test_ingest_query_span (register %llu B <= 8192 B)\n",
               (unsigned long long)st.register_bytes);
    else
        printf("[FAIL] test_ingest_query_span\n");
}

static void test_chunked_prefill(void) {
    int f0 = g_failures;
    memory_config_t cfg;
    default_cfg(&cfg, 1u, 64u, 4096u);
    cfg.budget_bytes = 8192u;
    cfg.repo_id = "jerry3/test";
    cfg.ingest_chunk_bytes = 200u; /* force external chunking */
    char err[256];
    memory_t *mem = NULL;
    CHECK(memory_open(&cfg, &mem, err, sizeof(err)) == 0, "memory_open chunked");
    if (!mem) return;

    j3_buf_t doc;
    build_doc(&doc, 1, 0, 0, 32);
    CHECK(memory_ingest_text(mem, doc.data) == 0, "chunked ingest");
    memory_status_t st;
    memory_status(mem, &st);
    CHECK(st.chunks_applied >= 10u, "doc split into multiple CLS chunk applies");
    CHECK(st.ingest_tokens == doc.len, "chunked ingest token total");
    CHECK(st.register_bytes > 0 && st.register_bytes <= cfg.budget_bytes, "bounded register");
    CHECK(st.has_register, "register from first chunk");
    memory_context_t ctx;
    CHECK(memory_query(mem, "what is ORION-7491-ZETA?", &ctx) == 0, "query after chunked ingest");
    if (ctx.text) {
        CHECK(strstr(ctx.text, "ORION-7491-ZETA") != NULL, "salient span survives chunked prefill");
    }
    memory_context_free(&ctx);
    memory_close(mem);
    j3_buf_free(&doc);
    if (g_failures == f0)
        printf("[PASS] test_chunked_prefill (%llu chunks of <=200 B)\n",
               (unsigned long long)st.chunks_applied);
    else
        printf("[FAIL] test_chunked_prefill\n");
}

static void test_persist_load(void) {
    int f0 = g_failures;
    memory_config_t cfg;
    default_cfg(&cfg, 1u, 64u, 4096u);
    cfg.budget_bytes = 8192u;
    cfg.repo_id = "jerry3/test";
    char err[256];
    memory_t *mem = NULL;
    CHECK(memory_open(&cfg, &mem, err, sizeof(err)) == 0, "memory_open persist");
    if (!mem) return;
    j3_buf_t doc;
    build_doc(&doc, 1, 1, 1, 24);
    CHECK(memory_ingest(mem, "user", doc.data) == 0, "ingest before persist");
    memory_status_t st1;
    memory_status(mem, &st1);
    CHECK(st1.has_register, "populated register");

    char dir_tmpl[] = "test_memory_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp");
    if (!dir) {
        memory_close(mem);
        j3_buf_free(&doc);
        return;
    }
    CHECK(memory_persist(mem, dir) == 0, "memory_persist");
    char path[4096];
    snprintf(path, sizeof(path), "%s/cls_register.bin", dir);
    struct stat fst;
    CHECK(stat(path, &fst) == 0 && fst.st_size > 0, "register file written");

    memory_t *mem2 = NULL;
    CHECK(memory_open(&cfg, &mem2, err, sizeof(err)) == 0, "open second memory");
    if (mem2) {
        CHECK(memory_load(mem2, dir, err, sizeof(err)) == 0, "memory_load");
        memory_status_t st2;
        memory_status(mem2, &st2);
        CHECK(st2.has_register, "loaded register present");
        CHECK(st2.register_bytes == st1.register_bytes, "loaded register same O(1) size");
        CHECK(st2.hippocampus_tokens == st1.hippocampus_tokens, "loaded token count");
        memory_context_t ctx;
        CHECK(memory_query(mem2, "what is ORION-7491-ZETA?", &ctx) == 0, "query loaded memory");
        if (ctx.text) {
            CHECK(strstr(ctx.text, "ORION-7491-ZETA") != NULL, "loaded memory returns expected span");
            CHECK(strstr(ctx.text, "VEGA-9Q2-KILO") != NULL, "loaded memory keeps second ID");
        }
        memory_context_free(&ctx);
        /* A loaded register can be updated incrementally (isolation intact). */
        CHECK(memory_update(mem2, "CRITICAL RECORD: LYRA-7X4-MU noted for review\n") == 0,
              "update loaded register");
        memory_close(mem2);
    }

    /* Wrong repo id must fail closed via HMAC isolation check. */
    memory_config_t cfg3 = cfg;
    cfg3.repo_id = "jerry3/other-session";
    memory_t *mem3 = NULL;
    CHECK(memory_open(&cfg3, &mem3, err, sizeof(err)) == 0, "open wrong-repo memory");
    if (mem3) {
        err[0] = '\0';
        CHECK(memory_load(mem3, dir, err, sizeof(err)) == -1, "load wrong repo fails");
        CHECK(strstr(err, "isolation") != NULL, "isolation failure reported");
        memory_status_t st3;
        memory_status(mem3, &st3);
        CHECK(!st3.has_register, "failed load leaves memory empty");
        memory_close(mem3);
    }

    unlink(path);
    rmdir(dir);
    memory_close(mem);
    j3_buf_free(&doc);
    if (g_failures == f0) printf("[PASS] test_persist_load (round-trip + wrong-repo isolation fail-closed)\n");
    else printf("[FAIL] test_persist_load\n");
}

static void test_capacity_escalation(void) {
    int f0 = g_failures;
    memory_config_t cfg;
    default_cfg(&cfg, 1u, 64u, 4096u);
    cfg.budget_bytes = 2048u; /* hip 204 -> capacity (204-148)/1 = 56 tokens */
    cfg.repo_id = "jerry3/test";
    cfg.ingest_chunk_bytes = 4096u;
    char err[256];
    memory_t *mem = NULL;
    CHECK(memory_open(&cfg, &mem, err, sizeof(err)) == 0, "memory_open tiny");
    if (!mem) return;

    j3_buf_t doc;
    build_doc(&doc, 1, 0, 1, 32);
    CHECK(memory_ingest_text(mem, doc.data) == 0, "ingest into tiny register");
    memory_status_t st;
    memory_status(mem, &st);
    CHECK(st.hippocampus_capacity == 56u, "tiny capacity");
    CHECK(st.register_bytes <= cfg.budget_bytes, "register within tiny budget");
    CHECK(st.evicted_symbols >= 1u, "critical symbols evicted into Bloom");

    memory_context_t ctx;
    CHECK(memory_query(mem, "what is ORION-7491-ZETA?", &ctx) == 0, "query evicted symbol");
    CHECK(ctx.needs_exact, "spill escalates: needs_exact");
    CHECK(ctx.spill.status == CLSV2_SPILL_CAPACITY_EXCEEDED, "CAPACITY_EXCEEDED status");
    CHECK(ctx.spill.should_escalate_to_ol, "should_escalate_to_ol set");
    CHECK(ctx.spill.evicted_symbol_hit, "evicted ORION symbol hit");
    CHECK(ctx.tokens <= 56u, "context still bounded");
    CHECK(ctx.num_query_symbols >= 1u, "query symbols exposed on memory_context");
    {
        bool found_orion = false, orion_evicted = false, any_evicted = false;
        for (size_t i = 0; i < ctx.num_query_symbols; ++i) {
            if (strcmp(ctx.query_symbols[i], "ORION-7491-ZETA") == 0) {
                found_orion = true;
                orion_evicted = ctx.query_symbol_evicted[i];
            }
            if (ctx.query_symbol_evicted[i]) any_evicted = true;
        }
        CHECK(found_orion, "ORION-7491-ZETA exposed as query symbol");
        CHECK(orion_evicted, "ORION-7491-ZETA flagged as evicted-symbol Bloom hit");
        CHECK(any_evicted, "at least one query symbol flagged evicted on needs_exact");
    }
    if (ctx.text) {
        CHECK(strstr(ctx.text, "ORION-7491-ZETA") == NULL,
              "evicted span not silently returned (fail-closed)");
    }
    memory_context_free(&ctx);

    /* Unrelated query stays within capacity (no evicted symbol hit). */
    CHECK(memory_query(mem, "what is ZZFILLER-END9-0000?", &ctx) == 0, "query unrelated symbol");
    CHECK(!ctx.spill.evicted_symbol_hit, "unrelated identifier not an evicted hit");
    CHECK(ctx.num_query_symbols >= 1u, "unrelated query symbol exposed");
    {
        bool found = false, any_evicted = false;
        for (size_t i = 0; i < ctx.num_query_symbols; ++i) {
            if (strcmp(ctx.query_symbols[i], "ZZFILLER-END9-0000") == 0) found = true;
            if (ctx.query_symbol_evicted[i]) any_evicted = true;
        }
        CHECK(found, "ZZFILLER-END9-0000 exposed as query symbol");
        CHECK(!any_evicted, "unrelated identifier not flagged evicted");
    }
    memory_context_free(&ctx);

    memory_close(mem);
    j3_buf_free(&doc);
    if (g_failures == f0) printf("[PASS] test_capacity_escalation (cap 56 tokens, evicted ORION hit -> CAPACITY_EXCEEDED)\n");
    else printf("[FAIL] test_capacity_escalation\n");
}

/* ---- W30: in-register output-weight LoRA export ------------------------ */

static int out_lora_eval_salience(void *ctx, const int32_t *tokens, size_t len,
                                  const clsv2_salience_config_t *scfg,
                                  clsv2_salience_step_t *out_steps) {
    (void) ctx; (void) tokens; (void) scfg;
    for (size_t i = 0; i < len; ++i) {
        out_steps[i].surprisal_bits = 2.0f;
        out_steps[i].entropy_bits = 1.0f;
        out_steps[i].top2_mass = 0.90f;
        out_steps[i].topk_mass = 0.95f;
        out_steps[i].bimodal_fork = 0.0f;
        out_steps[i].oligomodal_fork = 0.0f;
        out_steps[i].raw_fork_score = 0.0f;
        out_steps[i].raw_violation_ratio = 0.0f;
    }
    return 0;
}

static int out_lora_ttt_step(void *ctx, const int32_t *chunk_tokens, size_t chunk_len,
                             clsv2_lora_adapter_t *adapters, size_t num_targets,
                             float eff_lr, float lora_scale, float weight_decay,
                             float grad_clip, float *out_loss,
                             const float *w_chunk_opt) {
    (void) ctx; (void) chunk_tokens; (void) chunk_len; (void) eff_lr;
    (void) lora_scale; (void) weight_decay; (void) grad_clip; (void) w_chunk_opt;
    if (!adapters || num_targets == 0 || !adapters[0].A || !adapters[0].B) {
        return -1;
    }
    clsv2_lora_adapter_t *ad = &adapters[0];
    for (uint32_t r = 0; r < ad->rank; ++r) {
        ad->A[(size_t) r * ad->d_in + (r % ad->d_in)] += 0.01f;
    }
    for (uint32_t o = 0; o < ad->d_out; ++o) {
        ad->B[(size_t) o * ad->rank + (o % ad->rank)] += 0.01f;
    }
    if (out_loss) *out_loss = 1.0f;
    return 0;
}

static size_t count_nonzero(const float *v, size_t n) {
    size_t nz = 0;
    for (size_t i = 0; i < n; ++i) {
        if (v[i] != 0.0f) ++nz;
    }
    return nz;
}

static void test_export_output_lora(void) {
    int f0 = g_failures;
    const uint32_t d_in = 8u, d_out = 256u;
    clsv2_target_spec_t target;
    memset(&target, 0, sizeof(target));
    snprintf(target.name, sizeof(target.name), "output.weight");
    target.d_in = d_in;
    target.d_out = d_out;

    clsv2_backend_t be;
    memset(&be, 0, sizeof(be));
    be.targets = &target;
    be.num_targets = 1u;
    be.eval_salience = out_lora_eval_salience;
    be.ttt_step = out_lora_ttt_step;

    memory_geometry_t geom = {256u, 1u, d_in, 4096u};
    memory_config_t cfg;
    memory_config_default(&cfg, &geom);
    cfg.budget_bytes = 4096u; /* rank 15 for the 8x256 output target */
    cfg.repo_id = "jerry3/test";
    cfg.backend = &be;
    cfg.ttt_steps = 1;
    char err[256];
    memory_t *mem = NULL;
    CHECK(memory_open(&cfg, &mem, err, sizeof(err)) == 0, "memory_open output-lora backend");
    if (!mem) return;

    /* No register: rank query fails, adapters returns 1, is_zero true. */
    uint32_t rk = 99;
    size_t nt = 99, nads = 0;
    clsv2_lora_adapter_t *ads = NULL;
    CHECK(memory_neocortex_rank(mem, &rk, &nt) == 1, "rank query without register returns 1");
    CHECK(memory_neocortex_adapters(mem, &ads, &nads) == 1 && ads == NULL && nads == 0,
          "adapters without register returns 1");
    CHECK(memory_neocortex_is_zero(mem), "is_zero true before any register");
    const int32_t *hids = NULL;
    size_t hn = 99;
    CHECK(memory_hippocampus_tokens(mem, &hids, &hn) == 1 && hids == NULL && hn == 0,
          "hippocampus tokens without register returns 1");

    CHECK(memory_ingest(mem, "user", "My name is Ada. Remember it.") == 0,
          "ingest with TTT backend");
    const uint64_t v1 = memory_neocortex_version(mem);
    CHECK(v1 > 0, "version bumped by prefill/update_diff TTT");
    memory_status_t st;
    memory_status(mem, &st);
    CHECK(st.neocortex_rank > 0, "neocortex plan has a rank");
    CHECK(st.neocortex_bytes > 0, "neocortex packed bytes");
    CHECK(memory_neocortex_rank(mem, &rk, &nt) == 0 && rk == st.neocortex_rank && nt == 1u,
          "rank/targets match plan after TTT");
    CHECK(!memory_neocortex_is_zero(mem), "is_zero false after TTT step");
    CHECK(memory_hippocampus_tokens(mem, &hids, &hn) == 0 && hn > 0 && hids != NULL,
          "hippocampus tokens exposed after ingest");

    CHECK(memory_neocortex_adapters(mem, &ads, &nads) == 0 && nads == 1u,
          "adapters unpacked after TTT");
    CHECK(ads && ads[0].rank == rk && ads[0].d_in == d_in && ads[0].d_out == d_out &&
          ads[0].A && ads[0].B, "adapter shape matches target");
    if (ads) {
        CHECK(count_nonzero(ads[0].A, (size_t) rk * d_in) > 0, "unpacked A non-zero");
        CHECK(count_nonzero(ads[0].B, (size_t) rk * d_out) > 0, "unpacked B non-zero");
    }

    /* Store roundtrip: store(adapters, is_zero=false) -> unpack returns the same
     * A/B up to INT8 quantization. */
    CHECK(memory_neocortex_store(mem, ads, nads, false) == 0, "store adapters into register");
    CHECK(memory_neocortex_version(mem) > v1, "store bumps neocortex version");
    clsv2_lora_adapter_t *ads2 = NULL;
    size_t nads2 = 0;
    CHECK(memory_neocortex_adapters(mem, &ads2, &nads2) == 0 && nads2 == 1u &&
          ads2 && ads2[0].rank == rk && ads2[0].d_in == d_in && ads2[0].d_out == d_out,
          "re-unpack after store");
    if (ads && ads2) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < (size_t) rk * d_in; ++i) {
            const double d = (double) ads2[0].A[i] - (double) ads[0].A[i];
            num += d * d;
            den += (double) ads[0].A[i] * (double) ads[0].A[i];
        }
        for (size_t i = 0; i < (size_t) rk * d_out; ++i) {
            const double d = (double) ads2[0].B[i] - (double) ads[0].B[i];
            num += d * d;
            den += (double) ads[0].B[i] * (double) ads[0].B[i];
        }
        CHECK(den > 0.0 && num <= 0.05 * den, "INT8 roundtrip relative error <= 5%");
    }
    memory_adapters_free(ads, nads);
    memory_adapters_free(ads2, nads2);
    ads = NULL;
    ads2 = NULL;
    /* Isolation refresh: an incremental update must succeed after the host
     * replaced the packed neocortex (the tag covers the neocortex bytes). */
    CHECK(memory_update(mem, "later text after a host-side neocortex store") == 0,
          "update_diff succeeds after memory_neocortex_store (isolation refreshed)");

    /* Persist -> load in a fresh handle: adapters survive. */
    char dir_tmpl[] = "test_memory_lora_XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    CHECK(dir != NULL, "mkdtemp neocortex adapters");
    if (dir) {
        CHECK(memory_persist(mem, dir) == 0, "persist neocortex register");
        memory_t *mem2 = NULL;
        CHECK(memory_open(&cfg, &mem2, err, sizeof(err)) == 0, "open second neocortex memory");
        if (mem2) {
            CHECK(memory_load(mem2, dir, err, sizeof(err)) == 0, "load neocortex register");
            CHECK(memory_neocortex_version(mem2) > 0, "version bumped by memory_load");
            clsv2_lora_adapter_t *la = NULL;
            size_t ln = 0;
            CHECK(memory_neocortex_adapters(mem2, &la, &ln) == 0 && ln == 1u && la != NULL,
                  "loaded register unpacks adapter");
            if (la) {
                CHECK(la[0].rank == rk && la[0].d_in == d_in && la[0].d_out == d_out &&
                      count_nonzero(la[0].B, (size_t) rk * d_out) > 0,
                      "loaded adapter shape + non-zero B");
            }
            memory_adapters_free(la, ln);
            memory_close(mem2);
        }
        char path[4096];
        snprintf(path, sizeof(path), "%s/cls_register.bin", dir);
        unlink(path);
        rmdir(dir);
    }
    memory_close(mem);

    /* Zero register (engine TTT off): is_zero true, unpack gives B=0; a store
     * with non-zero B flips is_zero false. */
    cfg.ttt_steps = 0;
    memory_t *memz = NULL;
    CHECK(memory_open(&cfg, &memz, err, sizeof(err)) == 0, "open zero-register memory");
    if (memz) {
        CHECK(memory_ingest(memz, "user", "My name is Ada. Remember it.") == 0,
              "ingest without engine TTT");
        CHECK(memory_neocortex_is_zero(memz), "zero register reports is_zero");
        CHECK(memory_neocortex_rank(memz, &rk, &nt) == 0 && rk > 0 && nt == 1u,
              "zero register still has a planned rank");
        clsv2_lora_adapter_t *za = NULL;
        size_t zn = 0;
        CHECK(memory_neocortex_adapters(memz, &za, &zn) == 0 && zn == 1u && za != NULL,
              "zero register unpacks (B = 0)");
        if (za) {
            CHECK(count_nonzero(za[0].B, (size_t) rk * d_out) == 0,
                  "is_zero unpack gives B all zero");
            za[0].B[0] = 0.25f;
            const uint64_t vz = memory_neocortex_version(memz);
            CHECK(memory_neocortex_store(memz, za, zn, false) == 0,
                  "store non-zero adapters into zero register");
            CHECK(memory_neocortex_version(memz) > vz, "store bumps version");
            CHECK(!memory_neocortex_is_zero(memz), "is_zero cleared after store");
        }
        memory_adapters_free(za, zn);
        memory_close(memz);
    }
    if (g_failures == f0) printf("[PASS] test_export_output_lora (W34 adapters: rank/unpack/store/roundtrip + persist/load + zero)\n");
    else printf("[FAIL] test_export_output_lora\n");
}

/* ---- pluggable tokenizer seam: byte shifted to model-like token ids ---- */
typedef struct { int32_t base; } shift_tok_t;

static int shift_tokenize(void *ud, const char *text, size_t len,
                          int32_t **out_tokens, size_t *out_n) {
    shift_tok_t *c = (shift_tok_t *)ud;
    int32_t *t = (int32_t *)malloc(len * sizeof(int32_t));
    if (!t && len > 0) return -1;
    for (size_t i = 0; i < len; ++i) t[i] = c->base + (int32_t)(uint8_t)text[i];
    *out_tokens = t;
    *out_n = len;
    return 0;
}

static int shift_detokenize(void *ud, const int32_t *tokens, size_t n,
                            char **out_text, size_t *out_len) {
    shift_tok_t *c = (shift_tok_t *)ud;
    char *s = (char *)malloc(n + 1u);
    if (!s) return -1;
    for (size_t i = 0; i < n; ++i) {
        /* separator token for vocab > 256 is 0; render it as newline */
        s[i] = (tokens[i] == 0) ? '\n' : (char)(uint8_t)(tokens[i] - c->base);
    }
    s[n] = '\0';
    *out_text = s;
    *out_len = n;
    return 0;
}

static void test_tokenizer_seam(void) {
    int f0 = g_failures;
    shift_tok_t tokctx = {1000};
    memory_tokenizer_t tok = {shift_tokenize, shift_detokenize, &tokctx};
    memory_geometry_t geom = {2000u, 1u, 32u, 4096u};
    memory_config_t cfg;
    memory_config_default(&cfg, &geom);
    cfg.budget_bytes = 8192u; /* word width 4: cap (819-148)/4 = 167 tokens */
    cfg.repo_id = "jerry3/test";
    cfg.tokenizer = &tok;
    char err[256];
    memory_t *mem = NULL;
    CHECK(memory_open(&cfg, &mem, err, sizeof(err)) == 0, "memory_open custom tokenizer");
    if (!mem) return;
    memory_status_t st;
    memory_status(mem, &st);
    CHECK(st.vocab_size == 2000u && st.tokenizer_vocab == 2000u, "model vocab used");

    j3_buf_t doc;
    build_doc(&doc, 1, 0, 1, 14);
    CHECK(memory_ingest_text(mem, doc.data) == 0, "ingest via custom tokenizer");
    memory_status(mem, &st);
    CHECK(st.has_register && st.register_bytes <= cfg.budget_bytes, "bounded register");
    CHECK(st.hippocampus_capacity == 167u, "int32 token width capacity");
    CHECK(st.hippocampus_tokens > 0 && st.hippocampus_tokens <= 167u, "token count bounded");
    memory_context_t ctx;
    CHECK(memory_query(mem, "what is ORION-7491-ZETA?", &ctx) == 0, "query via custom tokenizer");
    if (ctx.text) {
        CHECK(strstr(ctx.text, "ORION-7491-ZETA") != NULL, "detokenized span contains expected ID");
        CHECK(!ctx.needs_exact, "within capacity");
    }
    memory_context_free(&ctx);
    memory_close(mem);
    j3_buf_free(&doc);
    if (g_failures == f0) printf("[PASS] test_tokenizer_seam (custom tokenizer, vocab 2000, width 4)\n");
    else printf("[FAIL] test_tokenizer_seam\n");
}


/* `test_memory --demo`: model-free demonstration of ingest -> query and the
 * retrieved span inserted as a bounded memory block in an agent prompt. */
static int run_demo(void) {
    memory_config_t cfg;
    default_cfg(&cfg, 1u, 64u, 4096u);
    cfg.budget_bytes = 8192u;
    cfg.repo_id = "jerry3/demo";
    char err[256];
    memory_t *mem = NULL;
    if (memory_open(&cfg, &mem, err, sizeof(err)) != 0) {
        fprintf(stderr, "demo: %s\n", err);
        return 1;
    }
    j3_buf_t doc;
    build_doc(&doc, 1, 1, 1, 32);
    if (memory_ingest(mem, "user", doc.data) != 0) {
        fprintf(stderr, "demo: ingest failed: %s\n", memory_last_error(mem));
        memory_close(mem);
        j3_buf_free(&doc);
        return 1;
    }
    memory_status_t st;
    memory_status(mem, &st);
    const char *prompt = "What does the record say about ORION-7491-ZETA?";
    memory_context_t ctx;
    if (memory_query(mem, prompt, &ctx) != 0) {
        fprintf(stderr, "demo: query failed: %s\n", memory_last_error(mem));
        memory_close(mem);
        j3_buf_free(&doc);
        return 1;
    }
    bool have = ctx.text && strstr(ctx.text, "ORION-7491-ZETA") != NULL;
    printf("[demo] document: %zu bytes ingested into CLS register\n", doc.len);
    printf("[demo] geometry: vocab=%u layers=%u d_model=%u context_tokens=%u\n",
           st.tokenizer_vocab, st.num_layers, st.d_model, st.context_tokens);
    printf("[demo] register: %llu B (budget %llu B) neo=%llu B hip=%llu B rank=%u\n",
           (unsigned long long)st.register_bytes, (unsigned long long)st.budget_bytes,
           (unsigned long long)st.neocortex_bytes, (unsigned long long)st.hippocampus_bytes,
           st.neocortex_rank);
    printf("[demo] hippocampus: %u/%u tokens, retained_spans=%u evicted_spans=%u evicted_symbols=%u\n",
           st.hippocampus_tokens, st.hippocampus_capacity, st.retained_spans,
           st.evicted_spans, st.evicted_symbols);
    printf("[demo] spill: %s (needs_exact=%d evicted_hit=%d fill=%.3f)\n",
           clsv2_spill_status_name((clsv2_spill_status_t)ctx.spill.status),
           ctx.needs_exact ? 1 : 0, ctx.spill.evicted_symbol_hit ? 1 : 0,
           (double)ctx.spill.bloom_fill_ratio);
    printf("[demo] query: \"%s\"\n", prompt);
    printf("[demo] retrieved span present: %s (context %zu bytes, %s full document)\n",
           have ? "YES" : "NO", ctx.bytes, ctx.bytes < doc.len ? "smaller than" : "equals");
    printf("[demo] assembled prompt with bounded memory block:\n");
    printf("----- prompt begin -----\n");
    printf("<memory>\n%s\n</memory>\n%s\n", ctx.text ? ctx.text : "", prompt);
    printf("----- prompt end -----\n");
    memory_context_free(&ctx);
    memory_close(mem);
    j3_buf_free(&doc);
    return have ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--demo") == 0) {
        return run_demo();
    }
    test_config_and_empty_query();
    test_ingest_query_span();
    test_chunked_prefill();
    test_persist_load();
    test_capacity_escalation();
    test_export_output_lora();
    test_tokenizer_seam();
    printf("memory tests: %d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("ALL memory TESTS PASSED.\n");
    }
    return g_failures == 0 ? 0 : 1;
}
