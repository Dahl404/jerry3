/* Jerry-3 — CLS escalation exact-excerpt tests (W29; model-free).
 *
 * Exercises src/escalate.{c,h}: bounded excerpt extraction around a target
 * symbol (line + ±context, cap), symbol priority, no-hit, long-line window,
 * line-boundary snapping, and the bounded from-file re-read. */
#include "escalate.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

static void test_text_excerpt(void) {
    int f0 = g_failures;
    j3_buf_t b;
    j3_buf_init(&b);
    j3_buf_append_str(&b, "ZZFIRSTLINEZZ alpha\n");
    for (int i = 0; i < 40; ++i) {
        j3_buf_appendf(&b, "filler line %02d of ordinary notes without identifiers\n", i);
        if (i == 20) {
            j3_buf_append_str(&b, "CRITICAL RECORD: ORION-7491-ZETA noted for review\n");
        }
    }
    j3_buf_append_str(&b, "ZZLASTLINEZZ omega\n");

    const char *syms[2] = { "ORION-7491-ZETA" };
    char out[ESCALATE_EXCERPT_MAX + 1];
    char sym[ESCALATE_SYMBOL_MAX];
    int n = escalate_extract_excerpt(b.data, b.len, syms, 1, out, sizeof(out),
                                     sym, sizeof(sym));
    CHECK(n > 0, "excerpt extracted for ORION");
    CHECK(n <= (int)ESCALATE_EXCERPT_MAX, "excerpt within hard cap");
    CHECK((size_t)n == strlen(out), "excerpt length matches strlen");
    CHECK(strstr(out, "ORION-7491-ZETA") != NULL, "excerpt contains symbol");
    CHECK(strstr(out, "CRITICAL RECORD") != NULL, "excerpt contains containing line");
    CHECK(strcmp(sym, "ORION-7491-ZETA") == 0, "matched symbol reported");
    CHECK(strstr(out, "ZZFIRSTLINEZZ") == NULL, "far head line not included");
    CHECK(strstr(out, "ZZLASTLINEZZ") == NULL, "far tail line not included");
    /* Both ends of a multi-line excerpt sit on line boundaries of the source. */
    const char *in_text = strstr(b.data, out);
    CHECK(in_text != NULL, "excerpt is a verbatim slice of the source");
    if (in_text) {
        const size_t off = (size_t)(in_text - b.data);
        CHECK(off == 0 || b.data[off - 1u] == '\n', "excerpt starts at a line start");
        const char *after = b.data + off + (size_t)n;
        CHECK(*after == '\0' || *after == '\n', "excerpt ends at a line end");
    }

    /* Priority: absent symbol skipped, present symbol matched; first present wins. */
    const char *syms2[3] = { "MISSING-0000-AAA", "ORION-7491-ZETA", "CRITICAL" };
    n = escalate_extract_excerpt(b.data, b.len, syms2, 3, out, sizeof(out),
                                 sym, sizeof(sym));
    CHECK(n > 0 && strcmp(sym, "ORION-7491-ZETA") == 0, "absent symbol skipped");
    const char *syms3[2] = { "CRITICAL", "ORION-7491-ZETA" };
    n = escalate_extract_excerpt(b.data, b.len, syms3, 2, out, sizeof(out),
                                 sym, sizeof(sym));
    CHECK(n > 0 && strcmp(sym, "CRITICAL") == 0, "priority order respected");

    /* No hit -> -1, matched symbol cleared. */
    snprintf(sym, sizeof(sym), "stale");
    const char *syms_none[1] = { "ABSENT-9999-ZZZ" };
    n = escalate_extract_excerpt(b.data, b.len, syms_none, 1, out, sizeof(out),
                                 sym, sizeof(sym));
    CHECK(n == -1, "no target symbol -> -1");
    CHECK(sym[0] == '\0', "matched symbol cleared on miss");

    /* Degenerate arguments. */
    CHECK(escalate_extract_excerpt(NULL, 0, syms, 1, out, sizeof(out), NULL, 0) == -1,
          "null text rejected");
    CHECK(escalate_extract_excerpt(b.data, b.len, syms, 1, out, 1, NULL, 0) == -1,
          "tiny output buffer rejected");
    j3_buf_free(&b);
    if (g_failures == f0) printf("[PASS] test_text_excerpt\n");
    else printf("[FAIL] test_text_excerpt\n");
}

static void test_long_line_window(void) {
    int f0 = g_failures;
    /* Single ~3000-char line: containing line > cap -> window centered on symbol. */
    j3_buf_t b;
    j3_buf_init(&b);
    for (int i = 0; i < 1500; ++i) j3_buf_append_char(&b, 'x');
    j3_buf_append_str(&b, " ORION-7491-ZETA ");
    for (int i = 0; i < 1500; ++i) j3_buf_append_char(&b, 'y');
    j3_buf_append_char(&b, '\n');

    const char *syms[1] = { "ORION-7491-ZETA" };
    char out[ESCALATE_EXCERPT_MAX + 1];
    char sym[ESCALATE_SYMBOL_MAX];
    int n = escalate_extract_excerpt(b.data, b.len, syms, 1, out, sizeof(out),
                                     sym, sizeof(sym));
    CHECK(n > 0 && n <= (int)ESCALATE_EXCERPT_MAX, "long-line excerpt within cap");
    CHECK(strstr(out, "ORION-7491-ZETA") != NULL, "long-line window keeps symbol");
    const char *hit = strstr(out, "ORION-7491-ZETA");
    if (hit) {
        const size_t before = (size_t)(hit - out);
        const size_t after = strlen(out) - before - strlen("ORION-7491-ZETA");
        CHECK(before > 100 && after > 100, "long-line window centered on symbol");
    }
    j3_buf_free(&b);
    if (g_failures == f0) printf("[PASS] test_long_line_window\n");
    else printf("[FAIL] test_long_line_window\n");
}

static void test_small_cap_and_context_snap(void) {
    int f0 = g_failures;
    /* Symbol line is short; context is trimmed so a small output cap still fits. */
    j3_buf_t b;
    j3_buf_init(&b);
    j3_buf_append_str(&b, "short line before\nORION-7491-ZETA\nshort line after\n");
    const char *syms[1] = { "ORION-7491-ZETA" };
    char out[64];
    char sym[ESCALATE_SYMBOL_MAX];
    int n = escalate_extract_excerpt(b.data, b.len, syms, 1, out, sizeof(out),
                                     sym, sizeof(sym));
    CHECK(n > 0 && n < 64, "small out_cap respected");
    CHECK(strstr(out, "ORION-7491-ZETA") != NULL, "symbol kept under small cap");
    CHECK((size_t)n == strlen(out), "small-cap excerpt NUL-terminated");
    j3_buf_free(&b);

    /* Context start snaps forward to the next line start (never mid-line). */
    j3_buf_free(&b);
    j3_buf_init(&b);
    for (int i = 0; i < 30; ++i) {
        j3_buf_appendf(&b, "line %02d with enough characters to occupy a full row of the log\n", i);
    }
    j3_buf_append_str(&b, "CRITICAL RECORD: ORION-7491-ZETA noted for review\n");
    for (int i = 0; i < 30; ++i) {
        j3_buf_appendf(&b, "tail %02d with enough characters to occupy a full row of the log\n", i);
    }
    char out_big[ESCALATE_EXCERPT_MAX + 1];
    n = escalate_extract_excerpt(b.data, b.len, syms, 1, out_big, sizeof(out_big),
                                 sym, sizeof(sym));
    CHECK(n > 0 && n <= (int)ESCALATE_EXCERPT_MAX, "multi-line excerpt bounded");
    const char *in_text = strstr(b.data, out_big);
    CHECK(in_text != NULL, "verbatim slice");
    if (in_text) {
        const size_t off = (size_t)(in_text - b.data);
        CHECK(off == 0 || b.data[off - 1u] == '\n', "context snapped to line start");
        const char *hit = strstr(out_big, "ORION-7491-ZETA");
        CHECK(hit != NULL, "multi-line excerpt contains symbol");
        if (hit) {
            const size_t before = (size_t)(hit - out_big);
            CHECK(before <= ESCALATE_CONTEXT_CHARS + 120u, "preceding context bounded");
        }
        const char *after = b.data + off + (size_t) n;
        CHECK(*after == '\0' || *after == '\n', "context ends at a line end");
    }
    j3_buf_free(&b);
    if (g_failures == f0) printf("[PASS] test_small_cap_and_context_snap\n");
    else printf("[FAIL] test_small_cap_and_context_snap\n");
}

static void test_from_file(void) {
    int f0 = g_failures;
    char tmpl_a[] = "test_escalate_a_XXXXXX";
    int fd_a = mkstemp(tmpl_a);
    CHECK(fd_a >= 0, "mkstemp A");
    if (fd_a < 0) return;
    close(fd_a);
    FILE *f = fopen(tmpl_a, "wb");
    CHECK(f != NULL, "open A");
    if (f) {
        for (int i = 0; i < 900; ++i) {
            fprintf(f, "filler line %04d of a reasonably long ordinary log file entry\n", i);
            if (i == 450) {
                fprintf(f, "CRITICAL RECORD: ORION-7491-ZETA noted for review\n");
            }
        }
        fclose(f);
    }
    const char *syms[1] = { "ORION-7491-ZETA" };
    char out[ESCALATE_EXCERPT_MAX + 1];
    char sym[ESCALATE_SYMBOL_MAX];
    int n = escalate_extract_from_file(tmpl_a, syms, 1, 0, out, sizeof(out),
                                       sym, sizeof(sym));
    CHECK(n > 0, "from_file excerpt found within first 512 KB");
    CHECK(strstr(out, "ORION-7491-ZETA") != NULL, "from_file excerpt contains symbol");
    CHECK(strcmp(sym, "ORION-7491-ZETA") == 0, "from_file matched symbol");
    const char *syms_none[1] = { "ABSENT-9999-ZZZ" };
    CHECK(escalate_extract_from_file(tmpl_a, syms_none, 1, 0, out, sizeof(out),
                                     NULL, 0) == -1, "from_file no symbol -> -1");

    /* Symbol beyond the read bound (file > ESCALATE_FILE_MAX_BYTES) is missed. */
    char tmpl_b[] = "test_escalate_b_XXXXXX";
    int fd_b = mkstemp(tmpl_b);
    CHECK(fd_b >= 0, "mkstemp B");
    if (fd_b >= 0) {
        close(fd_b);
        f = fopen(tmpl_b, "wb");
        CHECK(f != NULL, "open B");
        if (f) {
            const size_t filler = 560u * 1024u;
            for (size_t i = 0; i < filler; i += 32u) {
                fputs("0123456789abcdef0123456789abcdef", f);
            }
            fputs("\nCRITICAL RECORD: ORION-7491-ZETA noted for review\n", f);
            fclose(f);
            CHECK(escalate_extract_from_file(tmpl_b, syms, 1, 0, out, sizeof(out),
                                             NULL, 0) == -1,
                  "symbol past 512 KB bound not found");
        }
        unlink(tmpl_b);
    }

    CHECK(escalate_extract_from_file("/nonexistent/jerry3/no-such-file", syms, 1, 0,
                                     out, sizeof(out), NULL, 0) == -1,
          "missing file -> -1");
    unlink(tmpl_a);
    if (g_failures == f0) printf("[PASS] test_from_file (512 KB bound)\n");
    else printf("[FAIL] test_from_file\n");
}

int main(void) {
    test_text_excerpt();
    test_long_line_window();
    test_small_cap_and_context_snap();
    test_from_file();
    printf("escalate tests: %d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("ALL escalate TESTS PASSED.\n");
    }
    return g_failures == 0 ? 0 : 1;
}
