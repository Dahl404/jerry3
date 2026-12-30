/* SPDX-License-Identifier: LicenseRef-MITNC-1.0
 *
 * C11/AArch64-NEON port and Android work for Jerry-3 (Dahl404,
 * github.com/Dahl404), derived from the Hybrid CLS-v2 reference design
 * (github.com/Symbolia-Assurance/hybrid-cls-v2). MITNC-1.0 applies.
 *
 * Stage 1 auxiliaries ported from router.py / semantic_salience.py:
 *   - A5 : SiteTableExtractor (lexical + document extractors) and the
 *          intrinsic/plugin candidate merge.
 *   - A6 : char<->token mapping (_char_to_tok_span + offset index semantics).
 *   - A19: structural noise char mask (_detect_structural_noise_char_mask).
 *   - A21 residual: local_spike (UUID/hex literal boost for the spike channel).
 *
 * The extractors are regex-driven. This file embeds a compact backtracking regex
 * engine covering the Python `re` subset those patterns use (classes, groups,
 * alternation, quantifiers, anchors, \b, IGNORECASE / MULTILINE) and matches over
 * UTF-8-decoded codepoints, so offsets are Python `str` character offsets.
 *
 * NOT ported: SiteTableExtractor._extract_python_ast (needs a Python parser). For
 * inputs that are wholly valid Python (<= 250k chars) the reference's AST first-pass
 * changes some symbol names (guard_L vs pred_L, return_True vs return_L) and admits
 * leading-underscore UPPER constants. Documented in docs/FEEDBACK.md.
 */

#include "clsv2.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ===================================================================== */
/* UTF-8 decode -> codepoints (errors="ignore", like Python's decode)     */
/* ===================================================================== */

static size_t utf8_decode(const uint8_t *b, size_t n, uint32_t *out) {
    size_t i = 0, o = 0;
    while (i < n) {
        uint8_t c = b[i];
        if (c < 0x80u) { out[o++] = c; i++; continue; }
        size_t need = 0; uint32_t cp = 0;
        if ((c & 0xE0u) == 0xC0u) { need = 1; cp = c & 0x1Fu; }
        else if ((c & 0xF0u) == 0xE0u) { need = 2; cp = c & 0x0Fu; }
        else if ((c & 0xF8u) == 0xF0u) { need = 3; cp = c & 0x07u; }
        else { i++; continue; } /* invalid lead byte: ignore */
        if (i + need >= n) { i++; continue; }
        size_t k; int ok = 1;
        for (k = 1; k <= need; ++k) {
            uint8_t cc = b[i + k];
            if ((cc & 0xC0u) != 0x80u) { ok = 0; break; }
            cp = (cp << 6) | (uint32_t)(cc & 0x3Fu);
        }
        if (!ok) { i++; continue; }
        out[o++] = cp;
        i += need + 1;
    }
    return o;
}

static int cp_is_space(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}
static int cp_is_word(uint32_t c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
}
static int cp_is_digit(uint32_t c) { return c >= '0' && c <= '9'; }
static int cp_is_alpha(uint32_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static uint32_t cp_tolower(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32u : c; }
static int cp_is_upper(uint32_t c) { return c >= 'A' && c <= 'Z'; }
static int cp_is_lower(uint32_t c) { return c >= 'a' && c <= 'z'; }

/* ===================================================================== */
/* Minimal backtracking regex engine (Python re subset)                   */
/* ===================================================================== */

#define RX_MAX_NODES 512
#define RX_MAX_INST  1024

enum {
    RX_EMPTY = 0, RX_CHAR, RX_ANY, RX_CLASS, RX_ALT, RX_SEQ, RX_REP, RX_GROUP,
    RX_BOL, RX_EOL, RX_WORDB, RX_NWORDB
};

typedef struct rx_node {
    uint8_t  type;
    uint8_t  neg;
    uint16_t group;
    int16_t  a, b;
    int16_t  rmin, rmax;   /* rmax < 0 = unbounded */
    uint8_t  set[32];
} rx_node_t;

enum { RX_I_CLASS = 0, RX_I_ANY, RX_I_SPLIT, RX_I_JMP, RX_I_SAVE, RX_I_MATCH,
       RX_I_BOL, RX_I_EOL, RX_I_WORDB, RX_I_NWORDB };

typedef struct rx_inst {
    uint8_t  op;
    uint8_t  neg;
    uint8_t  icase;
    uint8_t  multiline;
    uint16_t group;
    int16_t  x, y;
    uint8_t  set[32];
} rx_inst_t;

typedef struct rx_prog {
    rx_inst_t *code;
    int n, cap;
    int ngroups;
    int icase, multiline;
    int ok;
} rx_prog_t;

typedef struct {
    const char *p;
    int icase;
    rx_node_t nodes[RX_MAX_NODES];
    int n;
    int ngroups;
    int err;
} rx_parse_t;

static void bset_add(uint8_t *s, unsigned c) {
    if (c < 256u) s[c >> 3] |= (uint8_t)(1u << (c & 7u));
}
static int bset_has(const uint8_t *s, unsigned c) {
    return c < 256u && ((s[c >> 3] >> (c & 7u)) & 1u);
}
static void bset_union(uint8_t *dst, const uint8_t *src) {
    for (int i = 0; i < 32; ++i) dst[i] |= src[i];
}
static void bset_case_close(uint8_t *s) {
    for (unsigned c = 'a'; c <= 'z'; ++c) {
        if (bset_has(s, c) || bset_has(s, c - 32u)) { bset_add(s, c); bset_add(s, c - 32u); }
    }
}

static int rx_new_node(rx_parse_t *P, int type) {
    if (P->n >= RX_MAX_NODES) { P->err = 1; return -1; }
    int id = P->n++;
    memset(&P->nodes[id], 0, sizeof(rx_node_t));
    P->nodes[id].type = (uint8_t)type;
    P->nodes[id].a = P->nodes[id].b = -1;
    return id;
}

/* class membership set for escapes \s \d \w (and their negated forms) */
static int rx_escape_set(char e, uint8_t *set, int *neg_out) {
    memset(set, 0, 32);
    *neg_out = 0;
    if (e == 's' || e == 'S') {
        bset_add(set, ' '); bset_add(set, '\t'); bset_add(set, '\n');
        bset_add(set, '\r'); bset_add(set, '\f'); bset_add(set, '\v');
        if (e == 'S') *neg_out = 1;
        return 1;
    }
    if (e == 'd' || e == 'D') {
        for (unsigned c = '0'; c <= '9'; ++c) bset_add(set, c);
        if (e == 'D') *neg_out = 1;
        return 1;
    }
    if (e == 'w' || e == 'W') {
        for (unsigned c = 'a'; c <= 'z'; ++c) { bset_add(set, c); bset_add(set, c - 32u); }
        for (unsigned c = '0'; c <= '9'; ++c) bset_add(set, c);
        bset_add(set, '_');
        if (e == 'W') *neg_out = 1;
        return 1;
    }
    return 0;
}

static int rx_esc_char(char e) {
    switch (e) {
        case 'n': return '\n';
        case 't': return '\t';
        case 'r': return '\r';
        case 'f': return '\f';
        case 'v': return '\v';
        default: return (int)(unsigned char)e;
    }
}

static int rx_parse_alt(rx_parse_t *P);

static int rx_parse_class(rx_parse_t *P) {
    int id = rx_new_node(P, RX_CLASS);
    if (id < 0) return -1;
    uint8_t set[32];
    memset(set, 0, sizeof(set));
    int neg = 0;
    if (*P->p == '^') { neg = 1; P->p++; }
    int first = 1;
    while (*P->p && (*P->p != ']' || first)) {
        first = 0;
        uint32_t c0 = 0;
        uint8_t tmp[32]; int tneg = 0;
        int have_c0 = 0;
        if (*P->p == '\\') {
            char e = P->p[1];
            if (!e) break;
            P->p += 2;
            if (rx_escape_set(e, tmp, &tneg)) {
                if (tneg) { /* negated escape inside class: approximate by union of complement */
                    memset(tmp, 0, 32);
                    for (unsigned c = 0; c < 128; ++c) {
                        uint8_t one[32]; int n1 = 0;
                        rx_escape_set(e, one, &n1);
                        if (!bset_has(one, c)) bset_add(tmp, c);
                    }
                }
                bset_union(set, tmp);
                continue;
            }
            c0 = (uint32_t)rx_esc_char(e);
            have_c0 = 1;
        } else {
            c0 = (uint32_t)(unsigned char)*P->p;
            P->p++;
            have_c0 = 1;
        }
        if (have_c0) {
            if (*P->p == '-' && P->p[1] && P->p[1] != ']') {
                P->p++;
                uint32_t c1;
                if (*P->p == '\\') {
                    char e = P->p[1];
                    P->p += 2;
                    c1 = (uint32_t)rx_esc_char(e);
                } else {
                    c1 = (uint32_t)(unsigned char)*P->p;
                    P->p++;
                }
                for (uint32_t c = c0; c <= c1 && c < 256u; ++c) bset_add(set, c);
            } else {
                bset_add(set, c0);
            }
        }
    }
    if (*P->p == ']') P->p++;
    if (P->icase) bset_case_close(set);
    memcpy(P->nodes[id].set, set, 32);
    P->nodes[id].neg = (uint8_t)neg;
    return id;
}

static int rx_parse_atom(rx_parse_t *P) {
    char c = *P->p;
    if (c == '\0') return -1;
    if (c == '(') {
        P->p++;
        int cap = 1;
        if (P->p[0] == '?' && P->p[1] == ':') { cap = 0; P->p += 2; }
        else if (P->p[0] == '?') { return -1; } /* lookahead etc. unsupported */
        int g = 0;
        if (cap) g = ++P->ngroups;
        int inner = rx_parse_alt(P);
        if (P->err) return -1;
        if (*P->p == ')') P->p++;
        if (!cap) return inner;
        int id = rx_new_node(P, RX_GROUP);
        if (id < 0) return -1;
        P->nodes[id].a = (int16_t)inner;
        P->nodes[id].group = (uint16_t)g;
        return id;
    }
    if (c == '[') { P->p++; return rx_parse_class(P); }
    if (c == '.') { P->p++; return rx_new_node(P, RX_ANY); }
    if (c == '^') { P->p++; return rx_new_node(P, RX_BOL); }
    if (c == '$') { P->p++; return rx_new_node(P, RX_EOL); }
    if (c == '\\') {
        char e = P->p[1];
        if (!e) { P->p++; return -1; }
        P->p += 2;
        if (e == 'b') return rx_new_node(P, RX_WORDB);
        if (e == 'B') return rx_new_node(P, RX_NWORDB);
        uint8_t set[32]; int neg = 0;
        if (rx_escape_set(e, set, &neg)) {
            int id = rx_new_node(P, RX_CLASS);
            if (id < 0) return -1;
            memcpy(P->nodes[id].set, set, 32);
            P->nodes[id].neg = (uint8_t)neg;
            return id;
        }
        int id = rx_new_node(P, RX_CHAR);
        if (id < 0) return -1;
        bset_add(P->nodes[id].set, (unsigned)rx_esc_char(e));
        return id;
    }
    P->p++;
    int id = rx_new_node(P, RX_CHAR);
    if (id < 0) return -1;
    bset_add(P->nodes[id].set, (unsigned char)c);
    if (P->icase) bset_case_close(P->nodes[id].set);
    return id;
}

static int rx_parse_rep(rx_parse_t *P) {
    int atom = rx_parse_atom(P);
    if (atom < 0 || P->err) return atom;
    char c = *P->p;
    int rmin = -1, rmax = -1;
    if (c == '*') { rmin = 0; rmax = -1; P->p++; }
    else if (c == '+') { rmin = 1; rmax = -1; P->p++; }
    else if (c == '?') { rmin = 0; rmax = 1; P->p++; }
    else if (c == '{') {
        const char *q = P->p + 1;
        int m = 0, n = 0, seen = 0, has_comma = 0;
        while (*q >= '0' && *q <= '9') { m = m * 10 + (*q - '0'); q++; seen = 1; }
        if (*q == ',') { has_comma = 1; q++;
            if (*q == '}') { n = -1; }
            else { while (*q >= '0' && *q <= '9') { n = n * 10 + (*q - '0'); q++; } }
        } else { n = m; }
        if (seen && *q == '}') {
            P->p = q + 1;
            rmin = m; rmax = has_comma ? n : m;
        }
    }
    if (rmin < 0) return atom;
    int id = rx_new_node(P, RX_REP);
    if (id < 0) return -1;
    P->nodes[id].a = (int16_t)atom;
    P->nodes[id].rmin = (int16_t)rmin;
    P->nodes[id].rmax = (int16_t)rmax;
    return id;
}

static int rx_parse_seq(rx_parse_t *P) {
    int first = -1, last = -1;
    while (*P->p && *P->p != '|' && *P->p != ')') {
        int item = rx_parse_rep(P);
        if (P->err) return -1;
        if (item < 0) break;
        if (first < 0) first = item;
        else {
            int seq = rx_new_node(P, RX_SEQ);
            if (seq < 0) return -1;
            P->nodes[seq].a = (int16_t)first;
            P->nodes[seq].b = (int16_t)item;
            first = seq;
        }
        last = item;
    }
    (void)last;
    if (first < 0) return rx_new_node(P, RX_EMPTY);
    return first;
}

static int rx_parse_alt(rx_parse_t *P) {
    int seq = rx_parse_seq(P);
    if (P->err) return -1;
    while (*P->p == '|') {
        P->p++;
        int rhs = rx_parse_seq(P);
        if (P->err) return -1;
        int id = rx_new_node(P, RX_ALT);
        if (id < 0) return -1;
        P->nodes[id].a = (int16_t)seq;
        P->nodes[id].b = (int16_t)rhs;
        seq = id;
    }
    return seq;
}

static int rx_emit(rx_prog_t *pg, rx_inst_t ins) {
    if (pg->n >= pg->cap) {
        int nc = pg->cap ? pg->cap * 2 : 64;
        rx_inst_t *p = (rx_inst_t *)realloc(pg->code, (size_t)nc * sizeof(rx_inst_t));
        if (!p) { pg->ok = 0; return -1; }
        pg->code = p; pg->cap = nc;
    }
    pg->code[pg->n] = ins;
    return pg->n++;
}

typedef struct { rx_prog_t *pg; const rx_node_t *nodes; } rx_emit_ctx_t;

static void rx_emit_node(rx_emit_ctx_t *E, int id) {
    rx_prog_t *pg = E->pg;
    const rx_node_t *nd = &E->nodes[id];
    rx_inst_t ins;
    memset(&ins, 0, sizeof(ins));
    ins.icase = (uint8_t)pg->icase;
    ins.multiline = (uint8_t)pg->multiline;
    switch (nd->type) {
        case RX_EMPTY: break;
        case RX_CHAR:
        case RX_CLASS:
            ins.op = RX_I_CLASS;
            ins.neg = nd->neg;
            memcpy(ins.set, nd->set, 32);
            rx_emit(pg, ins);
            break;
        case RX_ANY: ins.op = RX_I_ANY; rx_emit(pg, ins); break;
        case RX_BOL: ins.op = RX_I_BOL; rx_emit(pg, ins); break;
        case RX_EOL: ins.op = RX_I_EOL; rx_emit(pg, ins); break;
        case RX_WORDB: ins.op = RX_I_WORDB; rx_emit(pg, ins); break;
        case RX_NWORDB: ins.op = RX_I_NWORDB; rx_emit(pg, ins); break;
        case RX_SEQ:
            rx_emit_node(E, nd->a);
            rx_emit_node(E, nd->b);
            break;
        case RX_GROUP: {
            rx_inst_t sv; memset(&sv, 0, sizeof(sv));
            sv.op = RX_I_SAVE; sv.group = (uint16_t)(nd->group * 2 - 1);
            rx_emit(pg, sv);
            rx_emit_node(E, nd->a);
            sv.group = (uint16_t)(nd->group * 2);
            rx_emit(pg, sv);
            break;
        }
        case RX_ALT: {
            rx_inst_t sp; memset(&sp, 0, sizeof(sp));
            sp.op = RX_I_SPLIT;
            int split_at = rx_emit(pg, sp);
            int a_start = pg->n;
            rx_emit_node(E, nd->a);
            rx_inst_t jm; memset(&jm, 0, sizeof(jm));
            jm.op = RX_I_JMP;
            int jmp_at = rx_emit(pg, jm);
            int b_start = pg->n;
            rx_emit_node(E, nd->b);
            int end_at = pg->n;
            pg->code[split_at].x = (int16_t)a_start;
            pg->code[split_at].y = (int16_t)b_start;
            pg->code[jmp_at].x = (int16_t)end_at;
            break;
        }
        case RX_REP: {
            int i;
            for (i = 0; i < nd->rmin; ++i) rx_emit_node(E, nd->a);
            if (nd->rmax < 0) {
                rx_inst_t sp; memset(&sp, 0, sizeof(sp));
                sp.op = RX_I_SPLIT;
                int at = rx_emit(pg, sp);
                pg->code[at].x = (int16_t)(at + 1);
                rx_emit_node(E, nd->a);
                rx_inst_t jm; memset(&jm, 0, sizeof(jm));
                jm.op = RX_I_JMP; jm.x = (int16_t)at;
                rx_emit(pg, jm);
                pg->code[at].y = (int16_t)pg->n;
            } else {
                for (i = nd->rmin; i < nd->rmax; ++i) {
                    rx_inst_t sp; memset(&sp, 0, sizeof(sp));
                    sp.op = RX_I_SPLIT;
                    int at = rx_emit(pg, sp);
                    pg->code[at].x = (int16_t)(at + 1);
                    rx_emit_node(E, nd->a);
                    pg->code[at].y = (int16_t)pg->n;
                }
            }
            break;
        }
        default: break;
    }
}

static void rx_compile(rx_prog_t *pg, const char *pattern, int icase, int multiline) {
    memset(pg, 0, sizeof(*pg));
    pg->icase = icase;
    pg->multiline = multiline;
    rx_parse_t P;
    memset(&P, 0, sizeof(P));
    P.p = pattern;
    P.icase = icase;
    int root = rx_parse_alt(&P);
    if (P.err || root < 0) { pg->ok = 0; return; }
    pg->ngroups = P.ngroups;
    rx_emit_ctx_t E = { pg, P.nodes };
    rx_emit_node(&E, root);
    rx_inst_t m; memset(&m, 0, sizeof(m)); m.op = RX_I_MATCH;
    rx_emit(pg, m);
    pg->ok = pg->n > 0;
}

typedef struct {
    const uint32_t *s;
    int n;
    const rx_prog_t *pg;
    int caps[32];
    int endpos;
    long steps;
} rx_match_t;

static int rx_run(rx_match_t *m, int pc, int pos) {
    if (++m->steps > 4000000L) return 0;
    const rx_inst_t *ins = &m->pg->code[pc];
    switch (ins->op) {
        case RX_I_CLASS: {
            if (pos >= m->n) return 0;
            uint32_t c = m->s[pos];
            int in;
            if (c < 256u) in = bset_has(ins->set, c);
            else in = 0;
            if (ins->neg) in = !in;
            if (!in) return 0;
            return rx_run(m, pc + 1, pos + 1);
        }
        case RX_I_ANY:
            if (pos >= m->n || m->s[pos] == '\n') return 0;
            return rx_run(m, pc + 1, pos + 1);
        case RX_I_SPLIT:
            if (rx_run(m, ins->x, pos)) return 1;
            return rx_run(m, ins->y, pos);
        case RX_I_JMP:
            return rx_run(m, ins->x, pos);
        case RX_I_SAVE: {
            int g = ins->group;
            if (g >= 32) return rx_run(m, pc + 1, pos);
            int old = m->caps[g];
            m->caps[g] = pos;
            if (rx_run(m, pc + 1, pos)) return 1;
            m->caps[g] = old;
            return 0;
        }
        case RX_I_BOL: {
            int ok = (pos == 0) || (ins->multiline && m->s[pos - 1] == '\n');
            if (!ok) return 0;
            return rx_run(m, pc + 1, pos);
        }
        case RX_I_EOL: {
            int ok = (pos == m->n) || (m->s[pos] == '\n') ||
                     (!ins->multiline && pos == m->n - 1 && m->s[pos] == '\n');
            if (!ok) return 0;
            return rx_run(m, pc + 1, pos);
        }
        case RX_I_WORDB:
        case RX_I_NWORDB: {
            int pw = (pos > 0) && cp_is_word(m->s[pos - 1]);
            int nw = (pos < m->n) && cp_is_word(m->s[pos]);
            int b = (pw != nw);
            if (ins->op == RX_I_NWORDB) b = !b;
            if (!b) return 0;
            return rx_run(m, pc + 1, pos);
        }
        case RX_I_MATCH:
            m->endpos = pos;
            return 1;
        default:
            return 0;
    }
}

static int rx_search(const rx_prog_t *pg, const uint32_t *s, int n, int start,
                     int *out_start, int *out_end, int *caps, int ncaps) {
    if (!pg || !pg->ok) return 0;
    rx_match_t m;
    for (int st = start; st <= n; ++st) {
        m.s = s; m.n = n; m.pg = pg; m.steps = 0; m.endpos = -1;
        for (int i = 0; i < 32; ++i) m.caps[i] = -1;
        if (rx_run(&m, 0, st)) {
            if (out_start) *out_start = st;
            if (out_end) *out_end = m.endpos;
            if (caps) { for (int i = 0; i < ncaps && i < 32; ++i) caps[i] = m.caps[i]; }
            return 1;
        }
    }
    return 0;
}

static int rx_match_at(const rx_prog_t *pg, const uint32_t *s, int n,
                       int *out_end, int *caps, int ncaps) {
    if (!pg || !pg->ok) return 0;
    rx_match_t m;
    m.s = s; m.n = n; m.pg = pg; m.steps = 0; m.endpos = -1;
    for (int i = 0; i < 32; ++i) m.caps[i] = -1;
    if (!rx_run(&m, 0, 0)) return 0;
    if (out_end) *out_end = m.endpos;
    if (caps) { for (int i = 0; i < ncaps && i < 32; ++i) caps[i] = m.caps[i]; }
    return 1;
}

static int rx_has(const rx_prog_t *pg, const uint32_t *s, int n) {
    return rx_search(pg, s, n, 0, NULL, NULL, NULL, 0);
}

/* ===================================================================== */
/* Pattern table (transcribed verbatim from router.py)                    */
/* ===================================================================== */

static rx_prog_t g_pat[20];
static int g_pat_init = 0;

enum {
    P_CODE_SIGNAL = 0, P_UUID_HEX, P_ASSIGN_SECRET, P_SECRET_HINT, P_AUTH_GUARD,
    P_BRANCH_PRED, P_RETURN_LIT, P_SIGNATURE, P_CONST, P_LOCKFILE_PKG, P_HASH_LINE,
    P_DOC_ID, P_DOC_CONSTRAINT, P_DOC_NUMERIC, P_DOC_HEADING, P_DOC_KV, P_PEAK_SYMBOL
};

static void rx_init_all(void) {
    if (g_pat_init) return;
    g_pat_init = 1;
    rx_compile(&g_pat[P_CODE_SIGNAL],
        "^\\s*(?:def |class |import |from |fn |pub |struct |impl |func |function |export |const |let |var |#include\\b|package )",
        0, 1);
    rx_compile(&g_pat[P_UUID_HEX],
        "(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{16,64})",
        0, 0);
    rx_compile(&g_pat[P_ASSIGN_SECRET],
        "^\\s*(?:export\\s+|pub\\s+|const\\s+|let\\s+|var\\s+|static\\s+|final\\s+)?([A-Za-z_][A-Za-z0-9_]*)\\s*(?::\\s*[A-Za-z0-9_<>&\\[\\]:.,\\s]+)?\\s*(?:=|:=)\\s*[\"'`]?([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[A-Za-z0-9_\\-]{12,64})[\"'`]?",
        0, 0);
    rx_compile(&g_pat[P_SECRET_HINT],
        "(?:secret|token|uuid|apikey|api_key|key|salt|nonce|canary|digest|signature|hmac|seed|credential|password|passwd|auth)",
        1, 0);
    rx_compile(&g_pat[P_AUTH_GUARD],
        "(?:^|[_\\W])(?:auth[a-z0-9_]*|is_admin[a-z0-9_]*|permission[a-z0-9_]*|"
        "verify_[a-z0-9_]+|check_[a-z0-9_]+|require_[a-z0-9_]+|"
        "rbac|jwt|csrf|oauth|hmac|encrypt|decrypt|cipher|tls|ssl|"
        "forbid\\s*\\(\\s*unsafe_code\\s*\\))(?:$|[_\\W])",
        1, 0);
    rx_compile(&g_pat[P_BRANCH_PRED],
        "\\b(?:if|elif|else\\s+if|while|assert|ensure|require|match)\\b[^#\\n]*(?:>=|<=|==|!=|>|<)",
        0, 0);
    rx_compile(&g_pat[P_RETURN_LIT],
        "\\breturn\\s+(?:True|False|true|false|None|null|nil|Ok\\s*\\(|Err\\s*\\()\\b",
        0, 0);
    rx_compile(&g_pat[P_SIGNATURE],
        "^\\s*(?:async\\s+)?(?:def|class|pub(?:\\([^)]*\\))?\\s+(?:async\\s+)?fn|fn|pub\\s+struct|struct|"
        "export\\s+(?:async\\s+)?function|function|func)\\s+([A-Za-z_][A-Za-z0-9_]*)",
        0, 0);
    rx_compile(&g_pat[P_CONST],
        "^\\s*(?:pub\\s+)?(?:const\\s+|static\\s+)?([A-Z][A-Z0-9_]{2,})\\s*(?::[^=]+)?=\\s*([^\\n;#]+)",
        0, 0);
    rx_compile(&g_pat[P_LOCKFILE_PKG],
        "^\\s*(?:name\\s*=\\s*[\"']([A-Za-z0-9_.-]+)[\"']|([A-Za-z0-9][A-Za-z0-9_.-]*)==([0-9][A-Za-z0-9.+-]*)|"
        "[\"']([@A-Za-z0-9_./-]+)[\"']\\s*:\\s*[\"'][\\^~]?([0-9]+\\.[0-9]+[^\"']*)[\"'])",
        0, 0);
    rx_compile(&g_pat[P_HASH_LINE],
        "(?:sha256|sha512|sha384|integrity|checksum|resolved)\\s*[:=]|"
        "--hash=sha(?:256|512):[0-9a-fA-F]{32,}|[0-9a-fA-F]{48,}|[A-Za-z0-9+/]{64,}={0,2}",
        0, 0);
    rx_compile(&g_pat[P_DOC_ID],
        "\\b([A-Z]{2,8}-[A-Z0-9]{2,8}(?:-[A-Z0-9]{2,8}){1,3}|"
        "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\\b",
        0, 0);
    rx_compile(&g_pat[P_DOC_CONSTRAINT],
        "\\b(?:shall\\s+not|must\\s+not|may\\s+not|not\\s+liable|not\\s+exceed|"
        "prohibited|forbidden|strictly\\s+required|except\\s+(?:where|when|as|for)|"
        "unless\\s+expressly|subject\\s+to|at\\s+least|no\\s+more\\s+than|"
        "capped\\s+at|maximum\\s+of|minimum\\s+of|does\\s+not\\s+apply|void\\s+if)\\b",
        1, 0);
    rx_compile(&g_pat[P_DOC_NUMERIC],
        "(?:(?:USD|EUR|GBP|AUD|CAD|\\$|\u20ac|\u00a3)\\s?[0-9][0-9,]*(?:\\.[0-9]+)?(?:\\s?(?:million|billion|thousand|[MBK]))?\\b|"
        "\\b\\d{4}-\\d{2}-\\d{2}\\b|"
        "\\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\\s+\\d{1,2},\\s+\\d{4}\\b|"
        "\\b\\d+(?:\\.\\d+)?%\\b|"
        "\\b\\d+\\s+(?:calendar\\s+|business\\s+)?(?:days|months|years|hours)\\b)",
        1, 0);
    rx_compile(&g_pat[P_DOC_HEADING],
        "^\\s*(?:#{1,4}\\s+(.+)|(?:Section|Article|Clause|Chapter|Schedule|Exhibit|Appendix)\\s+([0-9IVX]+(?:\\.[0-9A-Za-z]+)*)\\b.*)",
        0, 0);
    rx_compile(&g_pat[P_DOC_KV],
        "^\\s*([A-Z][A-Za-z0-9 /_-]{2,36}):\\s+([^\\n]{2,120})$",
        0, 0);
    rx_compile(&g_pat[P_PEAK_SYMBOL],
        "\\b([A-Za-z_][A-Za-z0-9_]{2,40})\\s*(?:=|:|\\()",
        0, 0);
}

/* ===================================================================== */
/* Records                                                                */
/* ===================================================================== */

typedef struct {
    clsv2_site_record_t rec;
    size_t order;
} rec_ent_t;

typedef struct {
    rec_ent_t *v;
    size_t n, cap;
} rec_list_t;

static void rec_push(rec_list_t *L, const clsv2_site_record_t *r) {
    if (L->n == L->cap) {
        size_t nc = L->cap ? L->cap * 2 : 64;
        rec_ent_t *nv = (rec_ent_t *)realloc(L->v, nc * sizeof(rec_ent_t));
        if (!nv) return;
        L->v = nv; L->cap = nc;
    }
    L->v[L->n].rec = *r;
    L->v[L->n].order = L->n;
    L->n++;
}

static void cp_to_cstr(const uint32_t *cp, int a, int b, char *out, size_t cap) {
    size_t o = 0;
    if (a < 0) a = 0;
    if (b > a) {
        for (int i = a; i < b && o + 1 < cap; ++i) {
            uint32_t c = cp[i];
            out[o++] = (c < 128u) ? (char)c : '?';
        }
    }
    out[o] = '\0';
}

static void rec_add(rec_list_t *L, const char *sym, const char *kind,
                    size_t cs, size_t ce, uint32_t line_no, float prio, int crit) {
    clsv2_site_record_t r;
    memset(&r, 0, sizeof(r));
    snprintf(r.symbol, sizeof(r.symbol), "%s", sym);
    snprintf(r.kind, sizeof(r.kind), "%s", kind);
    r.char_start = cs;
    r.char_end = ce;
    r.line_no = line_no;
    r.priority = prio;
    r.is_critical = crit ? true : false;
    rec_push(L, &r);
}

/* helpers on codepoint slices */
static int cp_strip_bounds(const uint32_t *cp, int a, int b, int *oa, int *ob) {
    while (a < b && cp_is_space(cp[a])) a++;
    while (b > a && cp_is_space(cp[b - 1])) b--;
    *oa = a; *ob = b;
    return b - a;
}

/* text[t0:t1] with runs of chars outside `keep_set` collapsed to a single '_' (re.sub) */
static void cp_slug(const uint32_t *cp, int a, int b, const char *keep, char *out, size_t cap) {
    size_t o = 0;
    int in_run = 0;
    for (int i = a; i < b; ++i) {
        uint32_t c = cp[i];
        int keepc = (c < 128u) && strchr(keep, (int)c) != NULL;
        if (keepc) { in_run = 0; if (o + 1 < cap) out[o++] = (char)c; }
        else if (!in_run) { in_run = 1; if (o + 1 < cap) out[o++] = '_'; }
    }
    /* strip leading/trailing '_' (Python .strip("_")) */
    size_t s = 0, e = o;
    while (s < e && out[s] == '_') s++;
    while (e > s && out[e - 1] == '_') e--;
    size_t len = e - s;
    if (len >= cap) len = cap - 1;
    memmove(out, out + s, len);
    out[len] = '\0';
}

/* ===================================================================== */
/* _looks_like_high_entropy_literal                                       */
/* ===================================================================== */

static int cp_all_hex(const uint32_t *c, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t x = c[i];
        if (!((x >= '0' && x <= '9') || (x >= 'a' && x <= 'f') || (x >= 'A' && x <= 'F'))) return 0;
    }
    return 1;
}
static int cp_distinct(const uint32_t *c, int n) {
    int seen[128]; int ns = 0, cnt = 0;
    for (int i = 0; i < n; ++i) {
        uint32_t x = cp_tolower(c[i]);
        if (x >= 128u) { cnt++; continue; }
        int f = 0;
        for (int k = 0; k < ns; ++k) if (seen[k] == (int)x) { f = 1; break; }
        if (!f && ns < 128) { seen[ns++] = (int)x; cnt++; }
    }
    return cnt;
}

static int looks_like_high_entropy_literal(const uint32_t *c, int n) {
    if (n < 12) return 0;
    /* UUID 8-4-4-4-12 */
    if (n == 36 && c[8] == '-' && c[13] == '-' && c[18] == '-' && c[23] == '-') {
        int okseg = 1;
        static const int segs[5] = {0, 9, 14, 19, 24};
        static const int slen[5] = {8, 4, 4, 4, 12};
        for (int s = 0; s < 5 && okseg; ++s)
            if (!cp_all_hex(c + segs[s], slen[s])) okseg = 0;
        if (okseg) return 1;
    }
    if (n >= 16 && n <= 64 && cp_all_hex(c, n)) {
        int d = cp_distinct(c, n);
        return d >= 4 && ((double)d / (double)n) >= 0.20;
    }
    int has_sep = 0;
    for (int i = 0; i < n; ++i) if (c[i] == '_' || c[i] == '-') { has_sep = 1; break; }
    if (has_sep) {
        int i = 0;
        while (i < n) {
            int j = i;
            while (j < n && c[j] != '_' && c[j] != '-') j++;
            int sl = j - i;
            if (sl >= 8 && sl <= 64 && cp_all_hex(c + i, sl) && cp_distinct(c + i, sl) >= 3) return 1;
            if (sl >= 14) {
                int hd = 0, ha = 0;
                for (int k = i; k < j; ++k) { if (cp_is_digit(c[k])) hd = 1; if (cp_is_alpha(c[k])) ha = 1; }
                if (hd && ha && cp_distinct(c + i, sl) >= 8) return 1;
            }
            i = j + 1;
        }
        return 0;
    }
    if (n >= 16) {
        int hl = 0, hu = 0, hd = 0;
        for (int i = 0; i < n; ++i) {
            if (cp_is_lower(c[i])) hl = 1;
            if (cp_is_upper(c[i])) hu = 1;
            if (cp_is_digit(c[i])) hd = 1;
        }
        return (hl + hu + hd) >= 3 && cp_distinct(c, n) >= 10;
    }
    return 0;
}

/* ===================================================================== */
/* Line iteration                                                         */
/* ===================================================================== */

typedef struct { int s, e; } line_t;

static line_t *split_lines(const uint32_t *cp, int nc, int *out_n) {
    int cap = 64, n = 0, start = 0;
    line_t *ls = (line_t *)malloc((size_t)cap * sizeof(line_t));
    if (!ls) { *out_n = 0; return NULL; }
    for (int i = 0; i < nc; ++i) {
        if (cp[i] == '\n') {
            if (n == cap) { cap *= 2; line_t *t = (line_t *)realloc(ls, (size_t)cap * sizeof(line_t)); if (!t) break; ls = t; }
            ls[n].s = start; ls[n].e = i + 1; n++;
            start = i + 1;
        }
    }
    if (start < nc) {
        if (n == cap) { cap *= 2; line_t *t = (line_t *)realloc(ls, (size_t)cap * sizeof(line_t)); if (!t) { *out_n = n; return ls; } ls = t; }
        ls[n].s = start; ls[n].e = nc; n++;
    }
    *out_n = n;
    return ls;
}

/* ===================================================================== */
/* A19 — _detect_structural_noise_char_mask                               */
/* ===================================================================== */

size_t clsv2_structural_noise_char_mask(const char *utf8_text, size_t text_len,
                                        uint8_t *out_mask, size_t cap) {
    if (!out_mask) return 0;
    if (text_len == 0) return 0;
    rx_init_all();
    uint32_t *cp = (uint32_t *)malloc((text_len + 1) * sizeof(uint32_t));
    if (!cp) return 0;
    size_t nc = utf8_decode((const uint8_t *)utf8_text, text_len, cp);
    if (nc > cap) { free(cp); return nc; }
    memset(out_mask, 0, nc);

    int nl = 0;
    line_t *ls = split_lines(cp, (int)nc, &nl);
    if (!ls) { free(cp); return nc; }

    typedef struct { int s, e; uint8_t is_min, is_hash; } info_t;
    info_t *inf = (info_t *)calloc((size_t)(nl ? nl : 1), sizeof(info_t));
    for (int i = 0; i < nl; ++i) {
        int s = ls[i].s, e = ls[i].e;
        int len = e - s;
        inf[i].s = s; inf[i].e = e;
        inf[i].is_min = 0;
        if (len >= 300) {
            int ws = 0;
            for (int k = s; k < e; ++k) if (cp[k] == ' ' || cp[k] == '\t') ws++;
            if (((double)ws / (double)len) < 0.04) inf[i].is_min = 1;
        }
        int sa, sb;
        cp_strip_bounds(cp, s, e, &sa, &sb);
        int slen = sb - sa;
        int is_hash = rx_has(&g_pat[P_HASH_LINE], cp + sa, slen);
        if (is_hash) {
            int m_end = 0, caps[8];
            int am = rx_match_at(&g_pat[P_ASSIGN_SECRET], cp + sa, slen, &m_end, caps, 8);
            int has_sha = 0;
            for (int k = sa; k + 3 <= sb; ++k) {
                if (cp_tolower(cp[k]) == 's' && cp_tolower(cp[k + 1]) == 'h' &&
                    cp_tolower(cp[k + 2]) == 'a') { has_sha = 1; break; }
            }
            if (am && slen < 90 && !has_sha) is_hash = 0;
        }
        inf[i].is_hash = (uint8_t)is_hash;
    }
    for (int i = 0; i < nl; ++i)
        if (inf[i].is_min) memset(out_mask + inf[i].s, 1, (size_t)(inf[i].e - inf[i].s));

    int i = 0;
    while (i < nl) {
        if (!inf[i].is_hash) { i++; continue; }
        int run_start = i, last_hash = i, hcount = 0, gap = 0, j = i;
        while (j < nl) {
            if (inf[j].is_hash) { hcount++; last_hash = j; gap = 0; j++; }
            else { gap++; if (gap > 2) break; j++; }
        }
        int run_end = last_hash + 1;
        long total_span = (long)inf[last_hash].e - (long)inf[run_start].s;
        if (hcount >= 2 && total_span >= 120) {
            for (int k = run_start; k < run_end; ++k)
                if (inf[k].is_hash) memset(out_mask + inf[k].s, 1, (size_t)(inf[k].e - inf[k].s));
        }
        int ni = (run_end > i + 1) ? run_end : i + 1;
        i = ni;
    }
    free(inf); free(ls); free(cp);
    return nc;
}

/* ===================================================================== */
/* A6 — _char_to_tok_span                                                 */
/* ===================================================================== */

void clsv2_char_to_tok_span(size_t char_start, size_t char_end, size_t L, size_t txt_len,
                            const int32_t *offset_starts, const int32_t *offset_ends,
                            uint32_t pad_tokens, size_t *out_t0, size_t *out_t1) {
    size_t t0 = 0, t1 = 0;
    if (L == 0) { if (out_t0) *out_t0 = 0; if (out_t1) *out_t1 = 0; return; }
    if (offset_starts && offset_ends) {
        /* bisect_right(ends, char_start) */
        size_t lo = 0, hi = L;
        while (lo < hi) { size_t mid = (lo + hi) / 2;
            if ((double)offset_ends[mid] <= (double)char_start) lo = mid + 1; else hi = mid; }
        t0 = lo;
        /* bisect_left(starts, char_end) */
        lo = 0; hi = L;
        while (lo < hi) { size_t mid = (lo + hi) / 2;
            if ((double)offset_starts[mid] < (double)char_end) lo = mid + 1; else hi = mid; }
        t1 = lo;
        if (t0 >= L) t0 = L - 1;
        if (t1 <= t0) t1 = (t0 + 1 < L) ? t0 + 1 : L;
        if (pad_tokens > 0) {
            t0 = (t0 > pad_tokens) ? t0 - pad_tokens : 0;
            t1 = (t1 + pad_tokens < L) ? t1 + pad_tokens : L;
        }
    } else if (txt_len > 0) {
        double scale = (double)txt_len / (double)L;
        double v0 = (double)char_start / scale;
        t0 = (size_t)v0; /* int(): trunc toward zero, values >= 0 */
        if (t0 >= L) t0 = L - 1;
        double v1 = ceil((double)char_end / scale);
        size_t a1 = (v1 > (double)L) ? L : (size_t)v1;
        t1 = (a1 > t0 + 1) ? a1 : (t0 + 1 < L ? t0 + 1 : L);
    } else {
        t0 = (char_start < L) ? char_start : (L - 1);
        size_t a1 = (char_end < L) ? char_end : L;
        t1 = (a1 > t0 + 1) ? a1 : (t0 + 1 < L ? t0 + 1 : L);
    }
    if (out_t0) *out_t0 = t0;
    if (out_t1) *out_t1 = t1;
}

void clsv2_structural_noise_token_mask(const uint8_t *char_mask, size_t txt_len, size_t L,
                                       const int32_t *offset_starts, const int32_t *offset_ends,
                                       uint8_t *out_tok_mask) {
    if (!out_tok_mask) return;
    memset(out_tok_mask, 0, L);
    if (!char_mask || txt_len == 0 || L == 0) return;
    if (txt_len == L) {
        for (size_t i = 0; i < L; ++i) out_tok_mask[i] = char_mask[i] ? 1u : 0u;
        return;
    }
    /* prefix sum of char mask */
    uint32_t *pref = (uint32_t *)calloc(txt_len + 1, sizeof(uint32_t));
    if (!pref) return;
    for (size_t i = 0; i < txt_len; ++i) pref[i + 1] = pref[i] + (char_mask[i] ? 1u : 0u);
    if (offset_starts && offset_ends) {
        for (size_t ti = 0; ti < L; ++ti) {
            size_t c0 = (offset_starts[ti] < 0) ? 0 : (size_t)offset_starts[ti];
            if (c0 > txt_len) c0 = txt_len;
            long c1 = (long)offset_ends[ti];
            if (c1 < (long)c0 + 1) c1 = (long)c0 + 1;
            if (c1 > (long)txt_len) c1 = (long)txt_len;
            if ((long)(pref[c1] - pref[c0]) * 2 >= (c1 - (long)c0)) out_tok_mask[ti] = 1u;
        }
    } else {
        double scale = (double)txt_len / (double)L;
        for (size_t ti = 0; ti < L; ++ti) {
            size_t c0 = (size_t)((double)ti * scale);
            if (c0 > txt_len) c0 = txt_len;
            long c1 = (long)((double)(ti + 1) * scale);
            if (c1 < (long)c0 + 1) c1 = (long)c0 + 1;
            if (c1 > (long)txt_len) c1 = (long)txt_len;
            if ((long)(pref[c1] - pref[c0]) * 2 >= (c1 - (long)c0)) out_tok_mask[ti] = 1u;
        }
    }
    free(pref);
}

/* ===================================================================== */
/* A21 residual — local_spike (4.2 on UUID/hex literal spans)             */
/* ===================================================================== */

void clsv2_compute_local_spike(const uint8_t *src_bytes, size_t raw_len, size_t L,
                               const int32_t *offset_starts, const int32_t *offset_ends,
                               float *out_local_spike) {
    if (!out_local_spike || L == 0) return;
    memset(out_local_spike, 0, L * sizeof(float));
    if (!src_bytes || raw_len == 0) return;
    rx_init_all();
    /* latin-1 view: each byte is one codepoint (all matches are ASCII hex/hyphen) */
    uint32_t *cp = (uint32_t *)malloc(raw_len * sizeof(uint32_t));
    if (!cp) return;
    for (size_t i = 0; i < raw_len; ++i) cp[i] = src_bytes[i];
    int pos = 0;
    int mstart, mend;
    while (pos <= (int)raw_len) {
        if (!rx_search(&g_pat[P_UUID_HEX], cp, (int)raw_len, pos, &mstart, &mend, NULL, 0)) break;
        if (mend <= mstart) break;
        if (looks_like_high_entropy_literal(cp + mstart, mend - mstart)) {
            if (raw_len == L) {
                for (int i = mstart; i < mend && i < (int)L; ++i) out_local_spike[i] = 4.2f;
            } else {
                size_t t0, t1;
                clsv2_char_to_tok_span((size_t)mstart, (size_t)mend, L, raw_len,
                                       offset_starts, offset_ends, 0, &t0, &t1);
                for (size_t t = t0; t < t1 && t < L; ++t) out_local_spike[t] = 4.2f;
            }
        }
        pos = mend;
    }
    free(cp);
}

/* ===================================================================== */
/* A5 — extractors                                                        */
/* ===================================================================== */

static void doc_extract(const uint32_t *cp, int nc, rec_list_t *out) {
    int nl = 0;
    line_t *ls = split_lines(cp, nc, &nl);
    if (!ls) return;
    char ctx[64] = "doc";
    for (int li = 0; li < nl; ++li) {
        int c_start = ls[li].s, c_end = ls[li].e;
        int line_len = c_end - c_start;
        if (line_len >= 300) {
            int ws = 0;
            for (int k = c_start; k < c_end; ++k) if (cp[k] == ' ' || cp[k] == '\t') ws++;
            if (((double)ws / (double)line_len) < 0.04) continue;
        }
        int sa, sb;
        int slen = cp_strip_bounds(cp, c_start, c_end, &sa, &sb);
        if (slen == 0) continue;
        if (rx_has(&g_pat[P_HASH_LINE], cp + sa, slen)) continue;

        int ms, me, caps[8];
        if (rx_search(&g_pat[P_DOC_ID], cp + sa, slen, 0, &ms, &me, caps, 8)) {
            char sym[128];
            cp_to_cstr(cp + sa, caps[1], caps[2], sym, sizeof(sym));
            rec_add(out, sym, "document_id", (size_t)c_start, (size_t)c_end,
                    (uint32_t)(li + 1), 105.0f, 1);
            continue;
        }
        int has_constraint = rx_has(&g_pat[P_DOC_CONSTRAINT], cp + sa, slen);
        int has_numeric = rx_has(&g_pat[P_DOC_NUMERIC], cp + sa, slen);
        if (has_constraint) {
            char sym[128];
            snprintf(sym, sizeof(sym), "%s::clause_L%d", ctx, li + 1);
            rec_add(out, sym, "constraint_clause", (size_t)c_start, (size_t)c_end,
                    (uint32_t)(li + 1), has_numeric ? 94.0f : 88.0f, 1);
            continue;
        }
        int m_end = 0;
        if (rx_match_at(&g_pat[P_DOC_HEADING], cp + c_start, line_len, &m_end, caps, 8)) {
            int ga0 = 0, gb0 = 0;
            if (caps[1] >= 0) { ga0 = caps[1]; gb0 = caps[2]; }
            else if (caps[3] >= 0) { ga0 = caps[3]; gb0 = caps[4]; }
            else { ga0 = sa - c_start; gb0 = sb - c_start; }
            int ta = ga0, tb = gb0;
            while (ta < tb && cp_is_space(cp[c_start + ta])) ta++;
            while (tb > ta && cp_is_space(cp[c_start + tb - 1])) tb--;
            if (tb - ta > 40) tb = ta + 40;
            char label[256], slug[128];
            cp_to_cstr(cp + c_start, ta, tb, label, sizeof(label));
            cp_slug(cp + c_start, ta, tb, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-",
                    slug, sizeof(slug));
            if (slug[0] == '\0') snprintf(slug, sizeof(slug), "doc");
            snprintf(ctx, sizeof(ctx), "%s", slug);
            char sym[128];
            snprintf(sym, sizeof(sym), "sec:%s", ctx);
            rec_add(out, sym, "section_heading", (size_t)c_start, (size_t)c_end,
                    (uint32_t)(li + 1), 54.0f, 0);
            continue;
        }
        if (rx_match_at(&g_pat[P_DOC_KV], cp + c_start, line_len, &m_end, caps, 8)) {
            int is_http = (slen >= 5 && cp[sa] == 'h' && cp[sa + 1] == 't' && cp[sa + 2] == 't' && cp[sa + 3] == 'p') ||
                          (slen >= 6 && cp[sa] == 'h' && cp[sa + 1] == 't' && cp[sa + 2] == 't' && cp[sa + 3] == 'p' && cp[sa + 4] == 's');
            if (!is_http) {
                /* group1: key */
                int k0 = caps[1], k1 = caps[2];
                int kta = k0, ktb = k1;
                while (kta < ktb && cp_is_space(cp[c_start + kta])) kta++;
                while (ktb > kta && cp_is_space(cp[c_start + ktb - 1])) ktb--;
                char key_slug[128];
                cp_slug(cp + c_start, kta, ktb,
                        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_",
                        key_slug, sizeof(key_slug));
                int is_crit = has_numeric ||
                    (rx_has(&g_pat[P_SECRET_HINT], (const uint32_t *)key_slug, (int)strlen(key_slug)));
                char sym[128];
                snprintf(sym, sizeof(sym), "kv:%s", key_slug);
                rec_add(out, sym, "metadata_kv", (size_t)c_start, (size_t)c_end,
                        (uint32_t)(li + 1), is_crit ? 86.0f : 62.0f, is_crit);
                continue;
            }
        }
        if (has_numeric) {
            char sym[128];
            snprintf(sym, sizeof(sym), "%s::fact_L%d", ctx, li + 1);
            rec_add(out, sym, "numeric_fact", (size_t)c_start, (size_t)c_end,
                    (uint32_t)(li + 1), 76.0f, 0);
        }
    }
    free(ls);
}

static void lex_extract(const uint32_t *cp, int nc, rec_list_t *out) {
    int nl = 0;
    line_t *ls = split_lines(cp, nc, &nl);
    if (!ls) return;
    char fn[128] = "module";
    for (int li = 0; li < nl; ++li) {
        int c_start = ls[li].s, c_end = ls[li].e;
        int line_len = c_end - c_start;
        if (line_len >= 300) {
            int ws = 0;
            for (int k = c_start; k < c_end; ++k) if (cp[k] == ' ' || cp[k] == '\t') ws++;
            if (((double)ws / (double)line_len) < 0.04) continue;
        }
        int sa, sb;
        int slen = cp_strip_bounds(cp, c_start, c_end, &sa, &sb);
        if (slen == 0) continue;
        /* comment-line skips */
        if (slen >= 2 && cp[sa] == '/' && cp[sa + 1] == '/') continue;
        if (slen >= 2 && cp[sa] == '/' && cp[sa + 1] == '*') continue;
        if (cp[sa] == '*') continue;
        if (slen >= 2 && cp[sa] == '#' && cp[sa + 1] == '!') {
            if (!(slen >= 3 && cp[sa + 2] == '[')) continue;
        }

        int m_end = 0, caps[12];
        int mhash = rx_has(&g_pat[P_HASH_LINE], cp + sa, slen);
        int msec = rx_match_at(&g_pat[P_ASSIGN_SECRET], cp + c_start, line_len, &m_end, caps, 12);
        if (mhash && !msec) {
            if (rx_match_at(&g_pat[P_LOCKFILE_PKG], cp + sa, slen, &m_end, caps, 12)) {
                /* group1 name= | g2 pkg==ver (g3) | g4 'pkg': 'ver' (g5) */
                int p0 = -1, p1 = -1, v0 = -1, v1 = -1;
                if (caps[1] >= 0) { p0 = caps[1]; p1 = caps[2]; }
                else if (caps[3] >= 0) { p0 = caps[3]; p1 = caps[4]; v0 = caps[5]; v1 = caps[6]; }
                else if (caps[7] >= 0) { p0 = caps[7]; p1 = caps[8]; v0 = caps[9]; v1 = caps[10]; }
                if (p0 >= 0) {
                    char pkg[96], ver[64], sym[160];
                    cp_to_cstr(cp + sa, p0, p1, pkg, sizeof(pkg));
                    if (v0 >= 0) { cp_to_cstr(cp + sa, v0, v1, ver, sizeof(ver));
                        snprintf(sym, sizeof(sym), "pkg:%s==%s", pkg, ver); }
                    else snprintf(sym, sizeof(sym), "pkg:%s", pkg);
                    size_t ce2 = (size_t)(c_start + 80 < c_end ? c_start + 80 : c_end);
                    rec_add(out, sym, "lockfile_entry", (size_t)c_start, ce2,
                            (uint32_t)(li + 1), 42.0f, 0);
                }
            }
            continue;
        }

        /* 1. signature */
        if (rx_match_at(&g_pat[P_SIGNATURE], cp + c_start, line_len, &m_end, caps, 12)) {
            cp_to_cstr(cp + c_start, caps[1], caps[2], fn, sizeof(fn));
            int is_sec = rx_has(&g_pat[P_AUTH_GUARD], (const uint32_t *)fn, (int)strlen(fn)) ||
                         rx_has(&g_pat[P_AUTH_GUARD], cp + sa, slen);
            rec_add(out, fn, is_sec ? "auth_guard" : "signature", (size_t)c_start, (size_t)c_end,
                    (uint32_t)(li + 1), is_sec ? 88.0f : 52.0f, is_sec);
            continue;
        }

        /* 2. secret assignment */
        if (msec) {
            char var[96], val[96];
            cp_to_cstr(cp + c_start, caps[1], caps[2], var, sizeof(var));
            int v0 = caps[3], v1 = caps[4];
            cp_to_cstr(cp + c_start, v0, v1, val, sizeof(val));
            int vlen = v1 - v0;
            int looks = looks_like_high_entropy_literal(cp + c_start + v0, vlen);
            int hint = rx_has(&g_pat[P_SECRET_HINT], (const uint32_t *)var, (int)strlen(var));
            if (looks || (hint && vlen >= 12)) {
                rec_add(out, var, "secret_assignment", (size_t)c_start, (size_t)c_end,
                        (uint32_t)(li + 1), 105.0f, 1);
                continue;
            }
        }

        /* 2b. lockfile package entry */
        if (rx_match_at(&g_pat[P_LOCKFILE_PKG], cp + sa, slen, &m_end, caps, 12)) {
            int p0 = -1, p1 = -1, v0 = -1, v1 = -1;
            if (caps[1] >= 0) { p0 = caps[1]; p1 = caps[2]; }
            else if (caps[3] >= 0) { p0 = caps[3]; p1 = caps[4]; v0 = caps[5]; v1 = caps[6]; }
            else if (caps[7] >= 0) { p0 = caps[7]; p1 = caps[8]; v0 = caps[9]; v1 = caps[10]; }
            if (p0 >= 0) {
                char pkg[96], ver[64], sym[160];
                cp_to_cstr(cp + sa, p0, p1, pkg, sizeof(pkg));
                if (v0 >= 0) { cp_to_cstr(cp + sa, v0, v1, ver, sizeof(ver));
                    snprintf(sym, sizeof(sym), "pkg:%s==%s", pkg, ver); }
                else snprintf(sym, sizeof(sym), "pkg:%s", pkg);
                int is_pqc = rx_has(&g_pat[P_AUTH_GUARD], (const uint32_t *)pkg, (int)strlen(pkg));
                rec_add(out, sym, "lockfile_entry", (size_t)c_start, (size_t)c_end,
                        (uint32_t)(li + 1), is_pqc ? 85.0f : 42.0f, is_pqc);
                continue;
            }
        }

        /* 3. auth guard */
        if (rx_has(&g_pat[P_AUTH_GUARD], cp + sa, slen)) {
            char sym[200];
            snprintf(sym, sizeof(sym), "%s::auth_L%d", fn, li + 1);
            rec_add(out, sym, "auth_guard", (size_t)c_start, (size_t)c_end,
                    (uint32_t)(li + 1), 85.0f, 1);
            continue;
        }

        /* 4. return literal */
        if (rx_has(&g_pat[P_RETURN_LIT], cp + sa, slen)) {
            int is_sec = rx_has(&g_pat[P_AUTH_GUARD], (const uint32_t *)fn, (int)strlen(fn)) ||
                         rx_has(&g_pat[P_AUTH_GUARD], cp + sa, slen);
            char sym[200];
            snprintf(sym, sizeof(sym), "%s::return_L%d", fn, li + 1);
            rec_add(out, sym, "return_literal", (size_t)c_start, (size_t)c_end,
                    (uint32_t)(li + 1), is_sec ? 90.0f : 68.0f, is_sec);
            continue;
        }

        /* 5. branch predicate */
        if (rx_has(&g_pat[P_BRANCH_PRED], cp + sa, slen)) {
            int is_sec = rx_has(&g_pat[P_AUTH_GUARD], (const uint32_t *)fn, (int)strlen(fn)) ||
                         rx_has(&g_pat[P_AUTH_GUARD], cp + sa, slen);
            char sym[200];
            snprintf(sym, sizeof(sym), "%s::pred_L%d", fn, li + 1);
            rec_add(out, sym, is_sec ? "auth_guard" : "branch_predicate",
                    (size_t)c_start, (size_t)c_end, (uint32_t)(li + 1),
                    is_sec ? 92.0f : 66.0f, is_sec);
            continue;
        }

        /* 6. constants */
        if (rx_match_at(&g_pat[P_CONST], cp + c_start, line_len, &m_end, caps, 12)) {
            char sym[96];
            cp_to_cstr(cp + c_start, caps[1], caps[2], sym, sizeof(sym));
            rec_add(out, sym, "constant", (size_t)c_start, (size_t)c_end,
                    (uint32_t)(li + 1), 46.0f, 0);
            continue;
        }

        /* 7. lockfile package entry (same as 2b) */
        if (rx_match_at(&g_pat[P_LOCKFILE_PKG], cp + sa, slen, &m_end, caps, 12)) {
            int p0 = -1, p1 = -1, v0 = -1, v1 = -1;
            if (caps[1] >= 0) { p0 = caps[1]; p1 = caps[2]; }
            else if (caps[3] >= 0) { p0 = caps[3]; p1 = caps[4]; v0 = caps[5]; v1 = caps[6]; }
            else if (caps[7] >= 0) { p0 = caps[7]; p1 = caps[8]; v0 = caps[9]; v1 = caps[10]; }
            if (p0 >= 0) {
                char pkg[96], ver[64], sym[160];
                cp_to_cstr(cp + sa, p0, p1, pkg, sizeof(pkg));
                if (v0 >= 0) { cp_to_cstr(cp + sa, v0, v1, ver, sizeof(ver));
                    snprintf(sym, sizeof(sym), "pkg:%s==%s", pkg, ver); }
                else snprintf(sym, sizeof(sym), "pkg:%s", pkg);
                rec_add(out, sym, "lockfile_entry", (size_t)c_start, (size_t)c_end,
                        (uint32_t)(li + 1), 42.0f, 0);
            }
        }
    }
    free(ls);
}

static int looks_like_code(const uint32_t *cp, int nc) {
    int sample = nc < 16384 ? nc : 16384;
    int cnt = 0, pos = 0, ms, me;
    while (pos <= sample) {
        if (!rx_search(&g_pat[P_CODE_SIGNAL], cp, sample, pos, &ms, &me, NULL, 0)) break;
        cnt++;
        if (cnt >= 2) return 1;
        if (me <= ms) break;
        pos = me;
    }
    return 0;
}

static int cmp_ent_prio(const void *a, const void *b) {
    const rec_ent_t *x = (const rec_ent_t *)a, *y = (const rec_ent_t *)b;
    if (x->rec.priority > y->rec.priority) return -1;
    if (x->rec.priority < y->rec.priority) return 1;
    if (x->rec.char_start < y->rec.char_start) return -1;
    if (x->rec.char_start > y->rec.char_start) return 1;
    if (x->order < y->order) return -1;
    if (x->order > y->order) return 1;
    return 0;
}
static int cmp_ent_pos(const void *a, const void *b) {
    const rec_ent_t *x = (const rec_ent_t *)a, *y = (const rec_ent_t *)b;
    if (x->rec.char_start < y->rec.char_start) return -1;
    if (x->rec.char_start > y->rec.char_start) return 1;
    if (x->order < y->order) return -1;
    if (x->order > y->order) return 1;
    return 0;
}

size_t clsv2_site_extract(const char *utf8_text, size_t text_len,
                          clsv2_site_record_t *out_records, size_t cap) {
    if (!utf8_text || text_len == 0) return 0;
    rx_init_all();
    uint32_t *cp = (uint32_t *)malloc((text_len + 1) * sizeof(uint32_t));
    if (!cp) return 0;
    int nc = (int)utf8_decode((const uint8_t *)utf8_text, text_len, cp);

    rec_list_t all; memset(&all, 0, sizeof(all));

    rec_list_t lex; memset(&lex, 0, sizeof(lex));
    lex_extract(cp, nc, &lex);
    for (size_t i = 0; i < lex.n; ++i) {
        int dup = 0;
        for (size_t k = 0; k < all.n; ++k)
            if (all.v[k].rec.char_start == lex.v[i].rec.char_start &&
                all.v[k].rec.char_end == lex.v[i].rec.char_end) { dup = 1; break; }
        if (!dup) rec_push(&all, &lex.v[i].rec);
    }
    free(lex.v);

    if (!looks_like_code(cp, nc)) {
        rec_list_t doc; memset(&doc, 0, sizeof(doc));
        doc_extract(cp, nc, &doc);
        for (size_t i = 0; i < doc.n; ++i) {
            int dup = 0;
            for (size_t k = 0; k < all.n; ++k)
                if (all.v[k].rec.char_start == doc.v[i].rec.char_start &&
                    all.v[k].rec.char_end == doc.v[i].rec.char_end) { dup = 1; break; }
            if (!dup) rec_push(&all, &doc.v[i].rec);
        }
        free(doc.v);
    }

    if (all.n > 1) qsort(all.v, all.n, sizeof(rec_ent_t), cmp_ent_prio);
    if (all.n > 4096) all.n = 4096;
    if (all.n > 1) qsort(all.v, all.n, sizeof(rec_ent_t), cmp_ent_pos);

    size_t nout = all.n < cap ? all.n : cap;
    for (size_t i = 0; i < nout; ++i) out_records[i] = all.v[i].rec;
    free(all.v);
    free(cp);
    return nout;
}

/* ===================================================================== */
/* A5 — merge_intrinsic_and_plugin_candidates                             */
/* ===================================================================== */

static int cmp_span_score(const void *a, const void *b) {
    const clsv2_candidate_span_t *x = (const clsv2_candidate_span_t *)a;
    const clsv2_candidate_span_t *y = (const clsv2_candidate_span_t *)b;
    if (x->priority > y->priority) return -1;
    if (x->priority < y->priority) return 1;
    if (x->start < y->start) return -1;
    if (x->start > y->start) return 1;
    return 0;
}

size_t clsv2_merge_candidate_spans(const clsv2_candidate_span_t *intrinsic, size_t n_intr,
                                   const clsv2_candidate_span_t *plugin, size_t n_plugin,
                                   clsv2_candidate_span_t *out, size_t out_cap, size_t max_total) {
    if (!out || out_cap == 0) return 0;
    size_t n = 0;
    for (size_t i = 0; i < n_plugin && n < out_cap; ++i) out[n++] = plugin[i];
    for (size_t i = 0; i < n_intr; ++i) {
        const clsv2_candidate_span_t *intr = &intrinsic[i];
        long overlapped = -1;
        for (size_t idx = 0; idx < n; ++idx) {
            const clsv2_candidate_span_t *ex = &out[idx];
            long inter = (long)(intr->end < ex->end ? intr->end : ex->end) -
                         (long)(intr->start > ex->start ? intr->start : ex->start);
            if (inter > 0) {
                size_t la = intr->end - intr->start, lb = ex->end - ex->start;
                size_t smin = (la < lb) ? la : lb;
                if (smin < 1) smin = 1;
                if (((double)inter / (double)smin) >= 0.45) { overlapped = (long)idx; break; }
            }
        }
        if (overlapped >= 0) {
            clsv2_candidate_span_t ex = out[overlapped];
            clsv2_candidate_span_t m = ex;
            m.start = ex.start < intr->start ? ex.start : intr->start;
            m.end = ex.end > intr->end ? ex.end : intr->end;
            float s = ex.priority > intr->priority ? ex.priority : intr->priority;
            m.priority = s + 12.0f;
            m.excess_bits = ex.excess_bits > intr->excess_bits ? ex.excess_bits : intr->excess_bits;
            m.is_critical = (ex.is_critical || intr->is_critical);
            out[overlapped] = m;
        } else if (n < out_cap) {
            out[n++] = *intr;
        }
    }
    qsort(out, n, sizeof(clsv2_candidate_span_t), cmp_span_score);
    size_t mt = max_total < 1 ? 1 : max_total;
    if (n > mt) n = mt;
    return n;
}

/* ===================================================================== */
/* Small helpers used by the engine wiring                               */
/* ===================================================================== */

size_t clsv2_utf8_cp_len(const char *utf8_text, size_t text_len) {
    if (!utf8_text || text_len == 0) return 0;
    uint32_t *cp = (uint32_t *)malloc((text_len + 1) * sizeof(uint32_t));
    if (!cp) return 0;
    size_t n = utf8_decode((const uint8_t *)utf8_text, text_len, cp);
    free(cp);
    return n;
}

/* Window-peak symbol derivation (`re.search(r"\b([A-Za-z_][A-Za-z0-9_]{2,40})\s*(?:=|:|\()", sub)`).
 * Returns 1 and writes the identifier when matched, else 0. */
int clsv2_peak_symbol(const char *utf8_text, size_t text_len, size_t c0, size_t c1,
                      char *out, size_t cap) {
    if (!utf8_text || text_len == 0 || !out || cap == 0) return 0;
    rx_init_all();
    uint32_t *cp = (uint32_t *)malloc((text_len + 1) * sizeof(uint32_t));
    if (!cp) return 0;
    int nc = (int)utf8_decode((const uint8_t *)utf8_text, text_len, cp);
    if (c0 > (size_t)nc) c0 = (size_t)nc;
    if (c1 > (size_t)nc) c1 = (size_t)nc;
    int slen = (int)(c1 - c0);
    int caps[8], ms, me;
    int got = rx_search(&g_pat[P_PEAK_SYMBOL], cp + c0, slen, 0, &ms, &me, caps, 8);
    int ok = 0;
    if (got && caps[1] >= 0) {
        cp_to_cstr(cp + c0, caps[1], caps[2], out, cap);
        ok = 1;
    }
    free(cp);
    return ok;
}

/* Window-integral excess (router.py:1253-1262), placed at the window centre. */
void clsv2_compute_window_excess(const float *spike_bits, size_t len, uint32_t w_span_in,
                                 float *out) {
    /* router.py:1253-1262: w_span = max(4, min(window_span_bytes, max(L, 1)));
     * if L >= w_span place the L-w_span+1 window sums at their centres (half_w = w_span//2);
     * else (L < w_span) the whole array is spike_bits.sum(). */
    if (!out) return;
    if (len == 0) return;
    size_t cap = len;
    size_t ws = (size_t)w_span_in;
    size_t w = (ws < cap) ? ws : cap;
    if (w < 4u) w = 4u;
    if (len >= w) {
        for (size_t i = 0; i < len; ++i) out[i] = 0.0f;
        double *csum = (double *)malloc((len + 1) * sizeof(double));
        if (!csum) return;
        csum[0] = 0.0;
        for (size_t i = 0; i < len; ++i) csum[i + 1] = csum[i] + (double)spike_bits[i];
        size_t nwin = len - w + 1;
        size_t half_w = w / 2u;
        for (size_t j = 0; j < nwin; ++j)
            out[half_w + j] = (float)(csum[j + w] - csum[j]);
        free(csum);
    } else {
        double tot = 0.0;
        for (size_t i = 0; i < len; ++i) tot += (double)spike_bits[i];
        for (size_t i = 0; i < len; ++i) out[i] = (float)tot;
    }
}
