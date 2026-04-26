#pragma once
// parser/private.h — shared helpers for parser/*.c
// ──────────────────────────────────────────────────────────────────────────────
// Inline token helpers, forward declarations, type checking predicates.
// Every parser/*.c includes this.

#include "parser.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ── Token helpers ───────────────────────────────────────────────────────────

static inline MSLToken cur(MSLParser *p) {
    if (p->pos < p->ts->count) return p->ts->tokens[p->pos];
    MSLToken eof = {.type = MSL_TOK_EOF};
    return eof;
}

static inline MSLToken peek_next(MSLParser *p) {
    size_t idx = p->pos + 1;
    if (idx < p->ts->count) return p->ts->tokens[idx];
    MSLToken eof = {.type = MSL_TOK_EOF};
    return eof;
}

static inline MSLToken advance_tok(MSLParser *p) {
    MSLToken t = cur(p);
    if (p->pos < p->ts->count) p->pos++;
    return t;
}

static inline int at_eof(MSLParser *p) {
    return cur(p).type == MSL_TOK_EOF;
}

static inline int check_type(MSLParser *p, MSLTokenType t) {
    return cur(p).type == t;
}

static inline int check_kw(MSLParser *p, MSLKeyword kw) {
    return cur(p).type == MSL_TOK_KEYWORD && cur(p).keyword == kw;
}

static inline int check_op(MSLParser *p, MSLOpKind op) {
    return cur(p).type == MSL_TOK_OPERATOR && cur(p).op_kind == op;
}

static inline int check_punct(MSLParser *p, char c) {
    MSLToken t = cur(p);
    return t.type == MSL_TOK_PUNCT && t.len == 1 &&
           p->src->data[t.pos] == c;
}

static inline int consume_punct(MSLParser *p, char c) {
    if (check_punct(p, c)) { advance_tok(p); return 1; }
    return 0;
}

static inline int consume_kw(MSLParser *p, MSLKeyword kw) {
    if (check_kw(p, kw)) { advance_tok(p); return 1; }
    return 0;
}

static inline void tok_text(MSLParser *p, MSLToken t, char *buf, size_t bufsz) {
    size_t n = t.len < bufsz - 1 ? t.len : bufsz - 1;
    memcpy(buf, p->src->data + t.pos, n);
    buf[n] = '\0';
}

static inline void parse_error(MSLParser *p, const char *msg) {
    if (p->error_count >= MSL_MAX_PARSE_ERRORS) return;
    MSLToken t = cur(p);
    /* Dedupe by source line so a single broken expression doesn't cascade
     * into 5+ squiggles as the recursive-descent parser advances token by
     * token. Editors only need one diagnostic per malformed construct;
     * downstream consumers (Problems panel, LSP clients) show them all at
     * once so the cascade is pure noise. */
    for (uint32_t i = 0; i < p->error_count; i++) {
        if (p->error_line[i] == t.line) return;
    }
    snprintf(p->errors[p->error_count], 256, "%s", msg);
    p->error_line[p->error_count] = t.line;
    p->error_col[p->error_count] = t.col;
    p->error_count++;
}

// ── Type checking predicates ────────────────────────────────────────────────

static inline int is_type_keyword(MSLKeyword kw) {
    return (kw >= MSL_KW_VOID && kw <= MSL_KW_USHORT) ||
           (kw >= MSL_KW_BOOL2 && kw <= MSL_KW_FLOAT4) ||
           (kw >= MSL_KW_FLOAT2X2 && kw <= MSL_KW_HALF4X4) ||
           (kw >= MSL_KW_TEXTURE1D && kw <= MSL_KW_SAMPLER) ||
           kw == MSL_KW_ATOMIC || kw == MSL_KW_ATOMIC_INT ||
           kw == MSL_KW_ATOMIC_UINT;
}

static inline int is_addr_space(MSLKeyword kw) {
    return kw == MSL_KW_DEVICE || kw == MSL_KW_CONSTANT ||
           kw == MSL_KW_THREAD || kw == MSL_KW_THREADGROUP ||
           kw == MSL_KW_RAY_DATA || kw == MSL_KW_OBJECT_DATA;
}

static inline int is_func_qualifier(MSLKeyword kw) {
    return kw == MSL_KW_VERTEX || kw == MSL_KW_FRAGMENT || kw == MSL_KW_KERNEL;
}

static inline int looks_like_type(MSLParser *p) {
    MSLToken t = cur(p);
    if (t.type == MSL_TOK_KEYWORD && is_type_keyword(t.keyword)) return 1;
    if (t.type == MSL_TOK_KEYWORD && is_addr_space(t.keyword)) return 1;
    if (t.type == MSL_TOK_KEYWORD && (t.keyword == MSL_KW_CONST ||
                                       t.keyword == MSL_KW_PACKED)) return 1;
    if (t.type == MSL_TOK_IDENTIFIER) {
        MSLToken nxt = peek_next(p);
        if (nxt.type == MSL_TOK_IDENTIFIER ||
            (nxt.type == MSL_TOK_OPERATOR && nxt.op_kind == MSL_OP_AMP) ||
            (nxt.type == MSL_TOK_OPERATOR && nxt.op_kind == MSL_OP_STAR))
            return 1;
        // Templated type followed by a name: `matmul2d<desc, exec<4>> op;`
        // Walk a balanced `<...>` and see whether an identifier follows. The
        // lexer merges `>>` into a single RSHIFT token, so we treat RSHIFT
        // as two `>` closings when inside a template argument list.
        if (nxt.type == MSL_TOK_OPERATOR && nxt.op_kind == MSL_OP_LT) {
            size_t i = p->pos + 2;
            int depth = 1;
            while (i < p->ts->count && depth > 0) {
                MSLToken tk = p->ts->tokens[i];
                if (tk.type == MSL_TOK_OPERATOR && tk.op_kind == MSL_OP_LT) depth++;
                else if (tk.type == MSL_TOK_OPERATOR && tk.op_kind == MSL_OP_GT) {
                    depth--;
                    if (depth == 0) { i++; break; }
                }
                else if (tk.type == MSL_TOK_OPERATOR && tk.op_kind == MSL_OP_RSHIFT) {
                    depth -= 2;
                    if (depth <= 0) { i++; break; }
                }
                i++;
            }
            if (depth <= 0 && i < p->ts->count) {
                MSLToken after = p->ts->tokens[i];
                if (after.type == MSL_TOK_IDENTIFIER) return 1;
            }
        }
    }
    return 0;
}

// ── Forward declarations (cross-file) ───────────────────────────────────────

// helpers.c
MSLTypeRef    parse_type(MSLParser *p);
MSLAttribute *parse_attributes(MSLParser *p);

// decl.c
MSLNode *parse_struct_decl(MSLParser *p);
MSLNode *parse_func_decl(MSLParser *p, MSLFuncQualifier qual);

// stmt.c
MSLNode *parse_stmt(MSLParser *p);
MSLNode *parse_block(MSLParser *p);
MSLNode *parse_var_decl_stmt(MSLParser *p);

// expr.c
MSLNode *parse_expr(MSLParser *p);
