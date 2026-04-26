// parser/expr.c — expression parsing (Pratt precedence climbing).
//
// Top-down precedence chain:
//   parse_expr → parse_assignment → parse_ternary
//     → parse_logical_or → ... → parse_mult → parse_unary
//     → parse_postfix → parse_primary
//
// Each binary level uses the PARSE_BINARY macro for left-associative
// folding; assignment and ternary are right-associative and hand-rolled.
// parse_primary dispatches by leading token to a focused per-kind helper.

#include "private.h"

// Forward declarations (file-local precedence chain)
static MSLNode *parse_assignment   (MSLParser *p);
static MSLNode *parse_ternary      (MSLParser *p);
static MSLNode *parse_logical_or   (MSLParser *p);
static MSLNode *parse_logical_and  (MSLParser *p);
static MSLNode *parse_bitwise_or   (MSLParser *p);
static MSLNode *parse_bitwise_xor  (MSLParser *p);
static MSLNode *parse_bitwise_and  (MSLParser *p);
static MSLNode *parse_equality     (MSLParser *p);
static MSLNode *parse_relational   (MSLParser *p);
static MSLNode *parse_shift        (MSLParser *p);
static MSLNode *parse_additive     (MSLParser *p);
static MSLNode *parse_mult         (MSLParser *p);
static MSLNode *parse_unary        (MSLParser *p);
static MSLNode *parse_postfix      (MSLParser *p);
static MSLNode *parse_primary      (MSLParser *p);

// ─────────────────────────────────────────────────────────────────────────────
// ── Small utilities ─────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Vector-component swizzle character. xyzw is the geometric basis,
// rgba the color basis, stpq the texture-coord basis. Mixing across
// bases isn't valid Metal — we accept it here and let downstream
// diagnose, since the test would just be more conservative.
static int is_swizzle_char(char c) {
    return strchr("xyzwrgbastpq", c) != NULL;
}

// Compound + plain assignment operators.
static int is_assign_op(MSLOpKind op) {
    switch (op) {
    case MSL_OP_ASSIGN:        case MSL_OP_PLUS_ASSIGN:
    case MSL_OP_MINUS_ASSIGN:  case MSL_OP_STAR_ASSIGN:
    case MSL_OP_SLASH_ASSIGN:  case MSL_OP_MOD_ASSIGN:
    case MSL_OP_AND_ASSIGN:    case MSL_OP_OR_ASSIGN:
    case MSL_OP_XOR_ASSIGN:
    case MSL_OP_LSHIFT_ASSIGN: case MSL_OP_RSHIFT_ASSIGN:
        return 1;
    default:
        return 0;
    }
}

// Skip a balanced punct pair starting at the current position (which
// must be on `open`). Returns 1 if the matching `close` was reached
// and consumed; 0 if the input ended mid-walk.
static int walk_balanced(MSLParser *p, char open, char close) {
    if (!check_punct(p, open)) return 0;
    advance_tok(p);                                  // open
    int depth = 1;
    while (!at_eof(p) && depth > 0) {
        if      (check_punct(p, open))  depth++;
        else if (check_punct(p, close)) depth--;
        advance_tok(p);
    }
    return depth == 0;
}

// MSL precision namespaces — `metal::fast::sin(x)` / `metal::precise::sin(x)`
// are libm precision hints; WGSL has only one precision per target, so
// we strip the prefix and let the bare name flow through the regular
// builtin path. Mutates `name` in place.
static void strip_msl_namespace_prefix(char *name) {
    static const char *strip_prefixes[] = {
        "metal::fast::", "metal::precise::", NULL
    };
    for (int i = 0; strip_prefixes[i]; i++) {
        size_t plen = strlen(strip_prefixes[i]);
        if (strncmp(name, strip_prefixes[i], plen) == 0) {
            memmove(name, name + plen, strlen(name) - plen + 1);
            return;
        }
    }
}

// Try to parse a `<arg1, arg2, ...>` template-arg list followed by `(`.
// On success returns 1, the position is just before the `(`, and (when
// `out_args` is non-NULL) `out_args[i]` is filled with each arg's
// verbatim token text. On failure returns 0 and rewinds to the start —
// `a < b` and similar genuine comparisons never commit.
//
// `out_args` may be NULL when the caller doesn't carry the args (e.g.
// `obj.method<T>(...)` where the method-call lookup discards them).
//
// Each arg is at most `MSL_TEMPLATE_ARG_TEXT_MAX` (= sizeof
// `call.template_args[0]`) bytes.
#define MSL_TEMPLATE_ARG_TEXT_MAX 64

static int try_parse_template_args(MSLParser *p,
                                   char (*out_args)[MSL_TEMPLATE_ARG_TEXT_MAX],
                                   int args_max,
                                   int *out_count) {
    if (out_count) *out_count = 0;
    if (!check_op(p, MSL_OP_LT)) return 0;

    size_t saved = p->pos;
    advance_tok(p);                                  // <

    size_t arg_start[MSL_MAX_TEMPLATE_PARAMS];
    size_t arg_end  [MSL_MAX_TEMPLATE_PARAMS];
    int    arg_n = 0;
    arg_start[0] = p->pos;

    int depth = 1;
    int ate_close = 0;
    while (!at_eof(p) && depth > 0) {
        if (check_op(p, MSL_OP_LT)) {
            depth++;
        } else if (check_op(p, MSL_OP_GT)) {
            depth--;
            if (depth == 0) {
                if (arg_n < MSL_MAX_TEMPLATE_PARAMS) arg_end[arg_n++] = p->pos;
                ate_close = 1;
                break;
            }
        } else if (check_op(p, MSL_OP_RSHIFT)) {
            // `>>` closes two levels at once (e.g. `<vec<int>>`).
            depth -= 2;
            if (depth <= 0) {
                if (arg_n < MSL_MAX_TEMPLATE_PARAMS) arg_end[arg_n++] = p->pos;
                advance_tok(p);
                ate_close = 1;
                break;
            }
        } else if (depth == 1 && check_punct(p, ',')) {
            if (arg_n < MSL_MAX_TEMPLATE_PARAMS) {
                arg_end[arg_n++] = p->pos;
                if (arg_n < MSL_MAX_TEMPLATE_PARAMS)
                    arg_start[arg_n] = p->pos + 1;
            }
        } else if (check_punct(p, ';') || check_punct(p, '{') ||
                   check_punct(p, '}')) {
            // Statement / block boundary mid-walk → can't be a template list.
            depth = -1;
            break;
        }
        advance_tok(p);
    }

    if (!ate_close || depth > 0) {
        p->pos = saved;
        return 0;
    }
    if (depth == 0) advance_tok(p);                  // eat the single `>`
    if (!check_punct(p, '(')) {
        p->pos = saved;
        return 0;
    }
    // Commit: serialize each arg's tokens into out_args[].
    if (out_args && args_max > 0) {
        int copy_n = arg_n < args_max ? arg_n : args_max;
        for (int ai = 0; ai < copy_n; ai++) {
            size_t out = 0;
            for (size_t i = arg_start[ai];
                 i < arg_end[ai] && out + 1 < MSL_TEMPLATE_ARG_TEXT_MAX; i++) {
                char part[32];
                tok_text(p, p->ts->tokens[i], part, sizeof(part));
                size_t plen = strlen(part);
                if (out + plen >= MSL_TEMPLATE_ARG_TEXT_MAX) break;
                memcpy(out_args[ai] + out, part, plen);
                out += plen;
            }
            out_args[ai][out] = '\0';
        }
    }
    if (out_count) *out_count = arg_n;
    return 1;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Top-level + assignment + ternary ────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

MSLNode *parse_expr(MSLParser *p) {
    return parse_assignment(p);
}

static MSLNode *parse_assignment(MSLParser *p) {
    MSLNode *left = parse_ternary(p);
    if (!is_assign_op(cur(p).op_kind) || cur(p).type != MSL_TOK_OPERATOR) {
        return left;
    }
    MSLToken op = advance_tok(p);
    MSLNode *right = parse_assignment(p);            // right-assoc
    MSLNode *bin = msl_arena_alloc(p->arena);
    bin->kind = MSL_NODE_BINARY_EXPR;
    bin->data.binary.op = op.op_kind;
    bin->line = op.line;
    msl_add_child(bin, left);
    msl_add_child(bin, right);
    return bin;
}

static MSLNode *parse_ternary(MSLParser *p) {
    MSLNode *cond = parse_logical_or(p);
    if (!check_op(p, MSL_OP_QUESTION)) return cond;

    advance_tok(p);                                  // ?
    MSLNode *then_expr = parse_expr(p);
    if (check_op(p, MSL_OP_COLON)) advance_tok(p);
    MSLNode *else_expr = parse_ternary(p);           // right-assoc
    MSLNode *tern = msl_arena_alloc(p->arena);
    tern->kind = MSL_NODE_TERNARY_EXPR;
    tern->line = cond->line;
    msl_add_child(tern, cond);
    msl_add_child(tern, then_expr);
    msl_add_child(tern, else_expr);
    return tern;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Binary operator chain ───────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Generates a left-associative binary parse rule for one precedence level.
#define PARSE_BINARY(name, inner, ...)                                         \
    static MSLNode *name(MSLParser *p) {                                       \
        MSLNode *left = inner(p);                                              \
        MSLOpKind ops[] = {__VA_ARGS__};                                       \
        int n = sizeof(ops) / sizeof(ops[0]);                                  \
        for (;;) {                                                             \
            int matched = 0;                                                   \
            for (int i = 0; i < n; i++) {                                      \
                if (check_op(p, ops[i])) {                                     \
                    MSLToken op = advance_tok(p);                              \
                    MSLNode *right = inner(p);                                 \
                    MSLNode *bin = msl_arena_alloc(p->arena);                  \
                    bin->kind = MSL_NODE_BINARY_EXPR;                          \
                    bin->data.binary.op = op.op_kind;                          \
                    bin->line = op.line;                                       \
                    msl_add_child(bin, left);                                  \
                    msl_add_child(bin, right);                                 \
                    left = bin;                                                \
                    matched = 1;                                               \
                    break;                                                     \
                }                                                              \
            }                                                                  \
            if (!matched) break;                                               \
        }                                                                      \
        return left;                                                           \
    }

// Highest-to-lowest precedence (matches C / MSL):
//   unary > * / % > + - > << >> > < > <= >= > == != > & > ^ > | > && > || > ?: > =
PARSE_BINARY(parse_logical_or,  parse_logical_and, MSL_OP_OR)
PARSE_BINARY(parse_logical_and, parse_bitwise_or,  MSL_OP_AND)
PARSE_BINARY(parse_bitwise_or,  parse_bitwise_xor, MSL_OP_PIPE)
PARSE_BINARY(parse_bitwise_xor, parse_bitwise_and, MSL_OP_CARET)
PARSE_BINARY(parse_bitwise_and, parse_equality,    MSL_OP_AMP)
PARSE_BINARY(parse_equality,    parse_relational,  MSL_OP_EQ, MSL_OP_NEQ)
PARSE_BINARY(parse_relational,  parse_shift,       MSL_OP_LT, MSL_OP_GT, MSL_OP_LEQ, MSL_OP_GEQ)
PARSE_BINARY(parse_shift,       parse_additive,    MSL_OP_LSHIFT, MSL_OP_RSHIFT)
PARSE_BINARY(parse_additive,    parse_mult,        MSL_OP_PLUS, MSL_OP_MINUS)
PARSE_BINARY(parse_mult,        parse_unary,       MSL_OP_STAR, MSL_OP_SLASH, MSL_OP_PERCENT)

// ─────────────────────────────────────────────────────────────────────────────
// ── Unary ───────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static MSLNode *parse_unary(MSLParser *p) {
    if (check_op(p, MSL_OP_MINUS) || check_op(p, MSL_OP_PLUS) ||
        check_op(p, MSL_OP_BANG)  || check_op(p, MSL_OP_TILDE) ||
        check_op(p, MSL_OP_INC)   || check_op(p, MSL_OP_DEC) ||
        check_op(p, MSL_OP_AMP)   || check_op(p, MSL_OP_STAR)) {
        MSLToken op = advance_tok(p);
        MSLNode *operand = parse_unary(p);
        MSLNode *u = msl_arena_alloc(p->arena);
        u->kind = MSL_NODE_UNARY_EXPR;
        u->data.unary.op = op.op_kind;
        u->line = op.line;
        msl_add_child(u, operand);
        return u;
    }
    return parse_postfix(p);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Postfix operations ──────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
// Each helper returns a new node that wraps `expr`, or NULL when the
// current token isn't its kind. parse_postfix loops applying them
// until none match.

// `.member` or `.swizzle`. A short identifier composed entirely of
// xyzw/rgba/stpq characters becomes a SWIZZLE_EXPR; anything else is a
// regular MEMBER_EXPR.
static MSLNode *postfix_member_or_swizzle(MSLParser *p, MSLNode *expr) {
    if (!check_op(p, MSL_OP_DOT)) return NULL;
    advance_tok(p);
    MSLToken mem = advance_tok(p);
    char member_name[128];
    tok_text(p, mem, member_name, sizeof(member_name));

    size_t mlen = strlen(member_name);
    int is_swizzle = (mlen > 0 && mlen <= 4);
    for (size_t i = 0; i < mlen && is_swizzle; i++) {
        if (!is_swizzle_char(member_name[i])) is_swizzle = 0;
    }

    MSLNode *acc = msl_arena_alloc(p->arena);
    acc->kind = is_swizzle ? MSL_NODE_SWIZZLE_EXPR : MSL_NODE_MEMBER_EXPR;
    acc->line = mem.line;
    memcpy(acc->data.member.member, member_name,
           sizeof(acc->data.member.member));
    msl_add_child(acc, expr);
    return acc;
}

// `[expr]`.
static MSLNode *postfix_index(MSLParser *p, MSLNode *expr) {
    if (!check_punct(p, '[')) return NULL;
    advance_tok(p);
    MSLNode *idx = parse_expr(p);
    consume_punct(p, ']');
    MSLNode *ie = msl_arena_alloc(p->arena);
    ie->kind = MSL_NODE_INDEX_EXPR;
    ie->line = idx->line;
    msl_add_child(ie, expr);
    msl_add_child(ie, idx);
    return ie;
}

// `obj.method<T, ...>(args)` — templated method call. Tries to consume
// `<...>` and verify a `(` follows; on commitment, the template args
// are dropped (WGSL has no user generics) and we leave `expr` for the
// regular postfix_call to pick up.
//
// Returns NULL whether or not we committed to consuming `<...>` —
// this helper just normalizes the position. The caller's call-site
// loop continues regardless.
static void postfix_consume_template_args_if_method_call(MSLParser *p,
                                                         const MSLNode *expr) {
    if (!check_op(p, MSL_OP_LT)) return;
    if (expr->kind != MSL_NODE_IDENTIFIER &&
        expr->kind != MSL_NODE_MEMBER_EXPR) return;
    // We don't carry the args anywhere in the method-call path —
    // try_parse_template_args either commits and consumes them, or
    // rewinds if `(` doesn't follow.
    int dummy_count = 0;
    (void)try_parse_template_args(p, NULL, 0, &dummy_count);
}

// Function call: `expr(args)`, or method call: `obj.method(args)`.
// Only valid when `expr` is an identifier or member-access node.
static MSLNode *postfix_call(MSLParser *p, MSLNode *expr) {
    if (!check_punct(p, '(')) return NULL;
    if (expr->kind != MSL_NODE_IDENTIFIER &&
        expr->kind != MSL_NODE_MEMBER_EXPR) return NULL;

    advance_tok(p);                                  // (
    MSLNode *call = msl_arena_alloc(p->arena);
    call->kind = MSL_NODE_CALL_EXPR;
    call->line = expr->line;
    if (expr->kind == MSL_NODE_IDENTIFIER) {
        memcpy(call->data.call.callee, expr->data.ident.name,
               sizeof(call->data.call.callee));
    } else {
        // `obj.method(args)` — store the method name; the receiver
        // becomes the first child so lower can pull it out as `self`.
        memcpy(call->data.call.callee, expr->data.member.member,
               sizeof(call->data.call.callee));
        if (expr->first_child) msl_add_child(call, expr->first_child);
    }
    while (!at_eof(p) && !check_punct(p, ')')) {
        MSLNode *arg = parse_expr(p);
        msl_add_child(call, arg);
        call->data.call.arg_count++;
        if (!consume_punct(p, ',')) break;
    }
    consume_punct(p, ')');
    return call;
}

// `expr++` / `expr--`.
static MSLNode *postfix_inc_dec(MSLParser *p, MSLNode *expr) {
    if (!check_op(p, MSL_OP_INC) && !check_op(p, MSL_OP_DEC)) return NULL;
    MSLToken op = advance_tok(p);
    MSLNode *pf = msl_arena_alloc(p->arena);
    pf->kind = MSL_NODE_POSTFIX_EXPR;
    pf->data.unary.op = op.op_kind;
    pf->line = op.line;
    msl_add_child(pf, expr);
    return pf;
}

static MSLNode *parse_postfix(MSLParser *p) {
    MSLNode *expr = parse_primary(p);
    for (;;) {
        // Note: try-template before postfix_call so `obj.method<T>(args)`
        // strips the `<T>` before postfix_call sees the `(`.
        postfix_consume_template_args_if_method_call(p, expr);

        MSLNode *next = postfix_member_or_swizzle(p, expr);
        if (!next) next = postfix_index   (p, expr);
        if (!next) next = postfix_call    (p, expr);
        if (!next) next = postfix_inc_dec (p, expr);
        if (!next) break;
        expr = next;
    }
    return expr;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Primary expression dispatch ─────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Integer literal, including hex (`0x..`) and binary (`0b..`) forms.
static MSLNode *parse_primary_int_literal(MSLParser *p) {
    MSLToken t = advance_tok(p);
    MSLNode *n = msl_arena_alloc(p->arena);
    n->kind = MSL_NODE_LITERAL_INT;
    n->line = t.line;
    char ibuf[32];
    tok_text(p, t, ibuf, sizeof(ibuf));
    if (ibuf[0] == '0' && (ibuf[1] == 'x' || ibuf[1] == 'X'))
        n->data.lit_int.value = strtol(ibuf, NULL, 16);
    else if (ibuf[0] == '0' && (ibuf[1] == 'b' || ibuf[1] == 'B'))
        n->data.lit_int.value = strtol(ibuf + 2, NULL, 2);
    else
        n->data.lit_int.value = strtol(ibuf, NULL, 10);
    return n;
}

static MSLNode *parse_primary_float_literal(MSLParser *p) {
    MSLToken t = advance_tok(p);
    MSLNode *n = msl_arena_alloc(p->arena);
    n->kind = MSL_NODE_LITERAL_FLOAT;
    n->line = t.line;
    char fbuf[64];
    tok_text(p, t, fbuf, sizeof(fbuf));
    n->data.lit_float.value = strtod(fbuf, NULL);
    return n;
}

// Strings appear in [[host_name("X")]] and similar attributes — the
// attribute parser handles those via tok_text on the literal token.
// In an expression context strings are rare but legal-looking; we
// produce an opaque LITERAL_INT(0) so the AST shape stays valid and
// downstream lowering ignores it (no MSL operator accepts a string
// as an operand).
static MSLNode *parse_primary_string_literal(MSLParser *p) {
    MSLToken t = advance_tok(p);
    MSLNode *n = msl_arena_alloc(p->arena);
    n->kind = MSL_NODE_LITERAL_INT;
    n->line = t.line;
    n->data.lit_int.value = 0;                       // explicit; arena
                                                     // alloc zeroes too
    return n;
}

// Parenthesized expression OR C-style cast.
//   (Type)expr             — simple type cast
//   (device const T*)expr  — address space + qualifiers + pointer cast
// WGSL has no cast syntax; we synthesize a CONSTRUCTOR_EXPR (for
// non-bitcasts) since `Type(value)` is the WGSL constructor form.
// Pointer casts drop the `*` and emit the bare element constructor;
// shader code rarely needs reinterpret-style pointer casts and WGSL
// can't express them anyway.
static MSLNode *parse_primary_paren_or_cast(MSLParser *p) {
    MSLToken next = peek_next(p);
    int cast_lead = (next.type == MSL_TOK_KEYWORD &&
                     (is_type_keyword(next.keyword) ||
                      is_addr_space(next.keyword)   ||
                      next.keyword == MSL_KW_CONST  ||
                      next.keyword == MSL_KW_CONSTEXPR));
    if (cast_lead) {
        size_t saved = p->pos;
        advance_tok(p);                              // (
        MSLTypeRef cast_ty = parse_type(p);
        if (check_punct(p, ')') &&
            cast_ty.name[0] && cast_ty.name[0] != '?') {
            advance_tok(p);                          // )
            MSLNode *operand = parse_unary(p);
            MSLNode *ctor = msl_arena_alloc(p->arena);
            ctor->kind = MSL_NODE_CONSTRUCTOR_EXPR;
            ctor->line = cur(p).line;
            snprintf(ctor->data.call.callee,
                     sizeof(ctor->data.call.callee),
                     "%s", cast_ty.name);
            ctor->data.call.arg_count = 1;
            msl_add_child(ctor, operand);
            return ctor;
        }
        p->pos = saved;                              // not a cast
    }
    advance_tok(p);                                  // (
    MSLNode *inner = parse_expr(p);
    consume_punct(p, ')');
    return inner;
}

// `floatN(...)`, `half2(...)` etc. — keyword type used as constructor.
// Falls back to a bare identifier node when the type isn't followed
// by `(` (rare; happens when a type name appears in a value context).
static MSLNode *parse_primary_type_constructor(MSLParser *p) {
    MSLToken type_tok = advance_tok(p);
    if (!check_punct(p, '(')) {
        MSLNode *id = msl_arena_alloc(p->arena);
        id->kind = MSL_NODE_IDENTIFIER;
        id->line = type_tok.line;
        tok_text(p, type_tok, id->data.ident.name, sizeof(id->data.ident.name));
        return id;
    }
    advance_tok(p);                                  // (
    MSLNode *ctor = msl_arena_alloc(p->arena);
    ctor->kind = MSL_NODE_CONSTRUCTOR_EXPR;
    ctor->line = type_tok.line;
    tok_text(p, type_tok, ctor->data.call.callee,
             sizeof(ctor->data.call.callee));

    while (!at_eof(p) && !check_punct(p, ')')) {
        MSLNode *arg = parse_expr(p);
        msl_add_child(ctor, arg);
        ctor->data.call.arg_count++;
        if (!consume_punct(p, ',')) break;
    }
    consume_punct(p, ')');
    return ctor;
}

// Lambda expressions `[capture](params) [mutable] [-> ret] { body }`.
// WGSL has no closures; we still consume the syntax to keep parsing
// alive past the offending site and emit a structured diagnostic so
// the user can see WHY their shader was rejected.
//
// MSL_LAMBDA_HEADER_SCAN_MAX caps the gap between `)` and `{` — the
// only tokens legal in that gap are the trailing return type, `mutable`,
// `noexcept`, and attribute brackets. 64 tokens is more than any real
// lambda header needs; if we exceed it we rewind (probably wasn't a
// lambda after all).
#define MSL_LAMBDA_HEADER_SCAN_MAX 64

static MSLNode *parse_primary_lambda(MSLParser *p) {
    size_t saved = p->pos;
    if (!walk_balanced(p, '[', ']')) { p->pos = saved; return NULL; }
    if (!check_punct(p, '(')) { p->pos = saved; return NULL; }
    if (!walk_balanced(p, '(', ')')) { p->pos = saved; return NULL; }
    int guard = MSL_LAMBDA_HEADER_SCAN_MAX;
    while (!at_eof(p) && !check_punct(p, '{') && guard-- > 0) {
        advance_tok(p);
    }
    if (!check_punct(p, '{')) { p->pos = saved; return NULL; }
    if (!walk_balanced(p, '{', '}')) { p->pos = saved; return NULL; }

    parse_error(p,
        "lambda expressions (Metal 3.2+) have no WGSL equivalent "
        "— extract the body into a named function");
    // Placeholder so downstream parsing doesn't crash on NULL.
    MSLNode *placeholder = msl_arena_alloc(p->arena);
    placeholder->kind = MSL_NODE_LITERAL_INT;
    placeholder->data.lit_int.value = 0;
    return placeholder;
}

// `{ a, b, c }` — array initializer.
static MSLNode *parse_primary_array_init(MSLParser *p) {
    MSLToken t = cur(p);
    advance_tok(p);                                  // {
    MSLNode *arr = msl_arena_alloc(p->arena);
    arr->kind = MSL_NODE_ARRAY_INIT;
    arr->line = t.line;
    while (!at_eof(p) && !check_punct(p, '}')) {
        MSLNode *elem = parse_expr(p);
        msl_add_child(arr, elem);
        if (!consume_punct(p, ',')) break;
    }
    consume_punct(p, '}');
    return arr;
}

// Build a `::`-scoped name: `ns::part::part::...`.
static void read_scoped_identifier(MSLParser *p, MSLToken first,
                                   char *out, size_t out_size) {
    tok_text(p, first, out, out_size);
    while (check_op(p, MSL_OP_SCOPE)) {
        advance_tok(p);                              // ::
        MSLToken part = advance_tok(p);
        char part_buf[64];
        tok_text(p, part, part_buf, sizeof(part_buf));
        size_t cur_len = strlen(out);
        snprintf(out + cur_len, out_size - cur_len, "::%s", part_buf);
    }
}

// Identifier in expression position. Handles `::`-scoped names, the
// Metal 4 tensor_ops reject, the metal::fast/precise prefix strip,
// optional `<T, ...>` template args, and either function-call or bare
// reference fallout.
static MSLNode *parse_primary_identifier(MSLParser *p) {
    MSLToken t = advance_tok(p);

    char scoped_name[128];
    read_scoped_identifier(p, t, scoped_name, sizeof(scoped_name));

    // Metal 4 tensor ops (`mpp::tensor_ops::matmul2d`, etc.) target
    // dedicated hardware units with no WGSL equivalent. Reject at
    // parse time — software emulation would be orders of magnitude
    // slower than the native op.
    if (strstr(scoped_name, "tensor_ops::") != NULL) {
        parse_error(p,
            "Metal 4 tensor operations have no WGSL equivalent — "
            "rewrite as an explicit compute kernel over a device buffer");
    }
    strip_msl_namespace_prefix(scoped_name);

    // Optional `<T, ..., N>` template-arg list — only commits if the
    // closing `>` is followed by `(`.
    char tpl_args[MSL_MAX_TEMPLATE_PARAMS][MSL_TEMPLATE_ARG_TEXT_MAX] = {{0}};
    int  tpl_arg_count = 0;
    (void)try_parse_template_args(p, tpl_args, MSL_MAX_TEMPLATE_PARAMS,
                                  &tpl_arg_count);

    if (check_punct(p, '(')) {
        advance_tok(p);                              // (
        MSLNode *call = msl_arena_alloc(p->arena);
        call->kind = MSL_NODE_CALL_EXPR;
        call->line = t.line;
        snprintf(call->data.call.callee, sizeof(call->data.call.callee),
                 "%s", scoped_name);
        call->data.call.template_arg_count = tpl_arg_count;
        for (int i = 0; i < tpl_arg_count; i++) {
            snprintf(call->data.call.template_args[i],
                     sizeof(call->data.call.template_args[i]),
                     "%s", tpl_args[i]);
        }
        while (!at_eof(p) && !check_punct(p, ')')) {
            MSLNode *arg = parse_expr(p);
            msl_add_child(call, arg);
            call->data.call.arg_count++;
            if (!consume_punct(p, ',')) break;
        }
        consume_punct(p, ')');
        return call;
    }

    MSLNode *id = msl_arena_alloc(p->arena);
    id->kind = MSL_NODE_IDENTIFIER;
    id->line = t.line;
    snprintf(id->data.ident.name, sizeof(id->data.ident.name),
             "%s", scoped_name);
    return id;
}

static MSLNode *parse_primary(MSLParser *p) {
    MSLToken t = cur(p);

    if (t.type == MSL_TOK_INTEGER_LIT) return parse_primary_int_literal(p);
    if (t.type == MSL_TOK_FLOAT_LIT)   return parse_primary_float_literal(p);
    if (t.type == MSL_TOK_STRING_LIT)  return parse_primary_string_literal(p);

    if (check_punct(p, '(')) return parse_primary_paren_or_cast(p);

    if (t.type == MSL_TOK_KEYWORD && is_type_keyword(t.keyword)) {
        return parse_primary_type_constructor(p);
    }

    // `[` at primary position is a lambda. Subscripts (`a[i]`) are
    // postfix and never reach here — they need a primary first.
    // Attribute brackets `[[...]]` are a different token type.
    if (check_punct(p, '[')) {
        MSLNode *lambda = parse_primary_lambda(p);
        if (lambda) return lambda;
        // Wasn't actually a lambda — fall through to the error path.
    }

    if (check_punct(p, '{')) return parse_primary_array_init(p);

    if (t.type == MSL_TOK_IDENTIFIER) return parse_primary_identifier(p);

    parse_error(p, "unexpected token in expression");
    advance_tok(p);                                  // skip
    MSLNode *err = msl_arena_alloc(p->arena);
    err->kind = MSL_NODE_IDENTIFIER;
    snprintf(err->data.ident.name, sizeof(err->data.ident.name), "<error>");
    return err;
}
