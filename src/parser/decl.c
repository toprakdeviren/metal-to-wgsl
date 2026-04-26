// parser/decl.c — struct, func, param declaration parsing.
//
// All three constructs share the same shape: type + name + optional
// `[N]` array suffix + optional [[attribute]] list. Per-construct
// functions stay focused on their unique frame; shared bits live in
// helpers above (`parse_array_suffix`, `latch_pending_template_onto`,
// `reject_inline_sampler_decl`).

#include "private.h"

// ─────────────────────────────────────────────────────────────────────────────
// ── Shared helpers ──────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Parse a `[N]` or `[name]` array suffix and apply it to `type`.
//   `[42]`  → is_array = 1, array_size = 42
//   `[N]`   → is_array = 1, array_size_name = "N"
//             (template_instantiate substitutes N with a literal int
//              before lowering reads array_size).
//
// Empty `T arr[]` is rejected with a structured diagnostic — without
// the guard we'd silently consume `]` as the size token and produce a
// zero-sized array.
static void parse_array_suffix(MSLParser *p, MSLTypeRef *type) {
    if (!check_punct(p, '[')) return;
    advance_tok(p);                                 // [
    if (check_punct(p, ']')) {
        parse_error(p,
            "array size required — `T arr[]` is not supported; "
            "use a literal `[N]` or a non-type template parameter");
        advance_tok(p);                             // ]
        return;
    }
    MSLToken sz = advance_tok(p);
    char ibuf[sizeof(type->array_size_name)];
    tok_text(p, sz, ibuf, sizeof(ibuf));
    type->is_array = 1;
    if (sz.type == MSL_TOK_INTEGER_LIT) {
        type->array_size = atoi(ibuf);
    } else {
        snprintf(type->array_size_name, sizeof(type->array_size_name),
                 "%s", ibuf);
    }
    consume_punct(p, ']');
}

// Latch any pending `template<typename T, int N>` prefix from the
// top-level loop onto this function declaration and clear it so the
// next func starts fresh.
static void latch_pending_template_onto(MSLParser *p, MSLNode *fn_node) {
    if (!p->pending_template) return;
    fn_node->data.func.is_template = 1;
    fn_node->data.func.template_param_count = p->pending_template_param_count;
    for (int i = 0; i < p->pending_template_param_count; i++) {
        snprintf(fn_node->data.func.template_params[i],
                 sizeof(fn_node->data.func.template_params[i]),
                 "%s", p->pending_template_params[i]);
        fn_node->data.func.template_param_is_non_type[i] =
            p->pending_template_param_is_non_type[i];
    }
    p->pending_template = 0;
    p->pending_template_param_count = 0;
}

// Inline sampler declarations (`constexpr sampler s(filter::linear, ...)`)
// parse as function decls returning sampler because of the constructor-
// style `(...)` after the name. WGSL has no inline sampler — every
// sampler comes from a `var<...>: sampler` binding. Surface a clear
// migration hint rather than silently emitting a function returning
// sampler (which compiles to nonsense WGSL).
//
// Returns 1 when the decl was rejected (caller bails out and returns
// the half-built node so other top-level constructs still parse).
static int reject_inline_sampler_decl(MSLParser *p, const MSLNode *node) {
    if (strcmp(node->data.func.return_type.name, "sampler") != 0) return 0;
    parse_error(p,
        "inline `sampler` declarations are not supported — WGSL has no "
        "compile-time sampler state; declare the sampler as a "
        "[[sampler(N)]] parameter or module-level binding and configure "
        "filter/address/compare on the host side");
    return 1;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Struct ──────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static MSLNode *parse_struct_field(MSLParser *p) {
    MSLNode *field = msl_arena_alloc(p->arena);
    field->kind = MSL_NODE_FIELD_DECL;
    field->line = cur(p).line;

    field->data.field.type = parse_type(p);

    MSLToken fname = advance_tok(p);
    tok_text(p, fname, field->data.field.name, sizeof(field->data.field.name));

    parse_array_suffix(p, &field->data.field.type);
    field->data.field.attributes = parse_attributes(p);
    consume_punct(p, ';');
    return field;
}

MSLNode *parse_struct_decl(MSLParser *p) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_STRUCT_DECL;
    node->line = cur(p).line;

    advance_tok(p);                                 // struct

    MSLToken name = advance_tok(p);
    tok_text(p, name, node->data.strct.name, sizeof(node->data.strct.name));

    if (!consume_punct(p, '{')) {
        parse_error(p, "expected '{' in struct declaration");
        return node;
    }
    while (!at_eof(p) && !check_punct(p, '}')) {
        MSLNode *field = parse_struct_field(p);
        msl_add_child(node, field);
        node->data.strct.field_count++;
    }
    consume_punct(p, '}');
    // Trailing `;` is required by C/C++ grammar but we tolerate the
    // missing case (consume_punct is non-fatal): MSL files written
    // without it should still parse cleanly rather than fail.
    consume_punct(p, ';');
    return node;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Function ────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static MSLNode *parse_param(MSLParser *p) {
    MSLNode *param = msl_arena_alloc(p->arena);
    param->kind = MSL_NODE_PARAM_DECL;
    param->line = cur(p).line;

    param->data.field.type = parse_type(p);

    if (cur(p).type == MSL_TOK_IDENTIFIER || cur(p).type == MSL_TOK_KEYWORD) {
        MSLToken pname = advance_tok(p);
        tok_text(p, pname, param->data.field.name,
                 sizeof(param->data.field.name));
    }
    // C-style array suffix on parameters: `T arr[N]` or `T arr[name]`.
    // Required for templates like
    //   template<typename T, int N> T fold(T arr[N], T init).
    parse_array_suffix(p, &param->data.field.type);
    param->data.field.attributes = parse_attributes(p);

    // Optional C++ default argument: `int b = 1`. Captured as an AST
    // node and re-lowered at each call site that omits the trailing
    // argument — WGSL has no default args, so expansion happens during
    // lowering.
    if (check_op(p, MSL_OP_ASSIGN)) {
        advance_tok(p);                             // =
        param->data.field.default_expr = parse_expr(p);
    } else {
        param->data.field.default_expr = NULL;
    }
    return param;
}

MSLNode *parse_func_decl(MSLParser *p, MSLFuncQualifier qual) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_FUNC_DECL;
    node->line = cur(p).line;
    node->data.func.qualifier = qual;

    latch_pending_template_onto(p, node);

    node->data.func.return_type = parse_type(p);

    MSLToken fname = advance_tok(p);
    tok_text(p, fname, node->data.func.name, sizeof(node->data.func.name));

    if (reject_inline_sampler_decl(p, node)) return node;

    if (!consume_punct(p, '(')) {
        parse_error(p, "expected '(' in function declaration");
        return node;
    }
    while (!at_eof(p) && !check_punct(p, ')')) {
        MSLNode *param = parse_param(p);
        msl_add_child(node, param);
        node->data.func.param_count++;
        if (!consume_punct(p, ',')) break;
    }
    consume_punct(p, ')');

    // `func(...) const { ... }` — C++ method const-qualifier. Rare in
    // pure shader code but C++-flavored MSL helpers use it; we accept
    // and discard since WGSL has no notion of const methods.
    if (check_kw(p, MSL_KW_CONST)) advance_tok(p);

    if (check_punct(p, '{')) {
        MSLNode *body = parse_block(p);
        msl_add_child(node, body);
    } else {
        // Forward declaration `T name(...)`. Common in MSL header files
        // for builtin signatures — accept and produce a body-less
        // FUNC_DECL; the lower pass treats it as a stub.
        consume_punct(p, ';');
    }
    return node;
}
