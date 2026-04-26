// parser/core.c — MSL parser orchestrator + debug helpers
//
// `msl_parse_program` is the top-level dispatcher. Each top-level
// construct (preprocessor directive, `using namespace`, struct, enum,
// typedef, template prefix, function/global) has its own focused
// helper; the orchestrator just classifies the next token and routes
// to the right one.
//
// Per-construct AST nodes (struct fields, function params, statements,
// expressions) are produced by parse_struct_decl / parse_func_decl /
// parse_var_decl_stmt in decl.c. We only own the top-level traffic
// here.

#include "private.h"

// ─────────────────────────────────────────────────────────────────────────────
// ── Static reject tables ────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Function-level [[...]] qualifiers that name Metal-only stages or
// pipelines. Each entry pairs the attribute with a migration hint that
// the user sees in `msl_diagnostic`. Mirror of the type-name reject
// table in parser/helpers.c.
//
// Note: [[visible]] and [[stitchable]] are intentionally *not* listed.
// They mark functions for function-pointer indirection / pipeline
// stitching — features WGSL doesn't have, but the body is still a
// regular callable function so emitting it as a plain WGSL `fn` is
// correct (just less powerful). The user only loses the indirect-call
// use case.
static const struct {
    const char *attr;
    const char *hint;
} unsupported_function_qualifiers[] = {
    { "mesh",
      "[[mesh]] shaders have no WGSL equivalent — emit "
      "geometry from a compute pass that writes a vertex buffer" },
    { "object",
      "[[object]] shaders have no WGSL equivalent — there is "
      "no mesh-shader pipeline in WebGPU" },
    { "tile",
      "[[tile]] shaders have no WGSL equivalent — tile memory "
      "is a Metal-only feature" },
    { "intersection",
      "[[intersection]] functions have no WGSL equivalent — "
      "WebGPU has no ray-tracing pipeline yet" },
    { "patch",
      "[[patch]] tessellation has no WGSL equivalent — "
      "WebGPU has no tessellation pipeline" },
    { NULL, NULL }
};

// ─────────────────────────────────────────────────────────────────────────────
// ── Init ────────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

void msl_parser_init(MSLParser *p, const MSLSource *src,
                     const MSLTokenStream *ts, MSLArena *arena) {
    memset(p, 0, sizeof(*p));
    p->src   = src;
    p->ts    = ts;
    p->pos   = 0;
    p->arena = arena;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Per-construct parsers ───────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// `#include "..."`, `#define X 1`, etc. The lexer captures the entire
// directive line as one MSL_TOK_PREPROCESSOR token; we just wrap it.
static MSLNode *parse_preprocessor_directive(MSLParser *p) {
    MSLToken t = cur(p);
    MSLNode *inc = msl_arena_alloc(p->arena);
    inc->kind = MSL_NODE_INCLUDE;
    inc->line = t.line;
    tok_text(p, t, inc->data.include.path, sizeof(inc->data.include.path));
    advance_tok(p);
    return inc;
}

// `using namespace metal;`. Common at the top of MSL files. We record
// it as a no-op AST node — WGSL has no namespaces, but the AST shape
// matters for round-trip dumps.
static MSLNode *parse_using_namespace_decl(MSLParser *p) {
    MSLToken t = cur(p);
    MSLNode *ns = msl_arena_alloc(p->arena);
    ns->kind = MSL_NODE_USING_NAMESPACE;
    ns->line = t.line;
    advance_tok(p);                     // using
    consume_kw(p, MSL_KW_NAMESPACE);
    advance_tok(p);                     // namespace name
    consume_punct(p, ';');
    return ns;
}

// `enum [class|struct] Name [: <underlying-type>] { val [= expr], ... };`
// MSL/C++ scoped enums (`enum class` / `enum struct`) are accepted
// alongside the unscoped form — both produce the same AST shape; the
// `class`/`struct` keyword is decorative for our purposes.
static MSLNode *parse_enum_decl(MSLParser *p) {
    MSLToken t = cur(p);
    advance_tok(p);                     // enum
    if (check_kw(p, MSL_KW_CLASS) || check_kw(p, MSL_KW_STRUCT)) {
        advance_tok(p);                 // optional `class` / `struct`
    }

    MSLNode *en = msl_arena_alloc(p->arena);
    en->kind = MSL_NODE_ENUM_DECL;
    en->line = t.line;
    // Default underlying type is `int` per MSL/C++ rules.
    snprintf(en->data.field.type.name, sizeof(en->data.field.type.name), "int");

    MSLToken name = advance_tok(p);
    tok_text(p, name, en->data.field.name, sizeof(en->data.field.name));

    if (check_op(p, MSL_OP_COLON)) {
        advance_tok(p);
        en->data.field.type = parse_type(p);
    }

    consume_punct(p, '{');
    while (!at_eof(p) && !check_punct(p, '}')) {
        MSLNode *val = msl_arena_alloc(p->arena);
        val->kind = MSL_NODE_FIELD_DECL;
        val->line = cur(p).line;
        MSLToken vn = advance_tok(p);
        tok_text(p, vn, val->data.field.name, sizeof(val->data.field.name));
        if (check_op(p, MSL_OP_ASSIGN)) {
            advance_tok(p);
            msl_add_child(val, parse_expr(p));
        }
        msl_add_child(en, val);
        if (check_punct(p, ',')) advance_tok(p);
    }
    consume_punct(p, '}');
    consume_punct(p, ';');
    return en;
}

// `typedef <type> <name>;`
static MSLNode *parse_typedef_decl(MSLParser *p) {
    MSLToken t = cur(p);
    advance_tok(p);                     // typedef
    MSLNode *td = msl_arena_alloc(p->arena);
    td->kind = MSL_NODE_TYPEDEF_DECL;
    td->line = t.line;
    td->data.field.type = parse_type(p);
    MSLToken name = advance_tok(p);
    tok_text(p, name, td->data.field.name, sizeof(td->data.field.name));
    consume_punct(p, ';');
    return td;
}

// Skip ahead to the next plausible top-level construct. Walks balanced
// `{}` for function bodies and stops at the matching `}`, or at the
// next `;` for non-function declarations. Used by the template-prefix
// recovery path so a malformed template doesn't poison the rest of
// the file.
static void skip_to_next_decl(MSLParser *p) {
    while (!at_eof(p)) {
        if (check_punct(p, '{')) {
            int depth = 1;
            advance_tok(p);
            while (!at_eof(p) && depth > 0) {
                if      (check_punct(p, '{')) depth++;
                else if (check_punct(p, '}')) depth--;
                advance_tok(p);
            }
            return;
        }
        if (check_punct(p, ';')) {
            advance_tok(p);
            return;
        }
        advance_tok(p);
    }
}

// Parse a `template<typename T, int N, ...>` prefix. Accepts a comma-
// separated list of `typename T` / `class T` (type params) and `int N`
// (non-type integer params). On success, stashes the params in
// `p->pending_template_*` so the next `parse_func_decl` latches them
// onto its FUNC_DECL node.
//
// Returns 1 on a parsed prefix, 0 on a malformed one. On 0, the caller
// is responsible for recovery (we leave `p` positioned just after the
// `template` keyword and the optional `<...>`).
static int parse_template_prefix(MSLParser *p) {
    advance_tok(p);                     // template
    if (!check_op(p, MSL_OP_LT)) return 0;
    advance_tok(p);                     // <

    char param_names[MSL_MAX_TEMPLATE_PARAMS][MSL_TEMPLATE_PARAM_NAME_MAX] = {{0}};
    int  is_non_type[MSL_MAX_TEMPLATE_PARAMS] = {0};
    int  count = 0;

    while (!at_eof(p) && !check_op(p, MSL_OP_GT) &&
           count < MSL_MAX_TEMPLATE_PARAMS) {
        int non_type = 0;
        if (check_kw(p, MSL_KW_TYPENAME) || check_kw(p, MSL_KW_CLASS)) {
            advance_tok(p);
        } else if (check_kw(p, MSL_KW_INT)) {
            // `int N` — non-type parameter (size, count, ...).
            // Other integer types and bool/enum can land later.
            advance_tok(p);
            non_type = 1;
        } else {
            return 0;
        }
        if (cur(p).type != MSL_TOK_IDENTIFIER) return 0;
        MSLToken n = advance_tok(p);
        tok_text(p, n, param_names[count], sizeof(param_names[count]));
        is_non_type[count] = non_type;
        count++;
        if (check_punct(p, ',')) advance_tok(p);
    }
    if (!check_op(p, MSL_OP_GT) || count == 0) return 0;
    advance_tok(p);                     // >

    p->pending_template = 1;
    p->pending_template_param_count = count;
    for (int i = 0; i < count; i++) {
        snprintf(p->pending_template_params[i],
                 sizeof(p->pending_template_params[i]),
                 "%s", param_names[i]);
        p->pending_template_param_is_non_type[i] = is_non_type[i];
    }
    return 1;
}

// Recovery wrapper for parse_template_prefix. On parse failure, walks
// the `<...>` body to consume it, emits a structured diagnostic, and
// skips to the next declaration so we don't drop the rest of the file.
static void recover_from_bad_template(MSLParser *p, size_t saved_pos) {
    p->pos = saved_pos;
    advance_tok(p);                     // template
    if (check_op(p, MSL_OP_LT)) {
        advance_tok(p);
        int depth = 1;
        while (!at_eof(p) && depth > 0) {
            if      (check_op(p, MSL_OP_LT)) depth++;
            else if (check_op(p, MSL_OP_GT)) depth--;
            advance_tok(p);
        }
    }
    parse_error(p, "template<...> must be a comma-separated list "
                   "of `typename T` / `class T` / `int N` parameters");
    skip_to_next_decl(p);
}

// Parse function-level [[...]] attributes (when present) and reject
// any that name Metal-only stages or pipelines. Returns the attribute
// list (possibly NULL) for the caller to attach to the function decl.
static MSLAttribute *parse_func_attrs_with_reject(MSLParser *p) {
    if (!check_type(p, MSL_TOK_ATTR_OPEN)) return NULL;
    MSLAttribute *attrs = parse_attributes(p);
    for (MSLAttribute *a = attrs; a; a = a->next) {
        for (int i = 0; unsupported_function_qualifiers[i].attr; i++) {
            if (strcmp(a->name, unsupported_function_qualifiers[i].attr) == 0) {
                parse_error(p, unsupported_function_qualifiers[i].hint);
                break;
            }
        }
    }
    return attrs;
}

// Map a function qualifier keyword (vertex/fragment/kernel) to its
// MSL_QUAL_* enum value, advancing past the token if matched. Returns
// MSL_QUAL_NONE for non-qualifier tokens.
static MSLFuncQualifier consume_optional_func_qualifier(MSLParser *p) {
    MSLToken t = cur(p);
    if (t.type != MSL_TOK_KEYWORD || !is_func_qualifier(t.keyword)) {
        return MSL_QUAL_NONE;
    }
    MSLFuncQualifier q = MSL_QUAL_NONE;
    if      (t.keyword == MSL_KW_VERTEX)   q = MSL_QUAL_VERTEX;
    else if (t.keyword == MSL_KW_FRAGMENT) q = MSL_QUAL_FRAGMENT;
    else if (t.keyword == MSL_KW_KERNEL)   q = MSL_QUAL_KERNEL;
    advance_tok(p);
    return q;
}

// Disambiguate function declaration vs global variable. Both start
// with `<type> <name>`; a `(` after the name turns it into a function.
// Returns the parsed AST node — caller attaches `attrs` to func decls
// (globals don't carry function-level attributes).
static MSLNode *parse_function_or_global(MSLParser *p, MSLFuncQualifier qual,
                                         MSLAttribute *fn_attrs) {
    size_t saved = p->pos;
    MSLTypeRef _t = parse_type(p);
    (void)_t;
    if (cur(p).type == MSL_TOK_IDENTIFIER) {
        advance_tok(p);
        if (check_punct(p, '(')) {
            // Function declaration — rewind so parse_func_decl re-parses
            // the type from scratch into its FUNC_DECL node.
            p->pos = saved;
            MSLNode *fn = parse_func_decl(p, qual);
            fn->data.func.attributes = fn_attrs;
            return fn;
        }
    }
    // Global variable — rewind and parse as a var decl statement.
    p->pos = saved;
    return parse_var_decl_stmt(p);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Top-level dispatcher ────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

MSLNode *msl_parse_program(MSLParser *p) {
    MSLNode *program = msl_arena_alloc(p->arena);
    program->kind = MSL_NODE_PROGRAM;

    while (!at_eof(p)) {
        if (check_type(p, MSL_TOK_PREPROCESSOR)) {
            msl_add_child(program, parse_preprocessor_directive(p));
            continue;
        }
        if (check_kw(p, MSL_KW_USING)) {
            msl_add_child(program, parse_using_namespace_decl(p));
            continue;
        }
        if (check_kw(p, MSL_KW_STRUCT)) {
            msl_add_child(program, parse_struct_decl(p));
            continue;
        }
        if (check_kw(p, MSL_KW_ENUM)) {
            msl_add_child(program, parse_enum_decl(p));
            continue;
        }
        if (check_kw(p, MSL_KW_TYPEDEF)) {
            msl_add_child(program, parse_typedef_decl(p));
            continue;
        }

        // `template<...>` is a prefix on the next function decl. On
        // success, params are stashed and we fall through to the
        // function/global path. On failure, recover and continue.
        if (check_kw(p, MSL_KW_TEMPLATE)) {
            size_t saved = p->pos;
            if (!parse_template_prefix(p)) {
                recover_from_bad_template(p, saved);
                continue;
            }
            // Fall through — the very next decl picks up the pending
            // template params.
        }

        // Function-level [[attrs]] can appear before the qualifier:
        //   [[max_total_threads_per_threadgroup(64)]] kernel void k(...) {}
        MSLAttribute *fn_attrs = parse_func_attrs_with_reject(p);

        MSLFuncQualifier qual = consume_optional_func_qualifier(p);

        // After (optional) attrs + qualifier we must be looking at a type.
        // Otherwise it's a stray token; advance and retry.
        MSLToken t = cur(p);
        if (looks_like_type(p) ||
            (t.type == MSL_TOK_KEYWORD && is_type_keyword(t.keyword))) {
            msl_add_child(program, parse_function_or_global(p, qual, fn_attrs));
            continue;
        }
        advance_tok(p);
    }

    return program;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Debug helpers ───────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

const char *msl_node_kind_name(MSLNodeKind k) {
    switch (k) {
    case MSL_NODE_PROGRAM:          return "PROGRAM";
    case MSL_NODE_INCLUDE:          return "INCLUDE";
    case MSL_NODE_USING_NAMESPACE:  return "USING_NAMESPACE";
    case MSL_NODE_STRUCT_DECL:      return "STRUCT_DECL";
    case MSL_NODE_FIELD_DECL:       return "FIELD_DECL";
    case MSL_NODE_FUNC_DECL:        return "FUNC_DECL";
    case MSL_NODE_PARAM_DECL:       return "PARAM_DECL";
    case MSL_NODE_VAR_DECL:         return "VAR_DECL";
    case MSL_NODE_VAR_DECL_LIST:    return "VAR_DECL_LIST";
    case MSL_NODE_TYPEDEF_DECL:     return "TYPEDEF_DECL";
    case MSL_NODE_ENUM_DECL:        return "ENUM_DECL";
    case MSL_NODE_BLOCK:            return "BLOCK";
    case MSL_NODE_RETURN_STMT:      return "RETURN_STMT";
    case MSL_NODE_IF_STMT:          return "IF_STMT";
    case MSL_NODE_FOR_STMT:         return "FOR_STMT";
    case MSL_NODE_WHILE_STMT:       return "WHILE_STMT";
    case MSL_NODE_EXPR_STMT:        return "EXPR_STMT";
    case MSL_NODE_BREAK_STMT:       return "BREAK_STMT";
    case MSL_NODE_CONTINUE_STMT:    return "CONTINUE_STMT";
    case MSL_NODE_DISCARD_STMT:     return "DISCARD_STMT";
    case MSL_NODE_DO_WHILE_STMT:    return "DO_WHILE_STMT";
    case MSL_NODE_SWITCH_STMT:      return "SWITCH_STMT";
    case MSL_NODE_CASE_LABEL:       return "CASE_LABEL";
    case MSL_NODE_BINARY_EXPR:      return "BINARY_EXPR";
    case MSL_NODE_UNARY_EXPR:       return "UNARY_EXPR";
    case MSL_NODE_POSTFIX_EXPR:     return "POSTFIX_EXPR";
    case MSL_NODE_CALL_EXPR:        return "CALL_EXPR";
    case MSL_NODE_CONSTRUCTOR_EXPR: return "CONSTRUCTOR_EXPR";
    case MSL_NODE_MEMBER_EXPR:      return "MEMBER_EXPR";
    case MSL_NODE_INDEX_EXPR:       return "INDEX_EXPR";
    case MSL_NODE_SWIZZLE_EXPR:     return "SWIZZLE_EXPR";
    case MSL_NODE_TERNARY_EXPR:     return "TERNARY_EXPR";
    case MSL_NODE_CAST_EXPR:        return "CAST_EXPR";
    case MSL_NODE_IDENTIFIER:       return "IDENTIFIER";
    case MSL_NODE_LITERAL_INT:      return "LITERAL_INT";
    case MSL_NODE_LITERAL_FLOAT:    return "LITERAL_FLOAT";
    case MSL_NODE_LITERAL_BOOL:     return "LITERAL_BOOL";
    case MSL_NODE_ARRAY_INIT:       return "ARRAY_INIT";
    default:                        return "?";
    }
}

void msl_ast_print(const MSLNode *node, int depth) {
    if (!node) return;
    for (int i = 0; i < depth; i++) printf("  ");
    printf("%s", msl_node_kind_name(node->kind));

    switch (node->kind) {
    case MSL_NODE_FUNC_DECL:
        printf(" \"%s\" qualifier=%d ret=%s params=%d",
               node->data.func.name, node->data.func.qualifier,
               node->data.func.return_type.name, node->data.func.param_count);
        break;
    case MSL_NODE_STRUCT_DECL:
        printf(" \"%s\" fields=%d",
               node->data.strct.name, node->data.strct.field_count);
        break;
    case MSL_NODE_FIELD_DECL:
    case MSL_NODE_PARAM_DECL:
    case MSL_NODE_VAR_DECL:
        printf(" \"%s\" : %s", node->data.field.name, node->data.field.type.name);
        if (node->data.field.attributes) {
            printf(" [[");
            for (MSLAttribute *a = node->data.field.attributes; a; a = a->next) {
                printf("%s", a->name);
                if (a->has_index) printf("(%d)", a->index);
                if (a->next) printf(", ");
            }
            printf("]]");
        }
        break;
    case MSL_NODE_IDENTIFIER:
        printf(" \"%s\"", node->data.ident.name);
        break;
    case MSL_NODE_LITERAL_INT:
        printf(" %lld", (long long)node->data.lit_int.value);
        break;
    case MSL_NODE_LITERAL_FLOAT:
        printf(" %g", node->data.lit_float.value);
        break;
    case MSL_NODE_CALL_EXPR:
    case MSL_NODE_CONSTRUCTOR_EXPR:
        printf(" \"%s\" args=%d",
               node->data.call.callee, node->data.call.arg_count);
        break;
    case MSL_NODE_MEMBER_EXPR:
    case MSL_NODE_SWIZZLE_EXPR:
        printf(" .%s", node->data.member.member);
        break;
    case MSL_NODE_INCLUDE:
        printf(" \"%s\"", node->data.include.path);
        break;
    default:
        break;
    }
    printf(" (L%d)\n", node->line);

    for (MSLNode *c = node->first_child; c; c = c->next_sibling)
        msl_ast_print(c, depth + 1);
}
