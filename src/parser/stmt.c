// parser/stmt.c — statement parsing.
//
//   var_decl   — `T name [N] = init;` (multi-declarator + init expr)
//   return     — `return [expr];`
//   if         — `if (cond) body [else body]`
//   for        — `for (init; cond; update) body`
//   while      — `while (cond) body`
//   do-while   — `do body while (cond);`
//   switch     — `switch (expr) { case ...: ... default: ... }`
//   block      — `{ ... }`
//   simple kws — break, continue, discard_fragment
//   expr stmt  — anything else, ending in `;`
//
// `parse_stmt` dispatches on the leading token; per-construct helpers
// own their own frame.

#include "private.h"

// ─────────────────────────────────────────────────────────────────────────────
// ── Shared helpers ──────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Body of an `if` / `for` / `while` / `do-while`: either a `{ ... }`
// block or a single statement. Used in five places — extracting it
// keeps the parent parsers focused on their unique frames.
static MSLNode *parse_block_or_stmt(MSLParser *p) {
    return check_punct(p, '{') ? parse_block(p) : parse_stmt(p);
}

// Parse a `[<size>]` array suffix on a var decl. The size can be:
//   • a bare integer literal:   [42]
//   • a constant expression:    [A * B], [N + 1], [TK * TN]
//
// We fold integer-literal expressions **left-to-right** (no operator
// precedence — `[A + B * 2]` evaluates as `(A + B) * 2`, not the C
// answer). Real shader code uses single-op forms (`[N * 4]`, `[N + 1]`)
// where the limitation doesn't bite. The constraint is documented so
// future readers don't expect full constant folding.
//
// On fold failure (non-literal token, unknown op) `array_size` stays
// at 0; the emitter writes `array<T, 0>` and the WGSL validator
// catches it loudly. Better than silently emitting a wrong size.
static void parse_var_decl_array_suffix(MSLParser *p, MSLTypeRef *type) {
    if (!check_punct(p, '[')) return;
    advance_tok(p);                                  // [
    type->is_array   = 1;
    type->array_size = 0;

    // Simple case: bare int literal directly followed by `]`.
    if (cur(p).type == MSL_TOK_INTEGER_LIT &&
        peek_next(p).type == MSL_TOK_PUNCT) {
        MSLToken sz = advance_tok(p);
        char ibuf[32];
        tok_text(p, sz, ibuf, sizeof(ibuf));
        type->array_size = atoi(ibuf);
        consume_punct(p, ']');
        return;
    }

    // Fold a simple (literal op literal)* expression left-to-right.
    long long acc = 0;
    int       have = 0;                              // -1 = abort, 0 = empty, 1 = ok
    char      pending_op = '+';
    int       depth = 1;
    while (!at_eof(p) && depth > 0) {
        if (check_punct(p, '[')) { depth++; advance_tok(p); continue; }
        if (check_punct(p, ']')) { if (--depth == 0) break; advance_tok(p); continue; }
        if (cur(p).type == MSL_TOK_INTEGER_LIT && have >= 0) {
            char ibuf[32];
            tok_text(p, cur(p), ibuf, sizeof(ibuf));
            long long v = strtoll(ibuf, NULL, 0);
            if      (!have)                   { acc = v; have = 1; }
            else if (pending_op == '+')       { acc += v; }
            else if (pending_op == '-')       { acc -= v; }
            else if (pending_op == '*')       { acc *= v; }
            else if (pending_op == '/' && v)  { acc /= v; }
            else                              { have = -1; }
            advance_tok(p);
            continue;
        }
        if (check_op(p, MSL_OP_STAR))  { pending_op = '*'; advance_tok(p); continue; }
        if (check_op(p, MSL_OP_SLASH)) { pending_op = '/'; advance_tok(p); continue; }
        if (check_op(p, MSL_OP_PLUS))  { pending_op = '+'; advance_tok(p); continue; }
        if (check_op(p, MSL_OP_MINUS)) { pending_op = '-'; advance_tok(p); continue; }
        // Unrecognized token — abort fold, leave size at 0.
        have = -1;
        advance_tok(p);
    }
    if (have == 1) type->array_size = (int)acc;
    consume_punct(p, ']');
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Variable declaration ────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Parse a single variable declarator (name, optional `[N]`, optional
// `[[function_constant(N)]]` attribute, optional `= init`) using the
// type that the caller has already parsed.
static MSLNode *parse_one_declarator(MSLParser *p, MSLTypeRef type, uint32_t line) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_VAR_DECL;
    node->line = line;
    node->data.field.type = type;

    MSLToken vname = advance_tok(p);
    tok_text(p, vname, node->data.field.name, sizeof(node->data.field.name));

    // `[[function_constant(N)]]` and other declarator-level attributes
    // appear between the variable name and the optional initializer.
    // (Block-scope locals don't typically carry these, but module-scope
    // `constant` declarations rely on them — `function_constant` selects
    // a pipeline-overridable WGSL `@id(N) override`.)
    if (check_type(p, MSL_TOK_ATTR_OPEN)) {
        node->data.field.attributes = parse_attributes(p);
    }

    parse_var_decl_array_suffix(p, &node->data.field.type);

    if (check_op(p, MSL_OP_ASSIGN)) {
        advance_tok(p);
        msl_add_child(node, parse_expr(p));
    }
    return node;
}

MSLNode *parse_var_decl_stmt(MSLParser *p) {
    uint32_t   line = cur(p).line;
    MSLTypeRef type = parse_type(p);
    MSLNode   *first = parse_one_declarator(p, type, line);

    // Multi-var: `int a = 1, b = 2, c = 3;` — additional declarators
    // share the leading type. Wrap everything in a VAR_DECL_LIST so
    // lower_block can flatten it; for the single-var case we return
    // the bare VAR_DECL.
    if (check_punct(p, ',')) {
        MSLNode *list = msl_arena_alloc(p->arena);
        list->kind = MSL_NODE_VAR_DECL_LIST;
        list->line = line;
        msl_add_child(list, first);
        while (check_punct(p, ',')) {
            advance_tok(p);                          // ,
            MSLNode *next = parse_one_declarator(p, type, line);
            msl_add_child(list, next);
        }
        consume_punct(p, ';');
        return list;
    }

    consume_punct(p, ';');
    return first;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Control flow ────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

MSLNode *parse_return_stmt(MSLParser *p) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_RETURN_STMT;
    node->line = cur(p).line;
    advance_tok(p);                                  // return

    if (!check_punct(p, ';') && !check_punct(p, '}')) {
        msl_add_child(node, parse_expr(p));
    }
    consume_punct(p, ';');
    return node;
}

MSLNode *parse_if_stmt(MSLParser *p) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_IF_STMT;
    node->line = cur(p).line;
    advance_tok(p);                                  // if

    consume_punct(p, '(');
    msl_add_child(node, parse_expr(p));              // cond
    consume_punct(p, ')');

    msl_add_child(node, parse_block_or_stmt(p));     // then

    if (check_kw(p, MSL_KW_ELSE)) {
        advance_tok(p);
        msl_add_child(node, parse_block_or_stmt(p)); // else
    }
    return node;
}

MSLNode *parse_for_stmt(MSLParser *p) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_FOR_STMT;
    node->line = cur(p).line;
    advance_tok(p);                                  // for

    consume_punct(p, '(');

    // Init (var decl, expr, or empty).
    if (looks_like_type(p)) {
        msl_add_child(node, parse_var_decl_stmt(p)); // includes ;
    } else if (!check_punct(p, ';')) {
        msl_add_child(node, parse_expr(p));
        consume_punct(p, ';');
    } else {
        consume_punct(p, ';');
    }

    // Condition.
    if (!check_punct(p, ';')) msl_add_child(node, parse_expr(p));
    consume_punct(p, ';');

    // Increment.
    if (!check_punct(p, ')')) msl_add_child(node, parse_expr(p));
    consume_punct(p, ')');

    msl_add_child(node, parse_block_or_stmt(p));     // body
    return node;
}

MSLNode *parse_while_stmt(MSLParser *p) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_WHILE_STMT;
    node->line = cur(p).line;
    advance_tok(p);                                  // while

    consume_punct(p, '(');
    msl_add_child(node, parse_expr(p));
    consume_punct(p, ')');

    msl_add_child(node, parse_block_or_stmt(p));
    return node;
}

MSLNode *parse_do_while_stmt(MSLParser *p) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_DO_WHILE_STMT;
    node->line = cur(p).line;
    advance_tok(p);                                  // do

    msl_add_child(node, parse_block_or_stmt(p));     // body

    if (check_kw(p, MSL_KW_WHILE)) {
        advance_tok(p);
        consume_punct(p, '(');
        msl_add_child(node, parse_expr(p));
        consume_punct(p, ')');
    }
    consume_punct(p, ';');
    return node;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Switch ──────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Collect statements for one switch-case body, until the next
// `case` / `default` / `}`. Used by both branches of a switch.
static void parse_switch_case_body(MSLParser *p, MSLNode *label) {
    while (!at_eof(p) && !check_kw(p, MSL_KW_CASE) &&
           !check_kw(p, MSL_KW_DEFAULT) && !check_punct(p, '}')) {
        MSLNode *s = parse_stmt(p);
        if (s) {
            msl_add_child(label, s);
        } else {
            advance_tok(p);                          // recover
            break;
        }
    }
}

// Parse a `case <expr>:` or `default:` label and attach to `parent`.
static void parse_switch_case_label(MSLParser *p, MSLNode *parent,
                                    int is_default) {
    MSLNode *label = msl_arena_alloc(p->arena);
    label->kind = MSL_NODE_CASE_LABEL;
    label->line = cur(p).line;
    advance_tok(p);                                  // case | default
    if (is_default) {
        label->data.lit_int.value = -1;              // sentinel for default
    } else {
        msl_add_child(label, parse_expr(p));
    }
    if (check_op(p, MSL_OP_COLON)) advance_tok(p);
    parse_switch_case_body(p, label);
    msl_add_child(parent, label);
}

MSLNode *parse_switch_stmt(MSLParser *p) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_SWITCH_STMT;
    node->line = cur(p).line;
    advance_tok(p);                                  // switch

    consume_punct(p, '(');
    msl_add_child(node, parse_expr(p));
    consume_punct(p, ')');

    consume_punct(p, '{');
    while (!at_eof(p) && !check_punct(p, '}')) {
        if      (check_kw(p, MSL_KW_CASE))    parse_switch_case_label(p, node, 0);
        else if (check_kw(p, MSL_KW_DEFAULT)) parse_switch_case_label(p, node, 1);
        else                                  advance_tok(p);  // skip unexpected
    }
    consume_punct(p, '}');
    return node;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Block + dispatch ────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

MSLNode *parse_block(MSLParser *p) {
    MSLNode *node = msl_arena_alloc(p->arena);
    node->kind = MSL_NODE_BLOCK;
    node->line = cur(p).line;

    consume_punct(p, '{');
    while (!at_eof(p) && !check_punct(p, '}')) {
        // Preprocessor directives inside a function body (e.g.
        // `#if DEBUG ... #endif`) are dropped — the lexer has
        // already consumed the full line as a PREPROCESSOR token.
        if (check_type(p, MSL_TOK_PREPROCESSOR)) {
            advance_tok(p);
            continue;
        }
        MSLNode *s = parse_stmt(p);
        if (s) {
            msl_add_child(node, s);
        } else {
            advance_tok(p);                          // error recovery
            break;
        }
    }
    consume_punct(p, '}');
    return node;
}

// `break;` / `continue;` — single-token statement followed by `;`.
static MSLNode *parse_simple_keyword_stmt(MSLParser *p, MSLNodeKind kind) {
    MSLNode *n = msl_arena_alloc(p->arena);
    n->kind = kind;
    n->line = cur(p).line;
    advance_tok(p);
    consume_punct(p, ';');
    return n;
}

// `discard_fragment();` — Metal spec mandates the parens (`void
// discard_fragment()`). consume_punct is non-fatal so we tolerate
// `discard_fragment;` (parensiz form) as a forgiving accept; real
// MSL files always include them.
static MSLNode *parse_discard_stmt(MSLParser *p) {
    MSLNode *n = msl_arena_alloc(p->arena);
    n->kind = MSL_NODE_DISCARD_STMT;
    n->line = cur(p).line;
    advance_tok(p);                                  // discard_fragment
    consume_punct(p, '('); consume_punct(p, ')');
    consume_punct(p, ';');
    return n;
}

// `const` / `constexpr` / `static` / `volatile` / `inline` all start a
// var decl like `constexpr int TM = 64;`.
static int starts_qualified_var_decl(MSLToken t) {
    return t.type == MSL_TOK_KEYWORD &&
           (t.keyword == MSL_KW_CONST   || t.keyword == MSL_KW_CONSTEXPR ||
            t.keyword == MSL_KW_STATIC  || t.keyword == MSL_KW_VOLATILE  ||
            t.keyword == MSL_KW_INLINE);
}

MSLNode *parse_stmt(MSLParser *p) {
    MSLToken t = cur(p);

    if (check_punct(p, '{')) return parse_block(p);

    if (t.type == MSL_TOK_KEYWORD) {
        switch (t.keyword) {
        case MSL_KW_RETURN:           return parse_return_stmt(p);
        case MSL_KW_IF:               return parse_if_stmt(p);
        case MSL_KW_FOR:              return parse_for_stmt(p);
        case MSL_KW_WHILE:            return parse_while_stmt(p);
        case MSL_KW_DO:               return parse_do_while_stmt(p);
        case MSL_KW_SWITCH:           return parse_switch_stmt(p);
        case MSL_KW_BREAK:            return parse_simple_keyword_stmt(p, MSL_NODE_BREAK_STMT);
        case MSL_KW_CONTINUE:         return parse_simple_keyword_stmt(p, MSL_NODE_CONTINUE_STMT);
        case MSL_KW_DISCARD_FRAGMENT: return parse_discard_stmt(p);
        default:
            // Type keyword → var decl (`int x = 1;`, `device float* p;`).
            if (is_type_keyword(t.keyword) || is_addr_space(t.keyword)) {
                return parse_var_decl_stmt(p);
            }
            break;
        }
    }

    if (starts_qualified_var_decl(t)) return parse_var_decl_stmt(p);

    // User-type var decl: `MyStruct x = ...;`.
    if (looks_like_type(p)) return parse_var_decl_stmt(p);

    // Expression statement.
    MSLNode *expr = parse_expr(p);
    if (expr) {
        MSLNode *es = msl_arena_alloc(p->arena);
        es->kind = MSL_NODE_EXPR_STMT;
        es->line = expr->line;
        msl_add_child(es, expr);
        consume_punct(p, ';');
        return es;
    }

    parse_error(p, "unexpected token in statement");
    return NULL;
}
