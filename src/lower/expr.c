// src/lower/expr.c — Expression lowering and MIR construction helpers.
// ──────────────────────────────────────────────────────────────────────────────
// Owns three concerns that are tightly coupled and would bloat lower.c:
//
//   1. MIR builders (alloc_expr/alloc_stmt/make_*) and the per-function
//      symbol table — narrow, file-local infrastructure used by every
//      lowering pass.
//   2. lower_expr — the main expression dispatch. Walks the MSL AST and
//      produces MIRExpr trees, delegating MSL-specific stdlib rewrites
//      to rewrite_int_extension (in builtins.c).
//   3. WGSL operator mapping (mir_map_op, mir_op_prec) and small
//      utilities (msl_type_is_signed_int, mir_require_helper) called
//      from both lower_expr and rewrite_int_extension.
//
// Anything that crosses a translation-unit boundary (lower.c calls
// alloc_expr / lower_expr / symtab_*; builtins.c calls every builder
// and helper here) is declared in private.h. Everything else stays
// `static`.
// ──────────────────────────────────────────────────────────────────────────────

#include <stdio.h>
#include <string.h>

#include "private.h"
#include "types.h"

// ── Tunables ─────────────────────────────────────────────────────────────────
// PREC_* / MIR_HELPER_* live in private.h because builtins.c uses them too.

#define MSL_SYMTAB_MAX        128   // max identifiers per function body
#define MSL_SYMTAB_NAME_MAX   64    // identifier byte length cap
#define MSL_SYMTAB_TYPE_MAX   16    // MSL type-name byte length cap
#define MIR_MAX_ARRAY_INIT    64    // elements in a `{ a, b, ... }` literal

// ── Arena allocators ────────────────────────────────────────────────────────

MIRExpr *alloc_expr(MIRModule *mod, MIRExprKind kind) {
    MIRExpr *e = (MIRExpr *)mir_arena_alloc(&mod->arena, sizeof(MIRExpr));
    e->kind = kind;
    e->precedence = PREC_ATOM;
    return e;
}

MIRStmt *alloc_stmt(MIRModule *mod, MIRStmtKind kind) {
    MIRStmt *s = (MIRStmt *)mir_arena_alloc(&mod->arena, sizeof(MIRStmt));
    s->kind = kind;
    return s;
}

void block_append(MIRBlock *blk, MIRStmt *s) {
    if (!blk->first) blk->first = s;
    if (blk->last)   blk->last->next = s;
    blk->last = s;
    s->next = NULL;
    blk->count++;
}

// ── Operator mapping ────────────────────────────────────────────────────────

static const char *mir_map_op(MSLOpKind op) {
    switch (op) {
    case MSL_OP_PLUS:          return "+";
    case MSL_OP_MINUS:         return "-";
    case MSL_OP_STAR:          return "*";
    case MSL_OP_SLASH:         return "/";
    case MSL_OP_PERCENT:       return "%";
    case MSL_OP_AMP:           return "&";
    case MSL_OP_PIPE:          return "|";
    case MSL_OP_CARET:         return "^";
    case MSL_OP_TILDE:         return "~";
    case MSL_OP_BANG:          return "!";
    case MSL_OP_ASSIGN:        return "=";
    case MSL_OP_LT:            return "<";
    case MSL_OP_GT:            return ">";
    case MSL_OP_EQ:            return "==";
    case MSL_OP_NEQ:           return "!=";
    case MSL_OP_LEQ:           return "<=";
    case MSL_OP_GEQ:           return ">=";
    case MSL_OP_AND:           return "&&";
    case MSL_OP_OR:            return "||";
    case MSL_OP_LSHIFT:        return "<<";
    case MSL_OP_RSHIFT:        return ">>";
    case MSL_OP_PLUS_ASSIGN:   return "+=";
    case MSL_OP_MINUS_ASSIGN:  return "-=";
    case MSL_OP_STAR_ASSIGN:   return "*=";
    case MSL_OP_SLASH_ASSIGN:  return "/=";
    case MSL_OP_MOD_ASSIGN:    return "%=";
    case MSL_OP_AND_ASSIGN:    return "&=";
    case MSL_OP_OR_ASSIGN:     return "|=";
    case MSL_OP_XOR_ASSIGN:    return "^=";
    case MSL_OP_LSHIFT_ASSIGN: return "<<=";
    case MSL_OP_RSHIFT_ASSIGN: return ">>=";
    case MSL_OP_INC:           return "++";
    case MSL_OP_DEC:           return "--";
    default:                   return "?";
    }
}

static int mir_op_prec(MSLOpKind op) {
    switch (op) {
    case MSL_OP_STAR: case MSL_OP_SLASH: case MSL_OP_PERCENT:
        return PREC_MULTIPLICATIVE;
    case MSL_OP_PLUS: case MSL_OP_MINUS:
        return PREC_ADDITIVE;
    case MSL_OP_LSHIFT: case MSL_OP_RSHIFT:
    case MSL_OP_LT: case MSL_OP_GT: case MSL_OP_LEQ: case MSL_OP_GEQ:
        return PREC_RELATIONAL;
    case MSL_OP_EQ: case MSL_OP_NEQ:
    case MSL_OP_AMP:
        return PREC_BITWISE_HIGH;
    case MSL_OP_CARET: case MSL_OP_PIPE:
        return PREC_BITWISE_LOW;
    case MSL_OP_AND: case MSL_OP_OR:
        return PREC_LOGICAL;
    case MSL_OP_ASSIGN: case MSL_OP_PLUS_ASSIGN: case MSL_OP_MINUS_ASSIGN:
    case MSL_OP_STAR_ASSIGN: case MSL_OP_SLASH_ASSIGN: case MSL_OP_MOD_ASSIGN:
    case MSL_OP_AND_ASSIGN: case MSL_OP_OR_ASSIGN: case MSL_OP_XOR_ASSIGN:
    case MSL_OP_LSHIFT_ASSIGN: case MSL_OP_RSHIFT_ASSIGN:
        return PREC_ASSIGN;
    default:
        return PREC_DEFAULT;
    }
}

// ── Per-function symbol table ────────────────────────────────────────────────
// Flat name→MSL-type map scoped to the function currently being lowered.
// Populated from params (lower_function) and var-decls (lower_stmt); used
// by `lower_expr` to stamp identifier MIRExprs with their original MSL
// type so later rewrites (rotate, add_sat, sub_sat) can pick a
// signed/unsigned helper without re-parsing. Block nesting is ignored —
// shadowing is rare in shader code.

static struct {
    char name[MSL_SYMTAB_NAME_MAX];
    char mslType[MSL_SYMTAB_TYPE_MAX];
} g_symtab[MSL_SYMTAB_MAX];
static int g_symtab_count = 0;

void symtab_reset(void)         { g_symtab_count = 0; }
int  symtab_save (void)         { return g_symtab_count; }
void symtab_restore(int saved)  { g_symtab_count = saved; }

void symtab_put(const char *name, const char *mslType) {
    if (!name || !mslType || !*name) return;
    if (g_symtab_count >= MSL_SYMTAB_MAX) return;
    int i = g_symtab_count++;
    snprintf(g_symtab[i].name,    sizeof(g_symtab[i].name),    "%s", name);
    snprintf(g_symtab[i].mslType, sizeof(g_symtab[i].mslType), "%s", mslType);
}

const char *symtab_get(const char *name) {
    for (int i = g_symtab_count - 1; i >= 0; i--) {
        if (strcmp(g_symtab[i].name, name) == 0) return g_symtab[i].mslType;
    }
    return NULL;
}

int msl_type_is_signed_int(const char *t) {
    if (!t || !*t) return 0;
    return strcmp(t, "int")    == 0 || strcmp(t, "short")   == 0 ||
           strcmp(t, "char")   == 0 || strcmp(t, "int8_t")  == 0 ||
           strcmp(t, "int16_t")== 0 || strcmp(t, "int32_t") == 0;
}

// Register a WGSL helper function once per module. The emitter copies
// every helper's `wgsl_source` verbatim at the top of the output. Used
// for MSL builtins that can't be expressed as a single inline expression
// (e.g. `mulhi`, which needs temporaries to avoid duplicating args).
void mir_require_helper(MIRModule *mod, const char *name,
                        const char *wgsl_source) {
    int cap = (int)(sizeof(mod->helpers) / sizeof(mod->helpers[0]));
    for (int i = 0; i < mod->helper_count; i++) {
        if (strcmp(mod->helpers[i].name, name) == 0) return;
    }
    if (mod->helper_count >= cap) return;
    int h = mod->helper_count++;
    snprintf(mod->helpers[h].name, sizeof(mod->helpers[h].name),
             "%s", name);
    snprintf(mod->helpers[h].wgsl_source, sizeof(mod->helpers[h].wgsl_source),
             "%s", wgsl_source);
}

// ── MIR builders ────────────────────────────────────────────────────────────
// Used by lower_expr and rewrite_int_extension to synthesize MIR nodes
// during call-site rewrites. Grouped: literals → unary/binary → calls.

MIRExpr *make_int_literal(MIRModule *mod, long long v) {
    MIRExpr *e = alloc_expr(mod, MIR_EXPR_LITERAL_INT);
    e->data.int_val = v;
    return e;
}

MIRExpr *make_float_literal(MIRModule *mod, double v) {
    MIRExpr *e = alloc_expr(mod, MIR_EXPR_LITERAL_FLOAT);
    e->data.float_val = v;
    return e;
}

MIRExpr *make_unary(MIRModule *mod, const char *op, MIRExpr *operand) {
    MIRExpr *e = alloc_expr(mod, MIR_EXPR_UNARY);
    snprintf(e->data.unary.op, sizeof(e->data.unary.op), "%s", op);
    e->data.unary.operand = operand;
    return e;
}

MIRExpr *make_binop(MIRModule *mod, const char *op, int prec,
                    MIRExpr *lhs, MIRExpr *rhs) {
    MIRExpr *e = alloc_expr(mod, MIR_EXPR_BINARY);
    snprintf(e->data.binary.op, sizeof(e->data.binary.op), "%s", op);
    e->data.binary.op_prec = prec;
    e->data.binary.lhs = lhs;
    e->data.binary.rhs = rhs;
    return e;
}

MIRExpr *make_builtin_call(MIRModule *mod, const char *name,
                           MIRExpr *a0, MIRExpr *a1, MIRExpr *a2) {
    MIRExpr *e = alloc_expr(mod, MIR_EXPR_BUILTIN_CALL);
    snprintf(e->data.call.name, sizeof(e->data.call.name), "%s", name);
    int n = 0;
    if (a0) e->data.call.args[n++] = a0;
    if (a1) e->data.call.args[n++] = a1;
    if (a2) e->data.call.args[n++] = a2;
    e->data.call.arg_count = n;
    return e;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Static lookup tables — texture method dispatch ──────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Sampling / loading / storing methods. The MIR emits an MIR_EXPR_TEX_SAMPLE
// with the corresponding WGSL function name; runtime args (uv, sampler,
// level, etc.) flow through unchanged.
static const struct {
    const char *msl_method;
    const char *wgsl_fn;
} tex_method_table[] = {
    { "sample",         "textureSample" },
    { "read",           "textureLoad" },
    { "write",          "textureStore" },
    { "gather",         "textureGather" },
    { "sample_compare", "textureSampleCompare" },
    { "gather_compare", "textureGatherCompare" },
    { "sample_grad",    "textureSampleGrad" },
    { "sample_bias",    "textureSampleBias" },
    { NULL, NULL }
};

// Texture queries. Two shapes are encoded:
//   • `swizzle != NULL`  → emit `textureDimensions(tex).<swizzle>`
//   • `wgsl_fn != NULL`  → emit `<wgsl_fn>(tex)`
// Exactly one of the two is non-NULL per row.
static const struct {
    const char *msl_method;
    const char *wgsl_fn;
    const char *swizzle;
} tex_query_table[] = {
    { "get_width",          NULL,                "x" },
    { "get_height",         NULL,                "y" },
    { "get_depth",          NULL,                "z" },
    { "get_num_mip_levels", "textureNumLevels",  NULL },
    { "get_array_size",     "textureNumLayers",  NULL },
    { "get_num_samples",    "textureNumSamples", NULL },
    { NULL, NULL, NULL }
};

// ─────────────────────────────────────────────────────────────────────────────
// ── Per-call-kind lowering helpers ──────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
// Each `lower_*_call` returns NULL when the callee isn't its kind, so
// `lower_expr` can chain attempts. The first non-NULL win short-circuits
// the rest. Plain function calls fall through to the orchestrator.

// C++-style casts:
//   static_cast<T>(x)      → T(x)              (type constructor)
//   reinterpret_cast<T>(x) → bitcast<T>(x)     (bit reinterpret)
//   as_type<T>(x)          → bitcast<T>(x)     (MSL alias)
//   const_cast<T>(x)       → x                 (WGSL has no const)
static MIRExpr *lower_cpp_cast(MIRModule *mod, const char *callee,
                               const char *tpl, const MSLNode *node) {
    if (!node->first_child) return NULL;
    int is_static  = strcmp(callee, "static_cast") == 0;
    int is_reint   = strcmp(callee, "reinterpret_cast") == 0;
    int is_astype  = strcmp(callee, "as_type") == 0;
    int is_const   = strcmp(callee, "const_cast") == 0;
    if (!(is_static || is_reint || is_astype || is_const)) return NULL;

    MIRExpr *inner = lower_expr(mod, node->first_child);
    if (is_const || tpl[0] == '\0') return inner;

    int is_bitcast = (is_reint || is_astype);
    MIRExpr *e = alloc_expr(mod,
        is_bitcast ? MIR_EXPR_BUILTIN_CALL : MIR_EXPR_CONSTRUCT);
    if (is_bitcast) {
        snprintf(e->data.call.name, sizeof(e->data.call.name),
                 "bitcast<%s>", msl_map_type(tpl));
    } else {
        snprintf(e->data.call.name, sizeof(e->data.call.name),
                 "%s", msl_map_type(tpl));
    }
    e->data.call.arg_count = 1;
    e->data.call.args[0] = inner;
    return e;
}

// `sizeof(T)` → integer literal (compile-time fold via msl_type_size).
// MSL parses `sizeof(int)` as a call with a single identifier arg `int`;
// `sizeof<T>()` with a template arg also accepted.
static MIRExpr *lower_sizeof(MIRModule *mod, const char *callee,
                             const char *tpl, const MSLNode *node) {
    if (strcmp(callee, "sizeof") != 0) return NULL;
    const char *type_name = NULL;
    if (tpl[0]) {
        type_name = tpl;
    } else if (node->first_child &&
               node->first_child->kind == MSL_NODE_IDENTIFIER) {
        type_name = node->first_child->data.ident.name;
    }
    if (!type_name) return NULL;
    return make_int_literal(mod, msl_type_size(type_name));
}

// Detect the `mem_device` flag in a barrier argument list. Walks
// identifier nodes and binary-or chains looking for "mem_device" — works
// for `mem_flags::mem_device`, `mem_device`, and OR-combined variants.
static int barrier_has_mem_device(const MSLNode *args) {
    for (const MSLNode *a = args; a; a = a->next_sibling) {
        if (a->kind == MSL_NODE_IDENTIFIER &&
            strstr(a->data.ident.name, "mem_device")) return 1;
        if (a->kind == MSL_NODE_BINARY_EXPR) {
            for (const MSLNode *c = a->first_child; c; c = c->next_sibling) {
                if (c->kind == MSL_NODE_IDENTIFIER &&
                    strstr(c->data.ident.name, "mem_device")) return 1;
            }
        }
    }
    return 0;
}

// `threadgroup_barrier(mem_flags::mem_device)` → `storageBarrier()`
// (workgroup ordering of storage-buffer writes). The default
// `workgroupBarrier` mapping is handled later by the generic builtin
// path; this only intercepts the device-memory variant.
static MIRExpr *lower_threadgroup_barrier(MIRModule *mod, const char *callee,
                                          const MSLNode *node) {
    if (strcmp(callee, "threadgroup_barrier") != 0 || !node->first_child)
        return NULL;
    if (!barrier_has_mem_device(node->first_child)) return NULL;
    MIRExpr *e = alloc_expr(mod, MIR_EXPR_BUILTIN_CALL);
    snprintf(e->data.call.name, sizeof(e->data.call.name), "storageBarrier");
    e->data.call.arg_count = 0;
    return e;
}

// `tex.fence()` → `textureBarrier()`. Method form so `node->first_child`
// is the receiving texture; we drop it because WGSL's textureBarrier
// takes no arguments.
static MIRExpr *lower_texture_fence(MIRModule *mod, const char *callee,
                                    const MSLNode *node) {
    if (strcmp(callee, "fence") != 0) return NULL;
    if (!node->first_child || node->first_child->next_sibling) return NULL;
    MIRExpr *e = alloc_expr(mod, MIR_EXPR_BUILTIN_CALL);
    snprintf(e->data.call.name, sizeof(e->data.call.name), "textureBarrier");
    e->data.call.arg_count = 0;
    return e;
}

// Texture queries: `tex.get_width()` / `.get_height()` / `.get_depth()`
// → `textureDimensions(tex).<swizzle>`; `.get_num_mip_levels()` etc.
// → `textureNumLevels(tex)`. Driven by tex_query_table.
static MIRExpr *lower_texture_query(MIRModule *mod, const char *callee,
                                    const MSLNode *node) {
    if (!node->first_child) return NULL;
    for (int i = 0; tex_query_table[i].msl_method; i++) {
        if (strcmp(callee, tex_query_table[i].msl_method) != 0) continue;
        MIRExpr *tex = lower_expr(mod, node->first_child);
        if (tex_query_table[i].swizzle) {
            MIRExpr *dims = make_builtin_call(mod, "textureDimensions",
                                              tex, NULL, NULL);
            MIRExpr *m = alloc_expr(mod, MIR_EXPR_MEMBER);
            m->data.member.object = dims;
            snprintf(m->data.member.member, sizeof(m->data.member.member),
                     "%s", tex_query_table[i].swizzle);
            return m;
        }
        return make_builtin_call(mod, tex_query_table[i].wgsl_fn,
                                 tex, NULL, NULL);
    }
    return NULL;
}

// Sampling / loading / storing methods. First child is the texture
// receiver; remaining args (uv, sampler, level, etc.) flow through.
static MIRExpr *lower_texture_method(MIRModule *mod, const char *callee,
                                     const MSLNode *node) {
    if (!node->first_child) return NULL;
    const char *wgsl_fn = NULL;
    for (int i = 0; tex_method_table[i].msl_method; i++) {
        if (strcmp(callee, tex_method_table[i].msl_method) == 0) {
            wgsl_fn = tex_method_table[i].wgsl_fn;
            break;
        }
    }
    if (!wgsl_fn) return NULL;

    MIRExpr *e = alloc_expr(mod, MIR_EXPR_TEX_SAMPLE);
    snprintf(e->data.tex_sample.wgsl_fn, sizeof(e->data.tex_sample.wgsl_fn),
             "%s", wgsl_fn);
    e->data.tex_sample.arg_count = 0;
    e->data.tex_sample.args[e->data.tex_sample.arg_count++] =
        lower_expr(mod, node->first_child);
    for (MSLNode *arg = node->first_child->next_sibling;
         arg && e->data.tex_sample.arg_count < MIR_MAX_ARGS;
         arg = arg->next_sibling) {
        e->data.tex_sample.args[e->data.tex_sample.arg_count++] =
            lower_expr(mod, arg);
    }
    return e;
}

// Builtin function call (msl_is_builtin_func): map name + drop trailing
// args that have no WGSL counterpart (e.g. memory_order args on atomics).
static MIRExpr *lower_builtin_func_call(MIRModule *mod, const char *callee,
                                        const MSLNode *node) {
    if (!msl_is_builtin_func(callee)) return NULL;

    MIRExpr *e = alloc_expr(mod, MIR_EXPR_BUILTIN_CALL);
    snprintf(e->data.call.name, sizeof(e->data.call.name),
             "%s", msl_map_builtin_func(callee));

    int ast_arg_count = 0;
    for (const MSLNode *arg = node->first_child; arg; arg = arg->next_sibling)
        ast_arg_count++;
    int drop = msl_builtin_drop_trailing_args(callee);
    int keep = ast_arg_count - drop;
    if (keep < 0) keep = 0;

    e->data.call.arg_count = 0;
    int i = 0;
    for (MSLNode *arg = node->first_child;
         arg && i < keep && e->data.call.arg_count < MIR_MAX_ARGS;
         arg = arg->next_sibling, i++) {
        e->data.call.args[e->data.call.arg_count++] = lower_expr(mod, arg);
    }
    return e;
}

// Type constructor disguised as a call: `float3(1, 2, 3)` etc.
// `msl_map_constructor` returns its input unchanged for non-constructors,
// so we detect the case by string-inequality of the result.
static MIRExpr *lower_constructor_call(MIRModule *mod, const char *callee,
                                       const MSLNode *node) {
    const char *mapped = msl_map_constructor(callee);
    if (strcmp(mapped, callee) == 0) return NULL;

    MIRExpr *e = alloc_expr(mod, MIR_EXPR_CONSTRUCT);
    snprintf(e->data.call.name, sizeof(e->data.call.name), "%s", mapped);
    e->data.call.arg_count = 0;
    for (MSLNode *arg = node->first_child;
         arg && e->data.call.arg_count < MIR_MAX_ARGS;
         arg = arg->next_sibling) {
        e->data.call.args[e->data.call.arg_count++] = lower_expr(mod, arg);
    }
    return e;
}

// Resolve a templated callee to its monomorphic instance. Returns the
// resolved (possibly mangled) name, falling back to `callee` when the
// site doesn't carry template args or the named template isn't known.
static const char *resolve_template_call(MIRModule *mod, const char *callee,
                                         const MSLNode *node) {
    if (node->data.call.template_arg_count == 0) return callee;
    for (int ti = 0; ti < mod->template_count; ti++) {
        if (strcmp(mod->templates[ti].name, callee) != 0) continue;
        const char *concretes[MSL_MAX_TEMPLATE_PARAMS];
        int n = node->data.call.template_arg_count;
        if (n > MSL_MAX_TEMPLATE_PARAMS) n = MSL_MAX_TEMPLATE_PARAMS;
        for (int i = 0; i < n; i++) {
            concretes[i] = node->data.call.template_args[i];
        }
        const char *inst = instantiate_template(mod, ti, n, concretes);
        return inst ? inst : callee;
    }
    return callee;
}

// Pick the right MIR overload for `callee` and apply C++ default
// arguments. Mutates `call` in place — replaces its name with the chosen
// overload's emitted (possibly mangled) name and splices in any default
// expressions for trailing missing args.
//
// Three cases:
//   • 0 matches    — external/builtin; leave as-is.
//   • 1 match      — non-overloaded; redirect + apply defaults.
//   • 2+ matches   — try exact signature match from arg mslTypes; fall
//                     back to first arity match on ambiguity.
static void resolve_overload(MIRModule *mod, MIRExpr *call,
                             const char *callee) {
    const MIRFunction *chosen = NULL;
    const MIRFunction *first_name_match = NULL;
    int match_count = 0;
    for (int fi = 0; fi < mod->func_count; fi++) {
        if (strcmp(mod->functions[fi].mslName, callee) != 0) continue;
        if (!first_name_match) first_name_match = &mod->functions[fi];
        match_count++;
    }

    if (match_count == 1) {
        chosen = first_name_match;
    } else if (match_count > 1) {
        // Try exact signature match from arg mslTypes.
        for (int fi = 0; fi < mod->func_count; fi++) {
            const MIRFunction *cand = &mod->functions[fi];
            if (strcmp(cand->mslName, callee) != 0) continue;
            if (cand->param_count != call->data.call.arg_count) continue;
            int ok = 1;
            for (int ai = 0; ai < call->data.call.arg_count; ai++) {
                const char *arg_mt = call->data.call.args[ai]->mslType;
                if (!*arg_mt) { ok = 0; break; }   // unknown → can't disambiguate
                if (strcmp(msl_map_type(arg_mt),
                           cand->params[ai].wgslType) != 0) {
                    ok = 0; break;
                }
            }
            if (ok) { chosen = cand; break; }
        }
        if (!chosen) {
            // Ambiguous — fall back to the first arity match so we still
            // emit something rather than silently misdirecting.
            for (int fi = 0; fi < mod->func_count; fi++) {
                const MIRFunction *cand = &mod->functions[fi];
                if (strcmp(cand->mslName, callee) != 0) continue;
                if (cand->param_count == call->data.call.arg_count) {
                    chosen = cand; break;
                }
            }
            if (!chosen) chosen = first_name_match;
        }
    }
    if (!chosen) return;

    // Redirect to the (possibly mangled) emitted name.
    snprintf(call->data.call.name, sizeof(call->data.call.name),
             "%s", chosen->name);
    // Splice in C++ default args for trailing missing parameters.
    while (call->data.call.arg_count < chosen->param_count &&
           call->data.call.arg_count < MIR_MAX_ARGS &&
           chosen->params[call->data.call.arg_count].default_val) {
        call->data.call.args[call->data.call.arg_count] =
            chosen->params[call->data.call.arg_count].default_val;
        call->data.call.arg_count++;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── lower_expr — main expression dispatch ───────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

MIRExpr *lower_expr(MIRModule *mod, const MSLNode *node) {
    if (!node) return NULL;

    switch (node->kind) {
    case MSL_NODE_LITERAL_INT: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_LITERAL_INT);
        e->data.int_val = node->data.lit_int.value;
        snprintf(e->mslType, sizeof(e->mslType), "int");
        return e;
    }

    case MSL_NODE_LITERAL_FLOAT: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_LITERAL_FLOAT);
        e->data.float_val = node->data.lit_float.value;
        snprintf(e->mslType, sizeof(e->mslType), "float");
        return e;
    }

    case MSL_NODE_LITERAL_BOOL: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_LITERAL_BOOL);
        e->data.bool_val = node->data.lit_int.value ? 1 : 0;
        snprintf(e->mslType, sizeof(e->mslType), "bool");
        return e;
    }

    case MSL_NODE_IDENTIFIER: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_IDENT);
        snprintf(e->data.ident.name, sizeof(e->data.ident.name),
                 "%s", node->data.ident.name);
        const char *t = symtab_get(node->data.ident.name);
        if (t) snprintf(e->mslType, sizeof(e->mslType), "%s", t);
        return e;
    }

    case MSL_NODE_BINARY_EXPR: {
        MSLNode *lhs = node->first_child;
        MSLNode *rhs = lhs ? lhs->next_sibling : NULL;
        int prec = mir_op_prec(node->data.binary.op);

        MIRExpr *e = alloc_expr(mod, MIR_EXPR_BINARY);
        snprintf(e->data.binary.op, sizeof(e->data.binary.op), "%s",
                 mir_map_op(node->data.binary.op));
        e->data.binary.op_prec = prec;
        e->data.binary.lhs = lower_expr(mod, lhs);
        e->data.binary.rhs = lower_expr(mod, rhs);
        e->precedence = prec;
        return e;
    }

    case MSL_NODE_UNARY_EXPR: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_UNARY);
        snprintf(e->data.unary.op, sizeof(e->data.unary.op), "%s",
                 mir_map_op(node->data.unary.op));
        e->data.unary.operand = lower_expr(mod, node->first_child);
        e->precedence = PREC_UNARY;
        return e;
    }

    case MSL_NODE_POSTFIX_EXPR: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_POSTFIX);
        snprintf(e->data.unary.op, sizeof(e->data.unary.op), "%s",
                 node->data.unary.op == MSL_OP_INC ? "++" : "--");
        e->data.unary.operand = lower_expr(mod, node->first_child);
        e->precedence = PREC_POSTFIX;
        return e;
    }

    case MSL_NODE_MEMBER_EXPR: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_MEMBER);
        e->data.member.object = lower_expr(mod, node->first_child);
        snprintf(e->data.member.member, sizeof(e->data.member.member),
                 "%s", node->data.member.member);
        e->precedence = PREC_POSTFIX;
        return e;
    }

    case MSL_NODE_SWIZZLE_EXPR: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_SWIZZLE);
        e->data.member.object = lower_expr(mod, node->first_child);
        snprintf(e->data.member.member, sizeof(e->data.member.member),
                 "%s", node->data.member.member);
        e->precedence = PREC_POSTFIX;
        return e;
    }

    case MSL_NODE_INDEX_EXPR: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_INDEX);
        e->data.index.base  = lower_expr(mod, node->first_child);
        e->data.index.index = lower_expr(mod,
            node->first_child ? node->first_child->next_sibling : NULL);
        e->precedence = PREC_POSTFIX;
        return e;
    }

    case MSL_NODE_CONSTRUCTOR_EXPR: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_CONSTRUCT);
        snprintf(e->data.call.name, sizeof(e->data.call.name), "%s",
                 msl_map_constructor(node->data.call.callee));
        e->data.call.arg_count = 0;
        for (MSLNode *arg = node->first_child;
             arg && e->data.call.arg_count < MIR_MAX_ARGS;
             arg = arg->next_sibling) {
            e->data.call.args[e->data.call.arg_count++] = lower_expr(mod, arg);
        }
        return e;
    }

    case MSL_NODE_CALL_EXPR: {
        const char *callee = node->data.call.callee;
        const char *tpl = node->data.call.template_arg_count > 0
                          ? node->data.call.template_args[0] : "";

        // Subgroup-extension flag flip — covers both direct-mapped
        // (`simd_*` → `subgroup*`) and rewritten-inline (`quad_shuffle`
        // → `__quad_shuffle_<T>`) call sites.
        if (strncmp(callee, "simd_", 5) == 0 ||
            strncmp(callee, "quad_", 5) == 0 ||
            strcmp(callee, "simdgroup_barrier") == 0) {
            mod->uses_subgroups = 1;
        }

        // Try each specialized lowering in order. First non-NULL wins.
        MIRExpr *r;
        if ((r = lower_cpp_cast(mod, callee, tpl, node)))            return r;
        if ((r = lower_sizeof(mod, callee, tpl, node)))              return r;
        if ((r = lower_threadgroup_barrier(mod, callee, node)))      return r;
        if ((r = lower_texture_fence(mod, callee, node)))            return r;

        // MSL int/math extension rewrites (min3, abs_diff, hadd, etc.)
        // expect already-lowered arg expressions, so we lower them now
        // and feed the table.
        {
            MIRExpr *lowered_args[MIR_MAX_ARGS];
            int la = 0;
            for (MSLNode *arg = node->first_child;
                 arg && la < MIR_MAX_ARGS; arg = arg->next_sibling) {
                lowered_args[la++] = lower_expr(mod, arg);
            }
            r = rewrite_int_extension(mod, callee, lowered_args, la);
            if (r) return r;
        }

        if ((r = lower_texture_query(mod, callee, node)))            return r;
        if ((r = lower_texture_method(mod, callee, node)))           return r;
        if ((r = lower_builtin_func_call(mod, callee, node)))        return r;
        if ((r = lower_constructor_call(mod, callee, node)))         return r;

        // Plain function call. Resolve templates first (returns the
        // monomorphic instance name when applicable), then resolve
        // overloads and splice in default args.
        const char *resolved = resolve_template_call(mod, callee, node);
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_CALL);
        snprintf(e->data.call.name, sizeof(e->data.call.name),
                 "%s", resolved);
        e->data.call.arg_count = 0;
        for (MSLNode *arg = node->first_child;
             arg && e->data.call.arg_count < MIR_MAX_ARGS;
             arg = arg->next_sibling) {
            e->data.call.args[e->data.call.arg_count++] = lower_expr(mod, arg);
        }
        resolve_overload(mod, e, callee);
        return e;
    }

    case MSL_NODE_TERNARY_EXPR: {
        MSLNode *cond     = node->first_child;
        MSLNode *then_val = cond     ? cond->next_sibling     : NULL;
        MSLNode *else_val = then_val ? then_val->next_sibling : NULL;
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_TERNARY);
        e->data.ternary.cond     = lower_expr(mod, cond);
        e->data.ternary.then_val = lower_expr(mod, then_val);
        e->data.ternary.else_val = lower_expr(mod, else_val);
        return e;
    }

    case MSL_NODE_ARRAY_INIT: {
        MIRExpr *e = alloc_expr(mod, MIR_EXPR_ARRAY_INIT);
        e->data.array_init.elem_count = 0;
        for (MSLNode *elem = node->first_child;
             elem && e->data.array_init.elem_count < MIR_MAX_ARRAY_INIT;
             elem = elem->next_sibling) {
            e->data.array_init.elems[e->data.array_init.elem_count++] =
                lower_expr(mod, elem);
        }
        return e;
    }

    default:
        return NULL;
    }
}
