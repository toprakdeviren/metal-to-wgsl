// mir_to_wgsl.c — MIR → WGSL Emitter
// ──────────────────────────────────────────────────────────────────────────────
// Emits WGSL source from a MIRModule. Reads only MIR — no AST walks,
// no analysis. All shape decisions live in lower/.
//
// Expression emission uses pre-computed `op_prec` levels in MIRExpr to
// parenthesize without re-deriving precedence from operator tokens.
//
// File layout:
//   - buffer ops + tunables
//   - lookup tables / predicates
//   - emit_mir_expr  : expression-tree walker
//   - emit_mir_stmt  : statement walker (uses emit_mir_block)
//   - emit_mir_struct + struct_is_entry_io
//   - emit_mir_function
//   - mir_to_wgsl    : public orchestrator
// ──────────────────────────────────────────────────────────────────────────────

#include "mir_to_wgsl.h"
#include "types.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ─────────────────────────────────────────────────────────────────────────────
// ── Tunables ────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

#define MIR_WGSL_INITIAL_CAP    4096   // first wgsl_buf alloc
#define MIR_WGSL_GROW_FALLBACK  1024   // grow when capacity was 0
#define MIR_WGSL_FMT_BUF         512   // per-call vsnprintf buffer
#define MIR_WGSL_FLOAT_BUF        64   // float-literal formatting buffer

// ─────────────────────────────────────────────────────────────────────────────
// ── Buffer operations ───────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static void emit(WGSLBuf *b, const char *s) {
    size_t n = strlen(s);
    while (b->len + n + 1 >= b->capacity) {
        b->capacity = b->capacity ? b->capacity * 2 : MIR_WGSL_GROW_FALLBACK;
        b->data = (char *)realloc(b->data, b->capacity);
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void emitf(WGSLBuf *b, const char *fmt, ...) {
    char tmp[MIR_WGSL_FMT_BUF];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    emit(b, tmp);
}

static void emit_indent(WGSLBuf *b) {
    for (int i = 0; i < b->indent; i++) emit(b, "    ");
}

static void emit_nl(WGSLBuf *b) { emit(b, "\n"); }

// ─────────────────────────────────────────────────────────────────────────────
// ── Lookup tables / predicates ──────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// MSL field-builtin → WGSL @builtin name. Used by emit_mir_struct on
// entry-point IO struct fields. Mirrors `param_builtin_table` in
// lower/lower.c — keep the two in sync (same MSL→WGSL pairs). An
// unrecognized name passes through verbatim under `@builtin(<name>)`.
static const struct {
    const char *msl;
    const char *wgsl;
} field_builtin_map[] = {
    { "position",                "position"             },
    { "vertex_id",               "vertex_index"         },
    { "instance_id",             "instance_index"       },
    { "front_facing",            "front_facing"         },
    { "sample_id",               "sample_index"         },
    { "thread_position_in_grid", "global_invocation_id" },
    { "depth",                   "frag_depth"           },
    { "sample_mask",             "sample_mask"          },
    { "clip_distance",           "clip_distances"       },
    { NULL, NULL }
};

static const char *map_field_builtin(const char *msl_name) {
    for (int i = 0; field_builtin_map[i].msl; i++) {
        if (strcmp(field_builtin_map[i].msl, msl_name) == 0) {
            return field_builtin_map[i].wgsl;
        }
    }
    return msl_name;                                 // unknown — pass through
}

// True when the MSL source declared a builtin param narrower than the
// WGSL builtin requires (e.g. MSL `uint head_idx` for
// `[[threadgroup_position_in_grid]]`, where WGSL needs `vec3u`).
// The emitter puts the WGSL @builtin under a shadow name `<name>_bi`
// and injects `let <name> = <name>_bi.x;` at the top of the body.
static int builtin_param_needs_scalar_alias(const char *wgslType,
                                            const char *mslType) {
    return strcmp(wgslType, "vec3u") == 0 &&
           strcmp(mslType,  "uint3") != 0;
}

// Linear scan over module structs. Used by emit_mir_function to decide
// whether to add a `@location(0)` annotation on a fragment return type
// — struct returns carry per-field annotations, scalar/vector returns
// need the location applied at the function level.
static int is_struct_type(const MIRModule *mod, const char *name) {
    for (int i = 0; i < mod->struct_count; i++) {
        if (strcmp(mod->structs[i].name, name) == 0) return 1;
    }
    return 0;
}

// Emit `, ` between successive params. Caller flips `*first = 0` on
// every push; this helper hides the if-guard. Pre-condition: `*first`
// starts at 1 before the first push.
static void emit_param_separator(WGSLBuf *b, int *first) {
    if (!*first) emit(b, ", ");
    *first = 0;
}

// Emit `var <name>[: <type>][ = <init>]` without leading newline or
// trailing `;`. Used both by VAR_DECL statements and by FOR-init
// (which embeds a var decl inside the for-header).
static void emit_mir_expr(WGSLBuf *b, const MIRExpr *e);

static void emit_var_decl_inline(WGSLBuf *b,
                                 const char *name, const char *wgslType,
                                 int is_array, int array_size,
                                 const MIRExpr *init) {
    emitf(b, "var %s", name);
    // Type annotation is required when there's no initializer or for arrays.
    if (is_array || !init) {
        emit(b, ": ");
        if (is_array) emitf(b, "array<%s, %d>", wgslType, array_size);
        else          emit(b, wgslType);
    }
    if (init) {
        emit(b, " = ");
        emit_mir_expr(b, init);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Expression emission ─────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static void emit_mir_expr(WGSLBuf *b, const MIRExpr *e) {
    if (!e) return;

    switch (e->kind) {
    case MIR_EXPR_LITERAL_INT:
        emitf(b, "%lld", (long long)e->data.int_val);
        break;

    case MIR_EXPR_LITERAL_FLOAT: {
        char fbuf[MIR_WGSL_FLOAT_BUF];
        // %.17g preserves full double precision in round-trippable form;
        // WGSL accepts decimal, exponent, and hex floats.
        snprintf(fbuf, sizeof(fbuf), "%.17g", e->data.float_val);
        if (!strchr(fbuf, '.') && !strchr(fbuf, 'e')) strcat(fbuf, ".0");
        emit(b, fbuf);
        break;
    }

    case MIR_EXPR_LITERAL_BOOL:
        emit(b, e->data.bool_val ? "true" : "false");
        break;

    case MIR_EXPR_IDENT:
        emit(b, e->data.ident.name);
        break;

    case MIR_EXPR_BINARY: {
        int parent_prec = e->data.binary.op_prec;
        const MIRExpr *lhs = e->data.binary.lhs;
        const MIRExpr *rhs = e->data.binary.rhs;
        // Wrap each side in parens when it's a lower-precedence binop.
        int lhs_parens = lhs && lhs->kind == MIR_EXPR_BINARY &&
                         lhs->data.binary.op_prec < parent_prec;
        int rhs_parens = rhs && rhs->kind == MIR_EXPR_BINARY &&
                         rhs->data.binary.op_prec < parent_prec;
        if (lhs_parens) emit(b, "(");
        emit_mir_expr(b, lhs);
        if (lhs_parens) emit(b, ")");
        emitf(b, " %s ", e->data.binary.op);
        if (rhs_parens) emit(b, "(");
        emit_mir_expr(b, rhs);
        if (rhs_parens) emit(b, ")");
        break;
    }

    case MIR_EXPR_UNARY:
        // WGSL has no prefix/postfix `++` / `--` — even in for-loop
        // updates. Rewrite both UNARY(++x) and POSTFIX(x++) to
        // `x += 1` / `x -= 1`, valid as a statement and as a for-
        // continuing expression. The rare nested case (`a[i++]`) was
        // already invalid WGSL; this rewrite doesn't regress anything.
        if (strcmp(e->data.unary.op, "++") == 0 ||
            strcmp(e->data.unary.op, "--") == 0) {
            emit_mir_expr(b, e->data.unary.operand);
            emit(b, e->data.unary.op[0] == '+' ? " += 1" : " -= 1");
            break;
        }
        emit(b, e->data.unary.op);
        emit_mir_expr(b, e->data.unary.operand);
        break;

    case MIR_EXPR_POSTFIX:
        if (strcmp(e->data.unary.op, "++") == 0 ||
            strcmp(e->data.unary.op, "--") == 0) {
            emit_mir_expr(b, e->data.unary.operand);
            emit(b, e->data.unary.op[0] == '+' ? " += 1" : " -= 1");
            break;
        }
        emit_mir_expr(b, e->data.unary.operand);
        emit(b, e->data.unary.op);
        break;

    case MIR_EXPR_MEMBER:
    case MIR_EXPR_SWIZZLE: {
        const MIRExpr *obj = e->data.member.object;
        // Wrap the receiver when it's a binop/ternary/unary —
        // `(a + b).x` needs parens; `f().x` and `a[i].x` don't.
        int need_parens = obj && (obj->kind == MIR_EXPR_BINARY  ||
                                  obj->kind == MIR_EXPR_TERNARY ||
                                  obj->kind == MIR_EXPR_UNARY);
        if (need_parens) emit(b, "(");
        emit_mir_expr(b, obj);
        if (need_parens) emit(b, ")");
        emitf(b, ".%s", e->data.member.member);
        break;
    }

    case MIR_EXPR_INDEX:
        emit_mir_expr(b, e->data.index.base);
        emit(b, "[");
        emit_mir_expr(b, e->data.index.index);
        emit(b, "]");
        break;

    case MIR_EXPR_CONSTRUCT:
    case MIR_EXPR_BUILTIN_CALL:
    case MIR_EXPR_CALL:
        emitf(b, "%s(", e->data.call.name);
        for (int i = 0; i < e->data.call.arg_count; i++) {
            if (i > 0) emit(b, ", ");
            emit_mir_expr(b, e->data.call.args[i]);
        }
        emit(b, ")");
        break;

    case MIR_EXPR_TEX_SAMPLE: {
        const char *fn = e->data.tex_sample.wgsl_fn[0]
                             ? e->data.tex_sample.wgsl_fn
                             : "textureSample";
        emit(b, fn);
        emit(b, "(");
        for (int i = 0; i < e->data.tex_sample.arg_count; i++) {
            if (i > 0) emit(b, ", ");
            emit_mir_expr(b, e->data.tex_sample.args[i]);
        }
        emit(b, ")");
        break;
    }

    case MIR_EXPR_TERNARY:
        // WGSL spelling: select(falseVal, trueVal, cond)
        emit(b, "select(");
        emit_mir_expr(b, e->data.ternary.else_val);
        emit(b, ", ");
        emit_mir_expr(b, e->data.ternary.then_val);
        emit(b, ", ");
        emit_mir_expr(b, e->data.ternary.cond);
        emit(b, ")");
        break;

    case MIR_EXPR_ARRAY_INIT:
        emit(b, "array(");
        for (int i = 0; i < e->data.array_init.elem_count; i++) {
            if (i > 0) emit(b, ", ");
            emit_mir_expr(b, e->data.array_init.elems[i]);
        }
        emit(b, ")");
        break;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Statement emission ──────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static void emit_mir_block(WGSLBuf *b, const MIRBlock *blk);

static void emit_mir_stmt(WGSLBuf *b, const MIRStmt *s) {
    if (!s) return;

    switch (s->kind) {
    case MIR_STMT_VAR_DECL:
        emit_indent(b);
        emit_var_decl_inline(b,
            s->data.var_decl.name,
            s->data.var_decl.wgslType,
            s->data.var_decl.is_array,
            s->data.var_decl.array_size,
            s->data.var_decl.init);
        emit(b, ";");
        emit_nl(b);
        break;

    case MIR_STMT_RETURN:
        emit_indent(b);
        emit(b, "return");
        if (s->data.ret.value) {
            emit(b, " ");
            emit_mir_expr(b, s->data.ret.value);
        }
        emit(b, ";");
        emit_nl(b);
        break;

    case MIR_STMT_EXPR:
        emit_indent(b);
        emit_mir_expr(b, s->data.expr.expr);
        emit(b, ";");
        emit_nl(b);
        break;

    case MIR_STMT_IF:
        emit_indent(b);
        emit(b, "if (");
        emit_mir_expr(b, s->data.if_stmt.cond);
        emit(b, ") {");
        emit_nl(b);
        b->indent++;
        emit_mir_block(b, &s->data.if_stmt.then_body);
        b->indent--;
        emit_indent(b);
        emit(b, "}");
        if (s->data.if_stmt.else_body.count > 0) {
            emit(b, " else {");
            emit_nl(b);
            b->indent++;
            emit_mir_block(b, &s->data.if_stmt.else_body);
            b->indent--;
            emit_indent(b);
            emit(b, "}");
        }
        emit_nl(b);
        break;

    case MIR_STMT_FOR:
        emit_indent(b);
        emit(b, "for (");
        // Init — inline, no trailing `;` (the `for` header inserts it).
        if (s->data.for_stmt.init) {
            const MIRStmt *init = s->data.for_stmt.init;
            if (init->kind == MIR_STMT_VAR_DECL) {
                emit_var_decl_inline(b,
                    init->data.var_decl.name,
                    init->data.var_decl.wgslType,
                    init->data.var_decl.is_array,
                    init->data.var_decl.array_size,
                    init->data.var_decl.init);
            } else if (init->kind == MIR_STMT_EXPR) {
                emit_mir_expr(b, init->data.expr.expr);
            }
        }
        emit(b, "; ");
        emit_mir_expr(b, s->data.for_stmt.cond);
        emit(b, "; ");
        emit_mir_expr(b, s->data.for_stmt.update);
        emit(b, ") {");
        emit_nl(b);
        b->indent++;
        emit_mir_block(b, &s->data.for_stmt.body);
        b->indent--;
        emit_indent(b);
        emit(b, "}");
        emit_nl(b);
        break;

    case MIR_STMT_WHILE:
        emit_indent(b);
        emit(b, "while (");
        emit_mir_expr(b, s->data.while_stmt.cond);
        emit(b, ") {");
        emit_nl(b);
        b->indent++;
        emit_mir_block(b, &s->data.while_stmt.body);
        b->indent--;
        emit_indent(b);
        emit(b, "}");
        emit_nl(b);
        break;

    case MIR_STMT_DO_WHILE:
        // WGSL has no do-while; emit as
        //   loop { body; if (!cond) { break; } }
        emit_indent(b);
        emit(b, "loop {");
        emit_nl(b);
        b->indent++;
        emit_mir_block(b, &s->data.while_stmt.body);
        emit_indent(b);
        emit(b, "if (!(");
        emit_mir_expr(b, s->data.while_stmt.cond);
        emit(b, ")) { break; }");
        emit_nl(b);
        b->indent--;
        emit_indent(b);
        emit(b, "}");
        emit_nl(b);
        break;

    case MIR_STMT_SWITCH:
        emit_indent(b);
        emit(b, "switch (");
        emit_mir_expr(b, s->data.switch_stmt.expr);
        emit(b, ") {");
        emit_nl(b);
        b->indent++;
        for (int ci = 0; ci < s->data.switch_stmt.case_count; ci++) {
            emit_indent(b);
            if (s->data.switch_stmt.cases[ci].is_default) {
                emit(b, "default: {");
            } else {
                emit(b, "case ");
                emit_mir_expr(b, s->data.switch_stmt.cases[ci].value);
                emit(b, ": {");
            }
            emit_nl(b);
            b->indent++;
            emit_mir_block(b, &s->data.switch_stmt.cases[ci].body);
            b->indent--;
            emit_indent(b);
            emit(b, "}");
            emit_nl(b);
        }
        b->indent--;
        emit_indent(b);
        emit(b, "}");
        emit_nl(b);
        break;

    case MIR_STMT_BREAK:
        emit_indent(b);
        emit(b, "break;");
        emit_nl(b);
        break;

    case MIR_STMT_CONTINUE:
        emit_indent(b);
        emit(b, "continue;");
        emit_nl(b);
        break;

    case MIR_STMT_DISCARD:
        emit_indent(b);
        emit(b, "discard;");
        emit_nl(b);
        break;
    }
}

static void emit_mir_block(WGSLBuf *b, const MIRBlock *blk) {
    for (const MIRStmt *s = blk->first; s; s = s->next) {
        emit_mir_stmt(b, s);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Struct emission ─────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Is this struct used as a vertex stage_in or as a shader return type?
// Only those cases get @location / @builtin annotations on their
// fields in WGSL; uniform/storage and standalone/unused structs must
// emit plain (WGSL rejects @location on a non-IO struct type).
static int struct_is_entry_io(const MIRStruct *st, const MIRModule *mod) {
    for (int i = 0; i < mod->func_count; i++) {
        const MIRFunction *fn = &mod->functions[i];
        if (fn->hasStageIn && strcmp(fn->stageInType, st->name) == 0) return 1;
        if (strcmp(fn->returnType, st->name) == 0 &&
            (strcmp(fn->qualifier, "vertex") == 0 ||
             strcmp(fn->qualifier, "fragment") == 0)) {
            return 1;
        }
    }
    return 0;
}

static void emit_struct_field_attrs(WGSLBuf *b, const MIRField *f) {
    if (f->builtin[0] != '\0') {
        emitf(b, "@builtin(%s) ", map_field_builtin(f->builtin));
    } else if (f->location >= 0) {
        emitf(b, "@location(%d) ", f->location);
        if (f->interpolate[0] != '\0') {
            emitf(b, "@interpolate(%s) ", f->interpolate);
        }
    }
    // WGSL @invariant is only legal on @builtin(position). Drop it
    // silently elsewhere — the MSL semantic of [[invariant]] only
    // makes sense for the position output anyway.
    if (f->invariant && strcmp(f->builtin, "position") == 0) {
        emit(b, "@invariant ");
    }
}

static void emit_mir_struct(WGSLBuf *b, const MIRStruct *st,
                            const MIRModule *mod) {
    int is_entry_io = struct_is_entry_io(st, mod);
    emitf(b, "struct %s {", st->name);
    emit_nl(b);
    b->indent++;
    for (int i = 0; i < st->field_count; i++) {
        const MIRField *f = &st->fields[i];
        emit_indent(b);
        if (is_entry_io) emit_struct_field_attrs(b, f);
        emitf(b, "%s: %s,", f->name, f->wgslType);
        emit_nl(b);
    }
    b->indent--;
    emit(b, "};");
    emit_nl(b);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Function emission ───────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Emit the @vertex / @fragment / @compute attribute line(s).
static void emit_function_qualifier(WGSLBuf *b, const MIRFunction *fn) {
    if (strcmp(fn->qualifier, "vertex") == 0) {
        emit(b, "@vertex");
        emit_nl(b);
    } else if (strcmp(fn->qualifier, "fragment") == 0) {
        // MSL `[[early_fragment_tests]]` → WGSL `@early_depth_test`.
        // The attribute goes on its own line preceding `@fragment`.
        if (fn->earlyFragmentTests) {
            emit(b, "@early_depth_test");
            emit_nl(b);
        }
        emit(b, "@fragment");
        emit_nl(b);
    } else if (strcmp(fn->qualifier, "kernel") == 0) {
        emitf(b, "@compute @workgroup_size(%d, %d, %d)",
              fn->workgroup_size[0], fn->workgroup_size[1],
              fn->workgroup_size[2]);
        emit_nl(b);
    }
}

// Emit one builtin-stage param. `__derived_simdgroup_index` is special-
// cased — it has no real WGSL @builtin, so we emit two shadow @builtin
// params (`__lii_<i>`, `__sgs_<i>`) and synthesize the user-named value
// as a `let` at the top of the body.
static void emit_one_builtin_param(WGSLBuf *b, const MIRFunction *fn, int i) {
    const char *bi = fn->builtinParams[i].wgslBuiltin;
    const char *nm = fn->builtinParams[i].name;
    const char *wt = fn->builtinParams[i].wgslType;
    const char *mt = fn->builtinParams[i].mslType;
    if (strcmp(bi, "__derived_simdgroup_index") == 0) {
        emitf(b, "@builtin(local_invocation_index) __lii_%d: u32, "
                 "@builtin(subgroup_size) __sgs_%d: u32", i, i);
        return;
    }
    if (builtin_param_needs_scalar_alias(wt, mt)) {
        emitf(b, "@builtin(%s) %s_bi: %s", bi, nm, wt);
    } else {
        emitf(b, "@builtin(%s) %s: %s", bi, nm, wt);
    }
}

// Inject scalar aliases / synthesized lets at the top of the function
// body, one per builtin param that needed shadowing or derivation.
static void emit_builtin_param_body_init(WGSLBuf *b, const MIRFunction *fn) {
    for (int i = 0; i < fn->builtinParamCount; i++) {
        const char *bi = fn->builtinParams[i].wgslBuiltin;
        const char *nm = fn->builtinParams[i].name;
        const char *wt = fn->builtinParams[i].wgslType;
        const char *mt = fn->builtinParams[i].mslType;

        if (strcmp(bi, "__derived_simdgroup_index") == 0) {
            emit_indent(b);
            emitf(b, "let %s: u32 = __lii_%d / __sgs_%d;", nm, i, i);
            emit_nl(b);
            continue;
        }
        if (!builtin_param_needs_scalar_alias(wt, mt)) continue;
        emit_indent(b);
        if (strcmp(mt, "uint2") == 0) {
            emitf(b, "let %s: vec2u = %s_bi.xy;", nm, nm);
        } else {
            emitf(b, "let %s: u32 = %s_bi.x;", nm, nm);
        }
        emit_nl(b);
    }
}

static void emit_function_params(WGSLBuf *b, const MIRFunction *fn) {
    int first = 1;

    if (fn->hasStageIn) {
        emit_param_separator(b, &first);
        emitf(b, "in: %s", fn->stageInType);
    }
    if (fn->usesVertexIndex) {
        emit_param_separator(b, &first);
        emit(b, "@builtin(vertex_index) vid: u32");
    }
    if (fn->usesInstanceIndex) {
        emit_param_separator(b, &first);
        emit(b, "@builtin(instance_index) iid: u32");
    }
    for (int i = 0; i < fn->builtinParamCount; i++) {
        emit_param_separator(b, &first);
        emit_one_builtin_param(b, fn, i);
    }
    // Compute fallback: if the kernel declared no explicit
    // thread_position_in_grid param, synthesize one named `gid` so
    // body code still has a grid index.
    if (strcmp(fn->qualifier, "kernel") == 0 && fn->builtinParamCount == 0) {
        emit_param_separator(b, &first);
        emit(b, "@builtin(global_invocation_id) gid: vec3u");
    }
    for (int i = 0; i < fn->param_count; i++) {
        emit_param_separator(b, &first);
        emitf(b, "%s: %s", fn->params[i].name, fn->params[i].wgslType);
    }
}

// Emit the `-> <return-type>` clause. Fragment functions returning a
// scalar/vector get an implicit `@location(0)`; struct returns carry
// per-field annotations on the struct itself, so we add no annotation
// here (WGSL would reject it).
static void emit_function_return_type(WGSLBuf *b, const MIRFunction *fn,
                                      const MIRModule *mod) {
    if (strcmp(fn->returnType, "void") == 0 || fn->returnType[0] == '\0') {
        return;
    }
    emit(b, " -> ");
    if (strcmp(fn->qualifier, "fragment") == 0 &&
        !is_struct_type(mod, fn->returnType)) {
        emitf(b, "@location(0) %s", fn->returnType);
    } else {
        emit(b, fn->returnType);
    }
}

static void emit_mir_function(WGSLBuf *b, const MIRFunction *fn,
                              const MIRModule *mod) {
    emit_function_qualifier(b, fn);

    emitf(b, "fn %s(", fn->name);
    emit_function_params(b, fn);
    emit(b, ")");
    emit_function_return_type(b, fn, mod);
    emit(b, " {");
    emit_nl(b);

    if (fn->body.has_body) {
        b->indent++;
        emit_builtin_param_body_init(b, fn);
        emit_mir_block(b, &fn->body.stmts);
        b->indent--;
    }

    emit(b, "}");
    emit_nl(b);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Public API ──────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

int mir_to_wgsl(const MIRModule *mod, WGSLBuf *out) {
    wgsl_buf_init(out, MIR_WGSL_INITIAL_CAP);

    emit(out, "// Auto-generated WGSL from MIR (MiniSwift Metal Compiler)");
    emit_nl(out);

    // WGSL `enable` directives must appear before every other top-
    // level declaration. Each feature flag on MIRModule corresponds
    // to one WGSL extension.
    if (mod->uses_subgroups) {
        emit(out, "enable subgroups;");
        emit_nl(out);
    }
    emit_nl(out);

    // Lowering warnings (emitted as comments at the very top).
    for (int i = 0; i < mod->warning_count; i++) {
        emitf(out, "// WARNING: %s", mod->warnings[i]);
        emit_nl(out);
    }
    if (mod->warning_count > 0) emit_nl(out);

    // Type aliases (MSL `typedef T Name;` → WGSL `alias Name = T;`).
    for (int i = 0; i < mod->alias_count; i++) {
        emitf(out, "alias %s = %s;",
              mod->aliases[i].name, mod->aliases[i].wgslType);
        emit_nl(out);
    }
    if (mod->alias_count > 0) emit_nl(out);

    // Structs.
    for (int i = 0; i < mod->struct_count; i++) {
        emit_mir_struct(out, &mod->structs[i], mod);
        emit_nl(out);
    }

    // Uniform / storage buffer declarations.
    for (int i = 0; i < mod->binding_count; i++) {
        const MIRBinding *b = &mod->bindings[i];
        emitf(out, "@group(%d) @binding(%d) var<%s> %s: %s;",
              b->group, b->binding, b->type, b->name, b->dataType);
        emit_nl(out);
    }

    // Texture / sampler declarations.
    for (int i = 0; i < mod->texture_count; i++) {
        const MIRTexture *t = &mod->textures[i];
        emitf(out, "@group(%d) @binding(%d) var %s: %s;",
              t->group, t->binding, t->name, t->wgslType);
        emit_nl(out);
    }
    if (mod->binding_count > 0 || mod->texture_count > 0) emit_nl(out);

    // Module-scope globals / constants.
    for (int i = 0; i < mod->global_count; i++) {
        const MIRGlobal *g = &mod->globals[i];
        // [[function_constant(N)]] → @id(N) override (pipeline-
        // overridable). The host can pin a value at pipeline-creation
        // time; with no override the initializer (if any) is used.
        if (g->is_function_constant) {
            emitf(out, "@id(%d) override %s: %s",
                  g->function_constant_id, g->name, g->wgslType);
            if (g->init) {
                emit(out, " = ");
                emit_mir_expr(out, g->init);
            }
            emit(out, ";");
            emit_nl(out);
            continue;
        }
        emit(out, g->is_const     ? "const "
                : g->is_workgroup ? "var<workgroup> "
                                  : "var<private> ");
        emitf(out, "%s: ", g->name);
        if (g->is_array) emitf(out, "array<%s, %d>", g->wgslType, g->array_size);
        else             emit(out, g->wgslType);
        if (g->init) {
            emit(out, " = ");
            emit_mir_expr(out, g->init);
        }
        emit(out, ";");
        emit_nl(out);
    }
    if (mod->global_count > 0) emit_nl(out);

    // Synthetic helper functions (e.g. `__mulhi_u32`, `__sincos`).
    // Emitted before user functions so any call-site referencing a
    // helper is guaranteed to see it declared.
    for (int i = 0; i < mod->helper_count; i++) {
        emit(out, mod->helpers[i].wgsl_source);
        emit_nl(out);
    }
    if (mod->helper_count > 0) emit_nl(out);

    // User functions.
    for (int i = 0; i < mod->func_count; i++) {
        emit_mir_function(out, &mod->functions[i], mod);
        emit_nl(out);
    }

    return 0;
}
