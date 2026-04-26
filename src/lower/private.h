#pragma once
// src/lower/private.h — shared API for the lower/ pass.
// ──────────────────────────────────────────────────────────────────────────────
// The lowering layer was split out of a 2.5K-line lower.c into three
// translation units that each own a slice of responsibility:
//
//   lower.c     — pipeline orchestration: structs, function metadata,
//                 templates, vertex layout, statement lowering, public
//                 entry points (msl_lower / msl_lower_bodies)
//   expr.c      — expression lowering (lower_expr) + MIR builders
//                 (alloc_expr/alloc_stmt/make_*) + per-function symbol
//                 table + small WGSL-side helpers (mir_require_helper,
//                 mir_map_op, mir_op_prec, msl_type_is_signed_int)
//   builtins.c  — rewrite_int_extension: the table of MSL stdlib calls
//                 that have no direct WGSL equivalent and get rewritten
//                 inline (or via a synthesized helper) at lowering time
//
// This header collects every symbol that crosses a file boundary.
// Anything not declared here is file-local (`static`).
// ──────────────────────────────────────────────────────────────────────────────

#include "ast.h"
#include "ir.h"

// ── Lower-pass tunables ─────────────────────────────────────────────────────

#define MIR_HELPER_SRC_MAX     2048   // emitted WGSL helper source cap
#define MIR_HELPER_NAME_MAX    64     // emitted WGSL helper name cap

// Precedence rungs for binary-op parenthesization in the WGSL emitter.
// Higher = binds tighter. Values match WGSL's section 8.18 ordering and
// emit/wgsl.c's parenthesization rules; don't reorder without checking
// the emit side. Used by both lower_expr (in expr.c) and the rewrite
// table (in builtins.c) so both speak the same numbers.
enum {
    PREC_ASSIGN         = -1,   // = += -= *= /= %= &= |= ^= <<= >>=
    PREC_LOGICAL        = 0,    // && ||
    PREC_BITWISE_LOW    = 1,    // | ^
    PREC_BITWISE_HIGH   = 2,    // & == !=
    PREC_RELATIONAL     = 3,    // < > <= >= << >>
    PREC_ADDITIVE       = 4,    // + -
    PREC_MULTIPLICATIVE = 5,    // * / %
    PREC_UNARY          = 15,   // -x !x ~x
    PREC_POSTFIX        = 18,   // a.b a[i] a++ a--
    PREC_ATOM           = 20,   // literal, identifier, parenthesized
    PREC_DEFAULT        = 10    // unrecognized op — paren-friendly fallback
};

// ── Expression builders / dispatch (defined in expr.c) ──────────────────────

MIRExpr *alloc_expr(MIRModule *mod, MIRExprKind kind);
MIRStmt *alloc_stmt(MIRModule *mod, MIRStmtKind kind);
void     block_append(MIRBlock *blk, MIRStmt *s);

MIRExpr *make_builtin_call(MIRModule *mod, const char *name,
                           MIRExpr *a0, MIRExpr *a1, MIRExpr *a2);
MIRExpr *make_unary       (MIRModule *mod, const char *op, MIRExpr *operand);
MIRExpr *make_int_literal (MIRModule *mod, long long v);
MIRExpr *make_float_literal(MIRModule *mod, double v);
MIRExpr *make_binop       (MIRModule *mod, const char *op, int prec,
                           MIRExpr *l, MIRExpr *r);

// MIR helper-function injection (e.g. __mulhi_u32, __sincos). Deduped
// by name; emitted once at the top of the WGSL output.
void mir_require_helper(MIRModule *mod, const char *name,
                        const char *wgsl_source);

int  msl_type_is_signed_int(const char *t);

// ── Lowering diagnostics (defined in lower.c) ───────────────────────────────
//
// Push a structured diagnostic onto the module. Caller is responsible for
// also returning a placeholder MIR value so callers downstream don't
// dereference NULL. Excess errors past the fixed slot count are dropped.

void mir_push_error(MIRModule *mod, const char *message);

// Main expression lowering — recursive, called from itself, from
// lower.c (function-body walks), and from rewrite_int_extension.
MIRExpr *lower_expr(MIRModule *mod, const MSLNode *node);

// ── Per-function symbol table (defined in expr.c) ───────────────────────────
//
// Flat name→MSL-type map populated by lower.c (params, var decls) and
// queried by lower_expr to stamp identifier MIRExprs with their MSL
// type. Block nesting is ignored — shadowing is rare in shader code.

void        symtab_reset  (void);
int         symtab_save   (void);
void        symtab_restore(int saved);
void        symtab_put    (const char *name, const char *mslType);
const char *symtab_get    (const char *name);

// ── Builtin rewrite table (defined in builtins.c) ───────────────────────────
//
// Returns a synthesized MIR expression for MSL int/math/relational
// extension calls that have no direct WGSL builtin, or NULL if `callee`
// isn't one of them. `args` holds the already-lowered argument
// expressions; `argc` is their count.

MIRExpr *rewrite_int_extension(MIRModule *mod, const char *callee,
                               MIRExpr **args, int argc);

// ── Template instantiation (defined in lower.c) ─────────────────────────────
//
// Materialize a monomorphic copy of a template the first time a call
// site supplies concrete arguments. Subsequent calls with the same
// (template, args...) tuple return the cached instance name without
// re-lowering. Called from expr.c when lowering CALL_EXPR nodes that
// carry template_arg_count > 0.

const char *instantiate_template(MIRModule *mod,
                                 int template_idx,
                                 int arg_count,
                                 const char *const *concrete_msl_types);

// ── Statement lowering (defined in lower.c) ─────────────────────────────────
// Statement lowering stays in lower.c — it's tightly coupled to module
// orchestration (function bodies, template instantiation) and isn't
// needed from expr.c or builtins.c. The single cross-file caller is
// the recursive lower_block ↔ lower_stmt pair internally.
