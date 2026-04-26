// msl_lower.c — AST → MIR Lowering
// ──────────────────────────────────────────────────────────────────────────────
// Walks an MSL AST and produces a MIRModule — the central IR.
// Extracted from the former msl_mir.c's mir_collect_* functions.
//
// This is the single AST walk that resolves:
//   - Struct fields, types, attributes, locations
//   - Function signatures, qualifiers, parameter bindings
//   - Resource bindings (buffers, textures, samplers)
//   - Pipeline configuration (entry points, topology, vertex layout)
//   - Post-process pass detection
// ──────────────────────────────────────────────────────────────────────────────

#include "lower.h"
#include "types.h"
#include "private.h"

#include <stdio.h>
#include <string.h>

// ── Diagnostic helper ───────────────────────────────────────────────────────
// Single point of truth for "record a structured lowering error". The
// fixed slot count comes from MIRModule.errors[]; excess diagnostics
// are dropped silently — once the user fixes the first one they'll see
// the next on the rebuild.

void mir_push_error(MIRModule *mod, const char *message) {
    if (!mod || !message) return;
    int cap = (int)(sizeof(mod->errors) / sizeof(mod->errors[0]));
    if (mod->error_count >= cap) return;
    int i = mod->error_count++;
    snprintf(mod->errors[i].message, sizeof(mod->errors[0].message),
             "%s", message);
    mod->errors[i].line = 0;
    mod->errors[i].column = 0;
}

// ── Collect struct metadata ──────────────────────────────────────────────────

static void lower_struct(MIRModule *mod, const MSLNode *node) {
    if (mod->struct_count >= MIR_MAX_STRUCTS) return;
    MIRStruct *s = &mod->structs[mod->struct_count++];
    snprintf(s->name, sizeof(s->name), "%s", node->data.strct.name);
    s->field_count = 0;

    int loc_ctr = 0;
    for (MSLNode *f = node->first_child; f; f = f->next_sibling) {
        if (f->kind != MSL_NODE_FIELD_DECL) continue;
        if (s->field_count >= MIR_MAX_FIELDS) break;

        MIRField *fld = &s->fields[s->field_count++];
        snprintf(fld->name, sizeof(fld->name), "%s", f->data.field.name);
        snprintf(fld->mslType, sizeof(fld->mslType), "%s", f->data.field.type.name);
        snprintf(fld->wgslType, sizeof(fld->wgslType), "%s",
                 msl_map_type(f->data.field.type.name));

        fld->builtin[0] = '\0';
        fld->interpolate[0] = '\0';
        fld->location = -1;
        fld->invariant = 0;

        // Walk the full attribute list — interpolation modifiers, [[invariant]]
        // and the placement attribute (`[[location(N)]]`/`[[user(...)]]`/
        // `[[position]]` etc.) can all sit alongside one another.
        MSLAttribute *placement = NULL;
        for (MSLAttribute *a = f->data.field.attributes; a; a = a->next) {
            const char *interp = msl_map_interpolate(a->name);
            if (interp) {
                snprintf(fld->interpolate, sizeof(fld->interpolate), "%s", interp);
            } else if (strcmp(a->name, "invariant") == 0) {
                fld->invariant = 1;
            } else if (!placement) {
                placement = a;
            }
        }

        if (placement) {
            if (msl_is_builtin_attr(placement->name)) {
                snprintf(fld->builtin, sizeof(fld->builtin), "%s", placement->name);
            } else if (strcmp(placement->name, "color") == 0) {
                fld->location = placement->has_index ? placement->index : loc_ctr++;
            } else if (strcmp(placement->name, "attribute") == 0) {
                fld->location = placement->has_index ? placement->index : loc_ctr++;
            } else {
                fld->location = loc_ctr++;
            }
        } else {
            fld->location = loc_ctr++;
        }
    }
}

// Forward decls — lowering is mutually recursive: lower_function
// pre-lowers C++ default-arg expressions, and template instantiation
// calls back into lower_function + lower_block. Cross-file symbols
// (lower_expr, alloc_expr, symtab_*) come from private.h.
static void lower_function(MIRModule *mod, const MSLNode *node);
static void lower_block   (MIRModule *mod, const MSLNode *block_node, MIRBlock *out);

// ── Recursion detection helpers ──────────────────────────────────────────────
// Walk a function body and report whether it directly calls itself by
// MSL name. WGSL has no recursion, and emitting a self-call silently
// produces a shader the validator rejects with an opaque error message;
// catching the direct case here lets us hand back a structured
// diagnostic instead. Mutual recursion is rare in shaders and would
// require a full call-graph traversal to detect — that case still falls
// through to the validator today.
static int mir_block_has_self_call(const MIRBlock *b, const char *self);

static int mir_expr_has_self_call(const MIRExpr *e, const char *self) {
    if (!e || !self || !*self) return 0;
    switch (e->kind) {
    case MIR_EXPR_CALL:
        if (strcmp(e->data.call.name, self) == 0) return 1;
        for (int i = 0; i < e->data.call.arg_count; i++) {
            if (mir_expr_has_self_call(e->data.call.args[i], self)) return 1;
        }
        return 0;
    case MIR_EXPR_BUILTIN_CALL:
    case MIR_EXPR_CONSTRUCT:
        for (int i = 0; i < e->data.call.arg_count; i++) {
            if (mir_expr_has_self_call(e->data.call.args[i], self)) return 1;
        }
        return 0;
    case MIR_EXPR_BINARY:
        return mir_expr_has_self_call(e->data.binary.lhs, self) ||
               mir_expr_has_self_call(e->data.binary.rhs, self);
    case MIR_EXPR_UNARY:
    case MIR_EXPR_POSTFIX:
        return mir_expr_has_self_call(e->data.unary.operand, self);
    case MIR_EXPR_MEMBER:
    case MIR_EXPR_SWIZZLE:
        return mir_expr_has_self_call(e->data.member.object, self);
    case MIR_EXPR_INDEX:
        return mir_expr_has_self_call(e->data.index.base, self) ||
               mir_expr_has_self_call(e->data.index.index, self);
    case MIR_EXPR_TERNARY:
        return mir_expr_has_self_call(e->data.ternary.cond, self) ||
               mir_expr_has_self_call(e->data.ternary.then_val, self) ||
               mir_expr_has_self_call(e->data.ternary.else_val, self);
    case MIR_EXPR_TEX_SAMPLE:
        for (int i = 0; i < e->data.tex_sample.arg_count; i++) {
            if (mir_expr_has_self_call(e->data.tex_sample.args[i], self)) return 1;
        }
        return 0;
    case MIR_EXPR_ARRAY_INIT:
        for (int i = 0; i < e->data.array_init.elem_count; i++) {
            if (mir_expr_has_self_call(e->data.array_init.elems[i], self)) return 1;
        }
        return 0;
    default:
        return 0;
    }
}

static int mir_stmt_has_self_call(const MIRStmt *s, const char *self) {
    switch (s->kind) {
    case MIR_STMT_EXPR:
        return mir_expr_has_self_call(s->data.expr.expr, self);
    case MIR_STMT_VAR_DECL:
        return mir_expr_has_self_call(s->data.var_decl.init, self);
    case MIR_STMT_RETURN:
        return mir_expr_has_self_call(s->data.ret.value, self);
    case MIR_STMT_IF:
        return mir_expr_has_self_call(s->data.if_stmt.cond, self) ||
               mir_block_has_self_call(&s->data.if_stmt.then_body, self) ||
               mir_block_has_self_call(&s->data.if_stmt.else_body, self);
    case MIR_STMT_FOR:
        return (s->data.for_stmt.init && mir_stmt_has_self_call(s->data.for_stmt.init, self)) ||
               mir_expr_has_self_call(s->data.for_stmt.cond, self) ||
               mir_expr_has_self_call(s->data.for_stmt.update, self) ||
               mir_block_has_self_call(&s->data.for_stmt.body, self);
    case MIR_STMT_WHILE:
    case MIR_STMT_DO_WHILE:
        return mir_expr_has_self_call(s->data.while_stmt.cond, self) ||
               mir_block_has_self_call(&s->data.while_stmt.body, self);
    case MIR_STMT_SWITCH:
        if (mir_expr_has_self_call(s->data.switch_stmt.expr, self)) return 1;
        for (int i = 0; i < s->data.switch_stmt.case_count; i++) {
            if (s->data.switch_stmt.cases[i].value &&
                mir_expr_has_self_call(s->data.switch_stmt.cases[i].value, self)) return 1;
            if (mir_block_has_self_call(&s->data.switch_stmt.cases[i].body, self)) return 1;
        }
        return 0;
    default:
        return 0;
    }
}

static int mir_block_has_self_call(const MIRBlock *b, const char *self) {
    if (!b) return 0;
    for (const MIRStmt *s = b->first; s; s = s->next) {
        if (mir_stmt_has_self_call(s, self)) return 1;
    }
    return 0;
}

// ── Collect function metadata ────────────────────────────────────────────────

// ── AST cloning for template monomorphization ──────────────────────────────
//
// Recursively duplicates an MSLNode subtree, substituting every
// occurrence of any template parameter (e.g. `T`, `N`) with the matching
// concrete value at the same index. The clone lives in the same parser
// arena as the original, so arena lifetime covers both.
//
// Substitution touches: function return types, parameter / field / var
// declaration types, symbolic array sizes (`T arr[N]`), `sizeof(T)`-style
// template-argument carriers, and free-standing identifier references
// to a template parameter. Non-type parameters (`int N`) are substituted
// with their literal text (e.g. "4"); type parameters with the matching
// MSL type name (e.g. "float").

static MSLNode *clone_ast_subst(MSLArena *arena, const MSLNode *src,
                                int param_count,
                                const char *const *tp_names,
                                const char *const *concretes) {
    if (!src) return NULL;
    MSLNode *dst = msl_arena_alloc(arena);
    // Shallow copy first — kind, line, data union, leaving child/sibling
    // pointers to be rebuilt by the loop below.
    *dst = *src;
    dst->first_child = NULL;
    dst->last_child  = NULL;
    dst->next_sibling = NULL;
    dst->parent = NULL;

    // Substitute template params in name-bearing fields. We try every
    // (param, concrete) pair against each candidate field, breaking on
    // the first hit.
    switch (src->kind) {
    case MSL_NODE_FUNC_DECL:
        for (int i = 0; i < param_count; i++) {
            if (strcmp(src->data.func.return_type.name, tp_names[i]) == 0) {
                snprintf(dst->data.func.return_type.name,
                         sizeof(dst->data.func.return_type.name),
                         "%s", concretes[i]);
                break;
            }
        }
        break;
    case MSL_NODE_PARAM_DECL:
    case MSL_NODE_FIELD_DECL:
    case MSL_NODE_VAR_DECL:
        for (int i = 0; i < param_count; i++) {
            if (strcmp(src->data.field.type.name, tp_names[i]) == 0) {
                snprintf(dst->data.field.type.name,
                         sizeof(dst->data.field.type.name),
                         "%s", concretes[i]);
                break;
            }
        }
        // Substitute symbolic array sizes (`T arr[N]`) — when the size
        // identifier matches a non-type template parameter, pin it to
        // the concrete integer the call site supplied.
        if (src->data.field.type.array_size_name[0]) {
            for (int i = 0; i < param_count; i++) {
                if (strcmp(src->data.field.type.array_size_name,
                           tp_names[i]) == 0) {
                    dst->data.field.type.array_size = atoi(concretes[i]);
                    dst->data.field.type.array_size_name[0] = '\0';
                    break;
                }
            }
        }
        break;
    case MSL_NODE_CALL_EXPR:
        // `sizeof(T)`, `static_cast<T>(...)` and friends carry the type
        // in template_args[0]; the IDENTIFIER case below covers free-
        // standing references like `sizeof(T)` where T is a child node.
        if (dst->data.call.template_arg_count > 0) {
            for (int i = 0; i < param_count; i++) {
                if (strcmp(dst->data.call.template_args[0], tp_names[i]) == 0) {
                    snprintf(dst->data.call.template_args[0],
                             sizeof(dst->data.call.template_args[0]),
                             "%s", concretes[i]);
                    break;
                }
            }
        }
        break;
    case MSL_NODE_IDENTIFIER:
        // Free-standing references to `T` inside the body (e.g. as the
        // sole arg of `sizeof(T)`) — rewrite to the concrete value.
        for (int i = 0; i < param_count; i++) {
            if (strcmp(dst->data.ident.name, tp_names[i]) == 0) {
                snprintf(dst->data.ident.name,
                         sizeof(dst->data.ident.name),
                         "%s", concretes[i]);
                break;
            }
        }
        break;
    default:
        break;
    }

    // Recursively clone children in order.
    for (const MSLNode *c = src->first_child; c; c = c->next_sibling) {
        MSLNode *cc = clone_ast_subst(arena, c, param_count, tp_names, concretes);
        if (cc) msl_add_child(dst, cc);
    }
    return dst;
}

// Instantiate a template with one or more concrete arguments. Returns
// the emitted WGSL name of the instance (e.g. `identity__i32`), or NULL
// on failure. Subsequent calls with the same (template, concretes...)
// tuple return the cached instance name without re-lowering.
//
// The mangled name uses `__` as the separator between every segment
// — base name and each argument — so multi-arg instantiations are
// unambiguous: `foo<f32, 4>` becomes `foo__f32__4`, distinct from a
// hypothetical user type `foo<f32_4>` with a single underscore.
// Non-type args (literal integers like `4`) are emitted verbatim; type
// args go through msl_map_type so MSL types map to their WGSL spelling.
const char *instantiate_template(MIRModule *mod,
                                        int template_idx,
                                        int arg_count,
                                        const char *const *concrete_msl_types) {
    if (template_idx < 0 || template_idx >= mod->template_count) return NULL;
    if (!mod->ast_arena) return NULL;
    if (arg_count <= 0 || arg_count != mod->templates[template_idx].tp_count) {
        return NULL;
    }

    // Build the instance name with `__` between every (template name,
    // arg, arg, ...) piece. See header comment above for the rationale.
    char inst_name[MIR_MAX_FN_NAME];
    size_t w = (size_t)snprintf(inst_name, sizeof(inst_name), "%s",
                                mod->templates[template_idx].name);
    for (int i = 0; i < arg_count && w + 2 < sizeof(inst_name); i++) {
        // Always `__` between segments
        inst_name[w++] = '_';
        inst_name[w++] = '_';
        const char *src = mod->templates[template_idx].tp_is_non_type[i]
                          ? concrete_msl_types[i]                  // literal "4"
                          : msl_map_type(concrete_msl_types[i]);   // "float" → "f32"
        for (; *src && w + 1 < sizeof(inst_name); src++) {
            char c = *src;
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9')) inst_name[w++] = c;
        }
    }
    inst_name[w] = '\0';

    // Already instantiated? (match on final WGSL name — unique per instance)
    for (int i = 0; i < mod->func_count; i++) {
        if (strcmp(mod->functions[i].name, inst_name) == 0) {
            return mod->functions[i].name;
        }
    }

    // Clone and substitute, then run the full lowering pipeline on the
    // clone. We rename the cloned AST node to the instance name so
    // lower_function() records it under that name directly (no overload
    // collision with the template stub, which is excluded from
    // func_count).
    const MSLNode *src = mod->templates[template_idx].decl;
    const char *tp_names[MSL_MAX_TEMPLATE_PARAMS];
    for (int i = 0; i < arg_count; i++) {
        tp_names[i] = mod->templates[template_idx].tp_names[i];
    }
    MSLNode *clone = clone_ast_subst((MSLArena *)mod->ast_arena, src,
                                     arg_count, tp_names,
                                     concrete_msl_types);
    if (!clone) return NULL;
    clone->data.func.is_template = 0;  // clone is concrete now
    clone->data.func.template_param_count = 0;
    snprintf(clone->data.func.name, sizeof(clone->data.func.name),
             "%s", inst_name);

    // Register signature (pass 1 equivalent).
    lower_function(mod, clone);

    // Lower the body. We save and restore the symbol table so the
    // outer function we were lowering can continue unaffected.
    const MSLNode *body_node = NULL;
    for (const MSLNode *c = clone->first_child; c; c = c->next_sibling) {
        if (c->kind == MSL_NODE_BLOCK) { body_node = c; break; }
    }
    // Find the MIR entry we just added (its name matches inst_name).
    MIRFunction *fn = NULL;
    for (int i = mod->func_count - 1; i >= 0; i--) {
        if (strcmp(mod->functions[i].name, inst_name) == 0) {
            fn = &mod->functions[i];
            break;
        }
    }
    if (!fn) return NULL;
    if (body_node) {
        int saved = symtab_save();
        symtab_reset();
        for (const MSLNode *p = clone->first_child; p; p = p->next_sibling) {
            if (p->kind != MSL_NODE_PARAM_DECL) continue;
            symtab_put(p->data.field.name, p->data.field.type.name);
        }
        lower_block(mod, body_node, &fn->body.stmts);
        fn->body.has_body = 1;
        symtab_restore(saved);
    }
    // Return a pointer to the persistent name buffer on the MIR
    // function, not our local stack buffer.
    return fn->name;
}

// Build a mangled function name from the base name and the function's
// param list. Format: `base_wgsltype1_wgsltype2_...`. Non-alphanumeric
// characters in WGSL type names (e.g. `vec2<u64>` → `vec2u64`) are
// stripped so the output is always a valid identifier.
static void mangle_function_name(const char *base, const MIRFunction *fn,
                                 char *out, size_t out_size) {
    size_t w = (size_t)snprintf(out, out_size, "%s", base);
    if (w >= out_size) { out[out_size - 1] = '\0'; return; }
    for (int i = 0; i < fn->param_count && w + 1 < out_size; i++) {
        out[w++] = '_';
        const char *t = fn->params[i].wgslType;
        for (; *t && w + 1 < out_size; t++) {
            char c = *t;
            int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                     (c >= '0' && c <= '9');
            if (ok) out[w++] = c;
        }
    }
    out[w] = '\0';
}

// ── Static lookup tables for parameter handling ─────────────────────────────

// Param attributes that name Metal-only stages or pipelines. We surface
// each as a structured lowering error rather than silently emitting WGSL
// that drops the input — there's no clean polyfill, the user has to
// restructure.
static const struct {
    const char *attr;
    const char *hint;
} unsupported_param_attrs[] = {
    { "base_vertex",
      "[[base_vertex]] has no WGSL equivalent — "
      "WebGPU exposes no firstVertex value to the shader" },
    { "base_instance",
      "[[base_instance]] has no WGSL equivalent — "
      "WebGPU exposes no firstInstance value to the shader" },
    { "stencil",
      "[[stencil]] has no WGSL equivalent — "
      "WebGPU has no shader-side stencil output" },
    { "barycentric_coord",
      "[[barycentric_coord]] has no WGSL equivalent — "
      "barycentric coordinates need a Chrome-extension WebGPU build" },
    { "coherent",
      "[[coherent]] / [[memory_coherence]] have no WGSL equivalent — "
      "WebGPU memory coherence is implicit" },
    { "memory_coherence",
      "[[coherent]] / [[memory_coherence]] have no WGSL equivalent — "
      "WebGPU memory coherence is implicit" },
    { NULL, NULL }
};

// MSL stage builtin parameter → WGSL @builtin(...) mapping. The
// `needs_subgroups` flag marks attrs whose WGSL builtins live behind the
// subgroups extension; setting mod->uses_subgroups makes the emitter
// inject the `enable subgroups;` directive.
static const struct {
    const char *attr;
    const char *wgsl_builtin;
    const char *wgsl_type;
    int         needs_subgroups;
} param_builtin_table[] = {
    // Compute / kernel inputs
    { "thread_position_in_grid",        "global_invocation_id",   "vec3u", 0 },
    { "thread_position_in_threadgroup", "local_invocation_id",    "vec3u", 0 },
    { "thread_index_in_threadgroup",    "local_invocation_index", "u32",   0 },
    { "threadgroup_position_in_grid",   "workgroup_id",           "vec3u", 0 },
    { "threads_per_threadgroup",        "num_workgroups",         "vec3u", 0 },
    // SIMD-group / subgroup builtins
    { "threads_per_simdgroup",          "subgroup_size",          "u32",   1 },
    { "simdgroup_size",                 "subgroup_size",          "u32",   1 },
    { "thread_index_in_simdgroup",      "subgroup_invocation_id", "u32",   1 },
    // No direct WGSL builtin for this — the emitter recognizes the marker
    // and synthesizes `let <name> = local_invocation_index / subgroup_size`
    // with hidden shadow params.
    { "simdgroup_index_in_threadgroup", "__derived_simdgroup_index","u32", 1 },
    // Fragment-stage inputs
    { "position",                       "position",               "vec4f", 0 },
    { "front_facing",                   "front_facing",           "bool",  0 },
    // MSL `sample_id` → WGSL `sample_index`.
    { "sample_id",                      "sample_index",           "u32",   0 },
    { "sample_mask",                    "sample_mask",            "u32",   0 },
    { NULL, NULL, NULL, 0 }
};

// ── Per-parameter capture helpers ───────────────────────────────────────────

// Regular helper-function parameter (not an entry point). Records name,
// WGSL type (wrapped in `array<T, N>` for `T arr[N]` shapes), and the
// pre-lowered C++ default expression if any.
static void capture_helper_param(MIRFunction *fn, MIRModule *mod,
                                 const MSLNode *p) {
    int cap = (int)(sizeof(fn->params) / sizeof(fn->params[0]));
    if (fn->param_count >= cap) return;
    int i = fn->param_count++;
    snprintf(fn->params[i].name, sizeof(fn->params[0].name),
             "%s", p->data.field.name);
    if (p->data.field.type.is_array && p->data.field.type.array_size > 0) {
        snprintf(fn->params[i].wgslType, sizeof(fn->params[0].wgslType),
                 "array<%s, %d>",
                 msl_map_type(p->data.field.type.name),
                 p->data.field.type.array_size);
    } else {
        snprintf(fn->params[i].wgslType, sizeof(fn->params[0].wgslType),
                 "%s", msl_map_type(p->data.field.type.name));
    }
    fn->params[i].default_val = p->data.field.default_expr
                                  ? lower_expr(mod, p->data.field.default_expr)
                                  : NULL;
}

// Reject param attrs that have no WGSL equivalent.
static void reject_unsupported_param_attr(MIRModule *mod, const char *attr_name) {
    for (int i = 0; unsupported_param_attrs[i].attr; i++) {
        if (strcmp(attr_name, unsupported_param_attrs[i].attr) == 0) {
            mir_push_error(mod, unsupported_param_attrs[i].hint);
            return;
        }
    }
}

// Capture a stage builtin parameter. No-op when the attribute isn't a
// recognized stage builtin.
static void capture_builtin_param(MIRFunction *fn, MIRModule *mod,
                                  const char *attr_name, const MSLNode *p) {
    for (int i = 0; param_builtin_table[i].attr; i++) {
        if (strcmp(attr_name, param_builtin_table[i].attr) != 0) continue;
        if (param_builtin_table[i].needs_subgroups) mod->uses_subgroups = 1;
        int cap = (int)(sizeof(fn->builtinParams) / sizeof(fn->builtinParams[0]));
        if (fn->builtinParamCount >= cap) return;
        int bi = fn->builtinParamCount++;
        snprintf(fn->builtinParams[bi].name,
                 sizeof(fn->builtinParams[0].name),
                 "%s", p->data.field.name);
        snprintf(fn->builtinParams[bi].wgslBuiltin,
                 sizeof(fn->builtinParams[0].wgslBuiltin),
                 "%s", param_builtin_table[i].wgsl_builtin);
        snprintf(fn->builtinParams[bi].wgslType,
                 sizeof(fn->builtinParams[0].wgslType),
                 "%s", param_builtin_table[i].wgsl_type);
        snprintf(fn->builtinParams[bi].mslType,
                 sizeof(fn->builtinParams[0].mslType),
                 "%s", p->data.field.type.name);
        return;
    }
}

// Resolve a buffer's WGSL element type. The address-space-aware atomic
// forms collapse to `atomic<i32>` / `atomic<u32>`; pointer forms become
// `array<T>` (runtime-sized); everything else stays as the mapped
// scalar/struct type.
//
// `atomic<bool>` has no WGSL counterpart — we encode it as `atomic<u32>`
// with a 0/1 convention; host-side code must treat any non-zero value
// as true. (Documented in docs/MSL_Specification gap notes.)
static void resolve_buffer_element_type(const MSLNode *p,
                                        char *out, size_t out_size) {
    const char *raw = p->data.field.type.name;
    int is_atomic_alias = (strcmp(raw, "atomic_int") == 0 ||
                           strcmp(raw, "atomic_uint") == 0);
    int is_atomic_tpl   = (strcmp(raw, "atomic") == 0 &&
                           p->data.field.type.template_arg[0] != '\0');
    if (is_atomic_alias) {
        const char *inner = strcmp(raw, "atomic_int") == 0 ? "i32" : "u32";
        snprintf(out, out_size, "atomic<%s>", inner);
    } else if (is_atomic_tpl) {
        const char *t = p->data.field.type.template_arg;
        const char *inner = strcmp(t, "bool") == 0 ? "u32" : msl_map_type(t);
        snprintf(out, out_size, "atomic<%s>", inner);
    } else if (p->data.field.type.is_pointer) {
        snprintf(out, out_size, "array<%s>", msl_map_type(raw));
    } else {
        snprintf(out, out_size, "%s", msl_map_type(raw));
    }
}

// Capture a [[buffer(N)]] parameter into both the function's local list
// and the module's global bindings (deduped by group/binding/name).
static void capture_buffer_param(MIRFunction *fn, MIRModule *mod,
                                 const MSLAttribute *attr, const MSLNode *p) {
    if (fn->bufferCount >= MIR_MAX_BUFFER_BINDINGS) return;
    MIRBufferBinding *bb = &fn->bufferBindings[fn->bufferCount++];
    bb->index = attr->has_index ? attr->index : 0;
    snprintf(bb->name, sizeof(bb->name), "%s", p->data.field.name);
    snprintf(bb->type, sizeof(bb->type), "%s", p->data.field.type.name);
    snprintf(bb->addrSpace, sizeof(bb->addrSpace), "%s",
             p->data.field.type.addr_space == MSL_KW_CONSTANT ? "constant" :
             p->data.field.type.addr_space == MSL_KW_DEVICE   ? "device"   : "");

    // Dedupe against the module's global binding list.
    for (int gi = 0; gi < mod->binding_count; gi++) {
        if (mod->bindings[gi].group == 0 &&
            mod->bindings[gi].binding == bb->index &&
            strcmp(mod->bindings[gi].name, bb->name) == 0) return;
    }
    if (mod->binding_count >= MIR_MAX_BINDINGS) return;
    MIRBinding *gb = &mod->bindings[mod->binding_count++];
    gb->group   = 0;
    gb->binding = bb->index;
    snprintf(gb->type, sizeof(gb->type), "%s",
             p->data.field.type.addr_space == MSL_KW_CONSTANT ? "uniform"
                                                              : "storage");
    snprintf(gb->name, sizeof(gb->name), "%s", bb->name);
    resolve_buffer_element_type(p, gb->dataType, sizeof(gb->dataType));
    snprintf(gb->visibility, sizeof(gb->visibility), "%s", fn->qualifier);
}

// Capture a [[texture(N)]] parameter. Storage textures (with
// `access::write` etc.) get a `texture_storage_<dim><format,access>`
// type; sampled textures get the regular `texture_<dim><T>` type.
static void capture_texture_param(MIRFunction *fn, MIRModule *mod,
                                  const MSLAttribute *attr, const MSLNode *p) {
    if (fn->textureCount >= MIR_MAX_TEXTURE_BINDINGS) return;
    MIRTextureBinding *tb = &fn->textureBindings[fn->textureCount++];
    tb->index = attr->has_index ? attr->index : 0;
    snprintf(tb->name, sizeof(tb->name), "%s", p->data.field.name);
    snprintf(tb->type, sizeof(tb->type), "%s", p->data.field.type.name);

    for (int gi = 0; gi < mod->texture_count; gi++) {
        if (mod->textures[gi].binding == tb->index &&
            strcmp(mod->textures[gi].name, tb->name) == 0) return;
    }
    if (mod->texture_count >= MIR_MAX_TEXTURES) return;
    MIRTexture *gt = &mod->textures[mod->texture_count++];
    gt->group   = 0;
    gt->binding = tb->index;
    snprintf(gt->name, sizeof(gt->name), "%s", tb->name);
    snprintf(gt->dimension, sizeof(gt->dimension), "%s",
             msl_tex_dimension(tb->type));

    char storage_buf[96];
    if (msl_map_storage_texture(tb->type,
                                p->data.field.type.access,
                                p->data.field.type.pixel_format,
                                storage_buf, sizeof(storage_buf))) {
        snprintf(gt->wgslType, sizeof(gt->wgslType), "%s", storage_buf);
        snprintf(gt->resType,  sizeof(gt->resType),  "storageTexture");
        const char *fmt = p->data.field.type.pixel_format;
        snprintf(gt->pixelFormat, sizeof(gt->pixelFormat), "%s",
                 (fmt && fmt[0]) ? fmt : "rgba8unorm");
        snprintf(gt->access, sizeof(gt->access), "%s",
                 p->data.field.type.access);
    } else {
        snprintf(gt->wgslType, sizeof(gt->wgslType), "%s",
                 msl_map_type(tb->type));
        snprintf(gt->resType,  sizeof(gt->resType),  "texture");
        gt->pixelFormat[0] = '\0';
        gt->access[0]      = '\0';
    }
}

// Capture a [[sampler(N)]] parameter.
static void capture_sampler_param(MIRModule *mod,
                                  const MSLAttribute *attr,
                                  const MSLNode *p) {
    int sidx = attr->has_index ? attr->index : 0;
    for (int gi = 0; gi < mod->texture_count; gi++) {
        if (mod->textures[gi].binding == sidx &&
            strcmp(mod->textures[gi].name, p->data.field.name) == 0) return;
    }
    if (mod->texture_count >= MIR_MAX_TEXTURES) return;
    MIRTexture *gt = &mod->textures[mod->texture_count++];
    gt->group   = 0;
    gt->binding = sidx;
    snprintf(gt->name, sizeof(gt->name), "%s", p->data.field.name);
    snprintf(gt->dimension, sizeof(gt->dimension), "2d");
    snprintf(gt->wgslType,  sizeof(gt->wgslType),  "sampler");
    snprintf(gt->resType,   sizeof(gt->resType),   "sampler");
}

// Apply function-level [[...]] attributes — workgroup_size override,
// early_fragment_tests, and string-arg annotations (host_name etc.).
static void apply_function_attrs(MIRFunction *fn, const MSLAttribute *attrs) {
    int ann_cap = (int)(sizeof(fn->annotations) / sizeof(fn->annotations[0]));
    for (const MSLAttribute *fa = attrs; fa; fa = fa->next) {
        if (strcmp(fa->name, "max_total_threads_per_threadgroup") == 0 ||
            strcmp(fa->name, "required_threads_per_threadgroup") == 0) {
            if (fa->has_index) fn->workgroup_size[0] = fa->index;
        } else if (strcmp(fa->name, "early_fragment_tests") == 0) {
            fn->earlyFragmentTests = 1;
        } else if (fa->has_string && fn->annotation_count < ann_cap) {
            // [[host_name("X")]], [[user_annotation("...")]],
            // [[function_groups("a","b")]]: WGSL has no equivalent —
            // preserved as JSON metadata for the host.
            int a = fn->annotation_count++;
            snprintf(fn->annotations[a].key,
                     sizeof(fn->annotations[a].key),   "%s", fa->name);
            snprintf(fn->annotations[a].value,
                     sizeof(fn->annotations[a].value), "%s", fa->str_val);
        }
    }
}

// Record a function as the module's entry point of the appropriate
// stage. Functions named `vs_pass<N>` / `fs_pass<N>` / `fragment_pass<N>`
// are treated as post-process stages instead of the primary entry point.
static void record_entry_point(MIRModule *mod, const MIRFunction *fn,
                               MSLFuncQualifier qual) {
    if (qual == MSL_QUAL_VERTEX) {
        if (strncmp(fn->name, "vs_pass", 7) != 0) {
            snprintf(mod->vertexEntry, sizeof(mod->vertexEntry),
                     "%s", fn->name);
            if (fn->hasStageIn) {
                mod->pipeline.useVertexBuffer = 1;
            } else if (fn->usesVertexIndex && fn->bufferCount == 0) {
                mod->usesEmbeddedVertices = 1;
            }
        }
        return;
    }
    if (qual == MSL_QUAL_FRAGMENT) {
        int pp_idx = -1;
        if (sscanf(fn->name, "fs_pass%d", &pp_idx) == 1 ||
            sscanf(fn->name, "fragment_pass%d", &pp_idx) == 1) {
            if (mod->pp_count < MIR_MAX_PP) {
                MIRPostProcess *pp = &mod->postProcess[mod->pp_count++];
                snprintf(pp->fragmentEntry, sizeof(pp->fragmentEntry),
                         "%s", fn->name);
                snprintf(pp->label, sizeof(pp->label), "pass%d", pp_idx);
                pp->index = pp_idx;
            }
        } else {
            snprintf(mod->fragmentEntry, sizeof(mod->fragmentEntry),
                     "%s", fn->name);
        }
        return;
    }
    if (qual == MSL_QUAL_KERNEL) {
        snprintf(mod->computeEntry, sizeof(mod->computeEntry),
                 "%s", fn->name);
    }
}

static void lower_function(MIRModule *mod, const MSLNode *node) {
    if (mod->func_count >= MIR_MAX_FUNCTIONS) return;

    // Template functions are cached here and not lowered directly — they
    // are materialized by `instantiate_template()` when a call site
    // supplies a concrete type argument.
    if (node->data.func.is_template) {
        if (mod->template_count <
            (int)(sizeof(mod->templates) / sizeof(mod->templates[0]))) {
            int t = mod->template_count++;
            snprintf(mod->templates[t].name,
                     sizeof(mod->templates[t].name),
                     "%s", node->data.func.name);
            mod->templates[t].tp_count = node->data.func.template_param_count;
            for (int i = 0; i < node->data.func.template_param_count; i++) {
                snprintf(mod->templates[t].tp_names[i],
                         sizeof(mod->templates[t].tp_names[i]),
                         "%s", node->data.func.template_params[i]);
                mod->templates[t].tp_is_non_type[i] =
                    node->data.func.template_param_is_non_type[i];
            }
            mod->templates[t].decl = node;
        }
        return;
    }

    // MSL allows C++ overloading; WGSL does not. When we see a second
    // function with the same MSL name we mangle every overload — the first
    // one retroactively, subsequent ones on insertion — so each emitted
    // WGSL function has a unique name. Call sites resolve via `mslName` +
    // argument-type signature in lower_expr().
    const char *fname = node->data.func.name;
    int existing_idx = -1;
    for (int i = 0; i < mod->func_count; i++) {
        if (strcmp(mod->functions[i].mslName, fname) == 0) {
            existing_idx = i;
            break;
        }
    }
    if (existing_idx >= 0) {
        // First time we discover an overload: retroactively rename the
        // already-stored entry so its WGSL name is also mangled. After
        // this, all overloads of this mslName have unique `name` fields.
        MIRFunction *first = &mod->functions[existing_idx];
        if (strcmp(first->name, first->mslName) == 0) {
            char mangled[MIR_MAX_FN_NAME];
            mangle_function_name(first->mslName, first, mangled, sizeof(mangled));
            snprintf(first->name, sizeof(first->name), "%s", mangled);
        }
    }

    MIRFunction *fn = &mod->functions[mod->func_count++];
    memset(fn, 0, sizeof(*fn));

    snprintf(fn->mslName, sizeof(fn->mslName), "%s", node->data.func.name);
    snprintf(fn->name, sizeof(fn->name), "%s", node->data.func.name);
    snprintf(fn->mslReturnType, sizeof(fn->mslReturnType), "%s",
             node->data.func.return_type.name);
    snprintf(fn->returnType, sizeof(fn->returnType), "%s",
             msl_map_type(node->data.func.return_type.name));

    switch (node->data.func.qualifier) {
    case MSL_QUAL_VERTEX:   snprintf(fn->qualifier, sizeof(fn->qualifier), "vertex"); break;
    case MSL_QUAL_FRAGMENT: snprintf(fn->qualifier, sizeof(fn->qualifier), "fragment"); break;
    case MSL_QUAL_KERNEL:   snprintf(fn->qualifier, sizeof(fn->qualifier), "kernel"); break;
    default:                fn->qualifier[0] = '\0'; break;
    }

    // Default workgroup size; apply_function_attrs may override.
    fn->workgroup_size[0] = 64;
    fn->workgroup_size[1] = 1;
    fn->workgroup_size[2] = 1;
    apply_function_attrs(fn, node->data.func.attributes);

    // Walk parameters. Helper-function params are plain WGSL args; entry-
    // point params are tagged with [[...]] attributes and route into one
    // of the resource / builtin / stage_in capture helpers.
    int is_entry_point = (node->data.func.qualifier != MSL_QUAL_NONE);
    for (MSLNode *p = node->first_child; p; p = p->next_sibling) {
        if (p->kind != MSL_NODE_PARAM_DECL) continue;

        if (!is_entry_point) {
            capture_helper_param(fn, mod, p);
            continue;
        }
        const MSLAttribute *attr = p->data.field.attributes;
        if (!attr) continue;

        // Cheap flags first.
        if (strcmp(attr->name, "vertex_id")    == 0 ||
            strcmp(attr->name, "vertex_index") == 0)   fn->usesVertexIndex   = 1;
        if (strcmp(attr->name, "instance_id")  == 0 ||
            strcmp(attr->name, "instance_index") == 0) fn->usesInstanceIndex = 1;

        reject_unsupported_param_attr(mod, attr->name);
        capture_builtin_param(fn, mod, attr->name, p);

        if (strcmp(attr->name, "stage_in") == 0) {
            fn->hasStageIn = 1;
            snprintf(fn->stageInType, sizeof(fn->stageInType), "%s",
                     p->data.field.type.name);
        } else if (strcmp(attr->name, "buffer") == 0) {
            capture_buffer_param(fn, mod, attr, p);
        } else if (strcmp(attr->name, "texture") == 0) {
            capture_texture_param(fn, mod, attr, p);
        } else if (strcmp(attr->name, "sampler") == 0) {
            capture_sampler_param(mod, attr, p);
        }
    }

    record_entry_point(mod, fn, node->data.func.qualifier);

    // Finalize overload mangling for non-entry-point helpers (entry-point
    // names must remain stable so the host pipeline can reference them).
    if (existing_idx >= 0 && node->data.func.qualifier == MSL_QUAL_NONE) {
        char mangled[MIR_MAX_FN_NAME];
        mangle_function_name(fn->mslName, fn, mangled, sizeof(mangled));
        snprintf(fn->name, sizeof(fn->name), "%s", mangled);
    }
}

// ── Derive vertex layout from stage_in struct ────────────────────────────────

static void derive_vertex_layout(MIRModule *mod) {
    // Find vertex function
    MIRFunction *vsFn = NULL;
    for (int i = 0; i < mod->func_count; i++) {
        if (strcmp(mod->functions[i].qualifier, "vertex") == 0 &&
            strcmp(mod->functions[i].name, mod->vertexEntry) == 0) {
            vsFn = &mod->functions[i];
            break;
        }
    }
    if (!vsFn || !vsFn->hasStageIn) return;

    // Find the stage_in struct
    MIRStruct *stageInStruct = NULL;
    for (int i = 0; i < mod->struct_count; i++) {
        if (strcmp(mod->structs[i].name, vsFn->stageInType) == 0) {
            stageInStruct = &mod->structs[i];
            break;
        }
    }
    if (!stageInStruct) return;

    // Build vertex layout from struct fields
    mod->vertexLayout.has_layout = 1;
    mod->vertexLayout.stride = 0;
    mod->vertexLayout.attr_count = 0;

    for (int i = 0; i < stageInStruct->field_count; i++) {
        MIRField *f = &stageInStruct->fields[i];
        if (f->builtin[0] != '\0') continue; // skip builtins

        int loc = f->location >= 0 ? f->location : mod->vertexLayout.attr_count;
        int size = msl_type_size(f->mslType);
        const char *fmt = msl_vertex_format(f->mslType);

        if (mod->vertexLayout.attr_count < MIR_MAX_VL_ATTRS) {
            MIRVertexAttribute *va = &mod->vertexLayout.attrs[mod->vertexLayout.attr_count];
            va->shaderLocation = loc;
            va->offset = mod->vertexLayout.stride;
            snprintf(va->format, sizeof(va->format), "%s", fmt);
            mod->vertexLayout.attr_count++;
        }
        mod->vertexLayout.stride += size;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// ── Public API ──────────────────────────────────────────────────────────────
// ═════════════════════════════════════════════════════════════════════════════

int msl_lower(const MSLNode *program, const char *wgsl_code, MIRModule *out) {
    if (!program || program->kind != MSL_NODE_PROGRAM) return -1;

    memset(out, 0, sizeof(*out));

    // Initialize MIR arena early — needed for global initializer expressions
    mir_arena_init(&out->arena);

    // 1. Walk AST and collect all metadata
    for (const MSLNode *child = program->first_child; child; child = child->next_sibling) {
        if (child->kind == MSL_NODE_STRUCT_DECL) {
            lower_struct(out, child);
        } else if (child->kind == MSL_NODE_FUNC_DECL) {
            lower_function(out, child);
        } else if (child->kind == MSL_NODE_ENUM_DECL) {
            // WGSL has no enums; emit each value as a module-scope `const`
            // typed by the enum's underlying type. Auto-increment from the
            // last explicit value (default starts at 0).
            const char *underlying = msl_map_type(child->data.field.type.name);
            long long auto_val = 0;
            for (const MSLNode *v = child->first_child; v; v = v->next_sibling) {
                if (out->global_count >= MIR_MAX_GLOBALS) break;
                MIRGlobal *g = &out->globals[out->global_count++];
                snprintf(g->name, sizeof(g->name), "%s", v->data.field.name);
                snprintf(g->wgslType, sizeof(g->wgslType), "%s", underlying);
                g->is_const = 1;
                g->is_workgroup = 0;
                g->is_array = 0;
                g->array_size = 0;
                if (v->first_child) {
                    g->init = lower_expr(out, v->first_child);
                    if (g->init && g->init->kind == MIR_EXPR_LITERAL_INT) {
                        auto_val = g->init->data.int_val + 1;
                    }
                } else {
                    MIRExpr *lit = alloc_expr(out, MIR_EXPR_LITERAL_INT);
                    lit->data.int_val = auto_val++;
                    g->init = lit;
                }
            }
        } else if (child->kind == MSL_NODE_TYPEDEF_DECL) {
            if (out->alias_count < (int)(sizeof(out->aliases) / sizeof(out->aliases[0]))) {
                snprintf(out->aliases[out->alias_count].name,
                         sizeof(out->aliases[0].name), "%s", child->data.field.name);
                snprintf(out->aliases[out->alias_count].wgslType,
                         sizeof(out->aliases[0].wgslType), "%s",
                         msl_map_type(child->data.field.type.name));
                out->alias_count++;
            }
        } else if (child->kind == MSL_NODE_VAR_DECL) {
            // Module-scope global / constant
            if (out->global_count >= MIR_MAX_GLOBALS) continue;
            MIRGlobal *g = &out->globals[out->global_count++];
            snprintf(g->name, sizeof(g->name), "%s", child->data.field.name);
            snprintf(g->wgslType, sizeof(g->wgslType), "%s",
                     msl_map_type(child->data.field.type.name));
            g->is_const = (child->data.field.type.addr_space == MSL_KW_CONSTANT);
            g->is_array = child->data.field.type.is_array;
            g->array_size = child->data.field.type.array_size;
            // [[function_constant(N)]] → pipeline-overridable spec constant.
            for (MSLAttribute *a = child->data.field.attributes; a; a = a->next) {
                if (strcmp(a->name, "function_constant") == 0 && a->has_index) {
                    g->is_function_constant = 1;
                    g->function_constant_id = a->index;
                    break;
                }
            }
            // First child = initializer expression (if any)
            g->init = child->first_child ? lower_expr(out, child->first_child) : NULL;
        }
    }

    // 2. Derive pipeline configuration
    out->isComputeOnly = (out->computeEntry[0] != '\0' &&
                          out->vertexEntry[0] == '\0' &&
                          out->fragmentEntry[0] == '\0');

    // 3. Derive vertex layout from stage_in struct
    if (out->pipeline.useVertexBuffer) {
        derive_vertex_layout(out);
    }

    // 4. Set pipeline defaults
    snprintf(out->pipeline.topology, sizeof(out->pipeline.topology), "triangle-list");
    out->pipeline.instanceCount = 1;
    out->pipeline.clearColor[0] = 0.0f;
    out->pipeline.clearColor[1] = 0.0f;
    out->pipeline.clearColor[2] = 0.0f;
    out->pipeline.clearColor[3] = 1.0f;
    snprintf(out->pipeline.blendMode, sizeof(out->pipeline.blendMode), "none");
    snprintf(out->pipeline.cullMode, sizeof(out->pipeline.cullMode), "none");

    // 5. Detect vertex count from WGSL array declarations
    out->pipeline.vertexCount = out->isComputeOnly ? 6 : 3;
    if (!out->pipeline.useVertexBuffer && wgsl_code) {
        const char *am = strstr(wgsl_code, "array<");
        if (am) {
            const char *comma = strchr(am, ',');
            if (comma) {
                int cnt = 0;
                if (sscanf(comma + 1, " %d>", &cnt) == 1 && cnt > 0) {
                    out->pipeline.vertexCount = cnt;
                }
            }
        }
    }

    return 0;
}

// ═════════════════════════════════════════════════════════════════════════════

// ═════════════════════════════════════════════════════════════════════════════
// ── Statement Lowering (AST → MIRStmt) ─────────────────────────────────────
// ═════════════════════════════════════════════════════════════════════════════

static MIRStmt *lower_stmt(MIRModule *mod, const MSLNode *node);

static void lower_block(MIRModule *mod, const MSLNode *block_node, MIRBlock *out) {
    memset(out, 0, sizeof(*out));
    if (!block_node) return;
    for (const MSLNode *child = block_node->first_child; child; child = child->next_sibling) {
        // Multi-var decl: `int a = 1, b = 2;` parses as a VAR_DECL_LIST whose
        // children are individual VAR_DECLs. Flatten into the surrounding block.
        if (child->kind == MSL_NODE_VAR_DECL_LIST) {
            for (const MSLNode *vd = child->first_child; vd; vd = vd->next_sibling) {
                MIRStmt *s = lower_stmt(mod, vd);
                if (s) block_append(out, s);
            }
            continue;
        }
        MIRStmt *s = lower_stmt(mod, child);
        if (s) block_append(out, s);
    }
}

static MIRStmt *lower_stmt(MIRModule *mod, const MSLNode *node) {
    if (!node) return NULL;

    switch (node->kind) {
    case MSL_NODE_VAR_DECL: {
        // Hoist `threadgroup` locals to module-scope `var<workgroup>` (WGSL
        // requires workgroup vars at module scope; MSL allows them as kernel locals).
        if (node->data.field.type.addr_space == MSL_KW_THREADGROUP &&
            mod->global_count < MIR_MAX_GLOBALS) {
            MIRGlobal *g = &mod->globals[mod->global_count++];
            snprintf(g->name, sizeof(g->name), "%s", node->data.field.name);
            snprintf(g->wgslType, sizeof(g->wgslType), "%s",
                     msl_map_type(node->data.field.type.name));
            g->is_const = 0;
            g->is_workgroup = 1;
            g->is_array = node->data.field.type.is_array;
            g->array_size = node->data.field.type.array_size;
            g->init = NULL;  // workgroup vars cannot have initializers in WGSL
            return NULL;     // drop the local statement
        }

        MIRStmt *s = alloc_stmt(mod, MIR_STMT_VAR_DECL);
        snprintf(s->data.var_decl.name, sizeof(s->data.var_decl.name), "%s",
                 node->data.field.name);
        snprintf(s->data.var_decl.wgslType, sizeof(s->data.var_decl.wgslType), "%s",
                 msl_map_type(node->data.field.type.name));
        s->data.var_decl.is_array = node->data.field.type.is_array;
        s->data.var_decl.array_size = node->data.field.type.array_size;
        s->data.var_decl.init = lower_expr(mod, node->first_child);
        // Record the new binding so later identifier references can be
        // typed. Done AFTER lowering the init expression so a shadowing
        // redeclaration can't accidentally self-resolve.
        symtab_put(node->data.field.name, node->data.field.type.name);
        return s;
    }

    case MSL_NODE_RETURN_STMT: {
        MIRStmt *s = alloc_stmt(mod, MIR_STMT_RETURN);
        s->data.ret.value = lower_expr(mod, node->first_child);
        return s;
    }

    case MSL_NODE_EXPR_STMT: {
        MIRStmt *s = alloc_stmt(mod, MIR_STMT_EXPR);
        s->data.expr.expr = lower_expr(mod, node->first_child);
        return s;
    }

    case MSL_NODE_IF_STMT: {
        MIRStmt *s = alloc_stmt(mod, MIR_STMT_IF);
        MSLNode *cond = node->first_child;
        MSLNode *then_block = cond ? cond->next_sibling : NULL;
        MSLNode *else_block = then_block ? then_block->next_sibling : NULL;

        s->data.if_stmt.cond = lower_expr(mod, cond);

        if (then_block && then_block->kind == MSL_NODE_BLOCK) {
            lower_block(mod, then_block, &s->data.if_stmt.then_body);
        } else if (then_block) {
            MIRStmt *inner = lower_stmt(mod, then_block);
            if (inner) block_append(&s->data.if_stmt.then_body, inner);
        }

        if (else_block && else_block->kind == MSL_NODE_BLOCK) {
            lower_block(mod, else_block, &s->data.if_stmt.else_body);
        } else if (else_block) {
            MIRStmt *inner = lower_stmt(mod, else_block);
            if (inner) block_append(&s->data.if_stmt.else_body, inner);
        }
        return s;
    }

    case MSL_NODE_FOR_STMT: {
        MIRStmt *s = alloc_stmt(mod, MIR_STMT_FOR);
        MSLNode *child = node->first_child;

        // Init
        if (child && (child->kind == MSL_NODE_VAR_DECL || child->kind == MSL_NODE_EXPR_STMT)) {
            s->data.for_stmt.init = lower_stmt(mod, child);
            child = child->next_sibling;
        }

        // Condition
        if (child && child->kind != MSL_NODE_BLOCK) {
            s->data.for_stmt.cond = lower_expr(mod, child);
            child = child->next_sibling;
        }

        // Update
        if (child && child->kind != MSL_NODE_BLOCK) {
            s->data.for_stmt.update = lower_expr(mod, child);
            child = child->next_sibling;
        }

        // Body
        if (child && child->kind == MSL_NODE_BLOCK) {
            lower_block(mod, child, &s->data.for_stmt.body);
        }
        return s;
    }

    case MSL_NODE_WHILE_STMT: {
        MIRStmt *s = alloc_stmt(mod, MIR_STMT_WHILE);
        s->data.while_stmt.cond = lower_expr(mod, node->first_child);
        MSLNode *body = node->first_child ? node->first_child->next_sibling : NULL;
        if (body && body->kind == MSL_NODE_BLOCK) {
            lower_block(mod, body, &s->data.while_stmt.body);
        }
        return s;
    }

    case MSL_NODE_BREAK_STMT:
        return alloc_stmt(mod, MIR_STMT_BREAK);

    case MSL_NODE_CONTINUE_STMT:
        return alloc_stmt(mod, MIR_STMT_CONTINUE);

    case MSL_NODE_DISCARD_STMT:
        return alloc_stmt(mod, MIR_STMT_DISCARD);

    case MSL_NODE_DO_WHILE_STMT: {
        MIRStmt *s = alloc_stmt(mod, MIR_STMT_DO_WHILE);
        // first_child = body (BLOCK), second child = condition expr
        MSLNode *body = node->first_child;
        MSLNode *cond = body ? body->next_sibling : NULL;
        s->data.while_stmt.cond = lower_expr(mod, cond);
        if (body && body->kind == MSL_NODE_BLOCK) {
            lower_block(mod, body, &s->data.while_stmt.body);
        }
        return s;
    }

    case MSL_NODE_SWITCH_STMT: {
        MIRStmt *s = alloc_stmt(mod, MIR_STMT_SWITCH);
        // First child is the switch expression
        s->data.switch_stmt.expr = lower_expr(mod, node->first_child);
        s->data.switch_stmt.case_count = 0;

        // Remaining children are CASE_LABEL nodes
        for (const MSLNode *label = node->first_child ? node->first_child->next_sibling : NULL;
             label && s->data.switch_stmt.case_count < 32;
             label = label->next_sibling) {
            if (label->kind != MSL_NODE_CASE_LABEL) continue;
            int ci = s->data.switch_stmt.case_count++;
            // default: first_child is NULL, lit_int.value == -1
            int is_default = (label->first_child == NULL ||
                              label->data.lit_int.value == -1);
            s->data.switch_stmt.cases[ci].is_default = is_default;
            if (!is_default && label->first_child) {
                s->data.switch_stmt.cases[ci].value = lower_expr(mod, label->first_child);
            }
            // Body: children after the value expression (or all children for default)
            MIRBlock *body = &s->data.switch_stmt.cases[ci].body;
            memset(body, 0, sizeof(*body));
            const MSLNode *start = is_default ? label->first_child :
                                   (label->first_child ? label->first_child->next_sibling : NULL);
            for (const MSLNode *stmt = start; stmt; stmt = stmt->next_sibling) {
                MIRStmt *ms = lower_stmt(mod, stmt);
                if (ms) block_append(body, ms);
            }
        }
        return s;
    }

    default:
        return NULL;
    }
}

// ═════════════════════════════════════════════════════════════════════════════
// ── Public: Lower function bodies ───────────────────────────────────────────
// ═════════════════════════════════════════════════════════════════════════════

int msl_lower_bodies(const MSLNode *program, MIRModule *mod) {
    if (!program || program->kind != MSL_NODE_PROGRAM) return -1;

    // arena already initialized by msl_lower(); init only if not yet
    if (mod->arena.head == NULL) mir_arena_init(&mod->arena);

    for (const MSLNode *child = program->first_child; child; child = child->next_sibling) {
        if (child->kind != MSL_NODE_FUNC_DECL) continue;

        // Match by mslName + parameter signature. Overloaded functions
        // share an mslName; we compare each AST param's WGSL-mapped type
        // against the MIR entry's stored `params[].wgslType` to pick the
        // right overload. `!has_body` additionally protects us from
        // re-lowering the same target if the AST has an exact duplicate.
        const char *ast_name = child->data.func.name;
        int ast_param_count = 0;
        const MSLNode *ast_params[16] = {0};
        for (const MSLNode *p = child->first_child; p; p = p->next_sibling) {
            if (p->kind != MSL_NODE_PARAM_DECL) continue;
            if (ast_param_count < 16) ast_params[ast_param_count] = p;
            ast_param_count++;
        }

        MIRFunction *fn = NULL;
        for (int i = 0; i < mod->func_count; i++) {
            MIRFunction *candidate = &mod->functions[i];
            if (strcmp(candidate->mslName, ast_name) != 0) continue;
            if (candidate->body.has_body) continue;
            // Entry-point params populate buffer/texture bindings instead of
            // `params[]`, so their param_count is 0. We still want to match
            // them by name alone because entry points don't overload.
            if (candidate->param_count == 0 && ast_param_count > 0 &&
                strcmp(candidate->qualifier, "") == 0) {
                // helper with zero MIR params — signature mismatch, skip
                continue;
            }
            if (strcmp(candidate->qualifier, "") != 0) {
                fn = candidate;
                break;
            }
            // Helper function: compare each param's WGSL type.
            if (candidate->param_count != ast_param_count) continue;
            int all_match = 1;
            for (int pi = 0; pi < ast_param_count; pi++) {
                const char *ast_wgsl = msl_map_type(ast_params[pi]->data.field.type.name);
                if (strcmp(candidate->params[pi].wgslType, ast_wgsl) != 0) {
                    all_match = 0;
                    break;
                }
            }
            if (all_match) { fn = candidate; break; }
        }
        if (!fn) continue;

        // Find the function body (BLOCK node after params)
        const MSLNode *body_node = NULL;
        for (const MSLNode *c = child->first_child; c; c = c->next_sibling) {
            if (c->kind == MSL_NODE_BLOCK) {
                body_node = c;
                break;
            }
        }

        if (body_node) {
            // Seed the per-function symbol table with the callable's params
            // so identifier references inside the body carry their MSL type.
            symtab_reset();
            for (const MSLNode *p = child->first_child; p; p = p->next_sibling) {
                if (p->kind != MSL_NODE_PARAM_DECL) continue;
                symtab_put(p->data.field.name, p->data.field.type.name);
            }
            // Stage context for stage-aware diagnostics in builtin rewrites
            // (e.g. quad_* in fragment vs compute).
            mod->current_qualifier = fn->qualifier;
            lower_block(mod, body_node, &fn->body.stmts);
            mod->current_qualifier = NULL;
            fn->body.has_body = 1;

            // Direct recursion check — Metal allows self-calls (since 2.4)
            // but WGSL forbids them entirely. The WGSL validator would
            // emit an opaque "function not yet declared" error; catching
            // it here yields a clear migration hint instead. Mutual
            // recursion still slips through but is rare in shaders.
            if (mir_block_has_self_call(&fn->body.stmts, fn->mslName)) {
                char msg[256];
                snprintf(msg, sizeof(msg),
                         "function '%s' is recursive — WGSL has no "
                         "recursion; rewrite as iteration", fn->mslName);
                mir_push_error(mod, msg);
            }
        }
    }

    return 0;
}
