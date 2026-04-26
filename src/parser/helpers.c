// parser/helpers.c — Arena, tree, type reference, attribute parsing.
//
// Three independent concerns share this file because they're the
// "primitives" parse_program / parse_func_decl / parse_struct_decl all
// lean on:
//   1. Chunked AST/attribute arenas (alloc never invalidates pointers).
//   2. `parse_type` — type references with qualifier eating, the big
//      reject table, and Metal-style template-form rewrites.
//   3. `parse_attributes` — `[[name(arg, ...)]]` lists.

#include "private.h"

// ─────────────────────────────────────────────────────────────────────────────
// ── Arena / Tree ────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
//
// Chunked arena. We never move existing memory, so MSLNode* pointers
// handed out stay valid for the lifetime of the arena. The old flat-
// array implementation realloc'd to grow, which silently invalidated
// every live pointer (including the parent/sibling/first_child links
// already written into earlier nodes). That bug surfaced as a heap-
// use-after-free when parsing the bundled tests/Shaders/ suite.

#define MSL_ARENA_CHUNK_SIZE   1024
#define MSL_ATTR_CHUNK_SIZE     256

static MSLArenaChunk *new_node_chunk(void) {
    MSLArenaChunk *c = (MSLArenaChunk *)calloc(1, sizeof(MSLArenaChunk));
    c->nodes = (MSLNode *)calloc(MSL_ARENA_CHUNK_SIZE, sizeof(MSLNode));
    return c;
}

static MSLAttrChunk *new_attr_chunk(void) {
    MSLAttrChunk *c = (MSLAttrChunk *)calloc(1, sizeof(MSLAttrChunk));
    c->attrs = (MSLAttribute *)calloc(MSL_ATTR_CHUNK_SIZE, sizeof(MSLAttribute));
    return c;
}

// `cap` is a legacy capacity hint — the chunked allocator sizes itself
// from MSL_ARENA_CHUNK_SIZE / MSL_ATTR_CHUNK_SIZE and grows on demand.
// Kept in the API for source-compat with older callers.
void msl_arena_init(MSLArena *a, size_t cap) {
    (void)cap;
    memset(a, 0, sizeof(*a));
    a->node_list = new_node_chunk();
    a->node_head = a->node_list;
    a->attr_list = new_attr_chunk();
    a->attr_head = a->attr_list;
}

void msl_arena_free(MSLArena *a) {
    for (MSLArenaChunk *c = a->node_list; c; ) {
        MSLArenaChunk *next = c->next;
        free(c->nodes);
        free(c);
        c = next;
    }
    for (MSLAttrChunk *c = a->attr_list; c; ) {
        MSLAttrChunk *next = c->next;
        free(c->attrs);
        free(c);
        c = next;
    }
    memset(a, 0, sizeof(*a));
}

MSLNode *msl_arena_alloc(MSLArena *a) {
    if (!a->node_head) {
        a->node_list = new_node_chunk();
        a->node_head = a->node_list;
    }
    if (a->node_head->used >= MSL_ARENA_CHUNK_SIZE) {
        MSLArenaChunk *c = new_node_chunk();
        a->node_head->next = c;
        a->node_head = c;
    }
    MSLNode *n = &a->node_head->nodes[a->node_head->used++];
    memset(n, 0, sizeof(*n));
    return n;
}

MSLAttribute *msl_arena_alloc_attr(MSLArena *a) {
    if (!a->attr_head) {
        a->attr_list = new_attr_chunk();
        a->attr_head = a->attr_list;
    }
    if (a->attr_head->used >= MSL_ATTR_CHUNK_SIZE) {
        MSLAttrChunk *c = new_attr_chunk();
        a->attr_head->next = c;
        a->attr_head = c;
    }
    MSLAttribute *at = &a->attr_head->attrs[a->attr_head->used++];
    memset(at, 0, sizeof(*at));
    return at;
}

void msl_add_child(MSLNode *parent, MSLNode *child) {
    child->parent = parent;
    child->next_sibling = NULL;
    if (!parent->first_child) {
        parent->first_child = child;
        parent->last_child = child;
    } else {
        parent->last_child->next_sibling = child;
        parent->last_child = child;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── parse_type — static reject table ────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// MSL types with no WGSL equivalent. Each entry pairs the type name
// with a migration hint pointing at the WGSL pattern (or framework
// concept) that replaces it. Match is by exact identifier — `tensor<T>`
// and `tensor` both route through the same `tensor` entry because the
// lexer reads the bare name before the `<` opener.
//
// Mirror of the function-qualifier reject table in parser/core.c and
// the param-attribute reject table in lower/lower.c — same pattern,
// each parser layer rejects its own kind of feature.
static const struct {
    const char *name;
    const char *hint;
} unsupported_types[] = {
    // Metal 4 tensor types — dedicated matmul/conv hardware, no
    // viable software emulation in WGSL.
    { "tensor",
      "Metal 4 tensor types have no WGSL equivalent — rewrite as "
      "an explicit compute kernel over a device buffer" },
    { "cooperative_tensor",
      "Metal 4 tensor types have no WGSL equivalent — rewrite as "
      "an explicit compute kernel over a device buffer" },
    // Pull-model interpolation — WGSL only has declaration-level
    // @interpolate(...).
    { "interpolant",
      "interpolant<T> (pull-model interpolation) is not supported "
      "— WGSL only allows declaration-level interpolation modes; "
      "declare the field as `T` with `[[centroid_perspective]]` / "
      "`[[sample_perspective]]` etc. and use `in.field` directly "
      "instead of `in.field.interpolate_at_*()`" },
    // Ray tracing — WGSL has no ray-tracing types or operations.
    { "ray",
      "ray: Metal ray tracing has no WGSL equivalent — use a compute "
      "shader with a custom BVH structure or wait for the WebGPU "
      "ray-tracing extension" },
    { "intersector",
      "intersector<>: Metal ray tracing has no WGSL equivalent — "
      "use a compute shader with a custom BVH structure" },
    { "intersection_query",
      "intersection_query<>: Metal ray tracing has no WGSL "
      "equivalent — use a compute shader with a custom BVH structure" },
    { "intersection_function_table",
      "intersection_function_table<>: WGSL has no function tables; "
      "restructure as branched compute" },
    { "intersection_result",
      "intersection_result: Metal ray tracing has no WGSL equivalent" },
    { "intersection_result_ref",
      "intersection_result_ref: Metal ray tracing has no WGSL equivalent" },
    { "acceleration_structure",
      "acceleration_structure: no WGSL equivalent — build your own "
      "BVH in a device buffer for compute traversal" },
    { "primitive_acceleration_structure",
      "primitive_acceleration_structure: no WGSL equivalent" },
    { "instance_acceleration_structure",
      "instance_acceleration_structure: no WGSL equivalent" },
    { "visible_function_table",
      "visible_function_table<>: WGSL has no function pointers; "
      "restructure as branched dispatch" },
    // Mesh shader pipeline (Metal 3+) — WGSL has no mesh / object
    // function stages.
    { "mesh",
      "mesh<>: no WGSL equivalent — emit geometry from a compute "
      "pass that writes a vertex buffer instead" },
    { "mesh_grid_properties",
      "mesh_grid_properties: no WGSL equivalent (Metal mesh-shader type)" },
    // Imageblock & tile-memory — Metal-specific tile shading model.
    { "imageblock",
      "Metal imageblocks (tile memory) have no WGSL equivalent — "
      "use a storage buffer or storage texture for cross-fragment "
      "communication" },
    // SIMD-group matrix (Metal 2.3+) — no WGSL subgroup matrix
    // primitive yet (proposed extension only).
    { "simdgroup_matrix",
      "simdgroup_matrix has no WGSL equivalent yet — manually "
      "tile the matmul into subgroup-scope reductions" },
    { "simdgroup_half8x8",
      "simdgroup matrix types have no WGSL equivalent" },
    { "simdgroup_bfloat8x8",
      "simdgroup matrix types have no WGSL equivalent" },
    // Metal 4 performance primitives — depend on tensor hardware.
    { "matmul2d",
      "MetalPerformancePrimitives matmul2d has no WGSL equivalent "
      "— write the matmul as an explicit compute kernel" },
    { "convolution2d",
      "MetalPerformancePrimitives convolution2d has no WGSL "
      "equivalent — write the convolution as an explicit compute kernel" },
    { NULL, NULL }
};

static void reject_unsupported_type(MSLParser *p, const char *name) {
    for (int i = 0; unsupported_types[i].name; i++) {
        if (strcmp(name, unsupported_types[i].name) == 0) {
            parse_error(p, unsupported_types[i].hint);
            return;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── parse_type — helpers ────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Eat any ordering of leading qualifiers. MSL permits combinations like
//   `const device T*`, `device const T*`, `constant constexpr T`, etc.
// Address-space keywords are stashed on `ref->addr_space`; the rest
// (cv/storage qualifiers) are silently dropped — WGSL has no equivalents.
static void eat_type_qualifiers(MSLParser *p, MSLTypeRef *ref) {
    for (;;) {
        if (check_kw(p, MSL_KW_CONST)    || check_kw(p, MSL_KW_CONSTEXPR) ||
            check_kw(p, MSL_KW_STATIC)   || check_kw(p, MSL_KW_INLINE)    ||
            check_kw(p, MSL_KW_VOLATILE) || check_kw(p, MSL_KW_PACKED)) {
            advance_tok(p);
            continue;
        }
        MSLToken t = cur(p);
        if (t.type == MSL_TOK_KEYWORD && is_addr_space(t.keyword)) {
            ref->addr_space = t.keyword;
            advance_tok(p);
            continue;
        }
        break;
    }
}

// `unsigned <int-kind>` / `signed <int-kind>` → MSL one-word name
// (`uchar`, `ushort`, `uint`, `ulong` etc.). Bare `unsigned` means
// `unsigned int`. Returns 1 if a sign qualifier was consumed (and
// `ref->name` written), 0 otherwise.
static int parse_sign_qualified_int(MSLParser *p, MSLTypeRef *ref) {
    MSLToken t = cur(p);
    if (t.type != MSL_TOK_KEYWORD ||
        (t.keyword != MSL_KW_UNSIGNED && t.keyword != MSL_KW_SIGNED)) {
        return 0;
    }
    int is_unsigned = (t.keyword == MSL_KW_UNSIGNED);
    advance_tok(p);

    static const struct {
        MSLKeyword  kw;
        const char *signed_name;
        const char *unsigned_name;
    } targets[] = {
        { MSL_KW_CHAR,  "char",  "uchar"  },
        { MSL_KW_SHORT, "short", "ushort" },
        { MSL_KW_INT,   "int",   "uint"   },
        { MSL_KW_LONG,  "long",  "ulong"  },
    };
    const char *name = is_unsigned ? "uint" : "int";    // bare `unsigned`/`signed`
    MSLToken t2 = cur(p);
    if (t2.type == MSL_TOK_KEYWORD) {
        for (size_t i = 0; i < sizeof(targets) / sizeof(targets[0]); i++) {
            if (t2.keyword == targets[i].kw) {
                name = is_unsigned ? targets[i].unsigned_name
                                   : targets[i].signed_name;
                advance_tok(p);
                break;
            }
        }
    }
    snprintf(ref->name, sizeof(ref->name), "%s", name);
    ref->keyword = MSL_KW_NONE;
    return 1;
}

// Pixel-format identifiers in template arg position (e.g. `rgba8unorm`,
// `r32float`, `depth32float`, `bgra8unorm`, `stencil8`). They start
// with one of [r g b a d s] — generic identifiers like `vec4` or
// `mat3x3` start with other letters and so are filtered out, even
// though they contain digits.
static int looks_like_pixel_format(const char *name) {
    if (!name || !name[0]) return 0;
    char c0 = name[0];
    if (c0 != 'r' && c0 != 'g' && c0 != 'b' && c0 != 'a' &&
        c0 != 'd' && c0 != 's') {
        return 0;
    }
    for (size_t i = 1; name[i]; i++) {
        if (name[i] >= '0' && name[i] <= '9') return 1;
    }
    return 0;
}

// Walk a `<arg, arg, ...>` template-arg list and capture what we
// recognize:
//   • First arg's token text → `ref->template_arg`
//   • `access::write|read|read_write` → `ref->access`
//   • Pixel-format identifier → `ref->pixel_format`
//   • Integer literals at depth==1 → `int_args[]` (up to 2)
//
// The lexer glues `>>` into one RSHIFT token; we treat it as a double-
// closing bracket while inside a template arg list (e.g. `<vec<int>>`).
static void parse_template_args_into(MSLParser *p, MSLTypeRef *ref,
                                     int int_args[2], int *int_arg_count) {
    *int_arg_count = 0;
    if (!check_op(p, MSL_OP_LT)) return;
    advance_tok(p);                                  // <

    if (!at_eof(p)) {
        MSLToken t = cur(p);
        tok_text(p, t, ref->template_arg, sizeof(ref->template_arg));
    }

    int depth = 1;
    while (!at_eof(p) && depth > 0) {
        if (check_op(p, MSL_OP_LT)) {
            depth++; advance_tok(p); continue;
        }
        if (check_op(p, MSL_OP_GT)) {
            depth--;
            if (depth == 0) break;
            advance_tok(p); continue;
        }
        if (check_op(p, MSL_OP_RSHIFT)) {
            depth -= 2;
            if (depth <= 0) { advance_tok(p); depth = 0; break; }
            advance_tok(p); continue;
        }
        if (depth == 1 && check_punct(p, ',')) {
            advance_tok(p);
            MSLToken a = cur(p);
            // Integer literal → captured for array<>/vec<>/matrix<> rewrite.
            if (a.type == MSL_TOK_INTEGER_LIT) {
                if (*int_arg_count < 2) {
                    char ibuf[16];
                    tok_text(p, a, ibuf, sizeof(ibuf));
                    int_args[(*int_arg_count)++] = atoi(ibuf);
                }
                advance_tok(p);
                continue;
            }
            // `access::<mode>` → ref->access.
            if (a.type == MSL_TOK_IDENTIFIER) {
                char buf[32];
                tok_text(p, a, buf, sizeof(buf));
                if (strcmp(buf, "access") == 0) {
                    advance_tok(p);
                    if (check_op(p, MSL_OP_SCOPE)) {
                        advance_tok(p);
                        MSLToken a2 = cur(p);
                        if (a2.type == MSL_TOK_IDENTIFIER) {
                            tok_text(p, a2, ref->access, sizeof(ref->access));
                            advance_tok(p);
                        }
                    }
                    continue;
                }
                if (looks_like_pixel_format(buf)) {
                    snprintf(ref->pixel_format, sizeof(ref->pixel_format),
                             "%s", buf);
                    advance_tok(p);
                    continue;
                }
            }
            continue;
        }
        advance_tok(p);
    }
    if (check_op(p, MSL_OP_GT)) advance_tok(p);
}

// Rewrite Metal-style template type aliases into the bare equivalents
// the rest of the pipeline already handles. Pure aliases:
//   array<T, N>       → T[N]      (set is_array + array_size; name=T)
//   vec<T, N>         → T<N>      (e.g. float3)         — N must be 2/3/4
//   matrix<T, C, R>   → T<C>x<R>  (e.g. float4x4)       — C, R in 2..4
static void rewrite_metal_template_alias(MSLTypeRef *ref,
                                         const int *int_args,
                                         int int_arg_count) {
    if (!ref->template_arg[0]) return;

    if (strcmp(ref->name, "array") == 0 && int_arg_count == 1) {
        ref->is_array = 1;
        ref->array_size = int_args[0];
        snprintf(ref->name, sizeof(ref->name), "%s", ref->template_arg);
        ref->template_arg[0] = '\0';
        return;
    }
    if (strcmp(ref->name, "vec") == 0 && int_arg_count == 1 &&
        int_args[0] >= 2 && int_args[0] <= 4) {
        char rewritten[64];
        snprintf(rewritten, sizeof(rewritten), "%s%d",
                 ref->template_arg, int_args[0]);
        snprintf(ref->name, sizeof(ref->name), "%s", rewritten);
        ref->template_arg[0] = '\0';
        return;
    }
    if (strcmp(ref->name, "matrix") == 0 && int_arg_count == 2 &&
        int_args[0] >= 2 && int_args[0] <= 4 &&
        int_args[1] >= 2 && int_args[1] <= 4) {
        char rewritten[64];
        snprintf(rewritten, sizeof(rewritten), "%s%dx%d",
                 ref->template_arg, int_args[0], int_args[1]);
        snprintf(ref->name, sizeof(ref->name), "%s", rewritten);
        ref->template_arg[0] = '\0';
        return;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── parse_type — orchestrator ───────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

MSLTypeRef parse_type(MSLParser *p) {
    MSLTypeRef ref;
    memset(&ref, 0, sizeof(ref));

    eat_type_qualifiers(p, &ref);

    if (parse_sign_qualified_int(p, &ref)) {
        // sign-qualified — name is set; fall through to template / ptr / ref.
    } else {
        MSLToken t = cur(p);
        if (t.type == MSL_TOK_KEYWORD && is_type_keyword(t.keyword)) {
            tok_text(p, t, ref.name, sizeof(ref.name));
            ref.keyword = t.keyword;
            advance_tok(p);
        } else if (t.type == MSL_TOK_IDENTIFIER) {
            tok_text(p, t, ref.name, sizeof(ref.name));
            ref.keyword = MSL_KW_NONE;
            advance_tok(p);
            reject_unsupported_type(p, ref.name);
        } else {
            parse_error(p, "expected type name");
            snprintf(ref.name, sizeof(ref.name), "?");
            return ref;
        }
    }

    // Optional `<...>` arg list — captures template_arg / access /
    // pixel_format / int_args, then we rewrite Metal-style aliases.
    int int_args[2] = {0, 0};
    int int_arg_count = 0;
    parse_template_args_into(p, &ref, int_args, &int_arg_count);
    rewrite_metal_template_alias(&ref, int_args, int_arg_count);

    if (check_op(p, MSL_OP_STAR)) { ref.is_pointer   = 1; advance_tok(p); }
    if (check_op(p, MSL_OP_AMP))  { ref.is_reference = 1; advance_tok(p); }
    return ref;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Attribute parsing ───────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Concatenate a string-literal token into `out` (which already holds
// `*used` bytes). Strips the surrounding quotes from the lexer payload
// and inserts a `|` separator before the second-and-later args. Returns
// 1 on success, 0 if the buffer would overflow (caller stops collecting).
static int append_str_arg(MSLParser *p, MSLToken s,
                          char *out, size_t out_size, size_t *used) {
    size_t inner_len = s.len >= 2 ? s.len - 2 : 0;
    size_t sep = (*used > 0) ? 1 : 0;
    if (*used + sep + inner_len + 1 > out_size) return 0;
    if (sep) out[(*used)++] = '|';
    memcpy(out + *used, p->src->data + s.pos + 1, inner_len);
    *used += inner_len;
    out[*used] = '\0';
    return 1;
}

MSLAttribute *parse_attributes(MSLParser *p) {
    if (!check_type(p, MSL_TOK_ATTR_OPEN)) return NULL;
    advance_tok(p);

    MSLAttribute *head = NULL, *tail = NULL;

    while (!at_eof(p) && !check_type(p, MSL_TOK_ATTR_CLOSE)) {
        MSLAttribute *attr = msl_arena_alloc_attr(p->arena);
        MSLToken name_tok = advance_tok(p);
        tok_text(p, name_tok, attr->name, sizeof(attr->name));

        if (check_punct(p, '(')) {
            advance_tok(p);
            MSLToken arg_tok = cur(p);
            if (arg_tok.type == MSL_TOK_INTEGER_LIT) {
                advance_tok(p);
                attr->has_index = 1;
                char ibuf[32];
                tok_text(p, arg_tok, ibuf, sizeof(ibuf));
                attr->index = atoi(ibuf);
            } else if (arg_tok.type == MSL_TOK_STRING_LIT) {
                // [[host_name("X")]], [[user_annotation("...")]],
                // [[function_groups("a","b",...)]] — collect all
                // string args, joined by `|` so JSON metadata can
                // preserve them.
                attr->has_string = 1;
                attr->str_val[0] = '\0';
                size_t used = 0;
                while (cur(p).type == MSL_TOK_STRING_LIT) {
                    MSLToken s = advance_tok(p);
                    if (!append_str_arg(p, s, attr->str_val,
                                        sizeof(attr->str_val), &used)) break;
                    if (check_punct(p, ',')) advance_tok(p);
                }
            }
            consume_punct(p, ')');
        }

        if (!head) { head = attr; tail = attr; }
        else       { tail->next = attr; tail = attr; }

        if (check_punct(p, ',')) advance_tok(p);
    }

    if (check_type(p, MSL_TOK_ATTR_CLOSE)) advance_tok(p);
    return head;
}
