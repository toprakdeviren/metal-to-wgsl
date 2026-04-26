#pragma once
// msl_ir.h — Metal Intermediate Representation (MIR) Types
// ──────────────────────────────────────────────────────────────────────────────
// Central IR definition for the MSL compiler pipeline.
// Produced by msl_lower.c (AST → MIR), consumed by:
//   - mir_to_wgsl.c  (MIR → WGSL text)
//   - mir_to_json.c  (MIR → pipeline JSON)
//
// Architecture mirrors the Swift compiler's IRModule pattern:
//   MSL Source → Lexer → Parser → AST → MIRModule → WGSL / JSON
// ──────────────────────────────────────────────────────────────────────────────

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

// ── Limits ───────────────────────────────────────────────────────────────────
// Static caps sized for a bundled .metallib-equivalent — i.e. one WGSL
// module containing every entry point from a multi-file MSL project plus
// its transitive helpers and headers. Bumped from single-file defaults
// when the bundle API landed.
#define MIR_MAX_STRUCTS    64
#define MIR_MAX_FIELDS     64
#define MIR_MAX_FUNCTIONS  128
#define MIR_MAX_PARAMS     16
#define MIR_MAX_BINDINGS   64
#define MIR_MAX_TEXTURES   64
#define MIR_MAX_GLOBALS    128
#define MIR_MAX_PP         8
#define MIR_MAX_VL_ATTRS   16
#define MIR_MAX_BUFFER_BINDINGS 8
#define MIR_MAX_TEXTURE_BINDINGS 8
#define MIR_MAX_ARGS       16
#define MIR_MAX_FN_NAME    128   // mangled function-name buffer size
                                  // (used by lower.c for overload mangling
                                  // and template instantiation)

// ═════════════════════════════════════════════════════════════════════════════
// ── MIR Arena — Simple bump allocator for expression/statement nodes ────────
// ═════════════════════════════════════════════════════════════════════════════

#define MIR_ARENA_BLOCK_SIZE (64 * 1024)

typedef struct MIRArenaBlock {
    struct MIRArenaBlock *next;
    size_t used;
    size_t capacity;
    char   data[];
} MIRArenaBlock;

typedef struct {
    MIRArenaBlock *head;
} MIRArena;

static inline void mir_arena_init(MIRArena *a) {
    a->head = NULL;
}

static inline void *mir_arena_alloc(MIRArena *a, size_t size) {
    // Align to 8 bytes
    size = (size + 7) & ~(size_t)7;

    if (!a->head || a->head->used + size > a->head->capacity) {
        size_t cap = MIR_ARENA_BLOCK_SIZE;
        if (size > cap) cap = size;
        MIRArenaBlock *blk = (MIRArenaBlock *)malloc(sizeof(MIRArenaBlock) + cap);
        blk->capacity = cap;
        blk->used = 0;
        blk->next = a->head;
        a->head = blk;
    }

    void *ptr = a->head->data + a->head->used;
    a->head->used += size;
    memset(ptr, 0, size);
    return ptr;
}

static inline void mir_arena_free(MIRArena *a) {
    MIRArenaBlock *blk = a->head;
    while (blk) {
        MIRArenaBlock *next = blk->next;
        free(blk);
        blk = next;
    }
    a->head = NULL;
}

// ═════════════════════════════════════════════════════════════════════════════
// ── MIR Expression Nodes (tree-based) ───────────────────────────────────────
// ═════════════════════════════════════════════════════════════════════════════

typedef enum {
    MIR_EXPR_LITERAL_INT,     // int64 literal
    MIR_EXPR_LITERAL_FLOAT,   // double literal
    MIR_EXPR_LITERAL_BOOL,    // bool literal
    MIR_EXPR_IDENT,           // variable reference
    MIR_EXPR_BINARY,          // a + b, a * b, a = b, etc.
    MIR_EXPR_UNARY,           // -a, !a
    MIR_EXPR_POSTFIX,         // a++, a--
    MIR_EXPR_MEMBER,          // a.fieldName
    MIR_EXPR_SWIZZLE,         // a.xyz (same storage as member)
    MIR_EXPR_INDEX,           // a[i]
    MIR_EXPR_CALL,            // func(args...)
    MIR_EXPR_CONSTRUCT,       // vec4f(1,0,0,1) — type constructor
    MIR_EXPR_BUILTIN_CALL,    // normalize(v) — WGSL builtin
    MIR_EXPR_TEX_SAMPLE,      // textureSample(tex, s, uv)
    MIR_EXPR_TERNARY,         // select(false, true, cond)
    MIR_EXPR_ARRAY_INIT,      // array(elem, elem, ...)
} MIRExprKind;

typedef struct MIRExpr MIRExpr;

struct MIRExpr {
    MIRExprKind kind;
    int precedence;           // Pre-computed precedence level (for parenthesization)
    // MSL type inferred at lowering time — "" when unknown. Only populated
    // for identifiers (looked up in the per-function symbol table) and
    // literals. Used by `rewrite_int_extension` to pick signed vs unsigned
    // helper variants for rotate / add_sat / sub_sat.
    char mslType[16];

    union {
        // MIR_EXPR_LITERAL_INT
        int64_t int_val;

        // MIR_EXPR_LITERAL_FLOAT
        double float_val;

        // MIR_EXPR_LITERAL_BOOL
        int bool_val;

        // MIR_EXPR_IDENT
        struct { char name[128]; } ident;

        // MIR_EXPR_BINARY
        struct {
            char op[4];       // "+", "-", "*", "/", "=", "==", etc.
            int  op_prec;     // operator precedence
            MIRExpr *lhs;
            MIRExpr *rhs;
        } binary;

        // MIR_EXPR_UNARY, MIR_EXPR_POSTFIX
        struct {
            char op[4];       // "-", "!", "~", "++", "--"
            MIRExpr *operand;
        } unary;

        // MIR_EXPR_MEMBER, MIR_EXPR_SWIZZLE
        struct {
            MIRExpr *object;
            char member[64];
        } member;

        // MIR_EXPR_INDEX
        struct {
            MIRExpr *base;
            MIRExpr *index;
        } index;

        // MIR_EXPR_CALL, MIR_EXPR_BUILTIN_CALL, MIR_EXPR_CONSTRUCT
        struct {
            char name[128];   // function/type name (already WGSL-mapped)
            MIRExpr *args[MIR_MAX_ARGS];
            int arg_count;
        } call;

        // MIR_EXPR_TEX_SAMPLE — texture method call
        //   wgsl_fn: "textureSample" | "textureLoad" | "textureStore" | "textureGather"
        struct {
            char wgsl_fn[32];
            MIRExpr *args[MIR_MAX_ARGS]; // [tex, sampler?, uv, ...]
            int arg_count;
        } tex_sample;

        // MIR_EXPR_TERNARY → emitted as select(false_val, true_val, cond)
        struct {
            MIRExpr *cond;
            MIRExpr *then_val;
            MIRExpr *else_val;
        } ternary;

        // MIR_EXPR_ARRAY_INIT
        struct {
            MIRExpr *elems[64];
            int elem_count;
        } array_init;
    } data;
};

// ═════════════════════════════════════════════════════════════════════════════
// ── MIR Statement Nodes ─────────────────────────────────────────────────────
// ═════════════════════════════════════════════════════════════════════════════

typedef enum {
    MIR_STMT_EXPR,            // expression statement (includes assignments)
    MIR_STMT_VAR_DECL,        // var x: Type = init;
    MIR_STMT_RETURN,          // return [expr];
    MIR_STMT_IF,              // if (cond) { ... } [else { ... }]
    MIR_STMT_FOR,             // for (init; cond; update) { ... }
    MIR_STMT_WHILE,           // while (cond) { ... }
    MIR_STMT_DO_WHILE,        // do { ... } while (cond);
    MIR_STMT_SWITCH,           // switch (expr) { cases... }
    MIR_STMT_BREAK,           // break;
    MIR_STMT_CONTINUE,        // continue;
    MIR_STMT_DISCARD,         // discard;
} MIRStmtKind;

typedef struct MIRStmt MIRStmt;

// ── Statement list (linked list) ─────────────────────────────────────────────
typedef struct {
    MIRStmt *first;
    MIRStmt *last;
    int count;
} MIRBlock;

struct MIRStmt {
    MIRStmtKind kind;
    MIRStmt *next;            // linked list within block

    union {
        // MIR_STMT_EXPR
        struct { MIRExpr *expr; } expr;

        // MIR_STMT_VAR_DECL
        struct {
            char name[128];
            char wgslType[64];    // WGSL type name (already mapped)
            int  is_array;
            int  array_size;
            MIRExpr *init;        // NULL if no initializer
        } var_decl;

        // MIR_STMT_RETURN
        struct { MIRExpr *value; } ret; // value can be NULL for void return

        // MIR_STMT_IF
        struct {
            MIRExpr *cond;
            MIRBlock then_body;
            MIRBlock else_body;   // count==0 if no else
        } if_stmt;

        // MIR_STMT_FOR
        struct {
            MIRStmt *init;        // var_decl or expr statement (single)
            MIRExpr *cond;
            MIRExpr *update;
            MIRBlock body;
        } for_stmt;

        // MIR_STMT_WHILE
        struct {
            MIRExpr *cond;
            MIRBlock body;
        } while_stmt;

        // MIR_STMT_SWITCH
        struct {
            MIRExpr *expr;            // switch expression
            struct {
                MIRExpr *value;       // NULL = default case
                int      is_default;
                MIRBlock body;
            } cases[32];
            int case_count;
        } switch_stmt;
    } data;
};

// ── Function body ────────────────────────────────────────────────────────────
typedef struct {
    MIRBlock stmts;            // All statements in the function body
    int      has_body;         // 1 if body was lowered, 0 if metadata-only
} MIRFuncBody;

// ═════════════════════════════════════════════════════════════════════════════
// ── Pipeline metadata types (unchanged) ─────────────────────────────────────
// ═════════════════════════════════════════════════════════════════════════════

// ── Struct field ─────────────────────────────────────────────────────────────
typedef struct {
    char name[128];
    int  location;        // @location(N), -1 if builtin
    char builtin[64];     // "position", "vertex_index", etc. empty = no builtin
    char mslType[64];     // original MSL type name e.g. "float3"
    char wgslType[64];    // mapped WGSL type e.g. "vec3f"
    char interpolate[48]; // WGSL @interpolate(...) args, empty = default
    int  invariant;       // 1 if [[invariant]] — emit @invariant
} MIRField;

// ── Struct ───────────────────────────────────────────────────────────────────
typedef struct {
    char     name[128];
    MIRField fields[MIR_MAX_FIELDS];
    int      field_count;
} MIRStruct;

// ── Buffer binding (per-function) ────────────────────────────────────────────
typedef struct {
    int  index;           // [[buffer(N)]]
    char name[128];       // parameter name
    char type[64];        // type name e.g. "Uniforms"
    char addrSpace[16];   // "constant" | "device" | ""
} MIRBufferBinding;

// ── Texture binding (per-function) ───────────────────────────────────────────
typedef struct {
    int  index;           // [[texture(N)]]
    char name[128];       // parameter name
    char type[64];        // e.g. "texture2d"
} MIRTextureBinding;

// ── Function ─────────────────────────────────────────────────────────────────
typedef struct {
    char name[128];       // Emitted WGSL name. May be mangled (`f_i32_f32`)
                          // if MSL-level overloading required disambiguation.
    char mslName[128];    // Original MSL name before mangling. Stable across
                          // overloads — used for signature lookup at call
                          // sites and for body matching in pass 2.
    char qualifier[16];   // "vertex" | "fragment" | "kernel" | ""
    char returnType[64];  // WGSL return type
    char mslReturnType[64];
    int  usesVertexIndex;
    int  usesInstanceIndex;
    int  earlyFragmentTests;   // [[early_fragment_tests]] → @early_depth_test
    int  hasStageIn;
    char stageInType[64]; // struct name for stage_in param

    MIRBufferBinding  bufferBindings[MIR_MAX_BUFFER_BINDINGS];
    int               bufferCount;
    MIRTextureBinding textureBindings[MIR_MAX_TEXTURE_BINDINGS];
    int               textureCount;

    // Plain parameters (non-shader regular helper functions). For entry
    // points the params go into the shader-resource arrays above; for
    // regular functions they live here and are emitted verbatim.
    struct {
        char name[64];
        char wgslType[64];
        // Pre-lowered default expression for C++-style default args. NULL
        // when the param has no default. Used by call-site expansion in
        // lower_expr() to fill in missing trailing args.
        struct MIRExpr *default_val;
    } params[16];
    int  param_count;

    // Shader-stage builtin parameters — `[[thread_position_in_grid]]`,
    // `[[thread_index_in_simdgroup]]`, etc. Populated at lowering from
    // any MSL param with a recognized builtin attribute, preserving the
    // user's source param name so body references resolve.
    //
    // When the MSL source declares the param as a scalar (`uint`) but the
    // WGSL builtin is `vec3u` (e.g. `workgroup_id`, `global_invocation_id`,
    // `local_invocation_id`), we emit the builtin param under a shadow name
    // and inject an aliasing `let <user_name> = <shadow>.x;` at the top of
    // the function body so the rest of the MSL code still compiles.
    struct {
        char name[64];         // user-chosen MSL param name
        char wgslBuiltin[32];  // e.g. "global_invocation_id", "subgroup_size"
        char wgslType[16];     // "vec3u" | "u32"
        char mslType[16];      // original MSL type — "uint", "uint2", "uint3"
    } builtinParams[8];
    int  builtinParamCount;

    // Compute workgroup size — populated for kernel functions from
    // [[max_total_threads_per_threadgroup(N)]] or [[required_threads_per_threadgroup(N)]]
    // attributes; defaults to {64,1,1} when no attribute is present.
    int workgroup_size[3];

    // String-valued function attributes — [[host_name("X")]],
    // [[user_annotation("...")]], [[function_groups("a","b")]].
    // WGSL has no equivalent; preserved as JSON metadata so the host
    // tooling (pipeline creation, debug labels) can use them.
    // Multi-string payloads are joined with '|'.
    struct {
        char key[64];      // "host_name" | "user_annotation" | "function_groups"
        char value[256];
    } annotations[8];
    int annotation_count;

    // Function body (lowered expressions/statements)
    MIRFuncBody body;
} MIRFunction;

// ── Global binding (group/binding for WebGPU) ────────────────────────────────
typedef struct {
    int  group;
    int  binding;
    char type[16];        // "uniform" | "storage"
    char name[128];
    char dataType[64];
    char visibility[16];  // "vertex" | "fragment" | "compute"
} MIRBinding;

// ── Texture resource ─────────────────────────────────────────────────────────
typedef struct {
    int  group;
    int  binding;
    char name[128];
    char dimension[16];   // "2d" | "3d" | "cube" | "1d" | "2d-array" (JSON metadata)
    char wgslType[48];    // "texture_2d<f32>" | "sampler" | ... (WGSL emission)
    char resType[16];     // "texture" | "sampler" | "storageTexture"
    char pixelFormat[24]; // for storage textures: "rgba8unorm" etc.; "" otherwise
    char access[16];      // for storage textures: "read" | "write" | "read_write"; "" otherwise
} MIRTexture;

// ── Module-scope global / constant ───────────────────────────────────────────
//   `constant float k = 1.0;`     → `const k: f32 = 1.0;`
//   `constant float arr[3] = {1,2,3};` → `const arr: array<f32, 3> = array(...)`
//   `constant int  N [[function_constant(0)]];` → `@id(0) override N: i32;`
//                                                  (pipeline-overridable spec constant)
typedef struct {
    char     name[128];
    char     wgslType[64];
    int      is_const;             // 1 = MSL `constant` → WGSL `const`
    int      is_workgroup;         // 1 = MSL `threadgroup` → WGSL `var<workgroup>` (hoisted from kernel local)
    int      is_array;
    int      array_size;
    int      is_function_constant; // 1 = [[function_constant(N)]] → @id(N) override
    int      function_constant_id;
    MIRExpr *init;                 // initializer expression (NULL allowed)
} MIRGlobal;

// ── Post-process pass ────────────────────────────────────────────────────────
typedef struct {
    char fragmentEntry[128];
    char label[32];
    int  index;
} MIRPostProcess;

// ── Vertex layout attribute ──────────────────────────────────────────────────
typedef struct {
    int  shaderLocation;
    int  offset;
    char format[32];      // e.g. "float32x3"
} MIRVertexAttribute;

// ── Pipeline configuration ───────────────────────────────────────────────────
typedef struct {
    char topology[32];    // "triangle-list" etc.
    int  vertexCount;
    int  instanceCount;
    int  useVertexBuffer;
    int  depthStencilEnabled;
    char blendMode[16];   // "none" | "alpha" | ...
    char cullMode[16];    // "none" | "back" | "front"
    float clearColor[4];  // RGBA
} MIRPipeline;

// ── Vertex layout ────────────────────────────────────────────────────────────
typedef struct {
    int              has_layout;
    int              stride;
    MIRVertexAttribute attrs[MIR_MAX_VL_ATTRS];
    int              attr_count;
} MIRVertexLayout;

// ═════════════════════════════════════════════════════════════════════════════
// ── MIRModule — Central IR for the entire Metal shader ──────────────────────
// ═════════════════════════════════════════════════════════════════════════════

typedef struct {
    // ── Declarations ─────────────────────────────────────────────────────────
    MIRStruct    structs[MIR_MAX_STRUCTS];
    int          struct_count;

    MIRFunction  functions[MIR_MAX_FUNCTIONS];
    int          func_count;

    // ── Resources ────────────────────────────────────────────────────────────
    MIRBinding   bindings[MIR_MAX_BINDINGS];
    int          binding_count;

    MIRTexture   textures[MIR_MAX_TEXTURES];
    int          texture_count;

    MIRGlobal    globals[MIR_MAX_GLOBALS];
    int          global_count;

    // Type aliases (MSL `typedef T Name;` → WGSL `alias Name = T;`)
    struct {
        char name[64];
        char wgslType[64];
    } aliases[16];
    int alias_count;

    // Lowering diagnostics — emitted as `// WARNING:` comments at the top
    // of the WGSL output. Used for cases the parser accepts but lowering
    // can't represent (duplicate function names, unsupported features).
    char warnings[16][256];
    int  warning_count;

    // Lowering errors — structured diagnostics surfaced through the public
    // MSLDiagnostic API. The transpile aborts with msl_ok() returning 0
    // when error_count > 0. Use mir_push_error() in lower.c to populate.
    struct {
        char     message[256];
        uint32_t line;
        uint32_t column;
    } errors[8];
    int error_count;

    // Transient lowering state — points to the function whose body is
    // currently being walked. NULL outside body-lowering. Used by
    // builtin rewrites that need stage context (`vertex`/`fragment`/
    // `kernel`) to produce stage-aware diagnostics.
    const char *current_qualifier;

    // Injected WGSL helper functions. Some MSL builtins (mulhi, ...) cannot
    // be expressed as a single inline expression; we emit a synthetic WGSL
    // function and rewrite the call site to invoke it. Deduplicated by
    // `name` — each helper is emitted once no matter how many call sites
    // reference it.
    struct {
        char name[64];
        char wgsl_source[512];
    } helpers[8];
    int helper_count;

    // C++ function templates discovered in pass 1. Each entry points back
    // at the original FUNC_DECL AST node so call-site lowering can clone
    // and monomorphize on demand. Not counted toward `func_count` until a
    // concrete instantiation is materialized.
    struct {
        char name[128];               // MSL function name (e.g. "identity")
        // Multi-param template support (phase 1: count <= 1 always).
        // tp_is_non_type[i] = 0 for `typename T`, 1 for `int N`. When
        // a non-type slot is instantiated, the substituted text is
        // emitted verbatim wherever the param name appears (used for
        // array sizes etc.).
        int  tp_count;
        char tp_names[4][32];         // matches MSL_MAX_TEMPLATE_PARAMS
        int  tp_is_non_type[4];
        const struct MSLNode *decl;   // AST node to clone
    } templates[8];
    int template_count;

    // Parser arena pointer — needed by lower.c to allocate AST node
    // clones during template instantiation. Set by mir.c right before
    // msl_lower_bodies(). Opaque to ir.h consumers.
    struct MSLArena *ast_arena;

    // WGSL extension tracking. Each builtin/helper that depends on a
    // WGSL extension flips the matching flag; the emitter writes out
    // `enable <ext>;` directives for every flag that's set, before any
    // other top-level declaration.
    int uses_subgroups;

    // ── Pipeline state ───────────────────────────────────────────────────────
    char          vertexEntry[128];
    char          fragmentEntry[128];
    char          computeEntry[128];
    int           usesEmbeddedVertices;
    int           isComputeOnly;

    MIRPipeline      pipeline;
    MIRVertexLayout  vertexLayout;

    // ── Post-process ─────────────────────────────────────────────────────────
    MIRPostProcess postProcess[MIR_MAX_PP];
    int            pp_count;

    // ── Memory management ────────────────────────────────────────────────────
    MIRArena arena;  // Arena for MIRExpr/MIRStmt allocations
} MIRModule;

