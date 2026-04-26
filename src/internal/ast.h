#pragma once
// msl_ast.h — Metal Shading Language AST Node Definitions
// ──────────────────────────────────────────────────────────────────────────────
// Defines the abstract syntax tree nodes for parsed MSL code.
// Produced by msl_parser.c, consumed by msl_to_wgsl.c.
// ──────────────────────────────────────────────────────────────────────────────

#include "token.h"
#include <stdint.h>

// ── AST Node Kinds ───────────────────────────────────────────────────────────
typedef enum {
    MSL_NODE_PROGRAM,           // top-level: list of declarations
    MSL_NODE_INCLUDE,           // #include <metal_stdlib>
    MSL_NODE_USING_NAMESPACE,   // using namespace metal;
    MSL_NODE_STRUCT_DECL,       // struct VertexOut { ... };
    MSL_NODE_FIELD_DECL,        // float4 position [[position]];
    MSL_NODE_FUNC_DECL,         // vertex/fragment/kernel function
    MSL_NODE_PARAM_DECL,        // function parameter
    MSL_NODE_VAR_DECL,          // local variable declaration
    MSL_NODE_VAR_DECL_LIST,     // wraps multi-var decl: `int a = 1, b = 2;` — children are VAR_DECLs, flattened by lower_block
    MSL_NODE_TYPEDEF_DECL,      // typedef float4 Color;
    MSL_NODE_ENUM_DECL,         // enum class Color : int { Red = 0, Green = 1 }; — children are FIELD_DECLs (name + optional init)
    MSL_NODE_BLOCK,             // { ... }
    MSL_NODE_RETURN_STMT,       // return expr;
    MSL_NODE_IF_STMT,           // if (cond) { ... } else { ... }
    MSL_NODE_FOR_STMT,          // for (init; cond; incr) { ... }
    MSL_NODE_WHILE_STMT,        // while (cond) { ... }
    MSL_NODE_EXPR_STMT,         // expr;
    MSL_NODE_BREAK_STMT,
    MSL_NODE_CONTINUE_STMT,
    MSL_NODE_DISCARD_STMT,      // discard_fragment();
    MSL_NODE_DO_WHILE_STMT,     // do { ... } while (cond);
    MSL_NODE_SWITCH_STMT,       // switch (expr) { case ...: ... }
    MSL_NODE_CASE_LABEL,        // case 0: / default:
    MSL_NODE_BINARY_EXPR,       // a + b, a * b, a = b
    MSL_NODE_UNARY_EXPR,        // -x, !x, ++x
    MSL_NODE_POSTFIX_EXPR,      // x++, x--
    MSL_NODE_CALL_EXPR,         // func(args)
    MSL_NODE_CONSTRUCTOR_EXPR,  // float4(1,0,0,1)
    MSL_NODE_MEMBER_EXPR,       // out.position
    MSL_NODE_INDEX_EXPR,        // buffer[i]
    MSL_NODE_SWIZZLE_EXPR,      // vec.xyz
    MSL_NODE_TERNARY_EXPR,      // cond ? a : b
    MSL_NODE_CAST_EXPR,         // (float)x
    MSL_NODE_IDENTIFIER,        // names
    MSL_NODE_LITERAL_INT,       // 42, 0xFF
    MSL_NODE_LITERAL_FLOAT,     // 3.14f
    MSL_NODE_LITERAL_BOOL,      // true, false (if needed)
    MSL_NODE_ARRAY_INIT,        // {val1, val2, val3}
} MSLNodeKind;

// ── Function Qualifier ───────────────────────────────────────────────────────
typedef enum {
    MSL_QUAL_NONE = 0,
    MSL_QUAL_VERTEX,
    MSL_QUAL_FRAGMENT,
    MSL_QUAL_KERNEL,
} MSLFuncQualifier;

// ── Attribute ────────────────────────────────────────────────────────────────
typedef struct MSLAttribute MSLAttribute;
struct MSLAttribute {
    char name[64];          // e.g. "position", "buffer", "vertex_id", "stage_in"
    int has_index;          // 1 if [[buffer(0)]] style
    int index;              // the integer value
    int has_string;         // 1 if [[host_name("X")]] / [[user_annotation(...)]] style
    char str_val[256];      // raw payload, "|"-joined when multi-string
                            // (e.g. [[function_groups("a","b")]] → "a|b")
    MSLAttribute *next;     // linked list
};

// ── Type Reference ───────────────────────────────────────────────────────────
typedef struct {
    char name[64];          // "float4", "VertexOut", "uint", etc.
    MSLKeyword keyword;     // MSL_KW_FLOAT4, or MSL_KW_NONE for user types
    int is_pointer;         // 1 if `device float*`
    int is_reference;       // 1 if `constant Uniforms&`
    int is_array;           // 1 if type[N]
    int array_size;         // 3 if float2[3] — 0 when array_size_name is set
    char array_size_name[32]; // non-empty when array size is a non-type
                              // template parameter (e.g. `T arr[N]`); the
                              // template instantiator substitutes this with
                              // the concrete integer literal at clone time.
    MSLKeyword addr_space;  // MSL_KW_DEVICE, MSL_KW_CONSTANT, etc.
    // Template argument for textures: texture2d<float>
    char template_arg[32];
    // Storage texture metadata: texture2d<float, access::write, rgba8unorm>
    //   access: "read", "write", "read_write", or empty (defaults to sample)
    //   pixel_format: "rgba8unorm", "r32float", ... — empty unless access is set
    char access[16];
    char pixel_format[32];
} MSLTypeRef;

// ── AST Node ─────────────────────────────────────────────────────────────────
typedef struct MSLNode MSLNode;
struct MSLNode {
    MSLNodeKind kind;

    // Tree structure
    MSLNode *first_child;
    MSLNode *last_child;
    MSLNode *next_sibling;
    MSLNode *parent;

    // Source location
    uint32_t tok_idx;       // first token index
    uint32_t line;
    uint32_t col;

    // Node-specific data
    union {
        // FUNC_DECL
        struct {
            MSLFuncQualifier qualifier;
            MSLTypeRef return_type;
            char name[128];
            uint32_t param_count;
            MSLAttribute *attributes;   // function-level [[...]] attributes
            // C++ template<typename T> support. When `is_template` is set,
            // lower_function() caches the AST instead of emitting the
            // function directly. Each call site with an explicit template
            // arg (`foo<int>(...)`) triggers a monomorphic instantiation
            // where `T` → concrete type. MVP: single-param templates only.
            int  is_template;
            // Multi-parameter template support: each entry is a parameter
            // name (e.g. "T", "N") and `is_non_type[i]` distinguishes a
            // type parameter (`typename T`) from a non-type one (`int N`).
            #define MSL_MAX_TEMPLATE_PARAMS      4
            #define MSL_TEMPLATE_PARAM_NAME_MAX 32
            int  template_param_count;
            char template_params[MSL_MAX_TEMPLATE_PARAMS][MSL_TEMPLATE_PARAM_NAME_MAX];
            int  template_param_is_non_type[MSL_MAX_TEMPLATE_PARAMS];
        } func;

        // STRUCT_DECL
        struct {
            char name[128];
            uint32_t field_count;
        } strct;

        // FIELD_DECL, PARAM_DECL, VAR_DECL
        struct {
            MSLTypeRef type;
            char name[128];
            MSLAttribute *attributes;   // linked list
            // C++ default argument expression on PARAM_DECL (NULL when
            // absent). Captured by the parser, re-lowered by the call-site
            // expansion pass into each caller's argument list.
            struct MSLNode *default_expr;
        } field;

        // BINARY_EXPR
        struct {
            MSLOpKind op;
        } binary;

        // UNARY_EXPR / POSTFIX_EXPR
        struct {
            MSLOpKind op;
        } unary;

        // CALL_EXPR / CONSTRUCTOR_EXPR
        struct {
            char callee[128];
            // Template argument list when the callee was `ident<T, ...>(args)`.
            // Each slot holds raw token text (a type name like "f32" or a
            // non-type literal like "4"). Empty when the call has no
            // template args. Phase 1: count <= 1 always. Used by lowering
            // for static_cast / reinterpret_cast / as_type / const_cast /
            // sizeof rewrites and for monomorphic instantiation lookup.
            int      template_arg_count;
            char     template_args[MSL_MAX_TEMPLATE_PARAMS][64];
            uint32_t arg_count;
        } call;

        // MEMBER_EXPR / SWIZZLE_EXPR
        struct {
            char member[128];
        } member;

        // IDENTIFIER
        struct {
            char name[128];
        } ident;

        // LITERAL_INT
        struct {
            int64_t value;
        } lit_int;

        // LITERAL_FLOAT
        struct {
            double value;
        } lit_float;

        // TYPE_REF
        struct {
            MSLTypeRef ref;
        } type_ref;

        // INCLUDE
        struct {
            char path[256];
        } include;
    } data;
};

// ── AST Arena (chunked bump allocator) ──────────────────────────────────────
//
// Nodes are handed out from a linked list of fixed-size chunks. We never
// realloc or move existing chunks, so pointers returned from
// msl_arena_alloc() stay valid for the arena's lifetime — crucial because
// the AST stores parent/child/sibling links as raw MSLNode* fields. A
// previous flat-array implementation used `realloc` to grow and silently
// invalidated every live pointer when the vector moved.
typedef struct MSLArenaChunk {
    MSLNode *nodes;         // array of MSL_ARENA_CHUNK_SIZE nodes
    size_t   used;          // count of nodes handed out from this chunk
    struct MSLArenaChunk *next;
} MSLArenaChunk;

typedef struct MSLAttrChunk {
    MSLAttribute *attrs;
    size_t        used;
    struct MSLAttrChunk *next;
} MSLAttrChunk;

typedef struct {
    MSLArenaChunk *node_head;   // current (tail) chunk we're writing into
    MSLArenaChunk *node_list;   // head of the chunk list (for free)
    MSLAttrChunk  *attr_head;
    MSLAttrChunk  *attr_list;
} MSLArena;

void msl_arena_init(MSLArena *a, size_t cap);
void msl_arena_free(MSLArena *a);
MSLNode *msl_arena_alloc(MSLArena *a);
MSLAttribute *msl_arena_alloc_attr(MSLArena *a);

// ── Tree helpers ─────────────────────────────────────────────────────────────
void msl_add_child(MSLNode *parent, MSLNode *child);

// ── Debug ────────────────────────────────────────────────────────────────────
const char *msl_node_kind_name(MSLNodeKind k);
void msl_ast_print(const MSLNode *root, int depth);
