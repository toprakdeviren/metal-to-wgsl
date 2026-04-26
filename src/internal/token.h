#pragma once
// msl_token.h — Metal Shading Language Token Definitions
// ──────────────────────────────────────────────────────────────────────────────
// Defines token types, keyword IDs, and token/stream structures for the MSL
// lexer.  MSL is C99-based with additional GPU-specific qualifiers, SIMD
// vector/matrix types, and [[ ]] attribute syntax.
// ──────────────────────────────────────────────────────────────────────────────

#include <stddef.h>
#include <stdint.h>

// ── Token Types ──────────────────────────────────────────────────────────────
typedef enum {
    MSL_TOK_UNKNOWN = 0,
    MSL_TOK_IDENTIFIER,         // user-defined names
    MSL_TOK_KEYWORD,            // reserved keyword (see MSLKeyword)
    MSL_TOK_INTEGER_LIT,        // 42, 0xFF, 0b1010
    MSL_TOK_FLOAT_LIT,          // 3.14, 1.0f, 0.5h
    MSL_TOK_STRING_LIT,         // "hello"
    MSL_TOK_CHAR_LIT,           // 'a'
    MSL_TOK_OPERATOR,           // +, -, *, /, %, etc.
    MSL_TOK_PUNCT,              // (, ), {, }, [, ], ;, ,, .
    MSL_TOK_ATTR_OPEN,          // [[
    MSL_TOK_ATTR_CLOSE,         // ]]
    MSL_TOK_PREPROCESSOR,       // #include, #define, #pragma, etc.
    MSL_TOK_COMMENT,            // // or /* */
    MSL_TOK_WHITESPACE,
    MSL_TOK_NEWLINE,
    MSL_TOK_EOF = 255,
} MSLTokenType;

// ── MSL Keywords ─────────────────────────────────────────────────────────────
// Covers C99 keywords + Metal-specific qualifiers/types.
typedef enum {
    MSL_KW_NONE = 0,

    // ── GPU Function Qualifiers ──
    MSL_KW_VERTEX,              // vertex
    MSL_KW_FRAGMENT,            // fragment
    MSL_KW_KERNEL,              // kernel (compute shader)

    // ── Address Space Qualifiers ──
    MSL_KW_DEVICE,              // device
    MSL_KW_CONSTANT,            // constant (uniform)
    MSL_KW_THREAD,              // thread (per-thread private)
    MSL_KW_THREADGROUP,         // threadgroup (shared memory)
    MSL_KW_RAY_DATA,            // ray_data (Metal 2.3+ ray tracing)
    MSL_KW_OBJECT_DATA,         // object_data (Metal 3+ mesh/object functions)

    // ── Scalar Types ──
    MSL_KW_VOID,
    MSL_KW_BOOL,
    MSL_KW_CHAR,
    MSL_KW_SHORT,
    MSL_KW_INT,
    MSL_KW_UINT,
    MSL_KW_UNSIGNED,            // C-style `unsigned int`, `unsigned short`
    MSL_KW_SIGNED,              // C-style `signed char`
    MSL_KW_LONG,
    MSL_KW_ULONG,
    MSL_KW_FLOAT,
    MSL_KW_HALF,
    MSL_KW_SIZE_T,
    MSL_KW_UCHAR,
    MSL_KW_USHORT,

    // ── Vector Types ──
    MSL_KW_BOOL2,   MSL_KW_BOOL3,   MSL_KW_BOOL4,
    MSL_KW_CHAR2,   MSL_KW_CHAR3,   MSL_KW_CHAR4,
    MSL_KW_SHORT2,  MSL_KW_SHORT3,  MSL_KW_SHORT4,
    MSL_KW_INT2,    MSL_KW_INT3,    MSL_KW_INT4,
    MSL_KW_UINT2,   MSL_KW_UINT3,   MSL_KW_UINT4,
    MSL_KW_HALF2,   MSL_KW_HALF3,   MSL_KW_HALF4,
    MSL_KW_FLOAT2,  MSL_KW_FLOAT3,  MSL_KW_FLOAT4,

    // ── Matrix Types ──
    MSL_KW_FLOAT2X2, MSL_KW_FLOAT2X3, MSL_KW_FLOAT2X4,
    MSL_KW_FLOAT3X2, MSL_KW_FLOAT3X3, MSL_KW_FLOAT3X4,
    MSL_KW_FLOAT4X2, MSL_KW_FLOAT4X3, MSL_KW_FLOAT4X4,
    MSL_KW_HALF2X2,  MSL_KW_HALF2X3,  MSL_KW_HALF2X4,
    MSL_KW_HALF3X2,  MSL_KW_HALF3X3,  MSL_KW_HALF3X4,
    MSL_KW_HALF4X2,  MSL_KW_HALF4X3,  MSL_KW_HALF4X4,

    // ── Texture / Sampler Types ──
    MSL_KW_TEXTURE1D,
    MSL_KW_TEXTURE2D,
    MSL_KW_TEXTURE3D,
    MSL_KW_TEXTURECUBE,
    MSL_KW_TEXTURE2D_MS,        // texture2d_ms
    MSL_KW_TEXTURE1D_ARRAY,     // texture1d_array
    MSL_KW_TEXTURE2D_ARRAY,     // texture2d_array
    MSL_KW_TEXTURECUBE_ARRAY,   // texturecube_array
    MSL_KW_DEPTH2D,
    MSL_KW_DEPTH2D_MS,
    MSL_KW_DEPTH2D_ARRAY,       // depth2d_array
    MSL_KW_DEPTHCUBE,
    MSL_KW_DEPTHCUBE_ARRAY,     // depthcube_array (Metal 3+)
    MSL_KW_SAMPLER,

    // ── C Control Flow ──
    MSL_KW_IF,
    MSL_KW_ELSE,
    MSL_KW_FOR,
    MSL_KW_WHILE,
    MSL_KW_DO,
    MSL_KW_SWITCH,
    MSL_KW_CASE,
    MSL_KW_DEFAULT,
    MSL_KW_BREAK,
    MSL_KW_CONTINUE,
    MSL_KW_RETURN,
    MSL_KW_DISCARD_FRAGMENT,    // discard_fragment()

    // ── C Type Qualifiers ──
    MSL_KW_CONST,
    MSL_KW_STATIC,
    MSL_KW_CONSTEXPR,
    MSL_KW_INLINE,
    MSL_KW_VOLATILE,

    // ── C/C++ Declaration ──
    MSL_KW_STRUCT,
    MSL_KW_CLASS,
    MSL_KW_ENUM,
    MSL_KW_TYPEDEF,
    MSL_KW_USING,
    MSL_KW_NAMESPACE,
    MSL_KW_TEMPLATE,
    MSL_KW_TYPENAME,

    // ── Metal Specific ──
    MSL_KW_PACKED,              // packed_float3 etc (parsed as modifier)
    MSL_KW_ATOMIC,              // atomic_int, atomic_uint
    MSL_KW_ATOMIC_INT,
    MSL_KW_ATOMIC_UINT,

    MSL_KW__COUNT,
} MSLKeyword;

// ── Operator Kinds ───────────────────────────────────────────────────────────
typedef enum {
    MSL_OP_NONE = 0,
    MSL_OP_PLUS,        // +
    MSL_OP_MINUS,       // -
    MSL_OP_STAR,        // *
    MSL_OP_SLASH,       // /
    MSL_OP_PERCENT,     // %
    MSL_OP_AMP,         // &
    MSL_OP_PIPE,        // |
    MSL_OP_CARET,       // ^
    MSL_OP_TILDE,       // ~
    MSL_OP_BANG,        // !
    MSL_OP_ASSIGN,      // =
    MSL_OP_LT,          // <
    MSL_OP_GT,          // >
    MSL_OP_DOT,         // .
    MSL_OP_ARROW,       // ->
    MSL_OP_EQ,          // ==
    MSL_OP_NEQ,         // !=
    MSL_OP_LEQ,         // <=
    MSL_OP_GEQ,         // >=
    MSL_OP_AND,         // &&
    MSL_OP_OR,          // ||
    MSL_OP_LSHIFT,      // <<
    MSL_OP_RSHIFT,      // >>
    MSL_OP_PLUS_ASSIGN, // +=
    MSL_OP_MINUS_ASSIGN,// -=
    MSL_OP_STAR_ASSIGN, // *=
    MSL_OP_SLASH_ASSIGN,// /=
    MSL_OP_MOD_ASSIGN,  // %=
    MSL_OP_AND_ASSIGN,  // &=
    MSL_OP_OR_ASSIGN,   // |=
    MSL_OP_XOR_ASSIGN,  // ^=
    MSL_OP_LSHIFT_ASSIGN, // <<=
    MSL_OP_RSHIFT_ASSIGN, // >>=
    MSL_OP_INC,         // ++
    MSL_OP_DEC,         // --
    MSL_OP_QUESTION,    // ?
    MSL_OP_COLON,       // :
    MSL_OP_SCOPE,       // ::
} MSLOpKind;

// ── Token ────────────────────────────────────────────────────────────────────
typedef struct {
    MSLTokenType type;
    uint32_t pos;       // byte offset in source
    uint32_t len;       // byte length
    uint32_t line;      // 1-indexed
    uint32_t col;       // 1-indexed
    MSLKeyword keyword; // MSL_KW_NONE if not a keyword
    MSLOpKind op_kind;  // MSL_OP_NONE if not an operator
} MSLToken;

// ── Token Stream ─────────────────────────────────────────────────────────────
typedef struct {
    MSLToken *tokens;
    size_t count;
    size_t capacity;
} MSLTokenStream;

// ── Source (reusable — same shape as Swift Source) ────────────────────────────
typedef struct {
    const char *data;   // null-terminated source text
    size_t len;         // byte count (excl. \0)
    const char *filename;
} MSLSource;

// ── MSL Token API ────────────────────────────────────────────────────────────
void msl_token_stream_init(MSLTokenStream *ts, size_t initial_cap);
void msl_token_stream_free(MSLTokenStream *ts);
void msl_token_stream_push(MSLTokenStream *ts, MSLToken tok);

const char *msl_token_type_name(MSLTokenType t);
const char *msl_keyword_name(MSLKeyword kw);
const char *msl_token_text(const MSLSource *src, const MSLToken *tok);
