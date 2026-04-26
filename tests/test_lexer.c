// test_msl_lexer.c — Unit tests for MSL Lexer
// ──────────────────────────────────────────────────────────────────────────────
// Build:  cc -o test_msl_lexer test_msl_lexer.c msl_lexer.c -I. && ./test_msl_lexer
// ──────────────────────────────────────────────────────────────────────────────

#include "lexer.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static int pass_count = 0;
static int fail_count = 0;

#define TEST(name) static void name(void)
#define RUN(name)                                                              \
    do {                                                                       \
        printf("  %-50s", #name);                                              \
        name();                                                                \
        printf("✅ PASS\n");                                                   \
        pass_count++;                                                          \
    } while (0)

#define ASSERT_EQ(a, b)                                                        \
    do {                                                                       \
        if ((a) != (b)) {                                                      \
            printf("❌ FAIL: %s:%d: %s != %s (%d != %d)\n", __FILE__,         \
                   __LINE__, #a, #b, (int)(a), (int)(b));                      \
            fail_count++;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

#define ASSERT_STREQ(a, b)                                                     \
    do {                                                                       \
        if (strcmp((a), (b)) != 0) {                                            \
            printf("❌ FAIL: %s:%d: \"%s\" != \"%s\"\n", __FILE__, __LINE__,  \
                   (a), (b));                                                  \
            fail_count++;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

// ── Helper: tokenize string ──
static MSLTokenStream lex(const char *code) {
    MSLSource src = {.data = code, .len = strlen(code), .filename = "<test>"};
    MSLTokenStream ts;
    msl_lexer_tokenize(&src, &ts, 1); // skip whitespace
    return ts;
}

static MSLToken nth(MSLTokenStream *ts, size_t n) {
    assert(n < ts->count);
    return ts->tokens[n];
}

static const char *text(const char *code, MSLToken t) {
    static char buf[256];
    size_t n = t.len < 255 ? t.len : 255;
    memcpy(buf, code + t.pos, n);
    buf[n] = '\0';
    return buf;
}

// ── Tests ────────────────────────────────────────────────────────────────────

TEST(test_empty_input) {
    MSLTokenStream ts = lex("");
    ASSERT_EQ(ts.count, 1); // just EOF
    ASSERT_EQ(ts.tokens[0].type, MSL_TOK_EOF);
    msl_token_stream_free(&ts);
}

TEST(test_simple_identifier) {
    MSLTokenStream ts = lex("hello");
    ASSERT_EQ(ts.count, 2);
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_IDENTIFIER);
    ASSERT_EQ(nth(&ts, 0).len, 5);
    msl_token_stream_free(&ts);
}

TEST(test_gpu_keywords) {
    MSLTokenStream ts = lex("vertex fragment kernel");
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_KEYWORD);
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_VERTEX);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_KEYWORD);
    ASSERT_EQ(nth(&ts, 1).keyword, MSL_KW_FRAGMENT);
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_KEYWORD);
    ASSERT_EQ(nth(&ts, 2).keyword, MSL_KW_KERNEL);
    msl_token_stream_free(&ts);
}

TEST(test_vector_types) {
    MSLTokenStream ts = lex("float float2 float3 float4 half half2 int4");
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_FLOAT);
    ASSERT_EQ(nth(&ts, 1).keyword, MSL_KW_FLOAT2);
    ASSERT_EQ(nth(&ts, 2).keyword, MSL_KW_FLOAT3);
    ASSERT_EQ(nth(&ts, 3).keyword, MSL_KW_FLOAT4);
    ASSERT_EQ(nth(&ts, 4).keyword, MSL_KW_HALF);
    ASSERT_EQ(nth(&ts, 5).keyword, MSL_KW_HALF2);
    ASSERT_EQ(nth(&ts, 6).keyword, MSL_KW_INT4);
    msl_token_stream_free(&ts);
}

TEST(test_matrix_types) {
    MSLTokenStream ts = lex("float4x4 float3x3 half2x2");
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_FLOAT4X4);
    ASSERT_EQ(nth(&ts, 1).keyword, MSL_KW_FLOAT3X3);
    ASSERT_EQ(nth(&ts, 2).keyword, MSL_KW_HALF2X2);
    msl_token_stream_free(&ts);
}

TEST(test_texture_types) {
    MSLTokenStream ts = lex("texture2d sampler depth2d");
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_TEXTURE2D);
    ASSERT_EQ(nth(&ts, 1).keyword, MSL_KW_SAMPLER);
    ASSERT_EQ(nth(&ts, 2).keyword, MSL_KW_DEPTH2D);
    msl_token_stream_free(&ts);
}

TEST(test_address_space) {
    MSLTokenStream ts = lex("device constant thread threadgroup");
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_DEVICE);
    ASSERT_EQ(nth(&ts, 1).keyword, MSL_KW_CONSTANT);
    ASSERT_EQ(nth(&ts, 2).keyword, MSL_KW_THREAD);
    ASSERT_EQ(nth(&ts, 3).keyword, MSL_KW_THREADGROUP);
    msl_token_stream_free(&ts);
}

TEST(test_attribute_brackets) {
    const char *code = "[[position]]";
    MSLTokenStream ts = lex(code);
    // [[ position ]]
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_ATTR_OPEN);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_IDENTIFIER);
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_ATTR_CLOSE);
    msl_token_stream_free(&ts);
}

TEST(test_attribute_with_index) {
    const char *code = "[[buffer(0)]]";
    MSLTokenStream ts = lex(code);
    // [[ buffer ( 0 ) ]]
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_ATTR_OPEN);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_IDENTIFIER); // buffer
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_PUNCT);       // (
    ASSERT_EQ(nth(&ts, 3).type, MSL_TOK_INTEGER_LIT);  // 0
    ASSERT_EQ(nth(&ts, 4).type, MSL_TOK_PUNCT);       // )
    ASSERT_EQ(nth(&ts, 5).type, MSL_TOK_ATTR_CLOSE);
    msl_token_stream_free(&ts);
}

TEST(test_preprocessor) {
    const char *code = "#include <metal_stdlib>\nint x;";
    MSLTokenStream ts = lex(code);
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_PREPROCESSOR);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_KEYWORD); // int
    msl_token_stream_free(&ts);
}

TEST(test_integer_literals) {
    MSLTokenStream ts = lex("42 0xFF 0b1010 0777");
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_INTEGER_LIT);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_INTEGER_LIT); // 0xFF
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_INTEGER_LIT); // 0b1010
    ASSERT_EQ(nth(&ts, 3).type, MSL_TOK_INTEGER_LIT); // 0777
    msl_token_stream_free(&ts);
}

TEST(test_float_literals) {
    MSLTokenStream ts = lex("3.14 1.0f 0.5h 2e10");
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_FLOAT_LIT);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_FLOAT_LIT);
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_FLOAT_LIT);
    ASSERT_EQ(nth(&ts, 3).type, MSL_TOK_FLOAT_LIT);
    msl_token_stream_free(&ts);
}

TEST(test_operators) {
    MSLTokenStream ts = lex("+ - * / = == != < > <= >= && || -> ++ --");
    ASSERT_EQ(nth(&ts, 0).op_kind,  MSL_OP_PLUS);
    ASSERT_EQ(nth(&ts, 1).op_kind,  MSL_OP_MINUS);
    ASSERT_EQ(nth(&ts, 2).op_kind,  MSL_OP_STAR);
    ASSERT_EQ(nth(&ts, 3).op_kind,  MSL_OP_SLASH);
    ASSERT_EQ(nth(&ts, 4).op_kind,  MSL_OP_ASSIGN);
    ASSERT_EQ(nth(&ts, 5).op_kind,  MSL_OP_EQ);
    ASSERT_EQ(nth(&ts, 6).op_kind,  MSL_OP_NEQ);
    ASSERT_EQ(nth(&ts, 7).op_kind,  MSL_OP_LT);
    ASSERT_EQ(nth(&ts, 8).op_kind,  MSL_OP_GT);
    ASSERT_EQ(nth(&ts, 9).op_kind,  MSL_OP_LEQ);
    ASSERT_EQ(nth(&ts, 10).op_kind, MSL_OP_GEQ);
    ASSERT_EQ(nth(&ts, 11).op_kind, MSL_OP_AND);
    ASSERT_EQ(nth(&ts, 12).op_kind, MSL_OP_OR);
    ASSERT_EQ(nth(&ts, 13).op_kind, MSL_OP_ARROW);
    ASSERT_EQ(nth(&ts, 14).op_kind, MSL_OP_INC);
    ASSERT_EQ(nth(&ts, 15).op_kind, MSL_OP_DEC);
    msl_token_stream_free(&ts);
}

TEST(test_scope_operator) {
    MSLTokenStream ts = lex("metal::float4");
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_IDENTIFIER); // metal
    ASSERT_EQ(nth(&ts, 1).op_kind, MSL_OP_SCOPE);     // ::
    ASSERT_EQ(nth(&ts, 2).keyword, MSL_KW_FLOAT4);
    msl_token_stream_free(&ts);
}

TEST(test_punctuation) {
    MSLTokenStream ts = lex("( ) { } [ ] ; ,");
    for (int i = 0; i < 8; i++) {
        ASSERT_EQ(nth(&ts, i).type, MSL_TOK_PUNCT);
    }
    msl_token_stream_free(&ts);
}

TEST(test_line_comment) {
    const char *code = "int x; // comment\nfloat y;";
    MSLTokenStream ts = lex(code); // skip_ws=1 skips comments
    // int x ; float y ;
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_INT);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_IDENTIFIER); // x
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_PUNCT);       // ;
    ASSERT_EQ(nth(&ts, 3).keyword, MSL_KW_FLOAT);
    msl_token_stream_free(&ts);
}

TEST(test_block_comment) {
    MSLTokenStream ts = lex("/* hello */ int x;");
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_INT);
    msl_token_stream_free(&ts);
}

TEST(test_using_namespace) {
    MSLTokenStream ts = lex("using namespace metal;");
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_USING);
    ASSERT_EQ(nth(&ts, 1).keyword, MSL_KW_NAMESPACE);
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_IDENTIFIER); // metal
    ASSERT_EQ(nth(&ts, 3).type, MSL_TOK_PUNCT);       // ;
    msl_token_stream_free(&ts);
}

TEST(test_control_flow) {
    MSLTokenStream ts = lex("if else for while do switch case default break continue return");
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_IF);
    ASSERT_EQ(nth(&ts, 1).keyword, MSL_KW_ELSE);
    ASSERT_EQ(nth(&ts, 2).keyword, MSL_KW_FOR);
    ASSERT_EQ(nth(&ts, 3).keyword, MSL_KW_WHILE);
    ASSERT_EQ(nth(&ts, 4).keyword, MSL_KW_DO);
    ASSERT_EQ(nth(&ts, 5).keyword, MSL_KW_SWITCH);
    ASSERT_EQ(nth(&ts, 6).keyword, MSL_KW_CASE);
    ASSERT_EQ(nth(&ts, 7).keyword, MSL_KW_DEFAULT);
    ASSERT_EQ(nth(&ts, 8).keyword, MSL_KW_BREAK);
    ASSERT_EQ(nth(&ts, 9).keyword, MSL_KW_CONTINUE);
    ASSERT_EQ(nth(&ts, 10).keyword, MSL_KW_RETURN);
    msl_token_stream_free(&ts);
}

TEST(test_struct_decl) {
    const char *code = "struct VertexOut {\n  float4 position [[position]];\n};";
    MSLTokenStream ts = lex(code);
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_STRUCT);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_IDENTIFIER); // VertexOut
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_PUNCT);       // {
    ASSERT_EQ(nth(&ts, 3).keyword, MSL_KW_FLOAT4);
    ASSERT_EQ(nth(&ts, 4).type, MSL_TOK_IDENTIFIER); // position
    ASSERT_EQ(nth(&ts, 5).type, MSL_TOK_ATTR_OPEN);   // [[
    ASSERT_EQ(nth(&ts, 6).type, MSL_TOK_IDENTIFIER); // position (attr name)
    ASSERT_EQ(nth(&ts, 7).type, MSL_TOK_ATTR_CLOSE);  // ]]
    ASSERT_EQ(nth(&ts, 8).type, MSL_TOK_PUNCT);       // ;
    ASSERT_EQ(nth(&ts, 9).type, MSL_TOK_PUNCT);       // }
    ASSERT_EQ(nth(&ts, 10).type, MSL_TOK_PUNCT);      // ;
    msl_token_stream_free(&ts);
}

TEST(test_vertex_function_signature) {
    const char *code = "vertex float4 vs_main(uint vid [[vertex_id]])";
    MSLTokenStream ts = lex(code);
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_VERTEX);
    ASSERT_EQ(nth(&ts, 1).keyword, MSL_KW_FLOAT4);
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_IDENTIFIER); // vs_main
    ASSERT_EQ(nth(&ts, 3).type, MSL_TOK_PUNCT);       // (
    ASSERT_EQ(nth(&ts, 4).keyword, MSL_KW_UINT);
    ASSERT_EQ(nth(&ts, 5).type, MSL_TOK_IDENTIFIER); // vid
    ASSERT_EQ(nth(&ts, 6).type, MSL_TOK_ATTR_OPEN);
    ASSERT_EQ(nth(&ts, 7).type, MSL_TOK_IDENTIFIER); // vertex_id
    ASSERT_EQ(nth(&ts, 8).type, MSL_TOK_ATTR_CLOSE);
    ASSERT_EQ(nth(&ts, 9).type, MSL_TOK_PUNCT);       // )
    msl_token_stream_free(&ts);
}

TEST(test_fragment_with_stage_in) {
    const char *code = "fragment float4 fs_main(VertexOut in [[stage_in]])";
    MSLTokenStream ts = lex(code);
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_FRAGMENT);
    ASSERT_EQ(nth(&ts, 1).keyword, MSL_KW_FLOAT4);
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_IDENTIFIER); // fs_main
    ASSERT_EQ(nth(&ts, 3).type, MSL_TOK_PUNCT);       // (
    ASSERT_EQ(nth(&ts, 4).type, MSL_TOK_IDENTIFIER); // VertexOut
    ASSERT_EQ(nth(&ts, 5).type, MSL_TOK_IDENTIFIER);  // in (variable name)
    ASSERT_EQ(nth(&ts, 6).type, MSL_TOK_ATTR_OPEN);
    ASSERT_EQ(nth(&ts, 7).type, MSL_TOK_IDENTIFIER); // stage_in
    ASSERT_EQ(nth(&ts, 8).type, MSL_TOK_ATTR_CLOSE);
    ASSERT_EQ(nth(&ts, 9).type, MSL_TOK_PUNCT);       // )
    msl_token_stream_free(&ts);
}

TEST(test_constant_buffer) {
    const char *code = "constant Uniforms &uniforms [[buffer(0)]]";
    MSLTokenStream ts = lex(code);
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_CONSTANT);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_IDENTIFIER); // Uniforms
    ASSERT_EQ(nth(&ts, 2).op_kind, MSL_OP_AMP);       // &
    ASSERT_EQ(nth(&ts, 3).type, MSL_TOK_IDENTIFIER); // uniforms
    ASSERT_EQ(nth(&ts, 4).type, MSL_TOK_ATTR_OPEN);
    ASSERT_EQ(nth(&ts, 5).type, MSL_TOK_IDENTIFIER); // buffer
    ASSERT_EQ(nth(&ts, 6).type, MSL_TOK_PUNCT);       // (
    ASSERT_EQ(nth(&ts, 7).type, MSL_TOK_INTEGER_LIT); // 0
    ASSERT_EQ(nth(&ts, 8).type, MSL_TOK_PUNCT);       // )
    ASSERT_EQ(nth(&ts, 9).type, MSL_TOK_ATTR_CLOSE);
    msl_token_stream_free(&ts);
}

TEST(test_string_literal) {
    MSLTokenStream ts = lex("\"hello world\"");
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_STRING_LIT);
    msl_token_stream_free(&ts);
}

TEST(test_assign_operators) {
    MSLTokenStream ts = lex("+= -= *= /= %= &= |= ^=");
    ASSERT_EQ(nth(&ts, 0).op_kind, MSL_OP_PLUS_ASSIGN);
    ASSERT_EQ(nth(&ts, 1).op_kind, MSL_OP_MINUS_ASSIGN);
    ASSERT_EQ(nth(&ts, 2).op_kind, MSL_OP_STAR_ASSIGN);
    ASSERT_EQ(nth(&ts, 3).op_kind, MSL_OP_SLASH_ASSIGN);
    ASSERT_EQ(nth(&ts, 4).op_kind, MSL_OP_MOD_ASSIGN);
    ASSERT_EQ(nth(&ts, 5).op_kind, MSL_OP_AND_ASSIGN);
    ASSERT_EQ(nth(&ts, 6).op_kind, MSL_OP_OR_ASSIGN);
    ASSERT_EQ(nth(&ts, 7).op_kind, MSL_OP_XOR_ASSIGN);
    msl_token_stream_free(&ts);
}

TEST(test_discard_fragment) {
    MSLTokenStream ts = lex("discard_fragment()");
    ASSERT_EQ(nth(&ts, 0).keyword, MSL_KW_DISCARD_FRAGMENT);
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_PUNCT);
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_PUNCT);
    msl_token_stream_free(&ts);
}

TEST(test_line_numbers) {
    const char *code = "int x;\nfloat y;\nhalf z;";
    MSLTokenStream ts = lex(code);
    ASSERT_EQ(nth(&ts, 0).line, 1); // int
    ASSERT_EQ(nth(&ts, 2).line, 1); // ;
    ASSERT_EQ(nth(&ts, 3).line, 2); // float
    ASSERT_EQ(nth(&ts, 6).line, 3); // half
    msl_token_stream_free(&ts);
}

TEST(test_full_hello_triangle_shader) {
    const char *code =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct VertexOut {\n"
        "    float4 position [[position]];\n"
        "    float4 color;\n"
        "};\n"
        "\n"
        "vertex VertexOut vs_main(uint vid [[vertex_id]]) {\n"
        "    float2 positions[3] = {float2(0, 0.5), float2(-0.5, -0.5), float2(0.5, -0.5)};\n"
        "    float3 colors[3] = {float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1)};\n"
        "    VertexOut out;\n"
        "    out.position = float4(positions[vid], 0, 1);\n"
        "    out.color = float4(colors[vid], 1);\n"
        "    return out;\n"
        "}\n"
        "\n"
        "fragment float4 fs_main(VertexOut in [[stage_in]]) {\n"
        "    return in.color;\n"
        "}\n";

    MSLTokenStream ts = lex(code);
    // Should tokenize without errors
    int found_vertex = 0, found_fragment = 0, found_attr = 0;
    int found_struct = 0, found_return = 0;
    for (size_t i = 0; i < ts.count; i++) {
        if (ts.tokens[i].type == MSL_TOK_KEYWORD) {
            if (ts.tokens[i].keyword == MSL_KW_VERTEX) found_vertex = 1;
            if (ts.tokens[i].keyword == MSL_KW_FRAGMENT) found_fragment = 1;
            if (ts.tokens[i].keyword == MSL_KW_STRUCT) found_struct = 1;
            if (ts.tokens[i].keyword == MSL_KW_RETURN) found_return = 1;
        }
        if (ts.tokens[i].type == MSL_TOK_ATTR_OPEN) found_attr = 1;
    }
    ASSERT_EQ(found_vertex, 1);
    ASSERT_EQ(found_fragment, 1);
    ASSERT_EQ(found_struct, 1);
    ASSERT_EQ(found_return, 1);
    ASSERT_EQ(found_attr, 1);

    // Verify token count is reasonable (should be 100+ tokens)
    // (exact count depends on whitespace filtering but should be substantial)
    assert(ts.count > 80);

    msl_token_stream_free(&ts);
}

// ── Regressions for the post-cleanup lexer ───────────────────────────────────

// `1.f` is a float literal in C99/MSL. Earlier the dot-after-digit rule
// required a digit after the dot, so `1.f` tokenized as `1` `.` `f`.
TEST(test_trailing_dot_float) {
    MSLTokenStream ts = lex("1.f 2. 0.5");
    // 1.f → one float token (consumes the f suffix).
    ASSERT_EQ(nth(&ts, 0).type, MSL_TOK_FLOAT_LIT);
    ASSERT_EQ(nth(&ts, 0).len, 3);
    // 2. → one float token (no suffix).
    ASSERT_EQ(nth(&ts, 1).type, MSL_TOK_FLOAT_LIT);
    ASSERT_EQ(nth(&ts, 1).len, 2);
    // 0.5 → float token, sanity check old behavior is intact.
    ASSERT_EQ(nth(&ts, 2).type, MSL_TOK_FLOAT_LIT);
    ASSERT_EQ(nth(&ts, 2).len, 3);
    msl_token_stream_free(&ts);
}

// Integer suffix grammar: u/U combined with l/L/ll/LL, in either order,
// each at most once. Anything beyond that should NOT be consumed.
TEST(test_integer_suffix_grammar) {
    // Valid combos.
    MSLTokenStream ts = lex("1u 2U 3l 4L 5ll 6LL 7ul 8Lu 9ull 10LLU");
    for (size_t i = 0; i < ts.count - 1; i++) {
        ASSERT_EQ(nth(&ts, i).type, MSL_TOK_INTEGER_LIT);
    }
    msl_token_stream_free(&ts);

    // Over-permissive case: `0x1ULLLL` was previously eaten whole; the
    // lexer now stops after `ULL` and exposes the trailing `L L` as
    // separate identifier tokens.
    MSLTokenStream ts2 = lex("0x1ULLLL");
    ASSERT_EQ(nth(&ts2, 0).type, MSL_TOK_INTEGER_LIT);
    ASSERT_EQ(nth(&ts2, 0).len, 6);  // "0x1ULL"
    ASSERT_EQ(nth(&ts2, 1).type, MSL_TOK_IDENTIFIER);  // trailing "LL"
    msl_token_stream_free(&ts2);
}

// Unterminated literals and comments record a recoverable diagnostic and
// keep producing tokens.
TEST(test_unterminated_diagnostics) {
    MSLSource src = {.data = "\"hello", .len = 6, .filename = "<test>"};
    MSLLexer lex;
    msl_lexer_init(&lex, &src);
    msl_lexer_next(&lex);  // string token
    ASSERT_EQ(lex.diag_count, 1);

    MSLSource src2 = {.data = "/* unfinished", .len = 13, .filename = "<test>"};
    MSLLexer lex2;
    msl_lexer_init(&lex2, &src2);
    msl_lexer_next(&lex2);
    ASSERT_EQ(lex2.diag_count, 1);

    // Char literal with no closing quote.
    MSLSource src3 = {.data = "'a", .len = 2, .filename = "<test>"};
    MSLLexer lex3;
    msl_lexer_init(&lex3, &src3);
    msl_lexer_next(&lex3);
    ASSERT_EQ(lex3.diag_count, 1);

    // A clean source records no diagnostics.
    MSLSource src4 = {.data = "\"ok\" /*ok*/ 'a'", .len = 15, .filename="<test>"};
    MSLLexer lex4;
    msl_lexer_init(&lex4, &src4);
    while (msl_lexer_next(&lex4).type != MSL_TOK_EOF) {}
    ASSERT_EQ(lex4.diag_count, 0);
}

// ── Main ─────────────────────────────────────────────────────────────────────

int main(void) {
    printf("\n🔺 MSL Lexer Tests\n");
    printf("═══════════════════════════════════════════════════════\n\n");

    RUN(test_empty_input);
    RUN(test_simple_identifier);
    RUN(test_gpu_keywords);
    RUN(test_vector_types);
    RUN(test_matrix_types);
    RUN(test_texture_types);
    RUN(test_address_space);
    RUN(test_attribute_brackets);
    RUN(test_attribute_with_index);
    RUN(test_preprocessor);
    RUN(test_integer_literals);
    RUN(test_float_literals);
    RUN(test_operators);
    RUN(test_scope_operator);
    RUN(test_punctuation);
    RUN(test_line_comment);
    RUN(test_block_comment);
    RUN(test_using_namespace);
    RUN(test_control_flow);
    RUN(test_struct_decl);
    RUN(test_vertex_function_signature);
    RUN(test_fragment_with_stage_in);
    RUN(test_constant_buffer);
    RUN(test_string_literal);
    RUN(test_assign_operators);
    RUN(test_discard_fragment);
    RUN(test_line_numbers);
    RUN(test_full_hello_triangle_shader);
    RUN(test_trailing_dot_float);
    RUN(test_integer_suffix_grammar);
    RUN(test_unterminated_diagnostics);

    printf("\n═══════════════════════════════════════════════════════\n");
    printf("Results: %d passed, %d failed, %d total\n\n",
           pass_count, fail_count, pass_count + fail_count);

    return fail_count > 0 ? 1 : 0;
}
