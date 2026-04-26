// test_editor_api.c — Public lexer + diagnostics API (for LSP / editors).
// ──────────────────────────────────────────────────────────────────────────────
// Covers msl_lex / msl_lex_free and msl_diagnostic_count / msl_diagnostic.
// These are the stable entry points the language server, syntax highlighter,
// and migration tools lean on — independent of the transpile pipeline's
// WGSL/JSON output.
// ──────────────────────────────────────────────────────────────────────────────

#include "metal.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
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

#define FAIL(fmt, ...)                                                         \
    do {                                                                       \
        printf("❌ FAIL: %s:%d: " fmt "\n", __FILE__, __LINE__, __VA_ARGS__);  \
        fail_count++;                                                          \
        return;                                                                \
    } while (0)

#define EXPECT_EQ(a, b)                                                        \
    do { if ((a) != (b)) FAIL("%s != %s (%d vs %d)", #a, #b, (int)(a), (int)(b)); } while (0)

static int find_token_kind(const MSLLexToken *t, int n, MSLLexTokenKind k,
                           const char *src, const char *text) {
    size_t tlen = strlen(text);
    for (int i = 0; i < n; i++) {
        if (t[i].kind != k) continue;
        if (t[i].length != tlen) continue;
        if (memcmp(src + t[i].offset, text, tlen) == 0) return i;
    }
    return -1;
}

// ── Lexer API ────────────────────────────────────────────────────────────────

TEST(test_lex_basic_classification) {
    const char *src =
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float4 v = float4(1.0);\n"
        "  v = normalize(v);\n"
        "}\n";
    MSLLexToken *toks = NULL;
    int n = 0;
    EXPECT_EQ(msl_lex(src, &toks, &n), 0);
    if (n <= 0) FAIL("no tokens: %d", n);

    // `kernel` — keyword (function qualifier)
    if (find_token_kind(toks, n, MSL_LEX_KEYWORD, src, "kernel") < 0)
        FAIL("%s", "missing `kernel` keyword token");
    // `void`, `uint`, `float4` — type keywords
    if (find_token_kind(toks, n, MSL_LEX_TYPE, src, "void") < 0)
        FAIL("%s", "missing `void` type token");
    if (find_token_kind(toks, n, MSL_LEX_TYPE, src, "uint") < 0)
        FAIL("%s", "missing `uint` type token");
    if (find_token_kind(toks, n, MSL_LEX_TYPE, src, "float4") < 0)
        FAIL("%s", "missing `float4` type token");
    // `normalize` — builtin func (upgraded from identifier)
    if (find_token_kind(toks, n, MSL_LEX_BUILTIN_FUNC, src, "normalize") < 0)
        FAIL("%s", "expected `normalize` classified as BUILTIN_FUNC");
    // `v`, `gid`, `k`, `thread_position_in_grid` — plain identifiers
    if (find_token_kind(toks, n, MSL_LEX_IDENTIFIER, src, "v") < 0)
        FAIL("%s", "missing `v` identifier");
    // `[[` / `]]` — attribute tokens
    int open = find_token_kind(toks, n, MSL_LEX_ATTRIBUTE, src, "[[");
    int close = find_token_kind(toks, n, MSL_LEX_ATTRIBUTE, src, "]]");
    if (open < 0 || close < 0 || close <= open)
        FAIL("attr brackets missing or out of order: %d / %d", open, close);
    // `1.0` — number
    if (find_token_kind(toks, n, MSL_LEX_NUMBER, src, "1.0") < 0)
        FAIL("%s", "missing `1.0` number token");

    msl_lex_free(toks);
}

TEST(test_lex_positions_are_one_based) {
    const char *src = "float x;";
    MSLLexToken *toks = NULL;
    int n = 0;
    EXPECT_EQ(msl_lex(src, &toks, &n), 0);
    if (n < 3) FAIL("expected at least 3 tokens, got %d", n);

    // `float` at line 1 col 1 offset 0
    EXPECT_EQ(toks[0].line, 1u);
    EXPECT_EQ(toks[0].column, 1u);
    EXPECT_EQ(toks[0].offset, 0u);
    EXPECT_EQ(toks[0].length, 5u);
    EXPECT_EQ(toks[0].kind, MSL_LEX_TYPE);

    // `x` at col 7
    EXPECT_EQ(toks[1].column, 7u);
    EXPECT_EQ(toks[1].kind, MSL_LEX_IDENTIFIER);

    // `;` punct at col 8
    EXPECT_EQ(toks[2].column, 8u);
    EXPECT_EQ(toks[2].kind, MSL_LEX_PUNCT);

    msl_lex_free(toks);
}

TEST(test_lex_preserves_comments_drops_whitespace) {
    const char *src = "// hello\nint a;\n/* block */ int b;\n";
    MSLLexToken *toks = NULL;
    int n = 0;
    EXPECT_EQ(msl_lex(src, &toks, &n), 0);

    int line_comment = find_token_kind(toks, n, MSL_LEX_COMMENT, src, "// hello");
    if (line_comment < 0) FAIL("%s", "line comment token missing");
    int block = find_token_kind(toks, n, MSL_LEX_COMMENT, src, "/* block */");
    if (block < 0) FAIL("%s", "block comment token missing");

    // No whitespace tokens should leak through.
    for (int i = 0; i < n; i++) {
        if (toks[i].kind == MSL_LEX_UNKNOWN) FAIL("unknown token at index %d", i);
    }
    msl_lex_free(toks);
}

TEST(test_semantic_tokens_parser_enriched) {
    // Full parser walk upgrades identifier tokens to their semantic roles:
    // struct name, field, function, parameter, variable. A parameter named
    // `step` must beat the MSL `step(edge, x)` builtin — local declarations
    // shadow the global builtin table.
    const char *src =
        "struct TrainConfig {\n"
        "  uint32_t seq_len;\n"
        "  float beta1;\n"
        "};\n"
        "float compute_lr(float step, float lr) {\n"
        "  TrainConfig cfg;\n"
        "  float result = cfg.beta1 * step + lr;\n"
        "  return result;\n"
        "}\n";

    MSLLexToken *toks = NULL;
    int n = 0;
    EXPECT_EQ(msl_semantic_tokens(src, &toks, &n), 0);

    if (find_token_kind(toks, n, MSL_LEX_STRUCT_NAME, src, "TrainConfig") < 0)
        FAIL("%s", "`TrainConfig` should classify as STRUCT_NAME");
    if (find_token_kind(toks, n, MSL_LEX_FUNCTION_NAME, src, "compute_lr") < 0)
        FAIL("%s", "`compute_lr` should classify as FUNCTION_NAME");
    if (find_token_kind(toks, n, MSL_LEX_FIELD, src, "seq_len") < 0)
        FAIL("%s", "`seq_len` should classify as FIELD (declaration)");
    if (find_token_kind(toks, n, MSL_LEX_FIELD, src, "beta1") < 0)
        FAIL("%s", "`beta1` should classify as FIELD (both decl and use)");
    if (find_token_kind(toks, n, MSL_LEX_PARAMETER, src, "step") < 0)
        FAIL("%s", "local param `step` must shadow the builtin of the same name");
    if (find_token_kind(toks, n, MSL_LEX_PARAMETER, src, "lr") < 0)
        FAIL("%s", "`lr` should classify as PARAMETER");
    if (find_token_kind(toks, n, MSL_LEX_VARIABLE, src, "cfg") < 0)
        FAIL("%s", "`cfg` should classify as VARIABLE");
    if (find_token_kind(toks, n, MSL_LEX_VARIABLE, src, "result") < 0)
        FAIL("%s", "`result` should classify as VARIABLE");

    // Second TrainConfig occurrence (as a type in the function body) still
    // classifies as STRUCT_NAME — not as a plain identifier.
    int first = find_token_kind(toks, n, MSL_LEX_STRUCT_NAME, src, "TrainConfig");
    int hits = 0;
    for (int i = 0; i < n; i++) {
        if (toks[i].kind == MSL_LEX_STRUCT_NAME && toks[i].length == 11 &&
            memcmp(src + toks[i].offset, "TrainConfig", 11) == 0) hits++;
    }
    if (hits < 2) FAIL("expected both TrainConfig usages classified, got %d (first at %d)", hits, first);

    msl_lex_free(toks);
}

TEST(test_semantic_tokens_parse_error_falls_back_to_lexer) {
    // Deliberately broken source. Parser rejects it, but we still want a
    // token stream back so the editor keeps coloring the valid prefix.
    const char *src = "kernel void k( {\n";
    MSLLexToken *toks = NULL;
    int n = 0;
    EXPECT_EQ(msl_semantic_tokens(src, &toks, &n), 0);
    if (n <= 0) FAIL("expected token stream on parse failure, got %d", n);
    if (find_token_kind(toks, n, MSL_LEX_KEYWORD, src, "kernel") < 0)
        FAIL("%s", "lexer fallback should still produce `kernel` keyword token");
    msl_lex_free(toks);
}

TEST(test_lex_stdint_aliases_classified_as_type) {
    // C stdint aliases aren't MSL keywords in the lexer — they tokenize as
    // identifiers — but the editor API must still classify them as types.
    const char *src =
        "struct Cfg {\n"
        "  uint32_t a;\n"
        "  int64_t  b;\n"
        "  size_t   c;\n"   // size_t IS a real keyword
        "  uint8_t  d;\n"
        "};\n";
    MSLLexToken *toks = NULL;
    int n = 0;
    EXPECT_EQ(msl_lex(src, &toks, &n), 0);

    if (find_token_kind(toks, n, MSL_LEX_TYPE, src, "uint32_t") < 0)
        FAIL("%s", "uint32_t should be MSL_LEX_TYPE");
    if (find_token_kind(toks, n, MSL_LEX_TYPE, src, "int64_t") < 0)
        FAIL("%s", "int64_t should be MSL_LEX_TYPE");
    if (find_token_kind(toks, n, MSL_LEX_TYPE, src, "size_t") < 0)
        FAIL("%s", "size_t should be MSL_LEX_TYPE");
    if (find_token_kind(toks, n, MSL_LEX_TYPE, src, "uint8_t") < 0)
        FAIL("%s", "uint8_t should be MSL_LEX_TYPE");

    // Field names stay as plain identifiers.
    if (find_token_kind(toks, n, MSL_LEX_IDENTIFIER, src, "a") < 0)
        FAIL("%s", "field `a` should remain an identifier");

    msl_lex_free(toks);
}

TEST(test_lex_number_literals) {
    const char *src = "int a = 42; float b = 3.14; int c = 0xFF;";
    MSLLexToken *toks = NULL;
    int n = 0;
    EXPECT_EQ(msl_lex(src, &toks, &n), 0);
    if (find_token_kind(toks, n, MSL_LEX_NUMBER, src, "42") < 0)
        FAIL("%s", "missing `42`");
    if (find_token_kind(toks, n, MSL_LEX_NUMBER, src, "3.14") < 0)
        FAIL("%s", "missing `3.14`");
    if (find_token_kind(toks, n, MSL_LEX_NUMBER, src, "0xFF") < 0)
        FAIL("%s", "missing `0xFF`");
    msl_lex_free(toks);
}

TEST(test_lex_null_and_empty) {
    MSLLexToken *toks = NULL;
    int n = -1;
    // NULL source is an error.
    if (msl_lex(NULL, &toks, &n) == 0) FAIL("%s", "expected non-zero on NULL src");

    // Empty source produces zero tokens cleanly.
    EXPECT_EQ(msl_lex("", &toks, &n), 0);
    EXPECT_EQ(n, 0);
    msl_lex_free(toks);
}

// ── Diagnostics API ──────────────────────────────────────────────────────────

TEST(test_diagnostics_empty_on_success) {
    const char *src = "kernel void k() {}\n";
    MSLResult *r = msl_transpile(src);
    EXPECT_EQ(msl_ok(r), 1);
    EXPECT_EQ(msl_diagnostic_count(r), 0);
    if (msl_diagnostic(r, 0) != NULL) FAIL("%s", "expected NULL on empty");
    msl_free(r);
}

TEST(test_diagnostics_parse_error_has_location) {
    // Missing type after `(` triggers "expected type name" at a known spot.
    const char *src = "kernel void k( {\n";
    MSLResult *r = msl_transpile(src);
    EXPECT_EQ(msl_ok(r), 0);
    if (msl_diagnostic_count(r) < 1) FAIL("%s", "expected at least 1 diagnostic");

    const MSLDiagnostic *d = msl_diagnostic(r, 0);
    if (!d) FAIL("%s", "NULL diagnostic");
    EXPECT_EQ(d->severity, MSL_DIAG_ERROR);
    if (d->line != 1) FAIL("line=%d", d->line);
    if (d->column < 1) FAIL("col=%d", d->column);
    if (!d->message || !d->message[0]) FAIL("%s", "empty message");

    // Legacy msl_error() keeps working and includes the same message.
    if (!strstr(msl_error(r), "expected")) FAIL("%s", msl_error(r));

    msl_free(r);
}

TEST(test_diagnostics_out_of_range) {
    MSLResult *r = msl_transpile("kernel void k() {}\n");
    if (msl_diagnostic(r, -1) != NULL) FAIL("%s", "expected NULL for negative index");
    if (msl_diagnostic(r, 99) != NULL) FAIL("%s", "expected NULL for overflow index");
    msl_free(r);
}

int main(void) {
    printf("\n🔺 MSL Editor API Tests\n");
    printf("═══════════════════════════════════════════════════════\n\n");

    RUN(test_lex_basic_classification);
    RUN(test_lex_positions_are_one_based);
    RUN(test_lex_preserves_comments_drops_whitespace);
    RUN(test_lex_stdint_aliases_classified_as_type);
    RUN(test_semantic_tokens_parser_enriched);
    RUN(test_semantic_tokens_parse_error_falls_back_to_lexer);
    RUN(test_lex_number_literals);
    RUN(test_lex_null_and_empty);
    RUN(test_diagnostics_empty_on_success);
    RUN(test_diagnostics_parse_error_has_location);
    RUN(test_diagnostics_out_of_range);

    printf("\n═══════════════════════════════════════════════════════\n");
    printf("Results: %d passed, %d failed, %d total\n\n",
           pass_count, fail_count, pass_count + fail_count);
    return fail_count > 0 ? 1 : 0;
}
