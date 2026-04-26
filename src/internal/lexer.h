#pragma once
// msl_lexer.h — Metal Shading Language Lexer
// ──────────────────────────────────────────────────────────────────────────────
// Single-pass, deterministic lexer for MSL (C99 + GPU extensions).
//
// Usage:
//   MSLLexer lex;
//   msl_lexer_init(&lex, &src);
//   for (MSLToken t; (t = msl_lexer_next(&lex)).type != MSL_TOK_EOF; ) ...
//
//   // or bulk:
//   MSLTokenStream ts;
//   msl_lexer_tokenize(&src, &ts, /*skip_ws=*/1);
//
// Recoverable lexer errors (unterminated strings / chars / block
// comments) are accumulated on the lexer instance via `diags` /
// `diag_count`. Lexing always continues past the offending token, so
// callers see a complete stream and a separate list of diagnostics.
// ──────────────────────────────────────────────────────────────────────────────

#include "token.h"

#define MSL_LEXER_MAX_DIAGS    16
#define MSL_LEXER_DIAG_MSG_LEN 128

// ── Lexer Diagnostic ─────────────────────────────────────────────────────────
typedef struct {
    char     message[MSL_LEXER_DIAG_MSG_LEN];
    uint32_t line;      // 1-indexed
    uint32_t col;       // 1-indexed
} MSLLexerDiag;

// ── Lexer State ──────────────────────────────────────────────────────────────
typedef struct {
    const MSLSource *src;
    size_t           pos;        // current byte position
    uint32_t         line;       // 1-indexed
    uint32_t         col;        // 1-indexed
    // Recoverable diagnostics accumulated during lexing. Excess errors
    // past MSL_LEXER_MAX_DIAGS are silently dropped.
    MSLLexerDiag     diags[MSL_LEXER_MAX_DIAGS];
    int              diag_count;
} MSLLexer;

// ── API ──────────────────────────────────────────────────────────────────────

/// Initialize lexer from source
void msl_lexer_init(MSLLexer *l, const MSLSource *src);

/// Produce next token (whitespace/comment included; caller can filter)
MSLToken msl_lexer_next(MSLLexer *l);

/// Tokenize entire source into stream
/// @param skip_ws  1 = skip whitespace+newline+comment tokens
/// @return 0 on success, -1 on fatal error
int msl_lexer_tokenize(const MSLSource *src, MSLTokenStream *out, int skip_ws);
