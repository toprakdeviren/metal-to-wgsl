// wasm_api.c — WASM-exported wrapper for metal.h
// ──────────────────────────────────────────────────────────────────────────────
// Thin shim that re-exports the opaque MSLResult API for Emscripten/JS,
// plus a flat-buffer view over the lexer and diagnostics for consumers
// (language servers, migration tools) that can't cross struct ABIs
// directly. Every accessor is a plain int / const char * so the JS
// side never has to mirror our struct layout.
// ──────────────────────────────────────────────────────────────────────────────

#include "metal.h"
#include <stdlib.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT
#endif

// ─────────────────────────────────────────────────────────────────────────────
// ── Result API ──────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

EXPORT MSLResult *msl_compile_wasm(const char *src, int len) {
    (void)len;                                       // src is NUL-terminated;
                                                     // len kept for JS compat
    return msl_transpile(src);
}

EXPORT int         msl_result_ok      (const MSLResult *r) { return msl_ok(r); }
EXPORT const char *msl_result_wgsl    (const MSLResult *r) { return msl_wgsl(r); }
EXPORT int         msl_result_wgsl_len(const MSLResult *r) { return (int)msl_wgsl_len(r); }
EXPORT const char *msl_result_mir     (const MSLResult *r) { return msl_json(r); }
EXPORT int         msl_result_mir_len (const MSLResult *r) { return (int)msl_json_len(r); }
EXPORT const char *msl_result_error   (const MSLResult *r) { return msl_error(r); }
EXPORT void        msl_result_free    (MSLResult *r)       { msl_free(r); }

// ─────────────────────────────────────────────────────────────────────────────
// ── Diagnostics (flat accessors for JS) ─────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Bound-checked accessor for the index-based JS API. Returns NULL when
// out of range so the per-field accessors below collapse to safe
// defaults without each repeating the bounds check.
static const MSLDiagnostic *diag_at(const MSLResult *r, int i) {
    return msl_diagnostic(r, i);                     // already NULL-safe
}

EXPORT int msl_result_diagnostic_count(const MSLResult *r) {
    return msl_diagnostic_count(r);
}

EXPORT int msl_result_diagnostic_severity(const MSLResult *r, int i) {
    const MSLDiagnostic *d = diag_at(r, i);
    return d ? (int)d->severity : 0;
}

EXPORT int msl_result_diagnostic_line(const MSLResult *r, int i) {
    const MSLDiagnostic *d = diag_at(r, i);
    return d ? (int)d->line : 0;
}

EXPORT int msl_result_diagnostic_column(const MSLResult *r, int i) {
    const MSLDiagnostic *d = diag_at(r, i);
    return d ? (int)d->column : 0;
}

EXPORT int msl_result_diagnostic_end_line(const MSLResult *r, int i) {
    const MSLDiagnostic *d = diag_at(r, i);
    return d ? (int)d->end_line : 0;
}

EXPORT int msl_result_diagnostic_end_column(const MSLResult *r, int i) {
    const MSLDiagnostic *d = diag_at(r, i);
    return d ? (int)d->end_column : 0;
}

EXPORT const char *msl_result_diagnostic_message(const MSLResult *r, int i) {
    const MSLDiagnostic *d = diag_at(r, i);
    return d ? d->message : "";
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Lexer (flat-buffer view) ────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
//
// JS-side usage: call msl_lex_wasm(src) to produce an opaque handle,
// then read the count and iterate fields via the per-field accessors.
// `msl_lex_free_wasm` releases the handle. Keeping the MSLLexToken
// struct opaque on the JS side sidesteps struct-layout coupling;
// every accessor is a plain int / enum.

typedef struct {
    MSLLexToken *tokens;
    int          count;
} MSLLexHandle;

EXPORT MSLLexHandle *msl_lex_wasm(const char *src) {
    MSLLexHandle *h = (MSLLexHandle *)calloc(1, sizeof(MSLLexHandle));
    if (!h) return NULL;
    if (msl_lex(src, &h->tokens, &h->count) != 0) {
        free(h);
        return NULL;
    }
    return h;
}

EXPORT MSLLexHandle *msl_semantic_tokens_wasm(const char *src) {
    MSLLexHandle *h = (MSLLexHandle *)calloc(1, sizeof(MSLLexHandle));
    if (!h) return NULL;
    if (msl_semantic_tokens(src, &h->tokens, &h->count) != 0) {
        free(h);
        return NULL;
    }
    return h;
}

EXPORT void msl_lex_free_wasm(MSLLexHandle *h) {
    if (!h) return;
    msl_lex_free(h->tokens);
    free(h);
}

EXPORT int msl_lex_count(const MSLLexHandle *h) {
    return h ? h->count : 0;
}

// Bound-checked accessor — collapses the 5 lex_* per-field getters
// to a one-liner each.
static const MSLLexToken *lex_at(const MSLLexHandle *h, int i) {
    return (h && i >= 0 && i < h->count) ? &h->tokens[i] : NULL;
}

EXPORT int msl_lex_kind(const MSLLexHandle *h, int i) {
    const MSLLexToken *t = lex_at(h, i);
    return t ? (int)t->kind : 0;
}

EXPORT int msl_lex_offset(const MSLLexHandle *h, int i) {
    const MSLLexToken *t = lex_at(h, i);
    return t ? (int)t->offset : 0;
}

EXPORT int msl_lex_length(const MSLLexHandle *h, int i) {
    const MSLLexToken *t = lex_at(h, i);
    return t ? (int)t->length : 0;
}

EXPORT int msl_lex_line(const MSLLexHandle *h, int i) {
    const MSLLexToken *t = lex_at(h, i);
    return t ? (int)t->line : 0;
}

EXPORT int msl_lex_column(const MSLLexHandle *h, int i) {
    const MSLLexToken *t = lex_at(h, i);
    return t ? (int)t->column : 0;
}
