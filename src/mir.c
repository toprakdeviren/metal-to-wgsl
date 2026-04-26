// mir.c — MSL Compiler Orchestrator
//
//   MSL Source → preprocess → lex → parse → AST → MIR → WGSL + JSON
//
// This file owns the public API in include/metal.h plus the private
// editor-side helpers (lexer view, semantic tokens) used by language
// servers and migration tools. The actual transformation passes live
// in src/preprocess/, src/lexer/, src/parser/, src/lower/, src/emit/;
// here we just thread them together.

#include "metal.h"
#include "ir.h"
#include "ast.h"
#include "wgsl_buf.h"
#include "lexer.h"
#include "parser.h"
#include "lower.h"
#include "mir_to_json.h"
#include "mir_to_wgsl.h"
#include "preprocess.h"

#include <stdlib.h>
#include <stdio.h>
#include <string.h>

// ─────────────────────────────────────────────────────────────────────────────
// ── Opaque result ───────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

#define MSL_RESULT_MAX_DIAGS    32
#define MSL_RESULT_ERROR_MAX   256
#define MSL_RESULT_DIAG_MSG_MAX 256
#define MSL_RESULT_PP_ERR_BUF  512

typedef struct {
    MSLDiagnostic view;                          // .message → .msg below
    char          msg[MSL_RESULT_DIAG_MSG_MAX];
} MSLResultDiag;

struct MSLResult {
    char  *wgsl;
    size_t wgsl_len;
    char  *mir_json;
    size_t mir_json_len;
    int    ok;
    char   error[MSL_RESULT_ERROR_MAX];           // legacy: first diag's msg
    int    diag_count;
    MSLResultDiag diags[MSL_RESULT_MAX_DIAGS];
};

// ─────────────────────────────────────────────────────────────────────────────
// ── Diagnostic helpers ──────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static void result_push_diag(MSLResult *r, MSLDiagSeverity sev,
                             uint32_t line, uint32_t col, const char *msg) {
    if (!r || r->diag_count >= MSL_RESULT_MAX_DIAGS) return;
    MSLResultDiag *d = &r->diags[r->diag_count++];
    d->view.severity   = sev;
    d->view.line       = line;
    d->view.column     = col;
    d->view.end_line   = line;
    d->view.end_column = col + 1;
    snprintf(d->msg, sizeof(d->msg), "%s", msg ? msg : "");
    d->view.message = d->msg;
}

static void result_fail(MSLResult *r, const char *msg,
                        uint32_t line, uint32_t col) {
    snprintf(r->error, sizeof(r->error), "%s", msg ? msg : "");
    result_push_diag(r, MSL_DIAG_ERROR, line, col, msg);
}

// Fragile heuristic: scans the raw WGSL output for the first `array<T, N>`
// and uses N as the vertex count when the shader doesn't bind a vertex
// buffer. Misfires on any `array<T, N>` in struct fields or threadgroup
// vars (it picks up the first one). Per-decl array sizes are already
// tracked in MIR; lift this to read from MIR when the heuristic bites.
static void detect_embedded_vertex_count(MIRModule *mir, const char *wgsl) {
    if (mir->pipeline.useVertexBuffer || !wgsl) return;
    const char *am = strstr(wgsl, "array<");
    if (!am) return;
    const char *comma = strchr(am, ',');
    if (!comma) return;
    int cnt = 0;
    if (sscanf(comma + 1, " %d>", &cnt) == 1 && cnt > 0) {
        mir->pipeline.vertexCount = cnt;
    }
}

// Push every parser error as a structured diagnostic + populate the
// legacy `r->error` from the first one.
static void propagate_parser_errors(MSLResult *r, const MSLParser *parser) {
    for (uint32_t i = 0; i < parser->error_count; i++) {
        result_push_diag(r, MSL_DIAG_ERROR,
                         parser->error_line[i], parser->error_col[i],
                         parser->errors[i]);
    }
    snprintf(r->error, sizeof(r->error), "Parse error: %s (line %d)",
             parser->errors[0], parser->error_line[0]);
}

// Same pattern for lower-time errors (rejected builtins, recursion,
// unsupported attrs, etc.).
static void propagate_lower_errors(MSLResult *r, const MIRModule *mir) {
    for (int i = 0; i < mir->error_count; i++) {
        result_push_diag(r, MSL_DIAG_ERROR,
                         mir->errors[i].line, mir->errors[i].column,
                         mir->errors[i].message);
    }
    snprintf(r->error, sizeof(r->error), "%s", mir->errors[0].message);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Public: msl_transpile ───────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

MSLResult *msl_transpile(const char *src) {
    MSLResult *r = (MSLResult *)calloc(1, sizeof(MSLResult));
    if (!r) return r;
    if (!src) {
        result_fail(r, "NULL source", 1, 1);
        return r;
    }

    // All resources start zeroed; the cleanup label uses NULL/flag
    // checks to free only what was actually acquired. Adding a new
    // pipeline stage means: declare its resource here, set the flag
    // on success, and add one line to cleanup — no need to update
    // multiple error-return blocks like the old code did.
    char           *expanded            = NULL;
    int             tokens_init         = 0;
    MSLTokenStream  tokens              = {0};
    int             arena_init_done     = 0;
    MSLArena        arena               = {0};
    MIRModule      *mir                 = NULL;
    int             mir_arena_init_done = 0;
    WGSLBuf         wgsl_buf            = {0};
    WGSLBuf         mir_buf             = {0};

    // 0. Directive expansion: register `#define IDENT VALUE`,
    //    substitute whole-word identifiers (including predefined
    //    `__METAL_VERSION__` etc.), reject `#if`/`#ifdef`/etc.
    //    + function-like macros.
    char pp_err[MSL_RESULT_PP_ERR_BUF];
    expanded = msl_preprocess_directives(src, pp_err, sizeof(pp_err));
    if (!expanded) { result_fail(r, pp_err, 1, 1); goto cleanup; }

    // 1. Tokenize
    MSLSource source = { .data = expanded, .len = strlen(expanded),
                         .filename = "<input>" };
    if (msl_lexer_tokenize(&source, &tokens, 1) != 0) {
        result_fail(r, "Tokenization failed", 1, 1);
        goto cleanup;
    }
    tokens_init = 1;

    // 2. Parse
    msl_arena_init(&arena, 0);                    // cap: legacy hint, ignored
    arena_init_done = 1;
    MSLParser parser;
    msl_parser_init(&parser, &source, &tokens, &arena);
    MSLNode *program = msl_parse_program(&parser);

    if (parser.error_count > 0) {
        propagate_parser_errors(r, &parser);
        goto cleanup;
    }

    // 3. Lower AST → MIR metadata.
    // MIRModule is ~2 MB (arrays of structs/functions/globals).
    // Heap-alloc unconditionally — WASM stack is 512 KB; native cost
    // is one allocation per transpile.
    mir = (MIRModule *)calloc(1, sizeof(MIRModule));
    if (!mir) { result_fail(r, "Out of memory", 1, 1); goto cleanup; }
    if (msl_lower(program, NULL, mir) != 0) {
        result_fail(r, "MIR lowering failed", 1, 1);
        goto cleanup;
    }
    mir_arena_init_done = 1;                      // msl_lower init'd the arena

    // 4. Lower function bodies. Hand the parser arena to body-
    //    lowering so it can clone AST nodes for C++ template
    //    monomorphization. Set after `msl_lower()` because that pass
    //    zeros the entire MIRModule.
    mir->ast_arena = (struct MSLArena *)&arena;
    if (msl_lower_bodies(program, mir) != 0) {
        result_fail(r, "MIR body lowering failed", 1, 1);
        goto cleanup;
    }

    // 4b. Surface lowering errors (rejected builtins like quad_*)
    // as structured diagnostics and abort. Stops here so we don't
    // ship WGSL that references undefined helpers / placeholders.
    if (mir->error_count > 0) {
        propagate_lower_errors(r, mir);
        goto cleanup;
    }

    // 5. Emit WGSL
    if (mir_to_wgsl(mir, &wgsl_buf) != 0) {
        result_fail(r, "WGSL emission failed", 1, 1);
        goto cleanup;
    }

    // 6. Detect embedded vertex count from the emitted WGSL.
    detect_embedded_vertex_count(mir, wgsl_buf.data);

    // 7. Emit JSON
    if (mir_to_json(mir, &mir_buf) != 0) {
        result_fail(r, "JSON emission failed", 1, 1);
        goto cleanup;
    }

    // 8. Populate result. Transfer ownership of the emitted buffers
    //    to the result and null out the locals so the cleanup label
    //    doesn't double-free them.
    r->wgsl         = wgsl_buf.data;  wgsl_buf.data = NULL;
    r->wgsl_len     = wgsl_buf.len;
    r->mir_json     = mir_buf.data;   mir_buf.data  = NULL;
    r->mir_json_len = mir_buf.len;
    r->ok           = 1;

cleanup:
    if (mir_buf.data)  wgsl_buf_free(&mir_buf);
    if (wgsl_buf.data) wgsl_buf_free(&wgsl_buf);
    if (mir) {
        if (mir_arena_init_done) mir_arena_free(&mir->arena);
        free(mir);
    }
    if (arena_init_done) msl_arena_free(&arena);
    if (tokens_init)     msl_token_stream_free(&tokens);
    free(expanded);
    return r;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Public: msl_transpile_file / msl_transpile_bundle ───────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Wrap an `msl_preprocess_*` call in the standard "produce a result,
// transpile if successful, free intermediate" frame. Takes ownership
// of `src` (frees on success and failure).
static MSLResult *transpile_owned_source(char *src, const char *err) {
    if (!src) {
        MSLResult *r = (MSLResult *)calloc(1, sizeof(MSLResult));
        if (r) snprintf(r->error, sizeof(r->error), "%s", err);
        return r;
    }
    MSLResult *r = msl_transpile(src);
    free(src);
    return r;
}

MSLResult *msl_transpile_file(const char *root_path) {
    char err[MSL_RESULT_PP_ERR_BUF];
    return transpile_owned_source(
        msl_preprocess_file(root_path, err, sizeof(err)), err);
}

MSLResult *msl_transpile_bundle(const char **root_paths, int count) {
    char err[MSL_RESULT_PP_ERR_BUF];
    return transpile_owned_source(
        msl_preprocess_files(root_paths, count, err, sizeof(err)), err);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Public: result accessors ────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

int         msl_ok       (const MSLResult *r) { return r ? r->ok : 0; }
size_t      msl_wgsl_len (const MSLResult *r) { return r ? r->wgsl_len : 0; }
size_t      msl_json_len (const MSLResult *r) { return r ? r->mir_json_len : 0; }
const char *msl_wgsl     (const MSLResult *r) { return (r && r->wgsl)     ? r->wgsl     : ""; }
const char *msl_json     (const MSLResult *r) { return (r && r->mir_json) ? r->mir_json : ""; }
const char *msl_error    (const MSLResult *r) { return r ? r->error : ""; }

void msl_free(MSLResult *r) {
    if (!r) return;
    free(r->wgsl);
    free(r->mir_json);
    free(r);
}

int msl_diagnostic_count(const MSLResult *r) {
    return r ? r->diag_count : 0;
}

const MSLDiagnostic *msl_diagnostic(const MSLResult *r, int index) {
    if (!r || index < 0 || index >= r->diag_count) return NULL;
    return &r->diags[index].view;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Lexer API (editor view) ─────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// A keyword is a "type" when it matches one of the four type-keyword
// ranges parser/private.h uses internally. Duplicated here instead of
// `#include`-ing that private header so the public lexer API has no
// hidden dependencies.
static int lex_keyword_is_type(MSLKeyword kw) {
    return (kw >= MSL_KW_VOID      && kw <= MSL_KW_USHORT)    ||
           (kw >= MSL_KW_BOOL2     && kw <= MSL_KW_FLOAT4)    ||
           (kw >= MSL_KW_FLOAT2X2  && kw <= MSL_KW_HALF4X4)   ||
           (kw >= MSL_KW_TEXTURE1D && kw <= MSL_KW_SAMPLER)   ||
           kw == MSL_KW_ATOMIC_INT || kw == MSL_KW_ATOMIC_UINT;
}

/* Defined in src/lower/types.c. Re-declared here so mir.c does not
 * have to pull that header in. */
int msl_is_builtin_func(const char *name);

// C stdint and C++ helper aliases aren't reserved words in the MSL
// lexer — they tokenize as plain identifiers — but every shader in
// the wild uses them, and editors expect them coloured as types.
// Keep this list in sync with the aliases msl_map_type() in
// src/lower/types.c already understands so the classifier and the
// lowerer agree on what counts as a type.
static int lex_identifier_is_type_alias(const char *name) {
    static const char *aliases[] = {
        "int8_t",  "int16_t",  "int32_t",  "int64_t",
        "uint8_t", "uint16_t", "uint32_t", "uint64_t",
        "ptrdiff_t", "intptr_t", "uintptr_t", "ssize_t",
        NULL,
    };
    for (int i = 0; aliases[i]; i++) {
        if (strcmp(name, aliases[i]) == 0) return 1;
    }
    return 0;
}

static MSLLexTokenKind lex_classify(const MSLToken *t, const char *src) {
    switch (t->type) {
    case MSL_TOK_IDENTIFIER: {
        // Upgrade identifier to builtin function if the name matches
        // one of the MSL builtins. Same trick for C stdint-style
        // type aliases (int32_t, uint64_t, ...) which aren't MSL
        // keywords but are universally treated as types by humans.
        char buf[64];
        uint32_t n = t->len < sizeof(buf) - 1
                       ? t->len : (uint32_t)sizeof(buf) - 1;
        memcpy(buf, src + t->pos, n);
        buf[n] = '\0';
        if (msl_is_builtin_func(buf))            return MSL_LEX_BUILTIN_FUNC;
        if (lex_identifier_is_type_alias(buf))   return MSL_LEX_TYPE;
        return MSL_LEX_IDENTIFIER;
    }
    case MSL_TOK_KEYWORD:      return lex_keyword_is_type(t->keyword)
                                          ? MSL_LEX_TYPE : MSL_LEX_KEYWORD;
    case MSL_TOK_INTEGER_LIT:
    case MSL_TOK_FLOAT_LIT:    return MSL_LEX_NUMBER;
    case MSL_TOK_STRING_LIT:   return MSL_LEX_STRING;
    case MSL_TOK_CHAR_LIT:     return MSL_LEX_CHAR;
    case MSL_TOK_OPERATOR:     return MSL_LEX_OPERATOR;
    case MSL_TOK_PUNCT:        return MSL_LEX_PUNCT;
    case MSL_TOK_ATTR_OPEN:
    case MSL_TOK_ATTR_CLOSE:   return MSL_LEX_ATTRIBUTE;
    case MSL_TOK_PREPROCESSOR: return MSL_LEX_PREPROCESSOR;
    case MSL_TOK_COMMENT:      return MSL_LEX_COMMENT;
    default:                   return MSL_LEX_UNKNOWN;
    }
}

int msl_lex(const char *src, MSLLexToken **out_tokens, int *out_count) {
    if (!src || !out_tokens || !out_count) return 1;
    *out_tokens = NULL;
    *out_count  = 0;

    MSLSource source = { .data = src, .len = strlen(src),
                         .filename = "<input>" };
    MSLTokenStream ts;
    /* skip_ws = 0 keeps comments, whitespace, newlines — we filter
     * the pure whitespace/newline tokens below but keep comments
     * so editors can colour them. */
    if (msl_lexer_tokenize(&source, &ts, 0) != 0) {
        msl_token_stream_free(&ts);
        return 2;
    }

    int cap = (int)ts.count;
    MSLLexToken *arr = (MSLLexToken *)calloc((size_t)cap + 1, sizeof(MSLLexToken));
    if (!arr) {
        msl_token_stream_free(&ts);
        return 3;
    }

    int n = 0;
    for (size_t i = 0; i < ts.count; i++) {
        const MSLToken *t = &ts.tokens[i];
        if (t->type == MSL_TOK_WHITESPACE ||
            t->type == MSL_TOK_NEWLINE    ||
            t->type == MSL_TOK_EOF) continue;
        arr[n].kind   = lex_classify(t, src);
        arr[n].offset = t->pos;
        arr[n].length = t->len;
        arr[n].line   = t->line;
        arr[n].column = t->col;
        n++;
    }

    msl_token_stream_free(&ts);
    *out_tokens = arr;
    *out_count  = n;
    return 0;
}

void msl_lex_free(MSLLexToken *tokens) {
    free(tokens);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Semantic tokens (parser-enriched) ───────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
//
// Walks the AST produced by the full parser and builds a flat
// `name → semantic kind` dictionary. Then we iterate the lex token
// stream and upgrade every IDENTIFIER whose text appears in the
// dictionary. The map is intentionally *unscoped*: a parameter named
// `step` in one function will also colour plain identifiers named
// `step` elsewhere as parameters. Real scope tracking is a lot more
// code for marginal UX win in a shader-sized file, where names are
// almost never overloaded between a struct field and a local variable.
//
// Precedence is first-wins by walk order:
//   1. Struct declarations    → MSL_LEX_STRUCT_NAME
//   2. Function declarations  → MSL_LEX_FUNCTION_NAME
//   3. Parameters             → MSL_LEX_PARAMETER
//   4. Fields                 → MSL_LEX_FIELD
//   5. Local variables        → MSL_LEX_VARIABLE
//
// A later MEMBER_EXPR (`foo.bar`) also registers `bar` as a field —
// so field references get coloured even if they weren't declared
// in the same translation unit.

#define SEM_MAP_CAP        512
#define SEM_NAME_MAX       128

typedef struct {
    char            name[SEM_NAME_MAX];
    MSLLexTokenKind kind;
} SemEntry;

typedef struct {
    SemEntry entries[SEM_MAP_CAP];
    int      count;
} SemMap;

static void sem_map_put_once(SemMap *m, const char *name, MSLLexTokenKind kind) {
    if (!name || !name[0]) return;
    for (int i = 0; i < m->count; i++) {
        if (strcmp(m->entries[i].name, name) == 0) return;  // first-wins
    }
    if (m->count >= SEM_MAP_CAP) return;
    snprintf(m->entries[m->count].name,
             sizeof(m->entries[m->count].name), "%s", name);
    m->entries[m->count].kind = kind;
    m->count++;
}

static MSLLexTokenKind sem_map_get(const SemMap *m, const char *name) {
    for (int i = 0; i < m->count; i++) {
        if (strcmp(m->entries[i].name, name) == 0) return m->entries[i].kind;
    }
    return MSL_LEX_UNKNOWN;
}

static void sem_walk(const MSLNode *node, SemMap *m) {
    if (!node) return;
    switch (node->kind) {
    case MSL_NODE_STRUCT_DECL:
        sem_map_put_once(m, node->data.strct.name, MSL_LEX_STRUCT_NAME);
        break;
    case MSL_NODE_FUNC_DECL:
        sem_map_put_once(m, node->data.func.name, MSL_LEX_FUNCTION_NAME);
        break;
    case MSL_NODE_PARAM_DECL:
        sem_map_put_once(m, node->data.field.name, MSL_LEX_PARAMETER);
        break;
    case MSL_NODE_FIELD_DECL:
        sem_map_put_once(m, node->data.field.name, MSL_LEX_FIELD);
        break;
    case MSL_NODE_VAR_DECL:
        sem_map_put_once(m, node->data.field.name, MSL_LEX_VARIABLE);
        break;
    case MSL_NODE_MEMBER_EXPR:
        // `obj.field` — colour `field` even if declared in another TU.
        sem_map_put_once(m, node->data.member.member, MSL_LEX_FIELD);
        break;
    default:
        break;
    }
    for (const MSLNode *c = node->first_child; c; c = c->next_sibling) {
        sem_walk(c, m);
    }
}

// Upgrade identifier tokens whose text appears in `map`. Also reclaim
// BUILTIN_FUNC tokens when a local declaration shadows the global
// builtin table — e.g. a parameter named `step` beats the MSL
// `step(edge, x)` built-in inside its own function.
static void apply_sem_map(MSLLexToken *arr, int count, const char *src,
                          const SemMap *map) {
    char buf[SEM_NAME_MAX];
    for (int i = 0; i < count; i++) {
        if (arr[i].kind != MSL_LEX_IDENTIFIER &&
            arr[i].kind != MSL_LEX_BUILTIN_FUNC) continue;
        uint32_t n = arr[i].length < sizeof(buf) - 1
                       ? arr[i].length : (uint32_t)sizeof(buf) - 1;
        memcpy(buf, src + arr[i].offset, n);
        buf[n] = '\0';
        MSLLexTokenKind k = sem_map_get(map, buf);
        if (k != MSL_LEX_UNKNOWN) arr[i].kind = k;
    }
}

int msl_semantic_tokens(const char *src, MSLLexToken **out_tokens, int *out_count) {
    // First produce the raw lexer view — this is the fallback we
    // return if parse fails, so editors never lose highlighting on
    // a syntax error.
    int rc = msl_lex(src, out_tokens, out_count);
    if (rc != 0) return rc;

    MSLSource source = { .data = src, .len = strlen(src),
                         .filename = "<input>" };
    MSLTokenStream ts;
    if (msl_lexer_tokenize(&source, &ts, 1) != 0) {
        msl_token_stream_free(&ts);                // defensive
        return 0;                                  // keep lexer-only tokens
    }

    MSLArena arena;
    msl_arena_init(&arena, 0);                     // cap: legacy hint
    MSLParser parser;
    msl_parser_init(&parser, &source, &ts, &arena);
    MSLNode *program = msl_parse_program(&parser);

    if (parser.error_count == 0 && program) {
        SemMap *map = (SemMap *)calloc(1, sizeof(SemMap));
        if (map) {
            sem_walk(program, map);
            apply_sem_map(*out_tokens, *out_count, src, map);
            free(map);
        }
    }

    msl_arena_free(&arena);
    msl_token_stream_free(&ts);
    return 0;
}
