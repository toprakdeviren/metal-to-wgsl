/**
 * @file metal.h
 * @brief MSL → WGSL transpiler.  Turns Metal Shading Language source
 *        into WebGPU-ready WGSL plus a JSON pipeline-metadata sidecar.
 * @version 0.1.0
 *
 * "A transpiler is a translator with opinions.  The good ones make
 *  the meaning survive the trip; the great ones tell you when it
 *  can't."
 *
 * DESIGN PRINCIPLES
 *
 *   - One-shot API first (msl_transpile does everything)
 *   - Always returns non-NULL — failure is on the result, not the call
 *   - Owned-output strings (no caller buffers, no length guessing)
 *   - Structured diagnostics with source ranges (not just `errno`)
 *   - Loud rejects over silent fallbacks (MSL features without a
 *     WGSL equivalent surface as diagnostics, never as gibberish)
 *   - No hidden global state (each MSLResult is self-contained)
 *
 * QUICK START
 *
 *   #include <metal.h>
 *
 *   MSLResult *r = msl_transpile(shader_source);
 *   if (msl_ok(r)) {
 *       use(msl_wgsl(r));   // transpiled WGSL
 *       use(msl_json(r));   // pipeline metadata (JSON)
 *   } else {
 *       fprintf(stderr, "%s\n", msl_error(r));
 *   }
 *   msl_free(r);
 *
 * SECTIONS
 *
 *   1.  Transpile             — turn MSL into WGSL + JSON
 *   2.  Result                — inspect the output
 *   3.  Diagnostics           — structured errors with positions
 *   4.  Editor integration    — token stream for syntax highlighters
 */
#ifndef METAL_H
#define METAL_H

#define METAL_VERSION_MAJOR 0
#define METAL_VERSION_MINOR 1
#define METAL_VERSION_PATCH 0
#define METAL_VERSION_STRING "0.1.0"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Opaque result handle. Allocated by `msl_transpile*`,
 *         released with `msl_free`. */
typedef struct MSLResult MSLResult;

/* ┌──────────────────────────────────────────────────────────────────────────┐
 * │  1. TRANSPILE — turn MSL into WGSL + JSON                              │
 * └──────────────────────────────────────────────────────────────────────────┘
 *
 *  Three entry points, all returning a heap-allocated MSLResult that the
 *  caller owns.  The plain `msl_transpile` form takes source text; the
 *  `_file` and `_bundle` forms additionally resolve `#include "..."` against
 *  each source file's directory and dedupe re-included headers by canonical
 *  path.  System headers (`#include <metal_stdlib>`) are dropped silently.
 */

/**
 * @brief Transpile MSL source to WGSL + JSON.
 * @param src  NUL-terminated MSL source.  May be NULL (treated as empty).
 * @return     Non-NULL result.  Use `msl_ok()` to check for failure.
 */
MSLResult *msl_transpile(const char *src);

/**
 * @brief Transpile a single MSL file, resolving `#include` directives.
 * @param root_path  Path to the entry MSL file.  `#include "..."` is
 *                   resolved relative to each including file's directory.
 *                   Re-included headers are deduped by canonical path,
 *                   so include guards are not strictly required.
 * @return           Non-NULL result.  Use `msl_ok()` to check for failure.
 */
MSLResult *msl_transpile_file(const char *root_path);

/**
 * @brief Transpile multiple MSL files as one logical unit.
 *
 * The WGSL analog of a Metal `.metallib`.  All entry points (`vertex`,
 * `fragment`, `kernel`) end up in a single WGSL module; helpers and
 * headers included from more than one root are deduped so each only
 * appears once.  The host then picks an entry point by name at pipeline-
 * creation time.
 *
 * @param root_paths  Array of file paths.
 * @param count       Number of paths.
 * @return            Non-NULL result.  Use `msl_ok()` to check for failure.
 */
MSLResult *msl_transpile_bundle(const char **root_paths, int count);

/* ┌──────────────────────────────────────────────────────────────────────────┐
 * │  2. RESULT — inspect the output                                        │
 * └──────────────────────────────────────────────────────────────────────────┘
 *
 *  The strings returned by these accessors are owned by the MSLResult and
 *  live until `msl_free()` is called.  All accessors handle a NULL result
 *  gracefully — they return empty strings / zero counts instead of crashing.
 */

/**
 * @brief Did the pipeline complete without errors?
 * @param r  Result handle.
 * @return   1 on success, 0 on error (check `msl_error` / diagnostics).
 */
int msl_ok(const MSLResult *r);

/**
 * @brief Transpiled WGSL source.
 * @param r  Result handle.
 * @return   NUL-terminated WGSL text.  Empty string on error.
 */
const char *msl_wgsl(const MSLResult *r);

/**
 * @brief Byte length of the WGSL output (excluding NUL).
 * @param r  Result handle.
 * @return   Length in bytes, or 0 on error.
 */
size_t msl_wgsl_len(const MSLResult *r);

/**
 * @brief Pipeline metadata as JSON: entry points, bindings, vertex
 *        layout, builtin flags, function annotations.
 * @param r  Result handle.
 * @return   NUL-terminated JSON text.  Empty string on error.
 */
const char *msl_json(const MSLResult *r);

/**
 * @brief Byte length of the JSON output (excluding NUL).
 * @param r  Result handle.
 * @return   Length in bytes, or 0 on error.
 */
size_t msl_json_len(const MSLResult *r);

/**
 * @brief First diagnostic message, formatted for human display.
 *
 * Convenience for `if (!msl_ok(r)) fprintf(stderr, "%s\n", msl_error(r));`.
 * For full access to all diagnostics with positions and severities, walk
 * `msl_diagnostic_count` / `msl_diagnostic` (section 3).
 *
 * @param r  Result handle.
 * @return   NUL-terminated diagnostic.  Empty string on success.
 */
const char *msl_error(const MSLResult *r);

/**
 * @brief Free all memory owned by the result.
 * @param r  Result handle.  Safe to call with NULL.
 */
void msl_free(MSLResult *r);

/* ┌──────────────────────────────────────────────────────────────────────────┐
 * │  3. DIAGNOSTICS — structured errors with positions                     │
 * └──────────────────────────────────────────────────────────────────────────┘
 *
 *  The same pipeline `msl_transpile` runs surfaces every parser, lower,
 *  or emit error as an `MSLDiagnostic` with a 1-based line/column range.
 *  Editors can map these directly onto squiggly underlines; CLIs can pretty-
 *  print them.  Messages are owned by the MSLResult.
 */

/** @brief Severity level of a diagnostic.
 *  Values are stable for serialization; do not reorder. */
typedef enum {
    MSL_DIAG_ERROR   = 1,
    MSL_DIAG_WARNING = 2,
    MSL_DIAG_INFO    = 3,
    MSL_DIAG_HINT    = 4,
} MSLDiagSeverity;

/** @brief A single diagnostic.  All offsets are 1-based; the end column is
 *         exclusive (matches LSP semantics). */
typedef struct {
    MSLDiagSeverity severity;
    uint32_t        line;        /**< 1-based start line.            */
    uint32_t        column;      /**< 1-based start column.          */
    uint32_t        end_line;    /**< 1-based end line, inclusive.   */
    uint32_t        end_column;  /**< 1-based end column, exclusive. */
    const char     *message;     /**< Owned by MSLResult.            */
} MSLDiagnostic;

/**
 * @brief Number of diagnostics attached to the result.
 * @param r  Result handle.
 * @return   Diagnostic count, or 0 if `r` is NULL.
 *           On success `msl_ok(r) == 1`, this returns 0.
 *           On failure at least one diagnostic with severity ERROR is present.
 */
int msl_diagnostic_count(const MSLResult *r);

/**
 * @brief Access a diagnostic by index.
 * @param r      Result handle.
 * @param index  0-based index.
 * @return       Pointer owned by the result, or NULL when out of range.
 */
const MSLDiagnostic *msl_diagnostic(const MSLResult *r, int index);

/* ┌──────────────────────────────────────────────────────────────────────────┐
 * │  4. EDITOR INTEGRATION — token stream for syntax highlighters          │
 * └──────────────────────────────────────────────────────────────────────────┘
 *
 *  A stable, editor-friendly view over the lexer.  `msl_lex` runs only the
 *  tokenizer; `msl_semantic_tokens` additionally walks the parse tree and
 *  upgrades identifier tokens with their declarative role (struct name,
 *  function name, parameter, field, local variable).  Both emit comment and
 *  whitespace tokens so clients can round-trip the full stream.
 *
 *  The output array is heap-allocated and owned by the caller; release it
 *  with `msl_lex_free()`.
 */

/** @brief Lexical / semantic kind of a token, ordered roughly by editor
 *  scoping importance.  Values are stable for serialization. */
typedef enum {
    MSL_LEX_UNKNOWN = 0,
    MSL_LEX_IDENTIFIER,     /**< User-defined name, unclassified.       */
    MSL_LEX_KEYWORD,        /**< Control flow, qualifier, storage class.*/
    MSL_LEX_TYPE,           /**< Built-in type (`float4`, `texture2d`). */
    MSL_LEX_BUILTIN_FUNC,   /**< Known MSL builtin function.            */
    MSL_LEX_NUMBER,         /**< Integer or float literal.              */
    MSL_LEX_STRING,         /**< String literal.                        */
    MSL_LEX_CHAR,           /**< Character literal.                     */
    MSL_LEX_OPERATOR,       /**< Arithmetic / logical / bitwise op.     */
    MSL_LEX_PUNCT,          /**< `()` `{}` `,` `;` etc.                 */
    MSL_LEX_ATTRIBUTE,      /**< `[[` or `]]` bracket.                  */
    MSL_LEX_PREPROCESSOR,   /**< `#include`, `#define`, ...             */
    MSL_LEX_COMMENT,        /**< Line or block comment.                 */
    /* — Parser-enriched kinds (`msl_semantic_tokens` only) ─────────── */
    MSL_LEX_STRUCT_NAME,    /**< Name of a struct / class declaration.  */
    MSL_LEX_FUNCTION_NAME,  /**< Name of a user-defined function.       */
    MSL_LEX_FIELD,          /**< Struct field (decl or `obj.field`).    */
    MSL_LEX_PARAMETER,      /**< Function parameter name.               */
    MSL_LEX_VARIABLE,       /**< Local variable in a function body.     */
} MSLLexTokenKind;

/** @brief A single lexer token with byte and line/column position. */
typedef struct {
    MSLLexTokenKind kind;
    uint32_t        offset;   /**< Byte offset into source (0-based). */
    uint32_t        length;   /**< Byte length.                       */
    uint32_t        line;     /**< 1-based line number.               */
    uint32_t        column;   /**< 1-based column number.             */
} MSLLexToken;

/**
 * @brief Lex MSL source into a flat token array.
 *
 * Comments and whitespace are emitted as regular tokens so clients can
 * round-trip the stream.  Free the returned array with `msl_lex_free`.
 *
 * @param src         NUL-terminated source.  NULL is treated as empty.
 * @param out_tokens  Receives the heap-allocated token array.
 * @param out_count   Receives the token count.
 * @return            0 on success, non-zero on allocation failure.
 */
int msl_lex(const char *src, MSLLexToken **out_tokens, int *out_count);

/**
 * @brief Same flat token view as `msl_lex`, with parser-enriched
 *        identifier kinds.
 *
 * Walks a full parse of @p src; identifier tokens are upgraded to
 * `MSL_LEX_STRUCT_NAME`, `MSL_LEX_FUNCTION_NAME`, `MSL_LEX_FIELD`,
 * `MSL_LEX_PARAMETER`, and `MSL_LEX_VARIABLE` based on their declarative
 * role.  When the parse fails the function still returns a valid lexer-only
 * token array — parse errors don't make editor highlighting fall over.
 *
 * Output ownership matches `msl_lex`; free with `msl_lex_free`.
 *
 * @param src         NUL-terminated source.  NULL is treated as empty.
 * @param out_tokens  Receives the heap-allocated token array.
 * @param out_count   Receives the token count.
 * @return            0 on success, non-zero on allocation failure.
 */
int msl_semantic_tokens(const char *src, MSLLexToken **out_tokens, int *out_count);

/**
 * @brief Free an array returned by `msl_lex` / `msl_semantic_tokens`.
 * @param tokens  Array pointer.  Safe to call with NULL.
 */
void msl_lex_free(MSLLexToken *tokens);

#ifdef __cplusplus
}
#endif

#endif /* METAL_H */
