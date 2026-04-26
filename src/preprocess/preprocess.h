// Source-level include resolver for MSL files.
//
// WGSL has no module/import mechanism, so every transpiled shader must be
// self-contained. Real MSL projects split shared structs and utilities into
// header files included with `#include "header.metal"`. This module reads a
// root file from disk and inlines every quoted `#include` by path, producing
// one concatenated source string ready for `msl_transpile()`.
//
// The resolver:
//   - inlines `#include "path"` relative to the including file's directory;
//   - drops `#include <system>` (system headers — metal_stdlib etc.);
//   - dedupes by canonical path so each file is included at most once
//     (header guards aren't required, though they still work);
//   - caps recursion depth to catch cycles.
#ifndef METAL_PREPROCESS_H
#define METAL_PREPROCESS_H

#include <stddef.h>

// Read `root_path`, resolve `#include "..."` directives, and return a freshly
// malloc'd NUL-terminated concatenated source. Caller owns the buffer.
// On error, returns NULL and writes a diagnostic to `err_buf` (size `err_len`).
char *msl_preprocess_file(const char *root_path, char *err_buf, size_t err_len);

// Process multiple root files into one concatenated source, sharing the
// include-dedup set across roots. A header that is transitively included
// from root #1 will be skipped when root #2 tries to include it again —
// this matches the Metal `.metallib` model where the linker deduplicates
// shared headers across translation units.
char *msl_preprocess_files(const char **root_paths, int count,
                           char *err_buf, size_t err_len);

// Expand simple `#define IDENT VALUE` substitutions and predefined
// macros (`__METAL_VERSION__`, `__METAL__`, `TARGET_OS_*`) in `src`.
// No support for function-like macros, conditional directives
// (`#if`/`#ifdef`/etc.), or recursive expansion — those are rejected
// with a fatal diagnostic written to `err_buf`. Identifiers are
// matched whole-word outside of string literals.
//
// Returns a fresh malloc'd NUL-terminated buffer the caller must
// free, or NULL on error (with `err_buf` populated).
char *msl_preprocess_directives(const char *src,
                                char *err_buf, size_t err_len);

#endif
