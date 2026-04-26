/* Ask for POSIX.1-2008 before any include so emscripten's musl headers
 * expose realpath(), PATH_MAX, etc. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "preprocess.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

/* Emscripten's musl headers may still not expose PATH_MAX — fall back. */
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* realpath() lives in <stdlib.h>, but some sysroots hide it behind feature
 * macros. Declare it explicitly for the WASM build so we don't rely on
 * implicit declarations (-Werror would kill us otherwise). */
#ifdef __EMSCRIPTEN__
char *realpath(const char *path, char *resolved_path);
#endif

// File layout:
//   - shared utilities (Buf, read_file, path utils, directive_body)
//   - inc_*    : include resolver layer        (private)
//   - msl_preprocess_file{,s}                  (public API)
//   - pp_*     : directive expansion layer     (private)
//   - msl_preprocess_directives                (public API)
//
// The two layers are independent: include resolution flattens
// `#include "..."` chains; directive expansion folds `#define IDENT VAL`
// + predefined macros. Callers run them in sequence (`msl_transpile`
// chains through both).

// ─────────────────────────────────────────────────────────────────────────────
// ── Tunables ────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

#define BUF_INITIAL_CAP        1024  // first realloc when capacity was 0

#define INC_MAX_DEPTH            32  // include nesting limit (cycle catch)
#define INC_MAX_INCLUDED        256  // max distinct files in one transpile

#define PP_MAX_DEFINES          128  // user `#define`s + predefined macros
#define PP_DEFINE_NAME_MAX       64
#define PP_DEFINE_VALUE_MAX     256

// ─────────────────────────────────────────────────────────────────────────────
// ── Small growable char buffer ──────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} Buf;

static void buf_init(Buf *b) { b->data = NULL; b->len = 0; b->cap = 0; }

static int buf_reserve(Buf *b, size_t extra) {
    size_t need = b->len + extra + 1;
    if (need <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : BUF_INITIAL_CAP;
    while (ncap < need) ncap *= 2;
    char *p = realloc(b->data, ncap);
    if (!p) return -1;
    b->data = p;
    b->cap = ncap;
    return 0;
}

static int buf_append(Buf *b, const char *s, size_t n) {
    if (buf_reserve(b, n) < 0) return -1;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

static int buf_append_cstr(Buf *b, const char *s) {
    return buf_append(b, s, strlen(s));
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Shared directive helper ─────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Skip leading whitespace + `#` + any whitespace after `#`. Returns
// pointer to the directive keyword start (e.g. `"include"`, `"define"`,
// `"if"`), or NULL when `line` doesn't start with a `#` directive.
// Used by both layers' directive recognizers.
static const char *directive_body(const char *line) {
    const char *p = line;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '#') return NULL;
    p++;
    while (*p == ' ' || *p == '\t') p++;
    return p;
}

// Skip trailing whitespace before end of line.
static void skip_blanks(const char **p) {
    while (**p == ' ' || **p == '\t') (*p)++;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Path utilities ──────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Return the parent directory of `path` in `out` (with trailing slash).
// "a/b/c.metal" → "a/b/"; "c.metal" → "". `out_size` should be PATH_MAX.
static void dirname_with_slash(const char *path, char *out, size_t out_size) {
    const char *slash = strrchr(path, '/');
    if (!slash) { out[0] = '\0'; return; }
    size_t n = (size_t)(slash - path) + 1;
    if (n >= out_size) n = out_size - 1;
    memcpy(out, path, n);
    out[n] = '\0';
}

// Join `dir` + `rel`. If `rel` is absolute, `dir` is ignored.
static void path_join(const char *dir, const char *rel,
                      char *out, size_t out_size) {
    if (rel[0] == '/' || dir[0] == '\0') {
        snprintf(out, out_size, "%s", rel);
    } else {
        snprintf(out, out_size, "%s%s", dir, rel);
    }
}

// Canonicalize via realpath() so dedup works even when a header is
// reached through different relative paths. Falls back to the input
// path on failure (file doesn't exist yet, etc.).
static void canonicalize(const char *path, char *out, size_t out_size) {
    char resolved[PATH_MAX];
    if (realpath(path, resolved)) {
        snprintf(out, out_size, "%s", resolved);
    } else {
        snprintf(out, out_size, "%s", path);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── File I/O ────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static char *read_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Include resolver layer ──────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

typedef struct {
    char paths[INC_MAX_INCLUDED][PATH_MAX];
    int  count;
} IncludeSet;

static int inc_set_contains(const IncludeSet *s, const char *canon) {
    for (int i = 0; i < s->count; i++) {
        if (strcmp(s->paths[i], canon) == 0) return 1;
    }
    return 0;
}

static int inc_set_add(IncludeSet *s, const char *canon) {
    if (s->count >= INC_MAX_INCLUDED) return -1;
    snprintf(s->paths[s->count++], PATH_MAX, "%s", canon);
    return 0;
}

// Parse `#include "path"` from a line. Returns 1 and fills `out` on
// success; 0 if the line isn't a quoted include (system includes and
// non-include preprocessor lines return 0 — caller passes them through).
static int inc_parse_directive(const char *line, char *out, size_t out_size) {
    const char *p = directive_body(line);
    if (!p) return 0;
    if (strncmp(p, "include", 7) != 0) return 0;
    p += 7;
    skip_blanks(&p);
    if (*p != '"') return 0;                         // system include or malformed
    p++;
    const char *end = strchr(p, '"');
    if (!end) return 0;
    size_t n = (size_t)(end - p);
    if (n >= out_size) n = out_size - 1;
    memcpy(out, p, n);
    out[n] = '\0';
    return 1;
}

static int inc_process_file(const char *path, Buf *out, IncludeSet *seen,
                            int depth, char *err, size_t err_len);

static int inc_process_source(const char *src, const char *dir, Buf *out,
                              IncludeSet *seen, int depth,
                              char *err, size_t err_len) {
    const char *p = src;
    while (*p) {
        const char *line_end = strchr(p, '\n');
        size_t line_len = line_end ? (size_t)(line_end - p) + 1 : strlen(p);

        char rel[PATH_MAX];
        if (inc_parse_directive(p, rel, sizeof(rel))) {
            char joined[PATH_MAX];
            path_join(dir, rel, joined, sizeof(joined));
            if (inc_process_file(joined, out, seen, depth + 1,
                                 err, err_len) < 0) {
                return -1;
            }
        } else {
            // Copy the line through unchanged. System includes
            // (`#include <metal_stdlib>`) and other `#define`/`#if`
            // directives are preserved — the lexer drops them at
            // tokenization time.
            if (buf_append(out, p, line_len) < 0) return -1;
        }

        if (!line_end) break;
        p = line_end + 1;
    }
    return 0;
}

static int inc_process_file(const char *path, Buf *out, IncludeSet *seen,
                            int depth, char *err, size_t err_len) {
    if (depth > INC_MAX_DEPTH) {
        snprintf(err, err_len, "include depth exceeded %d at '%s'",
                 INC_MAX_DEPTH, path);
        return -1;
    }

    char canon[PATH_MAX];
    canonicalize(path, canon, sizeof(canon));
    if (inc_set_contains(seen, canon)) return 0;     // already pulled in
    if (inc_set_add(seen, canon) < 0) {
        snprintf(err, err_len, "too many included files (>%d)",
                 INC_MAX_INCLUDED);
        return -1;
    }

    size_t src_len = 0;
    char *src = read_file(canon, &src_len);
    if (!src) {
        snprintf(err, err_len, "cannot open include '%s'", path);
        return -1;
    }

    // Marker comment so the downstream tokenizer keeps file boundaries
    // visible in the flattened source — useful for error line reporting.
    buf_append_cstr(out, "// ─── ");
    buf_append_cstr(out, path);
    buf_append_cstr(out, " ───\n");

    char dir[PATH_MAX];
    dirname_with_slash(canon, dir, sizeof(dir));

    int rc = inc_process_source(src, dir, out, seen, depth, err, err_len);
    free(src);
    return rc;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Public API: include resolver ────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

char *msl_preprocess_files(const char **root_paths, int count,
                           char *err_buf, size_t err_len) {
    if (!root_paths || count <= 0) {
        if (err_buf && err_len) snprintf(err_buf, err_len, "no root paths");
        return NULL;
    }

    IncludeSet seen;
    seen.count = 0;

    Buf out;
    buf_init(&out);

    char err_local[512];
    char  *err = err_buf && err_len ? err_buf : err_local;
    size_t el  = err_buf && err_len ? err_len : sizeof(err_local);
    err[0] = '\0';

    for (int i = 0; i < count; i++) {
        if (!root_paths[i]) {
            snprintf(err, el, "null root path at index %d", i);
            free(out.data);
            return NULL;
        }
        if (inc_process_file(root_paths[i], &out, &seen, 0, err, el) < 0) {
            free(out.data);
            return NULL;
        }
    }

    if (!out.data) out.data = calloc(1, 1);
    return out.data;
}

char *msl_preprocess_file(const char *root_path, char *err_buf, size_t err_len) {
    return msl_preprocess_files(&root_path, 1, err_buf, err_len);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Directive expansion layer ───────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
// In-memory `#define IDENT VALUE` substitution + predefined macros.
// Function-like macros (`#define X(...)`) and conditional directives
// (`#if`/`#ifdef`/`#elif`/`#else`/`#endif`/`#undef`) are rejected
// loudly — there is no half-implemented behavior to mask a missing
// feature. Identifiers are matched whole-word outside of string and
// char literals.

typedef struct {
    char name [PP_DEFINE_NAME_MAX];
    char value[PP_DEFINE_VALUE_MAX];
} PPDefine;

typedef struct {
    PPDefine defs[PP_MAX_DEFINES];
    int      count;
} PPDefineMap;

static int pp_find_define(const PPDefineMap *m, const char *name, size_t name_len) {
    for (int i = 0; i < m->count; i++) {
        if (strlen(m->defs[i].name) == name_len &&
            memcmp(m->defs[i].name, name, name_len) == 0) {
            return i;
        }
    }
    return -1;
}

static void pp_add_define(PPDefineMap *m, const char *name, const char *value) {
    if (m->count >= PP_MAX_DEFINES) return;
    snprintf(m->defs[m->count].name,  sizeof(m->defs[m->count].name),
             "%s", name);
    snprintf(m->defs[m->count].value, sizeof(m->defs[m->count].value),
             "%s", value);
    m->count++;
}

// Standard MSL predefined identifiers. Values match Metal 3.2 / Metal 4.
// `__METAL_VERSION__` is hardcoded — host-side override would require an
// API extension we don't expose yet.
//
// Math constants from <metal_math> are inlined as numeric literals so
// the emitted WGSL stays self-contained without a per-shader header.
// `_F` (float), `_D` (double, treated as float — WGSL has no f64), and
// `_H` (half) variants share the same value — WGSL infers precision
// from context.
static const struct {
    const char *name;
    const char *value;
} pp_predefined_table[] = {
    // Toolchain identification
    { "__METAL__",          "1"   },
    { "__METAL_VERSION__",  "320" },
    { "__METAL_MACOS__",    "1"   },
    { "__METAL_IOS__",      "1"   },
    { "TARGET_OS_MAC",      "1"   },
    { "TARGET_OS_OSX",      "1"   },

    // Math constants (float precision)
    { "M_E_F",        "2.71828182845904523536" },
    { "M_LOG2E_F",    "1.44269504088896340736" },
    { "M_LOG10E_F",   "0.43429448190325182765" },
    { "M_LN2_F",      "0.69314718055994530942" },
    { "M_LN10_F",     "2.30258509299404568402" },
    { "M_PI_F",       "3.14159265358979323846" },
    { "M_PI_2_F",     "1.57079632679489661923" },
    { "M_PI_4_F",     "0.78539816339744830961" },
    { "M_1_PI_F",     "0.31830988618379067154" },
    { "M_2_PI_F",     "0.63661977236758134308" },
    { "M_2_SQRTPI_F", "1.12837916709551257390" },
    { "M_SQRT2_F",    "1.41421356237309504880" },
    { "M_SQRT1_2_F",  "0.70710678118654752440" },

    // Half-precision aliases — same numeric values, WGSL infers f16
    { "M_PI_H",       "3.14159265358979323846" },
    { "M_E_H",        "2.71828182845904523536" },
    { NULL, NULL }
};

static void pp_init_predefined(PPDefineMap *m) {
    for (int i = 0; pp_predefined_table[i].name; i++) {
        pp_add_define(m, pp_predefined_table[i].name,
                         pp_predefined_table[i].value);
    }
}

// Detect `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else`/`#endif`/`#undef`
// and reject. Returns 1 (and writes err) if the line is a rejected
// directive, 0 otherwise. Function-like `#define X(...)` is handled
// by pp_parse_define.
static int pp_reject_directive(const char *line,
                               char *err_buf, size_t err_len) {
    const char *p = directive_body(line);
    if (!p) return 0;

    static const char *unsupported[] = {
        "if", "ifdef", "ifndef", "elif", "else", "endif", "undef", NULL
    };
    for (int i = 0; unsupported[i]; i++) {
        size_t n = strlen(unsupported[i]);
        if (strncmp(p, unsupported[i], n) == 0 &&
            (!p[n] || p[n] == ' ' || p[n] == '\t' ||
             p[n] == '\n' || p[n] == '\r')) {
            snprintf(err_buf, err_len,
                "preprocessor directive `#%s` is not supported — "
                "use `[[function_constant(N)]]` for compile-time parameters "
                "or string concatenation in your build pipeline",
                unsupported[i]);
            return 1;
        }
    }
    return 0;
}

// Parse `#define IDENT VALUE`. Returns:
//    1 — registered, line should be skipped (emit blank to keep line numbers)
//    0 — not a `#define` line
//   -1 — function-like macro `#define X(...)`, rejected with err_buf set
static int pp_parse_define(const char *line, PPDefineMap *m,
                           char *err_buf, size_t err_len) {
    const char *p = directive_body(line);
    if (!p) return 0;
    if (strncmp(p, "define", 6) != 0) return 0;
    p += 6;
    if (*p != ' ' && *p != '\t') return 0;
    skip_blanks(&p);

    // Read identifier
    char name[PP_DEFINE_NAME_MAX] = {0};
    int  ni = 0;
    while ((isalnum((unsigned char)*p) || *p == '_') &&
           ni < (int)sizeof(name) - 1) {
        name[ni++] = *p++;
    }
    if (ni == 0) return 0;

    // Function-like macro — rejected.
    if (*p == '(') {
        snprintf(err_buf, err_len,
            "function-like macro `#define %s(...)` is not supported — "
            "use a regular function for parameterized expansion", name);
        return -1;
    }

    skip_blanks(&p);

    // Read value through end-of-line (no `\` continuation handling).
    char value[PP_DEFINE_VALUE_MAX] = {0};
    int  vi = 0;
    while (*p && *p != '\n' && *p != '\r' && vi < (int)sizeof(value) - 1) {
        value[vi++] = *p++;
    }
    while (vi > 0 && (value[vi-1] == ' ' || value[vi-1] == '\t')) vi--;
    value[vi] = '\0';

    pp_add_define(m, name, value);
    return 1;
}

// Count consecutive backslashes immediately preceding position `i`.
// A quote at `i` is escaped iff the count is odd.
//   "..."          → 0 preceding → not escaped
//   "...\""        → 1 preceding → escaped
//   "...\\"        → 2 preceding → not escaped (closes the string)
//   "...\\\""      → 3 preceding → escaped
static int pp_preceding_backslashes(const char *s, size_t i) {
    int count = 0;
    while (i > 0 && s[i - 1] == '\\') { count++; i--; }
    return count;
}

static int pp_is_escaped_at(const char *s, size_t i) {
    return (pp_preceding_backslashes(s, i) & 1) != 0;
}

// Walk `[line, line+n)` and copy into `out`, replacing whole-word
// identifiers that match a registered define. String / char literals
// are passed through verbatim (escaped quotes counted properly).
static void pp_substitute_line(const char *line, size_t n,
                               const PPDefineMap *m, Buf *out) {
    size_t i = 0;
    int in_string = 0, in_char = 0;
    while (i < n) {
        char c = line[i];
        if (!in_char && c == '"' && !pp_is_escaped_at(line, i)) {
            in_string = !in_string;
            buf_append(out, &c, 1);
            i++; continue;
        }
        if (!in_string && c == '\'' && !pp_is_escaped_at(line, i)) {
            in_char = !in_char;
            buf_append(out, &c, 1);
            i++; continue;
        }
        if (in_string || in_char) {
            buf_append(out, &c, 1);
            i++; continue;
        }
        if (isalpha((unsigned char)c) || c == '_') {
            size_t start = i;
            while (i < n && (isalnum((unsigned char)line[i]) ||
                             line[i] == '_')) i++;
            size_t len = i - start;
            int idx = pp_find_define(m, line + start, len);
            if (idx >= 0) {
                buf_append(out, m->defs[idx].value,
                           strlen(m->defs[idx].value));
            } else {
                buf_append(out, line + start, len);
            }
        } else {
            buf_append(out, &c, 1);
            i++;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Public API: directive expansion ─────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

char *msl_preprocess_directives(const char *src,
                                char *err_buf, size_t err_len) {
    if (!src) {
        if (err_buf && err_len) snprintf(err_buf, err_len, "null source");
        return NULL;
    }

    PPDefineMap map = {0};
    pp_init_predefined(&map);

    Buf out;
    buf_init(&out);

    const char *p = src;
    while (*p) {
        const char *line_end = strchr(p, '\n');
        size_t      line_len = line_end ? (size_t)(line_end - p) + 1
                                        : strlen(p);

        char err_local[256];
        if (pp_reject_directive(p, err_local, sizeof(err_local))) {
            if (err_buf && err_len) snprintf(err_buf, err_len, "%s", err_local);
            free(out.data);
            return NULL;
        }

        int def_rc = pp_parse_define(p, &map, err_local, sizeof(err_local));
        if (def_rc < 0) {
            if (err_buf && err_len) snprintf(err_buf, err_len, "%s", err_local);
            free(out.data);
            return NULL;
        }
        if (def_rc == 1) {
            // Drop the directive line but emit a newline so subsequent
            // diagnostic line numbers still match the input source.
            if (line_end) buf_append(&out, "\n", 1);
            if (!line_end) break;
            p = line_end + 1;
            continue;
        }

        pp_substitute_line(p, line_len, &map, &out);

        if (!line_end) break;
        p = line_end + 1;
    }

    // Ensure NUL-termination
    if (buf_reserve(&out, 1) == 0) {
        out.data[out.len] = '\0';
    }
    return out.data;
}
