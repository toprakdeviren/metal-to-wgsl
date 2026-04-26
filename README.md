# metal — Metal Shading Language → WebGPU transpiler

A standalone C library that takes Metal Shading Language source and produces WGSL plus a JSON pipeline-metadata sidecar. No LLVM, no codegen runtime, no external dependencies — just the transpiler.

```c
#include <metal.h>

MSLResult *r = msl_transpile(shader_source);
if (msl_ok(r)) {
    use(msl_wgsl(r));   // transpiled WGSL
    use(msl_json(r));   // pipeline metadata (entry points, bindings, vertex layout)
} else {
    fprintf(stderr, "%s\n", msl_error(r));
}
msl_free(r);
```

## What it does

metal implements the four passes any browser-targeted Metal pipeline needs:

```
MSL Source
     |
     v
 +-------+   +--------+   +-------+   +------+
 | Lexer | → | Parser | → | Lower | → | Emit |
 | token |   |  AST   |   |  MIR  |   | WGSL |
 +-------+   +--------+   +-------+   | JSON |
                                      +------+
```

**Lexer** — Tokenizes MSL source: ~106 keywords, full C99 operator set, double-bracket attributes (`[[position]]`, `[[buffer(0)]]`), preprocessor directives.

**Parser** — Recursive descent for declarations and statements, Pratt precedence climbing for expressions. Handles MSL's full surface: structs, function templates (single-param + multi-param + non-type int), `vertex`/`fragment`/`kernel` qualifiers, attributes, default arguments, function overloading.

**Lower** — AST → MIR. Type mapping (90+ scalar/vector/matrix/texture entries), attribute → builtin/location resolution, ~90 builtin function rewrites, template monomorphization, address-space tracking, function-constant detection.

**Emit** — MIR → WGSL text + JSON pipeline metadata. Operator-precedence-aware parenthesization, struct entry-point I/O detection, storage texture format/access threading.

## Build

```bash
make           # native libMetal.a (.build/libMetal.a)
make wasm      # WebAssembly libMetal.a (.build/wasm/libMetal.a)
make web       # Emscripten JS bundle (.build/msl_compiler.{js,wasm})
make test      # 224 tests (lexer, parser, MIR, WGSL, editor API)
```

Produces `libMetal.a` — link against it and `#include <metal.h>`.

**Requirements:** C11 compiler (Clang, GCC, MSVC). No external dependencies.

**Platforms:** macOS, Linux, Windows, WebAssembly.

## API

The full API is in [`include/metal.h`](include/metal.h) — 15 functions, 4 sections.

### One-shot transpilation

```c
MSLResult *r = msl_transpile(source);                     // string input
MSLResult *r = msl_transpile_file("shader.metal");        // resolves #include
MSLResult *r = msl_transpile_bundle(paths, count);        // many files → one WGSL
```

All three always return non-NULL — failure is reported on the result.

### Inspect the result

```c
if (msl_ok(r)) {
    const char *wgsl = msl_wgsl(r);   size_t wgsl_len = msl_wgsl_len(r);
    const char *json = msl_json(r);   size_t json_len = msl_json_len(r);
}
```

### Structured diagnostics

```c
for (int i = 0; i < msl_diagnostic_count(r); i++) {
    const MSLDiagnostic *d = msl_diagnostic(r, i);
    fprintf(stderr, "%u:%u-%u:%u  %s\n",
            d->line, d->column, d->end_line, d->end_column, d->message);
}
```

Each diagnostic carries a 1-based line/column range (LSP-compatible) and a severity (`MSL_DIAG_ERROR` / `WARNING` / `INFO` / `HINT`).

### Editor integration

```c
MSLLexToken *tokens; int count;
msl_semantic_tokens(source, &tokens, &count);
// each token has kind, byte offset, length, line, column
msl_lex_free(tokens);
```

`msl_lex` runs the tokenizer alone; `msl_semantic_tokens` upgrades identifier tokens with their declarative role (struct name, function name, parameter, field, local variable) using a full parse pass.

### Cleanup

```c
msl_free(r);   // releases everything at once
```

## Example

**Input (MSL):**

```metal
struct Uniforms { float4x4 mvp; float4 color; };
struct VOut     { float4 pos [[position]]; };

vertex VOut vs(constant Uniforms &u [[buffer(0)]],
               uint vid [[vertex_id]]) {
    VOut o;
    o.pos = u.mvp * float4(0, 0, 0, 1);
    return o;
}

fragment float4 fs(VOut in [[stage_in]],
                   constant Uniforms &u [[buffer(0)]]) {
    return u.color;
}
```

**Output (WGSL):**

```wgsl
struct Uniforms {
    mvp: mat4x4f,
    color: vec4f,
};
struct VOut {
    @builtin(position) pos: vec4f,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VOut {
    var o: VOut;
    o.pos = u.mvp * vec4f(0, 0, 0, 1);
    return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4f {
    return u.color;
}
```

## Project structure

```
include/
  metal.h               Public API (the only header you include)

src/
  mir.c                 Pipeline entry point (msl_transpile et al.)
  wasm_api.c            Emscripten shim for browser builds
  internal/             Module APIs (not public)
    ast.h               AST node, attribute, type-ref shapes
    ir.h                MIR module, function, struct, expression shapes
    lexer.h             Tokenization, diagnostics
    token.h             Token kinds, operators, keywords
    types.h             MSL→WGSL type mapping helpers
    parser.h            Parser-frontend types
    lower.h             Lower-pass entry points and diagnostics
    mir_to_wgsl.h       WGSL emission entry
    mir_to_json.h       JSON emission entry
    wgsl_buf.h          Output buffer

  lexer/
    lexer.c             Tokenizer + multi-char operator table

  preprocess/
    preprocess.c        #include resolution, simple #define substitution,
                        21 predefined macros (__METAL__, __METAL_VERSION__, ...)

  parser/
    core.c              Top-level dispatch, function and global parsing
    decl.c              Struct, parameter, function declarators
    stmt.c              Statement parsers
    expr.c              Expression parsing (Pratt)
    helpers.c           Type parsing, attribute parsing
    private.h           Parser-internal declarations

  lower/
    lower.c             AST → MIR walker, template instantiation,
                        recursion detection
    expr.c              Expression lowering, symbol table, helper-fn registry
    builtins.c          ~90 builtin function rewrites (sincos helper,
                        simd_/quad_ ops, pack/unpack, saturating conv,
                        atomic, barrier, ...)
    types.c             MSL → WGSL scalar/vector/matrix/texture mapping
    private.h           Cross-file API for the four files above

  emit/
    wgsl.c              MIR → WGSL text
    json.c              MIR → pipeline metadata JSON

tests/                  224 tests (lexer, parser, MIR, WGSL, editor API)
examples/               Fragment shader examples ready for live preview
docs/
  MSL_Specification/    Apple MSL 3.2 spec in markdown — gap-analysis source
```

## Design decisions

**One-shot API first** — `msl_transpile` runs the whole pipeline in a single call. Step-by-step access (token stream, AST walk) is available but not the primary surface.

**Always return non-NULL** — Failure is reported on the result via `msl_ok`/`msl_diagnostic`/`msl_error`, never via NULL or `errno`. Callers don't need defensive NULL checks before they can read the diagnostic.

**Loud rejects over silent fallbacks** — MSL features without a WGSL equivalent (ray tracing types, mesh shaders, inline samplers, lambdas, recursive functions, simdgroup matrices, ...) emit structured diagnostics with migration hints. They never silently produce gibberish WGSL.

**Helper functions over inline polyfills** — Operations WGSL doesn't expose directly (`sincos`, quad-scope reductions, saturating conversions, half pack/unpack) are emitted as `__name(...)` helpers declared once at the top of the WGSL output, not inlined per call site.

**Arena allocation** — AST nodes and MIR expressions are allocated from chunk-based arenas. Everything is released at once via `msl_free`.

## VSCode extension

The editor side (LSP server + VSCode extension + live WebGPU preview) lives in a separate public repo:

**<https://github.com/toprakdeviren/metal-shading-language-vscode-extension>**

That repo keeps a copy of the `make wasm` output under `metal-lsp/wasm/`; new builds are copied over manually:

```bash
cp .build/msl_compiler.{js,wasm} ../metal-shading-language-vscode-extension/metal-lsp/wasm/
```

## License

MIT
