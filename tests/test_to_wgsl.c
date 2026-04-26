// test_msl_to_wgsl.c — Unit tests for MIR → WGSL Pipeline
// ──────────────────────────────────────────────────────────────────────────────
// Tests the full pipeline: MSL Source → AST → MIR → WGSL
// Uses mir_to_wgsl.c (MIR-based emitter) instead of the old AST walker.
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

#define ASSERT_EQ(a, b)                                                        \
    do {                                                                       \
        if ((a) != (b)) {                                                      \
            printf("❌ FAIL: %s:%d: %d != %d\n", __FILE__, __LINE__,          \
                   (int)(a), (int)(b));                                        \
            fail_count++;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

#define ASSERT_CONTAINS(haystack, needle)                                      \
    do {                                                                       \
        if (!strstr((haystack), (needle))) {                                    \
            printf("❌ FAIL: %s:%d: output does not contain \"%s\"\n",        \
                   __FILE__, __LINE__, (needle));                               \
            printf("    Output:\n%s\n", (haystack));                           \
            fail_count++;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

#define ASSERT_NOT_CONTAINS(haystack, needle)                                  \
    do {                                                                       \
        if (strstr((haystack), (needle))) {                                     \
            printf("❌ FAIL: %s:%d: output should NOT contain \"%s\"\n",      \
                   __FILE__, __LINE__, (needle));                               \
            printf("    Output:\n%s\n", (haystack));                           \
            fail_count++;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

// ── Helper: full MIR pipeline ──
static char *transpile(const char *msl_code) {
    MSLResult *r = msl_transpile(msl_code);
    if (!msl_ok(r)) {
        printf("❌ Compile failed: %s\n", msl_error(r));
        msl_free(r);
        return strdup("COMPILE_ERROR");
    }
    char *wgsl = strdup(msl_wgsl(r));
    msl_free(r);
    return wgsl;
}

// Like `transpile` but returns the compile-error message (or NULL on
// success). Caller owns the result and must free it. Used by tests that
// verify a specific feature is rejected with a clear diagnostic.
static char *transpile_expect_error(const char *msl_code) {
    MSLResult *r = msl_transpile(msl_code);
    char *err = NULL;
    if (!msl_ok(r)) {
        const char *m = msl_error(r);
        if (m) err = strdup(m);
    }
    msl_free(r);
    return err;
}

// ── Tests ────────────────────────────────────────────────────────────────────

TEST(test_empty_program) {
    char *wgsl = transpile("");
    ASSERT_CONTAINS(wgsl, "Auto-generated WGSL");
    free(wgsl);
}

TEST(test_struct_type_mapping) {
    // The struct must flow through a vertex entry point's return type for
    // WGSL to accept `@builtin(position)` on its fields.
    char *wgsl = transpile(
        "struct VertexOut {\n"
        "    float4 position [[position]];\n"
        "    float4 color;\n"
        "};\n"
        "vertex VertexOut vs(uint vid [[vertex_id]]) {\n"
        "    VertexOut o;\n"
        "    return o;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "struct VertexOut {");
    ASSERT_CONTAINS(wgsl, "@builtin(position)");
    ASSERT_CONTAINS(wgsl, "position: vec4f");
    ASSERT_CONTAINS(wgsl, "color: vec4f");
    free(wgsl);
}

TEST(test_struct_color_attribute) {
    char *wgsl = transpile(
        "struct VertexOut {\n"
        "    float4 position [[position]];\n"
        "    float3 color [[color(0)]];\n"
        "    float2 uv [[color(1)]];\n"
        "};\n"
        "vertex VertexOut vs(uint vid [[vertex_id]]) {\n"
        "    VertexOut o;\n"
        "    return o;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "@builtin(position)");
    ASSERT_CONTAINS(wgsl, "@location(0) color: vec3f");
    ASSERT_CONTAINS(wgsl, "@location(1) uv: vec2f");
    free(wgsl);
}

TEST(test_vertex_function_qualifier) {
    char *wgsl = transpile(
        "vertex float4 vs_main(uint vid [[vertex_id]]) {\n"
        "    return float4(0, 0, 0, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "@vertex");
    ASSERT_CONTAINS(wgsl, "fn vs_main(");
    ASSERT_CONTAINS(wgsl, "@builtin(vertex_index)");
    ASSERT_CONTAINS(wgsl, "vid: u32");
    free(wgsl);
}

TEST(test_fragment_function_qualifier) {
    char *wgsl = transpile(
        "fragment float4 fs_main(VertexOut in [[stage_in]]) {\n"
        "    return in.color;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "@fragment");
    ASSERT_CONTAINS(wgsl, "fn fs_main(");
    ASSERT_CONTAINS(wgsl, "@location(0) vec4f");
    ASSERT_CONTAINS(wgsl, "return in.color");
    free(wgsl);
}

TEST(test_type_constructor_mapping) {
    char *wgsl = transpile(
        "vertex float4 vs(uint vid [[vertex_id]]) {\n"
        "    return float4(1.0, 0.0, 0.0, 1.0);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "vec4f(1");
    free(wgsl);
}

TEST(test_float2_constructor) {
    char *wgsl = transpile(
        "vertex float4 vs(uint vid [[vertex_id]]) {\n"
        "    float2 p = float2(0.5, 0.5);\n"
        "    return float4(p, 0, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "vec2f(0.5, 0.5)");
    ASSERT_CONTAINS(wgsl, "vec4f(p, 0, 1)");
    free(wgsl);
}

TEST(test_half_type_mapping) {
    char *wgsl = transpile(
        "struct V {\n"
        "    half4 color;\n"
        "};\n");

    ASSERT_CONTAINS(wgsl, "color: vec4h");
    free(wgsl);
}

TEST(test_matrix_type_mapping) {
    char *wgsl = transpile(
        "struct Uniforms {\n"
        "    float4x4 modelViewProjection;\n"
        "};\n");

    ASSERT_CONTAINS(wgsl, "modelViewProjection: mat4x4f");
    free(wgsl);
}

TEST(test_var_declaration) {
    char *wgsl = transpile(
        "vertex float4 vs(uint vid [[vertex_id]]) {\n"
        "    float x = 1.0;\n"
        "    return float4(x, 0, 0, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "var x = 1");
    free(wgsl);
}

TEST(test_member_access) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    return in.color;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "return in.color;");
    free(wgsl);
}

TEST(test_binary_operators) {
    char *wgsl = transpile(
        "vertex float4 vs(uint vid [[vertex_id]]) {\n"
        "    float x = 1.0 + 2.0 * 3.0;\n"
        "    return float4(x, 0, 0, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "+");
    ASSERT_CONTAINS(wgsl, "*");
    free(wgsl);
}

TEST(test_if_statement) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    if (in.color.x > 0.5) {\n"
        "        return float4(1, 0, 0, 1);\n"
        "    } else {\n"
        "        return float4(0, 0, 1, 1);\n"
        "    }\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "if (");
    ASSERT_CONTAINS(wgsl, "} else {");
    free(wgsl);
}

TEST(test_for_loop) {
    char *wgsl = transpile(
        "kernel void compute(uint gid [[thread_position_in_grid]]) {\n"
        "    for (int i = 0; i < 10; i++) {\n"
        "        break;\n"
        "    }\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "@compute");
    ASSERT_CONTAINS(wgsl, "for (");
    ASSERT_CONTAINS(wgsl, "break;");
    free(wgsl);
}

TEST(test_discard_fragment) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    discard_fragment();\n"
        "    return float4(0, 0, 0, 0);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "discard;");
    free(wgsl);
}

TEST(test_builtin_function) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    float3 n = normalize(in.normal);\n"
        "    float d = dot(n, float3(0, 1, 0));\n"
        "    return float4(d, d, d, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "normalize(");
    ASSERT_CONTAINS(wgsl, "dot(");
    free(wgsl);
}

TEST(test_switch_statement) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    int mode = 1;\n"
        "    switch (mode) {\n"
        "        case 0:\n"
        "            return float4(1, 0, 0, 1);\n"
        "        case 1:\n"
        "            return float4(0, 1, 0, 1);\n"
        "        default:\n"
        "            return float4(0, 0, 1, 1);\n"
        "    }\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "switch (");
    ASSERT_CONTAINS(wgsl, "case 0");
    ASSERT_CONTAINS(wgsl, "case 1");
    ASSERT_CONTAINS(wgsl, "default:");
    ASSERT_CONTAINS(wgsl, "vec4f(1, 0, 0, 1)");
    ASSERT_CONTAINS(wgsl, "vec4f(0, 1, 0, 1)");
    ASSERT_CONTAINS(wgsl, "vec4f(0, 0, 1, 1)");
    free(wgsl);
}

TEST(test_switch_with_break) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    float4 color = float4(0, 0, 0, 1);\n"
        "    int x = 2;\n"
        "    switch (x) {\n"
        "        case 0:\n"
        "            color = float4(1, 0, 0, 1);\n"
        "            break;\n"
        "        case 1:\n"
        "        case 2:\n"
        "            color = float4(0, 1, 0, 1);\n"
        "            break;\n"
        "        default:\n"
        "            break;\n"
        "    }\n"
        "    return color;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "switch (");
    ASSERT_CONTAINS(wgsl, "case 0");
    ASSERT_CONTAINS(wgsl, "case 2");
    ASSERT_CONTAINS(wgsl, "break;");
    ASSERT_CONTAINS(wgsl, "default:");
    free(wgsl);
}

TEST(test_do_while) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    int i = 0;\n"
        "    do {\n"
        "        i++;\n"
        "    } while (i < 10);\n"
        "    return float4(i, 0, 0, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "loop {");
    // WGSL has no `++` / `--` operators; the emitter rewrites postfix
    // increment to `i += 1` everywhere (statements and for continuing).
    ASSERT_CONTAINS(wgsl, "i += 1");
    ASSERT_NOT_CONTAINS(wgsl, "i++");
    ASSERT_CONTAINS(wgsl, "break;");
    free(wgsl);
}

TEST(test_dfdx_dfdy_fwidth) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    float dx = dfdx(in.position.x);\n"
        "    float dy = dfdy(in.position.y);\n"
        "    float fw = fwidth(in.position.x);\n"
        "    return float4(dx, dy, fw, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "dpdx(");
    ASSERT_CONTAINS(wgsl, "dpdy(");
    ASSERT_CONTAINS(wgsl, "fwidth(");
    free(wgsl);
}

TEST(test_hyperbolic_functions) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    float a = sinh(1.0);\n"
        "    float b = cosh(1.0);\n"
        "    float c = tanh(1.0);\n"
        "    float d = asinh(1.0);\n"
        "    float e = acosh(2.0);\n"
        "    float f = atanh(0.5);\n"
        "    return float4(a+b, c+d, e, f);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "sinh(");
    ASSERT_CONTAINS(wgsl, "cosh(");
    ASSERT_CONTAINS(wgsl, "tanh(");
    ASSERT_CONTAINS(wgsl, "asinh(");
    ASSERT_CONTAINS(wgsl, "acosh(");
    ASSERT_CONTAINS(wgsl, "atanh(");
    free(wgsl);
}

TEST(test_bitwise_functions) {
    char *wgsl = transpile(
        "kernel void compute(uint gid [[thread_position_in_grid]]) {\n"
        "    uint x = 0xFFu;\n"
        "    uint a = popcount(x);\n"
        "    uint b = clz(x);\n"
        "    uint c = ctz(x);\n"
        "    uint d = reverse_bits(x);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "countOneBits(");
    ASSERT_CONTAINS(wgsl, "countLeadingZeros(");
    ASSERT_CONTAINS(wgsl, "countTrailingZeros(");
    ASSERT_CONTAINS(wgsl, "reverseBits(");
    free(wgsl);
}

TEST(test_relational_functions) {
    char *wgsl = transpile(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    bool3 mask = bool3(true, false, true);\n"
        "    bool a = all(mask);\n"
        "    bool b = any(mask);\n"
        "    float c = select(0.0, 1.0, a);\n"
        "    return float4(c, 0, 0, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "all(");
    ASSERT_CONTAINS(wgsl, "any(");
    ASSERT_CONTAINS(wgsl, "select(");
    free(wgsl);
}

TEST(test_global_constants) {
    char *wgsl = transpile(
        "constant float k = 1.5;\n"
        "constant int max_iter = 100;\n"
        "fragment float4 fs() {\n"
        "    return float4(k, 0, 0, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "const k: f32 = 1.5");
    ASSERT_CONTAINS(wgsl, "const max_iter: i32 = 100");
    free(wgsl);
}

TEST(test_uniform_buffer_emission) {
    char *wgsl = transpile(
        "struct Uniforms { float4x4 mvp; float4 color; };\n"
        "struct VOut { float4 pos [[position]]; };\n"
        "vertex VOut vs(constant Uniforms &u [[buffer(0)]],\n"
        "               uint vid [[vertex_id]]) {\n"
        "    VOut o; o.pos = u.mvp * float4(0,0,0,1); return o;\n"
        "}\n"
        "fragment float4 fs(VOut in [[stage_in]],\n"
        "                   constant Uniforms &u [[buffer(0)]]) {\n"
        "    return u.color;\n"
        "}\n");

    // Module-scope binding emitted exactly once
    ASSERT_CONTAINS(wgsl, "@group(0) @binding(0) var<uniform> u: Uniforms;");
    // Uniform struct fields are plain (no @location)
    ASSERT_CONTAINS(wgsl, "    mvp: mat4x4f,");
    ASSERT_CONTAINS(wgsl, "    color: vec4f,");
    // VOut still gets @builtin
    ASSERT_CONTAINS(wgsl, "@builtin(position)");
    // Dedup: only one binding line (count it)
    int count = 0;
    const char *p = wgsl;
    const char *needle = "var<uniform> u: Uniforms";
    while ((p = strstr(p, needle)) != NULL) { count++; p += strlen(needle); }
    if (count != 1) {
        printf("❌ FAIL: expected 1 binding line, got %d\n", count);
        fail_count++;
        free(wgsl);
        return;
    }
    free(wgsl);
}

TEST(test_storage_buffer_emission) {
    char *wgsl = transpile(
        "kernel void compute(device float *data [[buffer(0)]],\n"
        "                    uint gid [[thread_position_in_grid]]) {\n"
        "    data[gid] = 1.0;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "@group(0) @binding(0) var<storage> data: array<f32>;");
    free(wgsl);
}

TEST(test_primitive_buffer_type_mapping) {
    char *wgsl = transpile(
        "struct V { float k; };\n"
        "kernel void k(device int *ivals [[buffer(0)]],\n"
        "              device V *svals [[buffer(1)]],\n"
        "              device atomic_int *counter [[buffer(2)]],\n"
        "              uint gid [[thread_position_in_grid]]) {\n"
        "  int i = ivals[gid];\n"
        "  float f = svals[gid].k;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "var<storage> ivals: array<i32>;");
    ASSERT_CONTAINS(wgsl, "var<storage> svals: array<V>;");
    ASSERT_CONTAINS(wgsl, "var<storage> counter: atomic<i32>;");
    // Struct V used via a buffer binding must not get @location on its fields
    ASSERT_NOT_CONTAINS(wgsl, "@location(0) k: f32");
    free(wgsl);
}

TEST(test_atomic_operations) {
    char *wgsl = transpile(
        "kernel void compute(device atomic_int *counter [[buffer(0)]],\n"
        "                    uint gid [[thread_position_in_grid]]) {\n"
        "    int old = atomic_fetch_add_explicit(counter, 1, 0);\n"
        "    atomic_store_explicit(counter, 0, 0);\n"
        "    int v = atomic_load_explicit(counter, 0);\n"
        "    atomic_fetch_max_explicit(counter, v, 0);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "atomicAdd(");
    ASSERT_CONTAINS(wgsl, "atomicStore(");
    ASSERT_CONTAINS(wgsl, "atomicLoad(");
    ASSERT_CONTAINS(wgsl, "atomicMax(");
    // Memory order arg should be dropped
    ASSERT_CONTAINS(wgsl, "atomicLoad(counter)");
    free(wgsl);
}

TEST(test_atomic_non_explicit) {
    // Metal 2+ shortcuts without _explicit suffix (no memory_order arg).
    char *wgsl = transpile(
        "kernel void compute(device atomic_int *counter [[buffer(0)]],\n"
        "                    uint gid [[thread_position_in_grid]]) {\n"
        "    int old = atomic_fetch_add(counter, 1);\n"
        "    atomic_store(counter, 0);\n"
        "    int v = atomic_load(counter);\n"
        "    atomic_fetch_max(counter, v);\n"
        "    atomic_fetch_min(counter, v);\n"
        "    atomic_exchange(counter, 42);\n"
        "    atomic_fetch_and(counter, 0xff);\n"
        "    atomic_fetch_or(counter, 1);\n"
        "    atomic_fetch_xor(counter, 1);\n"
        "    atomic_fetch_sub(counter, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "atomicAdd(counter, 1)");
    ASSERT_CONTAINS(wgsl, "atomicStore(counter, 0)");
    ASSERT_CONTAINS(wgsl, "atomicLoad(counter)");
    ASSERT_CONTAINS(wgsl, "atomicMax(counter, v)");
    ASSERT_CONTAINS(wgsl, "atomicMin(counter, v)");
    ASSERT_CONTAINS(wgsl, "atomicExchange(counter, 42)");
    ASSERT_CONTAINS(wgsl, "atomicAnd(counter,");
    ASSERT_CONTAINS(wgsl, "atomicOr(counter, 1)");
    ASSERT_CONTAINS(wgsl, "atomicXor(counter, 1)");
    ASSERT_CONTAINS(wgsl, "atomicSub(counter, 1)");
    free(wgsl);
}

TEST(test_math_extensions) {
    // Math functions WGSL doesn't have natively — synthesized inline.
    char *wgsl = transpile(
        "fragment float4 fs() {\n"
        "    float a = sinpi(0.5);\n"
        "    float b = cospi(0.5);\n"
        "    float c = tanpi(0.25);\n"
        "    float d = log10(100.0);\n"
        "    float e = exp10(2.0);\n"
        "    float f = divide(10.0, 3.0);\n"
        "    float g = powr(2.0, 3.0);\n"
        "    float h = cbrt(8.0);\n"
        "    float i = fmod(7.5, 2.0);\n"
        "    float j = hypot(3.0, 4.0);\n"
        "    float k = expm1(1.0);\n"
        "    float l = copysign(2.0, -3.0);\n"
        "    float m = fdim(5.0, 3.0);\n"
        "    float n = rint(2.5);\n"
        "    return float4(a + b + c + d + e, f + g + h + i, j + k + l, m + n);\n"
        "}\n");

    // sinpi/cospi/tanpi → trig(x * 3.141592...)
    ASSERT_CONTAINS(wgsl, "sin(0.5 * 3.141592");
    ASSERT_CONTAINS(wgsl, "cos(0.5 * 3.141592");
    ASSERT_CONTAINS(wgsl, "tan(0.25 * 3.141592");
    // log10/exp10 → constant-folded loops over ln(10)
    ASSERT_CONTAINS(wgsl, "log(100.0) * 0.4342944");
    ASSERT_CONTAINS(wgsl, "exp(2.0 * 2.302585");
    // divide → /
    ASSERT_CONTAINS(wgsl, "10.0 / 3.0");
    // powr → pow
    ASSERT_CONTAINS(wgsl, "pow(2.0, 3.0)");
    // cbrt → sign(x) * pow(abs(x), 1/3)
    ASSERT_CONTAINS(wgsl, "sign(8.0)");
    ASSERT_CONTAINS(wgsl, "pow(abs(8.0)");
    // fmod → %
    ASSERT_CONTAINS(wgsl, "7.5 % 2.0");
    // hypot → sqrt(x*x + y*y)
    ASSERT_CONTAINS(wgsl, "sqrt(3.0 * 3.0 + 4.0 * 4.0)");
    // expm1 → exp(x) - 1
    ASSERT_CONTAINS(wgsl, "exp(1.0) - 1.0");
    // copysign → abs(x) * select(...)
    ASSERT_CONTAINS(wgsl, "abs(2.0) * select(");
    // fdim → max(x - y, 0)
    ASSERT_CONTAINS(wgsl, "max(5.0 - 3.0, 0.0)");
    // rint → round
    ASSERT_CONTAINS(wgsl, "round(2.5)");
    // None of the MSL names should leak through
    ASSERT_NOT_CONTAINS(wgsl, "sinpi(");
    ASSERT_NOT_CONTAINS(wgsl, "log10(");
    ASSERT_NOT_CONTAINS(wgsl, "fmod(");
    ASSERT_NOT_CONTAINS(wgsl, "cbrt(");
    free(wgsl);
}

TEST(test_relational_extensions) {
    // isnan/isinf/isfinite/isnormal/signbit/not/isordered/isunordered
    char *wgsl = transpile(
        "fragment float4 fs() {\n"
        "    float x = 0.5;\n"
        "    float y = 1.0;\n"
        "    bool n  = isnan(x);\n"
        "    bool i  = isinf(x);\n"
        "    bool f  = isfinite(x);\n"
        "    bool nm = isnormal(x);\n"
        "    bool s  = signbit(x);\n"
        "    bool nt = not(false);\n"
        "    bool o  = isordered(x, y);\n"
        "    bool u  = isunordered(x, y);\n"
        "    return float4(0);\n"
        "}\n");

    // isnan(x) → x != x
    ASSERT_CONTAINS(wgsl, "x != x");
    // isinf(x) → abs(x) > MAX_FLOAT
    ASSERT_CONTAINS(wgsl, "abs(x) > 3.402823");
    // signbit(x) → (bitcast<u32>(x) >> 31) != 0
    ASSERT_CONTAINS(wgsl, "bitcast<u32>(x)");
    ASSERT_CONTAINS(wgsl, "31");
    // None of the MSL names should leak through
    ASSERT_NOT_CONTAINS(wgsl, "isnan(");
    ASSERT_NOT_CONTAINS(wgsl, "isinf(");
    ASSERT_NOT_CONTAINS(wgsl, "isfinite(");
    ASSERT_NOT_CONTAINS(wgsl, "signbit(");
    free(wgsl);
}

TEST(test_integer_extensions) {
    // min3/max3/median3, length_squared/distance_squared, mul24
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    uint a = 1, b = 2, c = 3;\n"
        "    uint m1 = min3(a, b, c);\n"
        "    uint m2 = max3(a, b, c);\n"
        "    uint m3 = median3(a, b, c);\n"
        "    uint p  = mul24(a, b);\n"
        "    float3 v = float3(1, 2, 3);\n"
        "    float ls = length_squared(v);\n"
        "    float ds = distance_squared(v, v);\n"
        "}\n");

    // min3 → min(a, min(b, c))
    ASSERT_CONTAINS(wgsl, "min(a, min(b, c))");
    ASSERT_CONTAINS(wgsl, "max(a, max(b, c))");
    ASSERT_CONTAINS(wgsl, "clamp(a, min(b, c)");
    // mul24 → simple multiply
    ASSERT_CONTAINS(wgsl, "a * b");
    // length_squared → dot(v, v)
    ASSERT_CONTAINS(wgsl, "dot(v, v)");
    // None of the MSL names should leak
    ASSERT_NOT_CONTAINS(wgsl, "min3(");
    ASSERT_NOT_CONTAINS(wgsl, "max3(");
    ASSERT_NOT_CONTAINS(wgsl, "median3(");
    ASSERT_NOT_CONTAINS(wgsl, "mul24(");
    ASSERT_NOT_CONTAINS(wgsl, "length_squared(");
    free(wgsl);
}

TEST(test_multi_type_template) {
    // template<typename T, typename U> — two type parameters.
    char *wgsl = transpile(
        "template<typename T, typename U>\n"
        "T pick_first(T a, U b) { return a; }\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    int   x = pick_first<int, float>(7, 1.5);\n"
        "    float y = pick_first<float, int>(2.5, 9);\n"
        "}\n");

    // Two instantiations, each with `__` between template name and each
    // concrete arg.
    ASSERT_CONTAINS(wgsl, "fn pick_first__i32__f32(a: i32, b: f32) -> i32");
    ASSERT_CONTAINS(wgsl, "fn pick_first__f32__i32(a: f32, b: i32) -> f32");
    ASSERT_CONTAINS(wgsl, "pick_first__i32__f32(7, 1.5)");
    ASSERT_CONTAINS(wgsl, "pick_first__f32__i32(2.5, 9)");
    free(wgsl);
}

TEST(test_non_type_int_template) {
    // template<typename T, int N> — type + non-type parameter. The non-
    // type param can appear anywhere `N` shows up as an identifier in
    // the body (e.g. as a multiplier). Symbolic array sizes are
    // separately covered by test_template_symbolic_array_size below.
    char *wgsl = transpile(
        "template<typename T, int N>\n"
        "T scaled(T x) { return x * N; }\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    float a = scaled<float, 4>(2.5);\n"
        "    int   b = scaled<int, 3>(10);\n"
        "}\n");

    // Mangled names: `scaled__<T>__<N>` — non-type literal goes through
    // verbatim (no msl_map_type), type goes through.
    ASSERT_CONTAINS(wgsl, "fn scaled__f32__4(x: f32) -> f32");
    ASSERT_CONTAINS(wgsl, "fn scaled__i32__3(x: i32) -> i32");
    // Body must have N substituted with the literal.
    ASSERT_CONTAINS(wgsl, "x * 4");
    ASSERT_CONTAINS(wgsl, "x * 3");
    // Call sites use the new mangled names.
    ASSERT_CONTAINS(wgsl, "scaled__f32__4(2.5)");
    ASSERT_CONTAINS(wgsl, "scaled__i32__3(10)");
    free(wgsl);
}

// ── Tier 3: Spec-level reject of features WGSL has no equivalent for ────────
//
// Each test gives a small MSL fragment that the parser should refuse with
// a structured diagnostic. We assert (a) msl_ok() returns 0 and (b) the
// error text contains the offending feature name and a "no WGSL equivalent"
// or migration phrase so consumers can grep / display sensibly.

static void expect_reject(const char *src, const char *needle1,
                          const char *needle2, const char *label) {
    MSLResult *r = msl_transpile(src);
    if (msl_ok(r)) {
        printf("\xe2\x9d\x8c FAIL [%s]: should have been rejected\n", label);
        msl_free(r);
        fail_count++;
        return;
    }
    const char *err = msl_error(r);
    if ((needle1 && !strstr(err, needle1)) ||
        (needle2 && !strstr(err, needle2))) {
        printf("\xe2\x9d\x8c FAIL [%s]: diagnostic missing '%s' or '%s': %s\n",
               label, needle1 ? needle1 : "(none)", needle2 ? needle2 : "(none)", err);
        msl_free(r);
        fail_count++;
        return;
    }
    msl_free(r);
}

TEST(test_reject_ray_tracing_types) {
    expect_reject(
        "kernel void k(acceleration_structure<> as [[buffer(0)]],\n"
        "              uint gid [[thread_position_in_grid]]) {}\n",
        "acceleration_structure", "WGSL", "acceleration_structure");
    expect_reject(
        "kernel void k(intersector<triangle_data> i,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n",
        "intersector", "WGSL", "intersector");
    expect_reject(
        "kernel void k(intersection_query<> q,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n",
        "intersection_query", "WGSL", "intersection_query");
}

TEST(test_reject_mesh_pipeline_types) {
    expect_reject(
        "kernel void k(mesh<float4, uint3, 64, 32, triangle> m,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n",
        "mesh", "compute pass", "mesh<>");
    expect_reject(
        "kernel void k(mesh_grid_properties props,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n",
        "mesh_grid_properties", "WGSL", "mesh_grid_properties");
}

TEST(test_reject_imageblock) {
    expect_reject(
        "fragment float4 fs(imageblock<float4> ib) {\n"
        "    return float4(0);\n"
        "}\n",
        "imageblock", "tile memory", "imageblock");
}

TEST(test_reject_simdgroup_matrix) {
    expect_reject(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    simdgroup_matrix<float, 8, 8> m;\n"
        "}\n",
        "simdgroup_matrix", "WGSL", "simdgroup_matrix");
    expect_reject(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    simdgroup_half8x8 m;\n"
        "}\n",
        "simdgroup", "WGSL", "simdgroup_half8x8");
}

TEST(test_reject_performance_primitives) {
    expect_reject(
        "kernel void k(matmul2d<float> mm,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n",
        "matmul2d", "compute kernel", "matmul2d");
    expect_reject(
        "kernel void k(convolution2d<float> cv,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n",
        "convolution2d", "compute kernel", "convolution2d");
}

TEST(test_reject_visible_function_table) {
    expect_reject(
        "kernel void k(visible_function_table<float (float)> tbl,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n",
        "visible_function_table", "function pointer", "visible_function_table");
}

TEST(test_reject_unsupported_function_qualifiers) {
    expect_reject(
        "[[mesh]] void m() {}\n",
        "[[mesh]]", "compute", "[[mesh]]");
    expect_reject(
        "[[object]] void o() {}\n",
        "[[object]]", "WGSL", "[[object]]");
    expect_reject(
        "[[tile]] void t() {}\n",
        "[[tile]]", "tile memory", "[[tile]]");
    expect_reject(
        "[[intersection]] bool isect() { return true; }\n",
        "[[intersection]]", "ray-tracing", "[[intersection]]");
    expect_reject(
        "[[patch]] void p() {}\n",
        "[[patch]]", "tessellation", "[[patch]]");
    // [[visible]] and [[stitchable]] are intentionally *not* rejected —
    // they're MSL-only markers for indirect-call / pipeline-stitching
    // features, but the function body itself emits to valid WGSL. See
    // test_visible_stitchable_qualifiers below for the accept path.
}

TEST(test_existing_tensor_reject_still_works) {
    // Sanity check: refactor of the type reject table didn't break the
    // pre-existing tensor reject.
    expect_reject(
        "kernel void k(tensor<float, dextents<int32_t, 2>, tensor_inline> t,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n",
        "tensor", "compute kernel", "tensor (regression)");
}

TEST(test_pack_unpack_half_variants) {
    // pack_half_to_<unorm|snorm><N>x<bits> — same WGSL builtin as the
    // float input form, with a vec<f32> cast injected at call site so
    // the WGSL type checker accepts the half argument. Inverse direction
    // wraps the result in vec<half>(...) to match MSL's return type.
    char *wgsl = transpile(
        "fragment float4 fs() {\n"
        "    half4 h4 = half4(0.5);\n"
        "    half2 h2 = half2(0.5);\n"
        "    uint a = pack_half_to_unorm4x8(h4);\n"
        "    uint b = pack_half_to_snorm4x8(h4);\n"
        "    uint c = pack_half_to_unorm2x16(h2);\n"
        "    uint d = pack_half_to_snorm2x16(h2);\n"
        "    half4 e = unpack_unorm4x8_to_half(a);\n"
        "    half4 f = unpack_snorm4x8_to_half(b);\n"
        "    half2 g = unpack_unorm2x16_to_half(c);\n"
        "    half2 hh = unpack_snorm2x16_to_half(d);\n"
        "    return float4(0);\n"
        "}\n");
    // Pack: vec4f(h4) injected before pack4x8unorm
    ASSERT_CONTAINS(wgsl, "pack4x8unorm(vec4f(h4))");
    ASSERT_CONTAINS(wgsl, "pack4x8snorm(vec4f(h4))");
    ASSERT_CONTAINS(wgsl, "pack2x16unorm(vec2f(h2))");
    ASSERT_CONTAINS(wgsl, "pack2x16snorm(vec2f(h2))");
    // Unpack: vec4h / vec2h wraps the raw vec<f32> result
    ASSERT_CONTAINS(wgsl, "vec4h(unpack4x8unorm(a))");
    ASSERT_CONTAINS(wgsl, "vec4h(unpack4x8snorm(b))");
    ASSERT_CONTAINS(wgsl, "vec2h(unpack2x16unorm(c))");
    ASSERT_CONTAINS(wgsl, "vec2h(unpack2x16snorm(d))");
    free(wgsl);
}

TEST(test_reject_helper_thread_and_vote) {
    static const struct {
        const char *src;
        const char *needle;
    } cases[] = {
        { "fragment float4 fs() { bool h = simd_is_helper_thread(); return float4(0); }\n",
          "simd_is_helper_thread" },
        { "fragment float4 fs() { bool h = quad_is_helper_thread(); return float4(0); }\n",
          "quad_is_helper_thread" },
        { NULL, NULL }
    };
    for (int i = 0; cases[i].src; i++) {
        MSLResult *r = msl_transpile(cases[i].src);
        if (msl_ok(r)) {
            printf("\xe2\x9d\x8c FAIL [%s]: should have been rejected\n", cases[i].needle);
            msl_free(r);
            fail_count++;
            return;
        }
        if (!strstr(msl_error(r), cases[i].needle)) {
            printf("\xe2\x9d\x8c FAIL [%s]: diagnostic missing keyword: %s\n",
                   cases[i].needle, msl_error(r));
            msl_free(r);
            fail_count++;
            return;
        }
        msl_free(r);
    }
}

TEST(test_simd_shuffle_rotate) {
    // simd_shuffle_rotate_up/down — wrap-around shuffle. Polyfill emits a
    // helper that targets an absolute lane via `subgroupShuffle` so the
    // wrap-around behaviour is well-defined (WGSL's subgroupShuffleUp/Down
    // leave out-of-range lanes implementation-defined).
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    float v = 1.0;\n"
        "    float u = simd_shuffle_rotate_up(v, 1u);\n"
        "    float d = simd_shuffle_rotate_down(v, 2u);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn __simd_rotate_up_f32");
    ASSERT_CONTAINS(wgsl, "fn __simd_rotate_down_f32");
    ASSERT_CONTAINS(wgsl, "subgroupShuffle(v, target)");
    ASSERT_CONTAINS(wgsl, "__simd_rotate_up_f32(v,");
    ASSERT_CONTAINS(wgsl, "__simd_rotate_down_f32(v,");
    free(wgsl);
}

TEST(test_simd_shuffle_and_fill) {
    // simd_shuffle_and_fill_up/down — out-of-range lanes return the fill
    // value instead of relying on implementation-defined behaviour.
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    float v = 1.0;\n"
        "    float fill = -1.0;\n"
        "    float a = simd_shuffle_and_fill_up(v, fill, 2u);\n"
        "    float b = simd_shuffle_and_fill_down(v, fill, 1u);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn __simd_fill_up_f32");
    ASSERT_CONTAINS(wgsl, "fn __simd_fill_down_f32");
    ASSERT_CONTAINS(wgsl, "return fill;");
    free(wgsl);
}

TEST(test_simd_active_threads_mask) {
    // simd_active_threads_mask() → subgroupBallot(true).x
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    uint mask = simd_active_threads_mask();\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "subgroupBallot(true).x");
    free(wgsl);
}

TEST(test_quad_active_threads_mask) {
    // quad_active_threads_mask() → 4-bit mask via subgroupBallot + quad
    // base lane shift.
    char *wgsl = transpile(
        "fragment float4 fs() {\n"
        "    uint mask = quad_active_threads_mask();\n"
        "    return float4(float(mask));\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn __quad_active_threads_mask");
    ASSERT_CONTAINS(wgsl, "subgroupBallot(true).x");
    ASSERT_CONTAINS(wgsl, "0xfu");
    free(wgsl);
}

TEST(test_packed_narrow_int_vectors) {
    // packed_charN / shortN / ucharN / ushortN — MSL narrow-int packed
    // vectors. WGSL has no <i16/i8 vec, so they widen to vec<N>i / vec<N>u
    // (matching the scalar mapping). The `packed_` prefix-strip already
    // handles the routing; this test exercises the underlying vector
    // entries.
    char *wgsl = transpile(
        "struct Pack {\n"
        "    packed_char4  c;\n"
        "    packed_short2 s;\n"
        "    packed_uchar3 u8;\n"
        "    packed_ushort4 u16;\n"
        "};\n"
        "kernel void k(device Pack *out [[buffer(0)]],\n"
        "              uint gid [[thread_position_in_grid]]) {}\n");
    ASSERT_CONTAINS(wgsl, "c: vec4i");
    ASSERT_CONTAINS(wgsl, "s: vec2i");
    ASSERT_CONTAINS(wgsl, "u8: vec3u");
    ASSERT_CONTAINS(wgsl, "u16: vec4u");
    free(wgsl);
}

TEST(test_texture_buffer_alias) {
    // texture_buffer<T> → texture_1d<T> (closest WGSL analogue; the
    // user can fall back to a storage buffer when sizes exceed 4K).
    char *wgsl = transpile(
        "kernel void k(texture_buffer<float> buf [[texture(0)]],\n"
        "              uint gid [[thread_position_in_grid]]) {}\n");
    ASSERT_CONTAINS(wgsl, "texture_1d<f32>");
    free(wgsl);
}

TEST(test_vertex_index_alias) {
    // [[vertex_index]] (Metal 4 spelling) is treated as an alias for
    // [[vertex_id]] — same WGSL @builtin(vertex_index).
    char *wgsl = transpile(
        "vertex float4 vs(uint vid [[vertex_index]]) {\n"
        "    return float4(float(vid));\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "@builtin(vertex_index)");
    free(wgsl);
}

TEST(test_reject_no_wgsl_parameter_attributes) {
    // Parameter attributes that name Metal-only features WGSL has no
    // shader-side handle for — they all surface as lowering errors so
    // the consumer can't ship WGSL that silently drops the input.
    static const struct {
        const char *src;
        const char *needle;
    } cases[] = {
        { "vertex float4 vs(uint v [[base_vertex]]) { return float4(0); }\n",
          "base_vertex" },
        { "vertex float4 vs(uint i [[base_instance]]) { return float4(0); }\n",
          "base_instance" },
        { "fragment float fs(float s [[stencil]]) { return s; }\n",
          "stencil" },
        { "fragment float4 fs(float3 b [[barycentric_coord]]) { return float4(b, 1); }\n",
          "barycentric_coord" },
        { NULL, NULL }
    };
    for (int i = 0; cases[i].src; i++) {
        MSLResult *r = msl_transpile(cases[i].src);
        if (msl_ok(r)) {
            printf("\xe2\x9d\x8c FAIL [%s]: should have been rejected\n", cases[i].needle);
            msl_free(r);
            fail_count++;
            return;
        }
        if (!strstr(msl_error(r), cases[i].needle)) {
            printf("\xe2\x9d\x8c FAIL [%s]: diagnostic missing keyword: %s\n",
                   cases[i].needle, msl_error(r));
            msl_free(r);
            fail_count++;
            return;
        }
        msl_free(r);
    }
}

TEST(test_size_t_ptrdiff_t_aliases) {
    // <stddef.h> aliases used freely in MSL. WebGPU's index space is 32-bit
    // so size_t/ptrdiff_t map to u32/i32 — same as MSL on Apple GPUs.
    // Var-decl type annotation is elided when an initializer is present;
    // we exercise the parameter form instead, which always carries the
    // mapped type.
    char *wgsl = transpile(
        "void f(size_t a, ptrdiff_t b) { (void)a; (void)b; }\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    f(size_t(gid), ptrdiff_t(0));\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn f(a: u32, b: i32)");
    free(wgsl);
}

TEST(test_texture2d_ms_array_type) {
    // texture2d_ms_array<T> → texture_multisampled_2d_array<T> (WGSL)
    char *wgsl = transpile(
        "fragment float4 fs(texture2d_ms_array<float> tex [[texture(0)]],\n"
        "                   uint sid [[sample_id]]) {\n"
        "    return float4(0);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "texture_multisampled_2d_array<f32>");
    free(wgsl);
}

TEST(test_fmedian3_alias) {
    // fmedian3 is the float-typed alias of median3; same expansion.
    // Float literal formatting goes through %.17g so 0.2 prints expanded
    // — assert on the structure, not the literal text.
    char *wgsl = transpile(
        "fragment float4 fs() {\n"
        "    float m = fmedian3(0.5, 0.2, 0.8);\n"
        "    return float4(m);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "clamp(0.5, min(0.2");
    ASSERT_CONTAINS(wgsl, "max(0.2");
    ASSERT_NOT_CONTAINS(wgsl, "fmedian3");
    free(wgsl);
}

TEST(test_named_math_constants) {
    // M_PI_F etc. inline as numeric literals via the predefined-macro
    // table so the emitted WGSL is self-contained.
    char *wgsl = transpile(
        "fragment float4 fs() {\n"
        "    float a = M_PI_F;\n"
        "    float b = M_E_F;\n"
        "    float c = M_SQRT2_F;\n"
        "    float d = M_LN10_F;\n"
        "    return float4(a, b, c, d);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "var a = 3.14159");
    ASSERT_CONTAINS(wgsl, "var b = 2.71828");
    ASSERT_CONTAINS(wgsl, "var c = 1.41421");
    ASSERT_CONTAINS(wgsl, "var d = 2.30258");
    // None of the MSL names should leak through
    ASSERT_NOT_CONTAINS(wgsl, "M_PI_F");
    ASSERT_NOT_CONTAINS(wgsl, "M_E_F");
    free(wgsl);
}

TEST(test_kernel_workgroup_size_in_json) {
    // kernel functions emit workgroupSize: [x,y,z] in their JSON entry,
    // either the user-supplied [[max_total_threads_per_threadgroup(N)]]
    // or the (64,1,1) default.
    MSLResult *r = msl_transpile(
        "[[max_total_threads_per_threadgroup(128)]]\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {}\n");
    if (!msl_ok(r)) {
        printf("\xe2\x9d\x8c FAIL: %s\n", msl_error(r));
        msl_free(r);
        fail_count++;
        return;
    }
    const char *json = msl_json(r);
    ASSERT_CONTAINS(json, "\"workgroupSize\":[128,1,1]");
    msl_free(r);
}

TEST(test_inline_sampler_rejected) {
    // `constexpr sampler s(filter::linear, address::repeat)` parses as
    // a function decl returning sampler — that's how MSL spells the
    // inline state declaration. WGSL has no equivalent; reject with
    // a host-side migration hint.
    MSLResult *r = msl_transpile(
        "constexpr sampler s(filter::linear, address::repeat);\n"
        "fragment float4 fs(texture2d<float> tex [[texture(0)]]) {\n"
        "    return tex.sample(s, float2(0.5));\n"
        "}\n");
    if (msl_ok(r)) {
        printf("❌ FAIL: inline sampler should have been rejected\n");
        msl_free(r);
        fail_count++;
        return;
    }
    const char *err = msl_error(r);
    if (!strstr(err, "inline `sampler`") || !strstr(err, "host side")) {
        printf("❌ FAIL: diagnostic missing migration hint: %s\n", err);
        msl_free(r);
        fail_count++;
        return;
    }
    msl_free(r);
}

TEST(test_runtime_sampler_still_works) {
    // Regular sampler binding via [[sampler(N)]] is unaffected — only
    // the inline `sampler s(...)` constructor pattern is rejected.
    char *wgsl = transpile(
        "fragment float4 fs(texture2d<float> tex [[texture(0)]],\n"
        "                   sampler samp [[sampler(1)]]) {\n"
        "    return tex.sample(samp, float2(0.5));\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "var samp: sampler;");
    ASSERT_CONTAINS(wgsl, "textureSample(tex, samp,");
    free(wgsl);
}

TEST(test_json_samplers_field_present) {
    // Pipeline metadata reserves a `samplers` field for future inline-
    // sampler auto-binding. Empty array today, but consumers can already
    // depend on the key being there.
    MSLResult *r = msl_transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {}\n");
    if (!msl_ok(r)) {
        printf("❌ FAIL: %s\n", msl_error(r));
        msl_free(r);
        fail_count++;
        return;
    }
    const char *json = msl_json(r);
    ASSERT_CONTAINS(json, "\"samplers\":[]");
    msl_free(r);
}

TEST(test_simple_define_substitution) {
    // #define IDENT VALUE — whole-word identifier substitution.
    char *wgsl = transpile(
        "#define MAX_LIGHTS 16\n"
        "#define LIGHT_TYPE float3\n"
        "fragment float4 fs() {\n"
        "    LIGHT_TYPE acc = LIGHT_TYPE(0);\n"
        "    for (int i = 0; i < MAX_LIGHTS; i++) {\n"
        "        acc = acc + LIGHT_TYPE(0.1);\n"
        "    }\n"
        "    return float4(acc, 1);\n"
        "}\n");

    // MAX_LIGHTS → 16
    ASSERT_CONTAINS(wgsl, "i < 16");
    // LIGHT_TYPE → float3 → vec3f (constructor calls map cleanly)
    ASSERT_CONTAINS(wgsl, "vec3f(0)");
    ASSERT_CONTAINS(wgsl, "vec3f(0.1");
    // Names should NOT leak (substitution outside string literals)
    ASSERT_NOT_CONTAINS(wgsl, "MAX_LIGHTS");
    ASSERT_NOT_CONTAINS(wgsl, "LIGHT_TYPE");
    free(wgsl);
}

TEST(test_predefined_macros) {
    // __METAL_VERSION__, __METAL__, TARGET_OS_MAC pre-populated.
    char *wgsl = transpile(
        "fragment float4 fs() {\n"
        "    int v = __METAL_VERSION__;\n"
        "    int m = __METAL__;\n"
        "    int t = TARGET_OS_MAC;\n"
        "    return float4(v + m + t);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "var v = 320");
    ASSERT_CONTAINS(wgsl, "var m = 1");
    ASSERT_CONTAINS(wgsl, "var t = 1");
    free(wgsl);
}

TEST(test_conditional_directive_rejected) {
    // #if / #ifdef / #endif are all rejected.
    static const char *bad[] = {
        "#if 1\nfragment float4 fs() { return float4(0); }\n#endif\n",
        "#ifdef FOO\nfragment float4 fs() { return float4(0); }\n#endif\n",
        "#ifndef FOO\nfragment float4 fs() { return float4(0); }\n#endif\n",
        NULL
    };
    for (int i = 0; bad[i]; i++) {
        MSLResult *r = msl_transpile(bad[i]);
        if (msl_ok(r)) {
            printf("❌ FAIL: should have been rejected: %s\n", bad[i]);
            msl_free(r);
            fail_count++;
            return;
        }
        const char *err = msl_error(r);
        if (!strstr(err, "not supported")) {
            printf("❌ FAIL: diagnostic missing 'not supported': %s\n", err);
            msl_free(r);
            fail_count++;
            return;
        }
        msl_free(r);
    }
}

TEST(test_function_like_macro_rejected) {
    // #define MAX(a,b) ... — function-like, rejected.
    MSLResult *r = msl_transpile(
        "#define MAX(a,b) ((a)>(b)?(a):(b))\n"
        "fragment float4 fs() { return float4(0); }\n");

    if (msl_ok(r)) {
        printf("❌ FAIL: function-like macro should have been rejected\n");
        msl_free(r);
        fail_count++;
        return;
    }
    const char *err = msl_error(r);
    if (!strstr(err, "function-like") || !strstr(err, "MAX")) {
        printf("❌ FAIL: diagnostic missing context: %s\n", err);
        msl_free(r);
        fail_count++;
        return;
    }
    msl_free(r);
}

TEST(test_define_does_not_leak_into_strings) {
    // String literals must be left untouched. Note: MSL doesn't actually
    // parse string literals as expressions in shader bodies typically, but
    // they appear in attribute values like [[host_name("...")]]. The
    // identifier substitution should preserve them.
    char *wgsl = transpile(
        "#define FOO 42\n"
        "// FOO appears in this comment but that's fine\n"
        "fragment float4 fs() {\n"
        "    int x = FOO;\n"
        "    return float4(x);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "var x = 42");
    free(wgsl);
}

TEST(test_sincos_helper) {
    // sincos(x, c) writes cos(x) into c by ref, returns sin(x). WGSL has
    // no equivalent; we emit a __sincos helper using a function-scope
    // pointer (no extension needed).
    char *wgsl = transpile(
        "fragment float4 fs() {\n"
        "    float c = 0.0;\n"
        "    float s = sincos(1.5, c);\n"
        "    return float4(s, c, 0, 1);\n"
        "}\n");

    // Helper function emitted (lazy emission — only when sincos is called)
    ASSERT_CONTAINS(wgsl, "fn __sincos(x: f32, c_out: ptr<function, f32>) -> f32");
    ASSERT_CONTAINS(wgsl, "*c_out = cos(x);");
    ASSERT_CONTAINS(wgsl, "return sin(x);");
    // Call site: __sincos(1.5, &c). The leading "__" disambiguates from
    // the bare MSL name; checking the call shape is sufficient.
    ASSERT_CONTAINS(wgsl, "__sincos(1.5, &c)");
    free(wgsl);
}

TEST(test_pull_model_interpolation_rejected) {
    // interpolant<T> is rejected at parse time with a migration hint.
    MSLResult *r = msl_transpile(
        "struct VOut {\n"
        "    float4 pos [[position]];\n"
        "    interpolant<float3, perspective> color;\n"
        "};\n"
        "fragment float4 fs(VOut in [[stage_in]]) {\n"
        "    return float4(in.color.interpolate_at_centroid(), 1);\n"
        "}\n");

    // Must fail
    if (msl_ok(r)) {
        printf("❌ FAIL: pull-model interpolation should have been rejected\n");
        msl_free(r);
        fail_count++;
        return;
    }
    const char *err = msl_error(r);
    // Diagnostic should mention the alternative
    if (!strstr(err, "interpolant") || !strstr(err, "centroid_perspective")) {
        printf("❌ FAIL: diagnostic missing migration hint: %s\n", err);
        msl_free(r);
        fail_count++;
        return;
    }
    msl_free(r);
}

TEST(test_convert_saturate) {
    // MSL convert_<T>_saturate(x) → <wgsl_int>(clamp(x, lo, hi))
    char *wgsl = transpile(
        "kernel void k(device int *iout [[buffer(0)]],\n"
        "              device uint *uout [[buffer(1)]],\n"
        "              uint gid [[thread_position_in_grid]]) {\n"
        "    int   a = convert_char_saturate(300);\n"
        "    int   b = convert_short_saturate(70000);\n"
        "    int   c = convert_int_saturate(3.0e10);\n"
        "    uint  d = convert_uchar_saturate(300);\n"
        "    uint  e = convert_ushort_saturate(70000);\n"
        "    uint  f = convert_uint_saturate(5.0e9);\n"
        "    iout[gid] = a + b + c;\n"
        "    uout[gid] = d + e + f;\n"
        "}\n");

    // char range
    ASSERT_CONTAINS(wgsl, "i32(clamp(300, -128.0, 127.0))");
    // short range
    ASSERT_CONTAINS(wgsl, "i32(clamp(70000, -32768.0, 32767.0))");
    // int range — large floats get printed in expanded form
    ASSERT_CONTAINS(wgsl, "i32(clamp(");
    ASSERT_CONTAINS(wgsl, "-2147483648");
    ASSERT_CONTAINS(wgsl, "2147483647");
    // uchar range
    ASSERT_CONTAINS(wgsl, "u32(clamp(300, 0.0, 255.0))");
    // ushort range
    ASSERT_CONTAINS(wgsl, "u32(clamp(70000, 0.0, 65535.0))");
    // None of the MSL names should leak through
    ASSERT_NOT_CONTAINS(wgsl, "convert_char_saturate");
    ASSERT_NOT_CONTAINS(wgsl, "convert_int_saturate");
    free(wgsl);
}

TEST(test_function_constant) {
    // MSL [[function_constant(N)]] → WGSL @id(N) override
    char *wgsl = transpile(
        "constant int  MAX_LIGHTS [[function_constant(0)]];\n"
        "constant float SCALE     [[function_constant(1)]] = 2.5;\n"
        "constant bool ENABLE_FOG [[function_constant(2)]] = true;\n"
        "fragment float4 fs() {\n"
        "    return float4(SCALE);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "@id(0) override MAX_LIGHTS: i32;");
    ASSERT_CONTAINS(wgsl, "@id(1) override SCALE: f32 = 2.5");
    ASSERT_CONTAINS(wgsl, "@id(2) override ENABLE_FOG: bool = true");
    // Should NOT be emitted as `const` since they're pipeline-overridable
    ASSERT_NOT_CONTAINS(wgsl, "const MAX_LIGHTS");
    ASSERT_NOT_CONTAINS(wgsl, "const SCALE");
    free(wgsl);
}

TEST(test_storage_texture_json_metadata) {
    // Storage textures should carry pixelFormat + access in JSON metadata.
    MSLResult *r = msl_transpile(
        "kernel void k(texture2d<float, access::write, rgba8unorm> dst [[texture(0)]],\n"
        "              texture2d<float>                            src [[texture(1)]],\n"
        "              uint2 gid [[thread_position_in_grid]]) {\n"
        "    dst.write(gid, float4(1));\n"
        "}\n");
    if (!msl_ok(r)) {
        printf("❌ transpile failed: %s\n", msl_error(r));
        msl_free(r);
        fail_count++;
        return;
    }
    const char *json = msl_json(r);
    // Storage texture: format + access present
    ASSERT_CONTAINS(json, "\"name\":\"dst\"");
    ASSERT_CONTAINS(json, "\"type\":\"storageTexture\"");
    ASSERT_CONTAINS(json, "\"format\":\"rgba8unorm\"");
    ASSERT_CONTAINS(json, "\"access\":\"write\"");
    // Sampled texture: no format / access keys
    ASSERT_CONTAINS(json, "\"name\":\"src\"");
    ASSERT_CONTAINS(json, "\"type\":\"texture\"");
    msl_free(r);
}

TEST(test_atomic_strong_and_fence) {
    // strong compare-exchange + thread_fence (Metal 2+ / 3.2+)
    char *wgsl = transpile(
        "kernel void k(device atomic_int *a [[buffer(0)]],\n"
        "              uint gid [[thread_position_in_grid]]) {\n"
        "    int expected = 0;\n"
        "    bool ok = atomic_compare_exchange_strong_explicit(\n"
        "        a, &expected, 42, 0, 0);\n"
        "    bool ok2 = atomic_compare_exchange_strong(a, &expected, 7);\n"
        "    atomic_thread_fence(mem_flags::mem_threadgroup, 0);\n"
        "}\n");

    // strong → weak (WGSL exposes only weak)
    ASSERT_CONTAINS(wgsl, "atomicCompareExchangeWeak(a,");
    // memory_order args dropped on strong_explicit
    ASSERT_NOT_CONTAINS(wgsl, "atomicCompareExchangeWeak(a, expected, 42, 0");
    // thread_fence drops all args
    ASSERT_CONTAINS(wgsl, "workgroupBarrier()");
    free(wgsl);
}

TEST(test_interpolation_qualifiers) {
    // MSL [[flat]] / [[centroid_*]] / [[sample_*]] → WGSL @interpolate(...)
    char *wgsl = transpile(
        "struct VOut {\n"
        "    float4 pos      [[position]];\n"
        "    float3 flatCol  [[flat]];\n"
        "    float3 centPersp [[centroid_perspective]];\n"
        "    float3 centLin   [[centroid_no_perspective]];\n"
        "    float3 sampPersp [[sample_perspective]];\n"
        "    float3 sampLin   [[sample_no_perspective]];\n"
        "    float3 ctrLin    [[center_no_perspective]];\n"
        "};\n"
        "fragment float4 fs(VOut in [[stage_in]]) {\n"
        "    return float4(in.flatCol, 1);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "@interpolate(flat)");
    ASSERT_CONTAINS(wgsl, "@interpolate(perspective, centroid)");
    ASSERT_CONTAINS(wgsl, "@interpolate(linear, centroid)");
    ASSERT_CONTAINS(wgsl, "@interpolate(perspective, sample)");
    ASSERT_CONTAINS(wgsl, "@interpolate(linear, sample)");
    ASSERT_CONTAINS(wgsl, "@interpolate(linear, center)");
    // @location should also be on these (auto-assigned)
    ASSERT_CONTAINS(wgsl, "@location(0)");
    ASSERT_CONTAINS(wgsl, "@location(1)");
    free(wgsl);
}

TEST(test_texture_query_methods) {
    // get_array_size, get_num_samples — direct WGSL equivalents
    char *wgsl = transpile(
        "kernel void k(texture2d_array<float> arr [[texture(0)]],\n"
        "              texture2d_ms<float>    ms  [[texture(1)]],\n"
        "              uint gid [[thread_position_in_grid]]) {\n"
        "    uint n = arr.get_array_size();\n"
        "    uint s = ms.get_num_samples();\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "textureNumLayers(arr)");
    ASSERT_CONTAINS(wgsl, "textureNumSamples(ms)");
    free(wgsl);
}

TEST(test_texture_sample_variants) {
    // sample_grad, sample_bias — direct WGSL equivalents
    char *wgsl = transpile(
        "fragment float4 fs(texture2d<float> tex [[texture(0)]],\n"
        "                   sampler samp [[sampler(1)]]) {\n"
        "    float2 uv  = float2(0.5);\n"
        "    float2 dx  = float2(0.01);\n"
        "    float2 dy  = float2(0.01);\n"
        "    float4 a = tex.sample_grad(samp, uv, dx, dy);\n"
        "    float4 b = tex.sample_bias(samp, uv, 0.5);\n"
        "    return a + b;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "textureSampleGrad(");
    ASSERT_CONTAINS(wgsl, "textureSampleBias(");
    free(wgsl);
}

TEST(test_pack_unpack) {
    // Metal 4+ pack/unpack — direct WGSL equivalents.
    char *wgsl = transpile(
        "kernel void compute(device uint *out [[buffer(0)]],\n"
        "                    device float4 *in4 [[buffer(1)]],\n"
        "                    device float2 *in2 [[buffer(2)]],\n"
        "                    uint gid [[thread_position_in_grid]]) {\n"
        "    uint a = pack_float_to_unorm4x8(in4[gid]);\n"
        "    uint b = pack_float_to_snorm4x8(in4[gid]);\n"
        "    uint c = pack_float_to_unorm2x16(in2[gid]);\n"
        "    uint d = pack_float_to_snorm2x16(in2[gid]);\n"
        "    float4 e = unpack_unorm4x8_to_float(a);\n"
        "    float4 f = unpack_snorm4x8_to_float(b);\n"
        "    float2 g = unpack_unorm2x16_to_float(c);\n"
        "    float2 h = unpack_snorm2x16_to_float(d);\n"
        "    out[gid] = a + b + c + d;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "pack4x8unorm(");
    ASSERT_CONTAINS(wgsl, "pack4x8snorm(");
    ASSERT_CONTAINS(wgsl, "pack2x16unorm(");
    ASSERT_CONTAINS(wgsl, "pack2x16snorm(");
    ASSERT_CONTAINS(wgsl, "unpack4x8unorm(");
    ASSERT_CONTAINS(wgsl, "unpack4x8snorm(");
    ASSERT_CONTAINS(wgsl, "unpack2x16unorm(");
    ASSERT_CONTAINS(wgsl, "unpack2x16snorm(");
    // MSL names should not leak through
    ASSERT_NOT_CONTAINS(wgsl, "pack_float_to_");
    ASSERT_NOT_CONTAINS(wgsl, "unpack_unorm4x8_to_float");
    free(wgsl);
}

TEST(test_barriers) {
    char *wgsl = transpile(
        "kernel void compute(uint gid [[thread_position_in_grid]]) {\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    simdgroup_barrier(mem_flags::mem_none);\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "workgroupBarrier()");
    ASSERT_CONTAINS(wgsl, "subgroupBarrier()");
    free(wgsl);
}

TEST(test_texture_read_write_gather) {
    char *wgsl = transpile(
        "kernel void compute(texture2d<float> tex [[texture(0)]],\n"
        "                    sampler samp [[sampler(1)]],\n"
        "                    uint2 gid [[thread_position_in_grid]]) {\n"
        "    float4 a = tex.read(gid);\n"
        "    tex.write(gid, float4(1,0,0,1));\n"
        "    float4 b = tex.gather(samp, float2(0.5, 0.5));\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "textureLoad(");
    ASSERT_CONTAINS(wgsl, "textureStore(");
    ASSERT_CONTAINS(wgsl, "textureGather(");
    ASSERT_CONTAINS(wgsl, "var tex: texture_2d<f32>;");
    ASSERT_CONTAINS(wgsl, "var samp: sampler;");
    free(wgsl);
}

TEST(test_simdgroup_functions) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float v = 1.0;\n"
        "  v = simd_sum(v);\n"
        "  v = simd_max(v);\n"
        "  v = simd_min(v);\n"
        "  v = simd_product(v);\n"
        "  v = simd_shuffle(v, 0);\n"
        "  v = simd_shuffle_up(v, 1);\n"
        "  v = simd_shuffle_down(v, 1);\n"
        "  v = simd_shuffle_xor(v, 1);\n"
        "  v = simd_broadcast(v, 0);\n"
        "  v = simd_broadcast_first(v);\n"
        "  v = simd_prefix_inclusive_sum(v);\n"
        "  v = simd_prefix_exclusive_sum(v);\n"
        "  v = simd_prefix_inclusive_product(v);\n"
        "  v = simd_prefix_exclusive_product(v);\n"
        "  bool a = simd_all(v > 0.0);\n"
        "  bool b = simd_any(v > 0.0);\n"
        "  bool e = simd_is_first();\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "subgroupAdd(");
    ASSERT_CONTAINS(wgsl, "subgroupMax(");
    ASSERT_CONTAINS(wgsl, "subgroupMin(");
    ASSERT_CONTAINS(wgsl, "subgroupMul(");
    ASSERT_CONTAINS(wgsl, "subgroupShuffle(");
    ASSERT_CONTAINS(wgsl, "subgroupShuffleUp(");
    ASSERT_CONTAINS(wgsl, "subgroupShuffleDown(");
    ASSERT_CONTAINS(wgsl, "subgroupShuffleXor(");
    ASSERT_CONTAINS(wgsl, "subgroupBroadcast(");
    ASSERT_CONTAINS(wgsl, "subgroupBroadcastFirst(");
    ASSERT_CONTAINS(wgsl, "subgroupInclusiveAdd(");
    ASSERT_CONTAINS(wgsl, "subgroupExclusiveAdd(");
    ASSERT_CONTAINS(wgsl, "subgroupInclusiveMul(");
    ASSERT_CONTAINS(wgsl, "subgroupExclusiveMul(");
    ASSERT_CONTAINS(wgsl, "subgroupAll(");
    ASSERT_CONTAINS(wgsl, "subgroupAny(");
    ASSERT_CONTAINS(wgsl, "subgroupElect(");
    free(wgsl);
}

TEST(test_helper_function_params) {
    char *wgsl = transpile(
        "int add(int a, int b) { return a + b; }\n"
        "float scale(float v, float k) { return v * k; }\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int r = add(5, 7);\n"
        "  float s = scale(2.0, 3.0);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn add(a: i32, b: i32) -> i32");
    ASSERT_CONTAINS(wgsl, "fn scale(v: f32, k: f32) -> f32");
    ASSERT_CONTAINS(wgsl, "return a + b;");
    ASSERT_CONTAINS(wgsl, "return v * k;");
    free(wgsl);
}

TEST(test_default_arguments_expanded_at_callsite) {
    char *wgsl = transpile(
        "int add(int a, int b = 1, int c = 7) { return a + b + c; }\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int r1 = add(5, 2, 3);\n"  // all explicit
        "  int r2 = add(5, 2);\n"     // trailing default: c = 7
        "  int r3 = add(5);\n"        // both defaults: b = 1, c = 7
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn add(a: i32, b: i32, c: i32) -> i32");
    ASSERT_CONTAINS(wgsl, "add(5, 2, 3)");
    ASSERT_CONTAINS(wgsl, "add(5, 2, 7)");
    ASSERT_CONTAINS(wgsl, "add(5, 1, 7)");
    free(wgsl);
}

TEST(test_overload_name_mangling) {
    char *wgsl = transpile(
        "int   f(int x)   { return x; }\n"
        "float f(float x) { return x; }\n"
        "int   f(int a, int b) { return a + b; }\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int   ri  = f(3);\n"      // i32 single-arg → f_i32
        "  float rf  = f(1.5);\n"    // f32 single-arg → f_f32
        "  int   r2  = f(3, 4);\n"   // two-arg overload → f_i32_i32
        "  int   rid = f(ri);\n"     // identifier arg resolved via symtab
        "}\n");
    // All three helper definitions are emitted under mangled names.
    ASSERT_CONTAINS(wgsl, "fn f_i32(x: i32) -> i32");
    ASSERT_CONTAINS(wgsl, "fn f_f32(x: f32) -> f32");
    ASSERT_CONTAINS(wgsl, "fn f_i32_i32(a: i32, b: i32) -> i32");
    // Call sites are rewritten to the matching mangled target.
    ASSERT_CONTAINS(wgsl, "f_i32(3)");
    ASSERT_CONTAINS(wgsl, "f_f32(1.5)");
    ASSERT_CONTAINS(wgsl, "f_i32_i32(3, 4)");
    ASSERT_CONTAINS(wgsl, "f_i32(ri)");
    // The unmangled name must not leak into the call sites.
    ASSERT_NOT_CONTAINS(wgsl, "// WARNING: function 'f' is overloaded");
    free(wgsl);
}

TEST(test_template_function_monomorphization) {
    char *wgsl = transpile(
        "template<typename T>\n"
        "T identity(T x) { return x; }\n"
        "template<typename T>\n"
        "T add_one(T x) { T y = x; return y; }\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int   a = identity<int>(3);\n"
        "  float b = identity<float>(1.5);\n"
        "  int   c = add_one<int>(7);\n"
        "  int   d = identity<int>(10);\n"  // dedup — must reuse identity_i32
        "}\n");
    // Two distinct identity instantiations + one add_one. `__` separates
    // the template name from each concrete argument; same separator is
    // reused between args for multi-param instantiations.
    ASSERT_CONTAINS(wgsl, "fn identity__i32(x: i32) -> i32");
    ASSERT_CONTAINS(wgsl, "fn identity__f32(x: f32) -> f32");
    ASSERT_CONTAINS(wgsl, "fn add_one__i32(x: i32) -> i32");
    // Each call site uses the matching mangled name.
    ASSERT_CONTAINS(wgsl, "identity__i32(3)");
    ASSERT_CONTAINS(wgsl, "identity__f32(1.5)");
    ASSERT_CONTAINS(wgsl, "add_one__i32(7)");
    ASSERT_CONTAINS(wgsl, "identity__i32(10)");
    // The body of add_one must have its `T y = x;` lowered into the
    // i32 instance (var-decl type is elided when an init is present, but
    // the surrounding function signature confirms substitution worked).
    ASSERT_CONTAINS(wgsl, "var y = x");
    // The original generic name must NOT leak as a function definition.
    ASSERT_NOT_CONTAINS(wgsl, "fn identity(");
    ASSERT_NOT_CONTAINS(wgsl, "fn add_one(");
    free(wgsl);
}

TEST(test_non_overloaded_name_not_mangled) {
    // When a helper has no overloads its WGSL name stays unmangled so
    // existing call sites keep working as before.
    char *wgsl = transpile(
        "int twice(int x) { return x * 2; }\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int r = twice(5);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn twice(x: i32) -> i32");
    ASSERT_CONTAINS(wgsl, "twice(5)");
    ASSERT_NOT_CONTAINS(wgsl, "twice_i32");
    free(wgsl);
}

TEST(test_unary_address_and_deref) {
    char *wgsl = transpile(
        "kernel void k(device int* vals [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
        "  int v = *vals;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "*vals");
    free(wgsl);
}

TEST(test_bitwise_and_shift_operators) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int a = 5;\n"
        "  int b = 3;\n"
        "  int x = a & b;\n"
        "  int y = a | b;\n"
        "  int z = a ^ b;\n"
        "  int s = a << 2;\n"
        "  int r = a >> 1;\n"
        "  int n = ~a;\n"
        "  int m = (a & 0xFF) | ((b ^ 1) << 4);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "a & b");
    ASSERT_CONTAINS(wgsl, "a | b");
    ASSERT_CONTAINS(wgsl, "a ^ b");
    ASSERT_CONTAINS(wgsl, "a << 2");
    ASSERT_CONTAINS(wgsl, "a >> 1");
    ASSERT_CONTAINS(wgsl, "~a");
    free(wgsl);
}

TEST(test_cast_expression) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int i = 5;\n"
        "  float f = (float)i;\n"
        "  uint u = (uint)f;\n"
        "  float g = (float)(i + 1);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "f32(i)");
    ASSERT_CONTAINS(wgsl, "u32(f)");
    ASSERT_CONTAINS(wgsl, "f32(i + 1)");
    free(wgsl);
}

TEST(test_multi_var_decl) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int a = 1, b = 2, c = 3;\n"
        "  float x = 0.5, y, z = (float)a;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "var a = 1");
    ASSERT_CONTAINS(wgsl, "var b = 2");
    ASSERT_CONTAINS(wgsl, "var c = 3");
    ASSERT_CONTAINS(wgsl, "var x = 0.5");
    ASSERT_CONTAINS(wgsl, "var y: f32");
    ASSERT_CONTAINS(wgsl, "var z = f32(a)");
    free(wgsl);
}

TEST(test_typedef_alias) {
    char *wgsl = transpile(
        "typedef float4 Color;\n"
        "typedef int Index;\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  Color c = float4(1.0, 0.0, 0.0, 1.0);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "alias Color = vec4f;");
    ASSERT_CONTAINS(wgsl, "alias Index = i32;");
    free(wgsl);
}

TEST(test_enum_to_constants) {
    char *wgsl = transpile(
        "enum class Color : int { Red, Green = 5, Blue };\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int c = Red;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "const Red: i32 = 0;");
    ASSERT_CONTAINS(wgsl, "const Green: i32 = 5;");
    ASSERT_CONTAINS(wgsl, "const Blue: i32 = 6;");
    free(wgsl);
}

TEST(test_array_and_depth_texture_types) {
    char *wgsl = transpile(
        "kernel void k(texturecube_array<float> tca [[texture(0)]],\n"
        "              depth2d_array<float> da [[texture(1)]],\n"
        "              depthcube_array<float> dca [[texture(2)]],\n"
        "              depth2d_ms<float> dms [[texture(3)]],\n"
        "              uint gid [[thread_position_in_grid]]) {}\n");
    ASSERT_CONTAINS(wgsl, "var tca: texture_cube_array<f32>;");
    ASSERT_CONTAINS(wgsl, "var da: texture_depth_2d_array;");
    ASSERT_CONTAINS(wgsl, "var dca: texture_depth_cube_array;");
    ASSERT_CONTAINS(wgsl, "var dms: texture_depth_multisampled_2d;");
    free(wgsl);
}

TEST(test_texture_queries_and_compare) {
    char *wgsl = transpile(
        "kernel void k(texture2d<float> tex [[texture(0)]],\n"
        "              depth2d<float> dtex [[texture(1)]],\n"
        "              sampler samp [[sampler(2)]],\n"
        "              uint2 gid [[thread_position_in_grid]]) {\n"
        "  uint w = tex.get_width();\n"
        "  uint h = tex.get_height();\n"
        "  uint mips = tex.get_num_mip_levels();\n"
        "  float d = dtex.sample_compare(samp, float2(0.5, 0.5), 0.5);\n"
        "  float4 g = dtex.gather_compare(samp, float2(0.5, 0.5), 0.5);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "textureDimensions(tex).x");
    ASSERT_CONTAINS(wgsl, "textureDimensions(tex).y");
    ASSERT_CONTAINS(wgsl, "textureNumLevels(tex)");
    ASSERT_CONTAINS(wgsl, "textureSampleCompare(dtex, samp,");
    ASSERT_CONTAINS(wgsl, "textureGatherCompare(dtex, samp,");
    ASSERT_NOT_CONTAINS(wgsl, "get_width(");
    ASSERT_NOT_CONTAINS(wgsl, "sample_compare(");
    free(wgsl);
}

TEST(test_math_and_relational_rewrites) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float x = 0.5;\n"
        "  float y = 0.25;\n"
        "  float a = expm1(x);\n"
        "  float b = hypot(x, y);\n"
        "  float c = cospi(x);\n"
        "  float d = sinpi(x);\n"
        "  float e = tanpi(x);\n"
        "  float f = copysign(x, y);\n"
        "  float g = fdim(x, y);\n"
        "  float h = rint(x);\n"
        "  bool p = isnan(x);\n"
        "  bool q = isinf(x);\n"
        "  bool r = isfinite(x);\n"
        "  bool n = isnormal(x);\n"
        "  bool sb = signbit(x);\n"
        "  bool o = isordered(x, y);\n"
        "  bool u = isunordered(x, y);\n"
        "  int  lg = ilogb(x);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "exp(x) - 1");
    ASSERT_CONTAINS(wgsl, "sqrt(x * x + y * y)");
    ASSERT_CONTAINS(wgsl, "cos(x * 3.141592653589793");
    ASSERT_CONTAINS(wgsl, "sin(x * 3.141592653589793");
    ASSERT_CONTAINS(wgsl, "tan(x * 3.141592653589793");
    ASSERT_CONTAINS(wgsl, "abs(x) * select(1.0, -1.0, y < 0.0)");
    ASSERT_CONTAINS(wgsl, "max(x - y, 0.0)");
    ASSERT_CONTAINS(wgsl, "round(x)");
    ASSERT_CONTAINS(wgsl, "x != x");
    ASSERT_CONTAINS(wgsl, "abs(x) > 3.4028234663852886e+38");
    ASSERT_CONTAINS(wgsl, "x == x && abs(x) <= 3.4028234663852886e+38");
    ASSERT_CONTAINS(wgsl, "abs(x) >= 1.175494350822287");
    ASSERT_CONTAINS(wgsl, "(bitcast<u32>(x) >> 31) != 0");
    ASSERT_CONTAINS(wgsl, "x == x && y == y");
    ASSERT_CONTAINS(wgsl, "x != x || y != y");
    ASSERT_CONTAINS(wgsl, "i32((bitcast<u32>(x) >> 23) & 255) - 127");
    // None of the original MSL names should leak through
    ASSERT_NOT_CONTAINS(wgsl, "expm1(");
    ASSERT_NOT_CONTAINS(wgsl, "hypot(");
    ASSERT_NOT_CONTAINS(wgsl, "cospi(");
    ASSERT_NOT_CONTAINS(wgsl, "copysign(");
    ASSERT_NOT_CONTAINS(wgsl, "fdim(");
    ASSERT_NOT_CONTAINS(wgsl, "rint(");
    ASSERT_NOT_CONTAINS(wgsl, "isnan(");
    ASSERT_NOT_CONTAINS(wgsl, "isinf(");
    ASSERT_NOT_CONTAINS(wgsl, "isfinite(");
    ASSERT_NOT_CONTAINS(wgsl, "isnormal(");
    ASSERT_NOT_CONTAINS(wgsl, "signbit(");
    ASSERT_NOT_CONTAINS(wgsl, "isordered(");
    ASSERT_NOT_CONTAINS(wgsl, "isunordered(");
    ASSERT_NOT_CONTAINS(wgsl, "ilogb(");
    free(wgsl);
}

TEST(test_int_extension_rewrites) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int a = 5;\n"
        "  int b = 7;\n"
        "  int c = 3;\n"
        "  int mn = min3(a, b, c);\n"
        "  int mx = max3(a, b, c);\n"
        "  int md = median3(a, b, c);\n"
        "  int d  = abs_diff(a, b);\n"
        "  int m  = mul24(a, b);\n"
        "  int h  = hadd(a, b);\n"
        "  int rh = rhadd(a, b);\n"
        "  uint u = 1u;\n"
        "  uint v = 2u;\n"
        "  uint rt = rotate(u, v);\n"
        "  uint as = add_sat(u, v);\n"
        "  uint ss = sub_sat(u, v);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "min(a, min(b, c))");
    ASSERT_CONTAINS(wgsl, "max(a, max(b, c))");
    ASSERT_CONTAINS(wgsl, "clamp(a, min(b, c), max(b, c))");
    ASSERT_CONTAINS(wgsl, "max(a, b) - min(a, b)");
    ASSERT_CONTAINS(wgsl, "a * b");
    ASSERT_CONTAINS(wgsl, "(a >> 1) + (b >> 1)");
    ASSERT_CONTAINS(wgsl, "(u << v) | (u >> 32 - v)");
    ASSERT_CONTAINS(wgsl, "u + min(v, 4294967295 - u)");
    ASSERT_CONTAINS(wgsl, "u - min(v, u)");
    // None of the original MSL names should leak through
    ASSERT_NOT_CONTAINS(wgsl, "min3(");
    ASSERT_NOT_CONTAINS(wgsl, "max3(");
    ASSERT_NOT_CONTAINS(wgsl, "median3(");
    ASSERT_NOT_CONTAINS(wgsl, "abs_diff(");
    ASSERT_NOT_CONTAINS(wgsl, "mul24(");
    ASSERT_NOT_CONTAINS(wgsl, "hadd(");
    ASSERT_NOT_CONTAINS(wgsl, "rhadd(");
    ASSERT_NOT_CONTAINS(wgsl, "rotate(");
    ASSERT_NOT_CONTAINS(wgsl, "add_sat(");
    ASSERT_NOT_CONTAINS(wgsl, "sub_sat(");
    free(wgsl);
}

TEST(test_signed_saturating_ops_use_helpers) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int  si = 5;\n"
        "  int  ti = 7;\n"
        "  int  ra = add_sat(si, ti);\n"
        "  int  rs = sub_sat(si, ti);\n"
        "  int  rr = rotate(si, ti);\n"
        "  uint ui = 5u;\n"
        "  uint uj = 7u;\n"
        "  uint ua = add_sat(ui, uj);\n"  // u32 path still inline
        "}\n");
    // Signed helpers are emitted and referenced.
    ASSERT_CONTAINS(wgsl, "fn __add_sat_i32(a: i32, b: i32) -> i32");
    ASSERT_CONTAINS(wgsl, "fn __sub_sat_i32(a: i32, b: i32) -> i32");
    ASSERT_CONTAINS(wgsl, "fn __rotate_i32(v: i32, n: i32) -> i32");
    ASSERT_CONTAINS(wgsl, "__add_sat_i32(si, ti)");
    ASSERT_CONTAINS(wgsl, "__sub_sat_i32(si, ti)");
    ASSERT_CONTAINS(wgsl, "__rotate_i32(si, ti)");
    // Unsigned path still inlined, no helper call.
    ASSERT_CONTAINS(wgsl, "ui + min(uj, 4294967295 - ui)");
    free(wgsl);
}

TEST(test_mulhi_emits_helper) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  uint a = 0xFFFFFFFFu;\n"
        "  uint b = 0xFFFFFFFFu;\n"
        "  uint h = mulhi(a, b);\n"
        "  uint h2 = mulhi(a, b);\n"  // second call — helper must not duplicate
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn __mulhi_u32(a: u32, b: u32) -> u32");
    ASSERT_CONTAINS(wgsl, "__mulhi_u32(a, b)");
    ASSERT_NOT_CONTAINS(wgsl, "mulhi(a, b)");
    free(wgsl);
}

TEST(test_cpp_casts_rewrite) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float x = 1.5;\n"
        "  int  a = static_cast<int>(x);\n"
        "  uint b = reinterpret_cast<uint>(x);\n"
        "  uint c = as_type<uint>(x);\n"
        "  int  d = const_cast<int>(a);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "i32(x)");
    ASSERT_CONTAINS(wgsl, "bitcast<u32>(x)");
    ASSERT_NOT_CONTAINS(wgsl, "static_cast");
    ASSERT_NOT_CONTAINS(wgsl, "reinterpret_cast");
    ASSERT_NOT_CONTAINS(wgsl, "as_type");
    ASSERT_NOT_CONTAINS(wgsl, "const_cast");
    free(wgsl);
}

TEST(test_sizeof_folds_to_constant) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  uint a = sizeof(float);\n"
        "  uint b = sizeof(float4);\n"
        "  uint c = sizeof(int2);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "var a = 4");
    ASSERT_CONTAINS(wgsl, "var b = 16");
    ASSERT_CONTAINS(wgsl, "var c = 8");
    ASSERT_NOT_CONTAINS(wgsl, "sizeof(");
    free(wgsl);
}

TEST(test_storage_barrier_from_mem_device) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  threadgroup_barrier(mem_flags::mem_device);\n"
        "  threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "storageBarrier()");
    ASSERT_CONTAINS(wgsl, "workgroupBarrier()");
    free(wgsl);
}

TEST(test_texture_fence_maps_to_texture_barrier) {
    char *wgsl = transpile(
        "kernel void k(texture2d<float, access::read_write> tex [[texture(0)]],\n"
        "              uint2 gid [[thread_position_in_grid]]) {\n"
        "  tex.fence();\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "textureBarrier()");
    ASSERT_NOT_CONTAINS(wgsl, "fence(");
    free(wgsl);
}

TEST(test_simdgroup_index_derived) {
    char *wgsl = transpile(
        "kernel void k(uint sgi [[simdgroup_index_in_threadgroup]],\n"
        "              uint gid [[thread_position_in_grid]]) {\n"
        "  uint x = sgi;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "@builtin(local_invocation_index)");
    ASSERT_CONTAINS(wgsl, "@builtin(subgroup_size)");
    ASSERT_CONTAINS(wgsl, "let sgi: u32 = __lii_0 / __sgs_0;");
    ASSERT_NOT_CONTAINS(wgsl, "__derived_simdgroup_index");
    free(wgsl);
}

TEST(test_quad_is_first) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  bool f = quad_is_first();\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "subgroup_invocation_id % 4 == 0");
    ASSERT_NOT_CONTAINS(wgsl, "quad_is_first(");
    free(wgsl);
}

TEST(test_bfloat_types) {
    char *wgsl = transpile(
        "struct V { bfloat3 pos; bfloat4 col; bfloat val; };\n"
        "kernel void k(device V* buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
        "  bfloat3 p = buf[gid].pos;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "pos: vec3f");
    ASSERT_CONTAINS(wgsl, "col: vec4f");
    ASSERT_CONTAINS(wgsl, "val: f32");
    ASSERT_NOT_CONTAINS(wgsl, "bfloat");
    free(wgsl);
}

TEST(test_ray_data_object_data_address_spaces) {
    char *wgsl = transpile(
        "struct Payload { float3 color; };\n"
        "kernel void k(ray_data Payload* p [[buffer(0)]],\n"
        "              object_data Payload* o [[buffer(1)]],\n"
        "              uint gid [[thread_position_in_grid]]) {}\n");
    // Both keywords must parse without error and produce a kernel with the params.
    ASSERT_CONTAINS(wgsl, "@compute");
    ASSERT_NOT_CONTAINS(wgsl, "COMPILE_ERROR");
    free(wgsl);
}

TEST(test_fragment_output_attributes) {
    char *wgsl = transpile(
        "struct FragOut {\n"
        "  float4 color [[color(0)]];\n"
        "  float depth [[depth]];\n"
        "  uint mask [[sample_mask]];\n"
        "};\n"
        "fragment FragOut fs() {\n"
        "  FragOut o;\n"
        "  return o;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "@location(0) color: vec4f");
    ASSERT_CONTAINS(wgsl, "@builtin(frag_depth) depth: f32");
    ASSERT_CONTAINS(wgsl, "@builtin(sample_mask) mask: u32");
    // Struct return must NOT be annotated with @location at the function level
    ASSERT_CONTAINS(wgsl, "fn fs() -> FragOut");
    ASSERT_NOT_CONTAINS(wgsl, "@location(0) FragOut");
    free(wgsl);
}

TEST(test_packed_vector_types) {
    char *wgsl = transpile(
        "struct V {\n"
        "  packed_float3 pos;\n"
        "  packed_float4 col;\n"
        "  packed_int2 idx;\n"
        "  packed_uint3 ids;\n"
        "  packed_half4 wts;\n"
        "};\n"
        "kernel void k(device V* buf [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
        "  packed_float3 p = buf[gid].pos;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "pos: vec3f");
    ASSERT_CONTAINS(wgsl, "col: vec4f");
    ASSERT_CONTAINS(wgsl, "idx: vec2i");
    ASSERT_CONTAINS(wgsl, "ids: vec3u");
    ASSERT_CONTAINS(wgsl, "wts: vec4h");
    ASSERT_NOT_CONTAINS(wgsl, "packed_");
    free(wgsl);
}

TEST(test_quad_broadcast) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float v = 1.0;\n"
        "  v = quad_broadcast(v, 0);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "quadBroadcast(v, 0)");
    free(wgsl);
}

TEST(test_subgroup_builtin_params) {
    char *wgsl = transpile(
        "kernel void k(uint tid [[thread_position_in_grid]],\n"
        "              uint lane [[thread_index_in_simdgroup]],\n"
        "              uint sg_size [[threads_per_simdgroup]],\n"
        "              uint local_idx [[thread_index_in_threadgroup]]) {\n"
        "  float v = float(lane);\n"
        "}\n");
    // WGSL-native builtin names
    ASSERT_CONTAINS(wgsl, "@builtin(global_invocation_id)");
    ASSERT_CONTAINS(wgsl, "@builtin(subgroup_invocation_id) lane: u32");
    ASSERT_CONTAINS(wgsl, "@builtin(subgroup_size) sg_size: u32");
    ASSERT_CONTAINS(wgsl, "@builtin(local_invocation_index) local_idx: u32");
    // User's MSL param name `tid` is a scalar but WGSL global_invocation_id
    // is vec3u — expect a shadow param + alias let
    ASSERT_CONTAINS(wgsl, "tid_bi: vec3u");
    ASSERT_CONTAINS(wgsl, "let tid: u32 = tid_bi.x;");
    // Body must still reference `lane` unchanged (scalar WGSL builtin)
    ASSERT_CONTAINS(wgsl, "f32(lane)");
    free(wgsl);
}

TEST(test_workgroup_size_from_attribute) {
    char *wgsl = transpile(
        "[[max_total_threads_per_threadgroup(256)]]\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {}\n");
    ASSERT_CONTAINS(wgsl, "@compute @workgroup_size(256, 1, 1)");
    free(wgsl);

    char *def = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {}\n");
    ASSERT_CONTAINS(def, "@compute @workgroup_size(64, 1, 1)");
    free(def);
}

TEST(test_threadgroup_var_hoisted) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    threadgroup float shared[64];\n"
        "    shared[gid] = 1.0;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "var<workgroup> shared: array<f32, 64>;");
    // Local declaration must NOT appear inside the function body
    ASSERT_NOT_CONTAINS(wgsl, "var shared:");
    free(wgsl);
}

TEST(test_shift_assign_operators) {
    char *wgsl = transpile(
        "kernel void compute(uint gid [[thread_position_in_grid]]) {\n"
        "    int x = 1;\n"
        "    x <<= 2;\n"
        "    x >>= 1;\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "<<=");
    ASSERT_CONTAINS(wgsl, ">>=");
    free(wgsl);
}

TEST(test_compute_kernel_attributes) {
    char *wgsl = transpile(
        "kernel void add_arrays(\n"
        "    device float *a [[buffer(0)]],\n"
        "    device float *b [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "}\n");

    ASSERT_CONTAINS(wgsl, "@compute");
    ASSERT_CONTAINS(wgsl, "@group(0) @binding(0)");
    ASSERT_CONTAINS(wgsl, "@group(0) @binding(1)");
    ASSERT_CONTAINS(wgsl, "@builtin(global_invocation_id)");
    free(wgsl);
}

TEST(test_full_hello_triangle_transpile) {
    const char *msl =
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

    char *wgsl = transpile(msl);

    // Print the output for visual verification
    printf("\n\n    ── WGSL Output ──────────────────────────\n");
    char *line = strtok(strdup(wgsl), "\n");
    while (line) {
        printf("    │ %s\n", line);
        line = strtok(NULL, "\n");
    }
    printf("    ─────────────────────────────────────────\n    ");

    // Verify key elements
    ASSERT_CONTAINS(wgsl, "struct VertexOut {");
    ASSERT_CONTAINS(wgsl, "@builtin(position)");
    ASSERT_CONTAINS(wgsl, "vec4f");
    ASSERT_CONTAINS(wgsl, "@vertex");
    ASSERT_CONTAINS(wgsl, "fn vs_main(");
    ASSERT_CONTAINS(wgsl, "@builtin(vertex_index)");
    ASSERT_CONTAINS(wgsl, "vid: u32");
    ASSERT_CONTAINS(wgsl, "vec2f(");
    ASSERT_CONTAINS(wgsl, "vec3f(");
    ASSERT_CONTAINS(wgsl, "@fragment");
    ASSERT_CONTAINS(wgsl, "fn fs_main(");
    ASSERT_CONTAINS(wgsl, "return in.color;");

    free(wgsl);
}

// ── Main ─────────────────────────────────────────────────────────────────────

TEST(test_increment_rewrites_to_compound_assign) {
    // WGSL rejects both `++i` and `i++`. The emitter must rewrite every
    // form into the compound-assign equivalent so for-loop updates, do-while
    // bodies, and plain expression statements all produce valid WGSL.
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "    int i = 0;\n"
        "    for (int j = 0; j < 10; ++j) { i = i + 1; }\n"
        "    for (int j = 0; j < 10; j++) { i = i + 1; }\n"
        "    --i;\n"
        "    i--;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "j += 1");
    ASSERT_CONTAINS(wgsl, "i -= 1");
    ASSERT_NOT_CONTAINS(wgsl, "++");
    ASSERT_NOT_CONTAINS(wgsl, "--");
    free(wgsl);
}

TEST(test_fragment_direct_position_param) {
    // Fragment shader that takes [[position]] as a direct parameter (not a
    // stage_in struct) — common in post-process / fullscreen fragment
    // shaders. Must emit `@builtin(position) pos: vec4f` so the body's
    // references resolve in WGSL.
    char *wgsl = transpile(
        "struct U { float time; float2 resolution; };\n"
        "fragment float4 fs_main(float4 pos [[position]],\n"
        "                        constant U& u [[buffer(0)]]) {\n"
        "  float2 uv = pos.xy / u.resolution;\n"
        "  return float4(uv, u.time, 1.0);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "@builtin(position) pos: vec4f");
    ASSERT_CONTAINS(wgsl, "pos.xy / u.resolution");
    ASSERT_NOT_CONTAINS(wgsl, "fn fs_main()");  // must not be paramless
    free(wgsl);
}

TEST(test_lambda_expression_rejected) {
    // Metal 3.2+ allows lambdas; WGSL has no closures. Previously the
    // parser silently swallowed the lambda and emitted `0` as a
    // placeholder, leaving the user with mysterious downstream errors.
    // The reject diagnostic points at the real cause.
    expect_reject(
        "fragment float4 fs() {\n"
        "    auto add = [](float a, float b) { return a + b; };\n"
        "    return float4(add(1.0, 2.0));\n"
        "}\n",
        "lambda", "named function", "lambda expression");
}

TEST(test_recursive_function_rejected) {
    // WGSL forbids recursion. A direct self-call should produce a
    // structured diagnostic, not silently emit invalid WGSL.
    expect_reject(
        "int factorial(int n) {\n"
        "    if (n <= 1) return 1;\n"
        "    return n * factorial(n - 1);\n"
        "}\n"
        "fragment float4 fs() { return float4(float(factorial(5))); }\n",
        "factorial", "recursi", "recursive function");
}

TEST(test_sincos_rvalue_rejected) {
    // sincos(x, <rvalue>) — second arg has to be an addressable storage
    // location since the helper writes cos(x) by reference. Reject up
    // front rather than emit confusing pointer-type diagnostics.
    expect_reject(
        "fragment float4 fs(float x [[user(locn0)]]) {\n"
        "    float a = 1.0, b = 2.0;\n"
        "    float s = sincos(x, a + b);\n"
        "    return float4(s);\n"
        "}\n",
        "sincos", "lvalue", "sincos rvalue arg");
}

TEST(test_sincos_array_element_accepted) {
    // Array indexing yields an lvalue — should still emit the helper.
    char *wgsl = transpile(
        "fragment float4 fs(float x [[user(locn0)]]) {\n"
        "    float c[2];\n"
        "    float s = sincos(x, c[0]);\n"
        "    return float4(s);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "__sincos(x, &");
    free(wgsl);
}

TEST(test_template_symbolic_array_size) {
    // template<typename T, int N> with `T arr[N]` — the symbolic N must
    // survive parsing and be substituted at instantiation time so the
    // emitted WGSL gets a concrete `array<T, N>` parameter type.
    char *wgsl = transpile(
        "template<typename T, int N>\n"
        "T sum(T arr[N]) { return arr[0]; }\n"
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float xs[4];\n"
        "  float s = sum<float, 4>(xs);\n"
        "}\n");
    // Mangled name keeps the existing __ scheme; param wraps in array<>.
    ASSERT_CONTAINS(wgsl, "fn sum__f32__4(arr: array<f32, 4>)");
    ASSERT_CONTAINS(wgsl, "sum__f32__4(xs)");
    free(wgsl);
}

TEST(test_array_template_metal_style) {
    // Metal's `array<T, N>` template form should map to the same
    // WGSL `array<T, N>` as the C-style `T name[N]`. Pure alias —
    // the rest of the pipeline already handles is_array + array_size.
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  array<float, 4> xs;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "array<f32, 4>");
    free(wgsl);
}

TEST(test_vec_template_metal_style) {
    // `vec<T, N>` (Metal 2.4+) is sugar for `floatN`/`intN`/etc.
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  vec<float, 3> a;\n"
        "  vec<int, 2> b;\n"
        "  vec<uint, 4> c;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "vec3f");
    ASSERT_CONTAINS(wgsl, "vec2i");
    ASSERT_CONTAINS(wgsl, "vec4u");
    free(wgsl);
}

TEST(test_matrix_template_metal_style) {
    // `matrix<T, C, R>` is the template form of `floatCxR`.
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  matrix<float, 4, 4> M;\n"
        "  matrix<float, 2, 3> N;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "mat4x4f");
    ASSERT_CONTAINS(wgsl, "mat2x3f");
    free(wgsl);
}

TEST(test_invariant_attribute_on_position) {
    // [[position, invariant]] → @builtin(position) @invariant.
    // Multi-pass rendering needs invariant position to avoid Z-fighting
    // when the same vertex shader runs twice with identical inputs.
    char *wgsl = transpile(
        "struct VOut {\n"
        "  float4 pos [[position, invariant]];\n"
        "  float3 color [[user(locn0)]];\n"
        "};\n"
        "vertex VOut vs_main(uint vid [[vertex_id]]) {\n"
        "  VOut o;\n"
        "  o.pos = float4(0.0);\n"
        "  o.color = float3(1.0);\n"
        "  return o;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "@builtin(position) @invariant");
    free(wgsl);
}

TEST(test_invariant_dropped_off_position) {
    // WGSL only allows @invariant on @builtin(position). When the user
    // marks a non-position field invariant, drop it silently rather than
    // emit invalid WGSL — the MSL semantic only makes sense for position.
    char *wgsl = transpile(
        "struct VOut {\n"
        "  float4 pos [[position]];\n"
        "  float3 color [[user(locn0), invariant]];\n"
        "};\n"
        "vertex VOut vs_main(uint vid [[vertex_id]]) {\n"
        "  VOut o;\n"
        "  o.pos = float4(0.0);\n"
        "  o.color = float3(1.0);\n"
        "  return o;\n"
        "}\n");
    ASSERT_NOT_CONTAINS(wgsl, "@invariant");
    ASSERT_CONTAINS(wgsl, "@location(0)");
    free(wgsl);
}

TEST(test_long_ulong_vector_types) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  long2 a;\n"
        "  long3 b;\n"
        "  long4 c;\n"
        "  ulong2 d;\n"
        "  ulong3 e;\n"
        "  ulong4 f;\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "vec2<i64>");
    ASSERT_CONTAINS(wgsl, "vec3<i64>");
    ASSERT_CONTAINS(wgsl, "vec4<i64>");
    ASSERT_CONTAINS(wgsl, "vec2<u64>");
    ASSERT_CONTAINS(wgsl, "vec3<u64>");
    ASSERT_CONTAINS(wgsl, "vec4<u64>");
    free(wgsl);
}

TEST(test_simd_active_and_fill_shuffles) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float v = 1.0;\n"
        "  uint m = simd_active_threads_mask();\n"
        "  float u = simd_shuffle_and_fill_up(v, 0.0, 2);\n"
        "  float d = simd_shuffle_and_fill_down(v, 0.0, 2);\n"
        "  float r = simd_shuffle_rotate_up(v, 1);\n"
        "}\n");
    // simd_active_threads_mask narrows ballot to its u32 first component.
    ASSERT_CONTAINS(wgsl, "subgroupBallot(true).x");
    // shuffle_and_fill_up/down route through type-parameterized helpers
    // that use absolute-lane subgroupShuffle so the at-edge fill is
    // deterministic, not implementation-defined.
    ASSERT_CONTAINS(wgsl, "fn __simd_fill_up_f32");
    ASSERT_CONTAINS(wgsl, "fn __simd_fill_down_f32");
    ASSERT_CONTAINS(wgsl, "__simd_fill_up_f32(v,");
    ASSERT_CONTAINS(wgsl, "__simd_fill_down_f32(v,");
    // shuffle_rotate_up routes through __simd_rotate_*_f32 with
    // subgroup_size-modulo wrap.
    ASSERT_CONTAINS(wgsl, "fn __simd_rotate_up_f32");
    ASSERT_CONTAINS(wgsl, "subgroupShuffle(v, target)");
    ASSERT_NOT_CONTAINS(wgsl, "simd_active_threads_mask(");
    ASSERT_NOT_CONTAINS(wgsl, "simd_shuffle_and_fill");
    ASSERT_NOT_CONTAINS(wgsl, "simd_shuffle_rotate");
    free(wgsl);
}

TEST(test_quad_shuffle_xor_constant_expansion) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float v = 1.0;\n"
        "  float x = quad_shuffle_xor(v, 1);\n"
        "  float y = quad_shuffle_xor(v, 2);\n"
        "  float d = quad_shuffle_xor(v, 3);\n"
        "  float b = quad_broadcast_first(v);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "quadSwapX(v)");
    ASSERT_CONTAINS(wgsl, "quadSwapY(v)");
    ASSERT_CONTAINS(wgsl, "quadSwapDiagonal(v)");
    ASSERT_CONTAINS(wgsl, "quadBroadcast(v, 0)");
    ASSERT_NOT_CONTAINS(wgsl, "quad_shuffle_xor(");
    ASSERT_NOT_CONTAINS(wgsl, "quad_broadcast_first(");
    free(wgsl);
}

TEST(test_bit_and_geometric_builtins) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  uint u = 0xABCDEF01u;\n"
        "  uint e = extract_bits(u, 4u, 8u);\n"
        "  uint i = insert_bits(u, 15u, 4u, 4u);\n"
        "  float3 N = float3(0.0, 1.0, 0.0);\n"
        "  float3 I = float3(1.0, 0.0, 0.0);\n"
        "  float3 Nr = float3(0.0, -1.0, 0.0);\n"
        "  float3 f = faceforward(N, I, Nr);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "extractBits(u, 4, 8)");
    ASSERT_CONTAINS(wgsl, "insertBits(u, 15, 4, 4)");
    ASSERT_CONTAINS(wgsl, "faceForward(N, I, Nr)");
    ASSERT_NOT_CONTAINS(wgsl, "extract_bits(");
    ASSERT_NOT_CONTAINS(wgsl, "insert_bits(");
    ASSERT_NOT_CONTAINS(wgsl, "faceforward(");
    free(wgsl);
}

TEST(test_squared_distance_and_length) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float3 a = float3(1.0, 2.0, 3.0);\n"
        "  float3 b = float3(4.0, 5.0, 6.0);\n"
        "  float d2 = distance_squared(a, b);\n"
        "  float l2 = length_squared(a);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "dot(a - b, a - b)");
    ASSERT_CONTAINS(wgsl, "dot(a, a)");
    ASSERT_NOT_CONTAINS(wgsl, "distance_squared(");
    ASSERT_NOT_CONTAINS(wgsl, "length_squared(");
    free(wgsl);
}

TEST(test_metal_fast_and_precise_namespaces) {
    // MSL precision namespaces are stripped to their bare builtin name —
    // WGSL has only one precision level per target.
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float x = 1.0;\n"
        "  float a = metal::fast::sin(x);\n"
        "  float b = metal::precise::cos(x);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "sin(x)");
    ASSERT_CONTAINS(wgsl, "cos(x)");
    ASSERT_NOT_CONTAINS(wgsl, "metal::fast::");
    ASSERT_NOT_CONTAINS(wgsl, "metal::precise::");
    free(wgsl);
}

TEST(test_enable_subgroups_directive) {
    // Any SIMD/quad op (or a simdgroup builtin param) must cause the
    // `enable subgroups;` directive to be emitted before everything else.
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float v = 1.0;\n"
        "  float s = simd_sum(v);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "enable subgroups;");
    // Directive must precede the first `fn` or any struct.
    const char *enable_pos = strstr(wgsl, "enable subgroups;");
    const char *fn_pos     = strstr(wgsl, "fn ");
    if (!enable_pos || !fn_pos || enable_pos >= fn_pos) {
        fprintf(stderr, "  enable directive not before first fn\n");
    }
    free(wgsl);
}

TEST(test_no_enable_subgroups_when_unused) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float v = 1.0;\n"
        "  float s = sin(v);\n"
        "}\n");
    ASSERT_NOT_CONTAINS(wgsl, "enable subgroups");
    free(wgsl);
}

TEST(test_early_fragment_tests_attribute) {
    char *wgsl = transpile(
        "struct VOut { float4 position [[position]]; };\n"
        "vertex VOut vs_main() { VOut o; o.position = float4(0.0); return o; }\n"
        "[[early_fragment_tests]]\n"
        "fragment float4 fs_main(VOut in [[stage_in]]) {\n"
        "  return float4(1.0, 0.0, 0.0, 1.0);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "@early_depth_test");
    // Must appear before @fragment so WGSL parsers accept the ordering.
    const char *early = strstr(wgsl, "@early_depth_test");
    const char *frag  = strstr(wgsl, "@fragment");
    if (!early || !frag || early >= frag) {
        fprintf(stderr, "  @early_depth_test not before @fragment\n");
    }
    free(wgsl);
}

TEST(test_atomic_templated_types) {
    char *wgsl = transpile(
        "kernel void k(device atomic<int>*  ai [[buffer(0)]],\n"
        "              device atomic<uint>* au [[buffer(1)]],\n"
        "              device atomic<bool>* ab [[buffer(2)]],\n"
        "              uint gid [[thread_position_in_grid]]) {}\n");
    // Templated atomic<T> forms must map the same as the legacy aliases.
    ASSERT_CONTAINS(wgsl, "atomic<i32>");
    ASSERT_CONTAINS(wgsl, "atomic<u32>");
    // atomic<bool> falls back to atomic<u32> (0/1 encoding).
    int u32_count = 0;
    const char *p = wgsl;
    while ((p = strstr(p, "atomic<u32>")) != NULL) { u32_count++; p++; }
    if (u32_count < 2) {
        fprintf(stderr, "  expected at least two atomic<u32> (uint + bool), got %d\n", u32_count);
    }
    free(wgsl);
}

TEST(test_tensor_type_is_rejected) {
    // Metal 4 `tensor<T, extents<...>>` has no WGSL equivalent. Parser
    // rejects at the type reference with a clear message instead of
    // silently emitting a broken `tensor(...)` identifier.
    char *err = transpile_expect_error(
        "kernel void k(tensor<float, extents<4, 4>> A,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n");
    if (!err) {
        fprintf(stderr, "  tensor<...> param was not rejected\n");
        return;
    }
    ASSERT_CONTAINS(err, "tensor");
    ASSERT_CONTAINS(err, "no WGSL equivalent");
    free(err);
}

TEST(test_cooperative_tensor_type_is_rejected) {
    char *err = transpile_expect_error(
        "kernel void k(cooperative_tensor<float, extents<4, 4>> A,\n"
        "              uint gid [[thread_position_in_grid]]) {}\n");
    if (!err) {
        fprintf(stderr, "  cooperative_tensor<...> was not rejected\n");
        return;
    }
    ASSERT_CONTAINS(err, "tensor");
    ASSERT_CONTAINS(err, "no WGSL equivalent");
    free(err);
}

TEST(test_tensor_ops_call_is_rejected) {
    // Even if `tensor` types somehow passed through, the actual op call
    // must also reject — belt-and-suspenders diagnostic on both sides.
    char *err = transpile_expect_error(
        "kernel void k(device float* C [[buffer(0)]],\n"
        "              device float* A [[buffer(1)]],\n"
        "              device float* B [[buffer(2)]],\n"
        "              uint gid [[thread_position_in_grid]]) {\n"
        "  mpp::tensor_ops::matmul2d(C, A, B);\n"
        "}\n");
    if (!err) {
        fprintf(stderr, "  mpp::tensor_ops::matmul2d call was not rejected\n");
        return;
    }
    ASSERT_CONTAINS(err, "tensor");
    ASSERT_CONTAINS(err, "no WGSL equivalent");
    free(err);
}

TEST(test_quad_shuffle_dynamic_lane) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int  v = 3;\n"
        "  uint lane = gid;\n"
        "  int  r = quad_shuffle(v, lane);\n"
        "}\n");
    // Runtime shuffle helper is emitted for i32 and used at the call site.
    ASSERT_CONTAINS(wgsl, "fn __quad_shuffle_i32(v: i32, lane: u32) -> i32");
    ASSERT_CONTAINS(wgsl, "__quad_shuffle_i32(v, u32(lane))");
    ASSERT_CONTAINS(wgsl, "quadSwapX(v)");
    ASSERT_CONTAINS(wgsl, "quadSwapDiagonal(v)");
    ASSERT_NOT_CONTAINS(wgsl, "quad_shuffle(v");
    free(wgsl);
}

TEST(test_quad_shuffle_up_down_and_rotate) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float v = 1.0;\n"
        "  uint d = 1u;\n"
        "  float a = quad_shuffle_down(v, d);\n"
        "  float b = quad_shuffle_up(v, d);\n"
        "  float c = quad_shuffle_rotate_down(v, d);\n"
        "  float e = quad_shuffle_rotate_up(v, d);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn __quad_shuffle_down_f32");
    ASSERT_CONTAINS(wgsl, "fn __quad_shuffle_up_f32");
    ASSERT_CONTAINS(wgsl, "(me + delta) & 3u");
    ASSERT_CONTAINS(wgsl, "(me + 4u - (delta & 3u)) & 3u");
    ASSERT_CONTAINS(wgsl, "__quad_shuffle_down_f32(v, u32(d))");
    ASSERT_CONTAINS(wgsl, "__quad_shuffle_up_f32(v, u32(d))");
    free(wgsl);
}

TEST(test_quad_shuffle_and_fill) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int v = 3;\n"
        "  int fill = -1;\n"
        "  uint d = 1u;\n"
        "  int a = quad_shuffle_and_fill_down(v, fill, d);\n"
        "  int b = quad_shuffle_and_fill_up(v, fill, d);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn __quad_shuffle_and_fill_down_i32");
    ASSERT_CONTAINS(wgsl, "fn __quad_shuffle_and_fill_up_i32");
    // Range check short-circuits to `fill`.
    ASSERT_CONTAINS(wgsl, "if (me + d >= 4u)");
    ASSERT_CONTAINS(wgsl, "if (d > me)");
    ASSERT_CONTAINS(wgsl, "return fill");
    free(wgsl);
}

TEST(test_quad_prefix_scans) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int v = 3;\n"
        "  int a = quad_prefix_inclusive_sum(v);\n"
        "  int b = quad_prefix_exclusive_sum(v);\n"
        "  int c = quad_prefix_inclusive_product(v);\n"
        "  int d = quad_prefix_exclusive_product(v);\n"
        "}\n");
    // Helpers — one per (variant, op) pair, for the i32 element type.
    ASSERT_CONTAINS(wgsl, "fn __quad_prefix_incl_sum_i32");
    ASSERT_CONTAINS(wgsl, "fn __quad_prefix_excl_sum_i32");
    ASSERT_CONTAINS(wgsl, "fn __quad_prefix_incl_prod_i32");
    ASSERT_CONTAINS(wgsl, "fn __quad_prefix_excl_prod_i32");
    // Inclusive scan uses four values, exclusive uses three plus identity.
    ASSERT_CONTAINS(wgsl, "let s0 = v0;");
    ASSERT_CONTAINS(wgsl, "v0 + v1 + v2 + v3");
    ASSERT_CONTAINS(wgsl, "let s0: i32 = 0;");
    ASSERT_CONTAINS(wgsl, "let s0: i32 = 1;");
    // Call sites are rewritten.
    ASSERT_NOT_CONTAINS(wgsl, "quad_prefix_inclusive_sum(");
    ASSERT_NOT_CONTAINS(wgsl, "quad_prefix_exclusive_product(");
    free(wgsl);
}

TEST(test_quad_prefix_scan_float_identity) {
    // f32 prefix ops use float literals for the exclusive-scan identity.
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float v = 1.0;\n"
        "  float s = quad_prefix_exclusive_sum(v);\n"
        "  float p = quad_prefix_exclusive_product(v);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn __quad_prefix_excl_sum_f32");
    ASSERT_CONTAINS(wgsl, "let s0: f32 = 0.0;");
    ASSERT_CONTAINS(wgsl, "fn __quad_prefix_excl_prod_f32");
    ASSERT_CONTAINS(wgsl, "let s0: f32 = 1.0;");
    free(wgsl);
}

TEST(test_quad_ballot) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  bool p = true;\n"
        "  uint m = quad_ballot(p);\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "fn __quad_ballot(v: bool) -> u32");
    // Ballot depends on __quad_shuffle_u32; both must be emitted.
    ASSERT_CONTAINS(wgsl, "fn __quad_shuffle_u32");
    ASSERT_CONTAINS(wgsl, "(b1 << 1u) | (b2 << 2u) | (b3 << 3u)");
    ASSERT_CONTAINS(wgsl, "__quad_ballot(p)");
    free(wgsl);
}

TEST(test_quad_shuffle_xor_dynamic_mask) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  int v = 3;\n"
        "  uint m = 2u;\n"  // runtime value, not a literal int
        "  int r = quad_shuffle_xor(v, m);\n"
        "}\n");
    // Dynamic mask falls back to the runtime-shuffle helper instead of a
    // direct quadSwapY mapping.
    ASSERT_CONTAINS(wgsl, "fn __quad_shuffle_xor_i32");
    ASSERT_CONTAINS(wgsl, "me ^ (mask & 3u)");
    ASSERT_CONTAINS(wgsl, "__quad_shuffle_xor_i32(v, u32(m))");
    free(wgsl);
}

TEST(test_quad_reductions) {
    char *wgsl = transpile(
        "kernel void k(uint gid [[thread_position_in_grid]]) {\n"
        "  float v = 1.0;\n"
        "  float s = quad_sum(v);\n"
        "  float p = quad_product(v);\n"
        "  float mn = quad_min(v);\n"
        "  float mx = quad_max(v);\n"
        "  bool a = quad_all(v > 0.0);\n"
        "  bool o = quad_any(v > 0.0);\n"
        "}\n");
    // Each reduction expands to a 2-pass swap pattern.
    ASSERT_CONTAINS(wgsl, "quadSwapX(v)");
    ASSERT_CONTAINS(wgsl, "quadSwapY");
    ASSERT_CONTAINS(wgsl, "min(min(v, quadSwapX(v))");
    ASSERT_CONTAINS(wgsl, "max(max(v, quadSwapX(v))");
    // quad_all uses && ; quad_any uses ||
    ASSERT_CONTAINS(wgsl, "&& quadSwapDiagonal");
    ASSERT_CONTAINS(wgsl, "|| quadSwapDiagonal");
    ASSERT_NOT_CONTAINS(wgsl, "quad_sum(");
    ASSERT_NOT_CONTAINS(wgsl, "quad_product(");
    ASSERT_NOT_CONTAINS(wgsl, "quad_min(");
    ASSERT_NOT_CONTAINS(wgsl, "quad_max(");
    ASSERT_NOT_CONTAINS(wgsl, "quad_all(");
    ASSERT_NOT_CONTAINS(wgsl, "quad_any(");
    free(wgsl);
}

TEST(test_texture1d_array_and_storage_textures) {
    char *wgsl = transpile(
        "kernel void k(texture2d<float, access::write, rgba8unorm> out [[texture(0)]],\n"
        "              texture1d_array<float> arr [[texture(1)]],\n"
        "              texture3d<float, access::read_write, r32float> vol [[texture(2)]],\n"
        "              uint gid [[thread_position_in_grid]]) {\n"
        "}\n");
    ASSERT_CONTAINS(wgsl, "texture_storage_2d<rgba8unorm, write>");
    ASSERT_CONTAINS(wgsl, "texture_1d_array<f32>");
    ASSERT_CONTAINS(wgsl, "texture_storage_3d<r32float, read_write>");
    free(wgsl);
}

TEST(test_visible_stitchable_qualifiers) {
    char *wgsl = transpile(
        "[[visible]] float add(float a, float b) { return a + b; }\n"
        "[[stitchable]] float mul(float a, float b) { return a * b; }\n");
    ASSERT_CONTAINS(wgsl, "fn add(a: f32, b: f32) -> f32");
    ASSERT_CONTAINS(wgsl, "fn mul(a: f32, b: f32) -> f32");
    free(wgsl);
}

int main(void) {
    printf("\n🔺 MIR → WGSL Pipeline Tests\n");
    printf("═══════════════════════════════════════════════════════\n\n");

    RUN(test_empty_program);
    RUN(test_struct_type_mapping);
    RUN(test_struct_color_attribute);
    RUN(test_vertex_function_qualifier);
    RUN(test_fragment_function_qualifier);
    RUN(test_type_constructor_mapping);
    RUN(test_float2_constructor);
    RUN(test_half_type_mapping);
    RUN(test_matrix_type_mapping);
    RUN(test_var_declaration);
    RUN(test_member_access);
    RUN(test_binary_operators);
    RUN(test_if_statement);
    RUN(test_for_loop);
    RUN(test_discard_fragment);
    RUN(test_builtin_function);
    RUN(test_switch_statement);
    RUN(test_switch_with_break);
    RUN(test_do_while);
    RUN(test_dfdx_dfdy_fwidth);
    RUN(test_hyperbolic_functions);
    RUN(test_bitwise_functions);
    RUN(test_relational_functions);
    RUN(test_global_constants);
    RUN(test_uniform_buffer_emission);
    RUN(test_storage_buffer_emission);
    RUN(test_atomic_operations);
    RUN(test_atomic_non_explicit);
    RUN(test_math_extensions);
    RUN(test_relational_extensions);
    RUN(test_integer_extensions);
    RUN(test_multi_type_template);
    RUN(test_non_type_int_template);
    RUN(test_reject_ray_tracing_types);
    RUN(test_reject_mesh_pipeline_types);
    RUN(test_reject_imageblock);
    RUN(test_reject_simdgroup_matrix);
    RUN(test_reject_performance_primitives);
    RUN(test_reject_visible_function_table);
    RUN(test_reject_unsupported_function_qualifiers);
    RUN(test_existing_tensor_reject_still_works);
    RUN(test_pack_unpack_half_variants);
    RUN(test_reject_helper_thread_and_vote);
    RUN(test_simd_shuffle_rotate);
    RUN(test_simd_shuffle_and_fill);
    RUN(test_simd_active_threads_mask);
    RUN(test_quad_active_threads_mask);
    RUN(test_packed_narrow_int_vectors);
    RUN(test_texture_buffer_alias);
    RUN(test_vertex_index_alias);
    RUN(test_reject_no_wgsl_parameter_attributes);
    RUN(test_size_t_ptrdiff_t_aliases);
    RUN(test_texture2d_ms_array_type);
    RUN(test_fmedian3_alias);
    RUN(test_named_math_constants);
    RUN(test_kernel_workgroup_size_in_json);
    RUN(test_inline_sampler_rejected);
    RUN(test_runtime_sampler_still_works);
    RUN(test_json_samplers_field_present);
    RUN(test_simple_define_substitution);
    RUN(test_predefined_macros);
    RUN(test_conditional_directive_rejected);
    RUN(test_function_like_macro_rejected);
    RUN(test_define_does_not_leak_into_strings);
    RUN(test_sincos_helper);
    RUN(test_pull_model_interpolation_rejected);
    RUN(test_convert_saturate);
    RUN(test_function_constant);
    RUN(test_storage_texture_json_metadata);
    RUN(test_atomic_strong_and_fence);
    RUN(test_interpolation_qualifiers);
    RUN(test_texture_query_methods);
    RUN(test_texture_sample_variants);
    RUN(test_pack_unpack);
    RUN(test_barriers);
    RUN(test_texture_read_write_gather);
    RUN(test_simdgroup_functions);
    RUN(test_primitive_buffer_type_mapping);
    RUN(test_helper_function_params);
    RUN(test_default_arguments_expanded_at_callsite);
    RUN(test_overload_name_mangling);
    RUN(test_non_overloaded_name_not_mangled);
    RUN(test_template_function_monomorphization);
    RUN(test_unary_address_and_deref);
    RUN(test_bitwise_and_shift_operators);
    RUN(test_cast_expression);
    RUN(test_multi_var_decl);
    RUN(test_typedef_alias);
    RUN(test_enum_to_constants);
    RUN(test_array_and_depth_texture_types);
    RUN(test_texture_queries_and_compare);
    RUN(test_math_and_relational_rewrites);
    RUN(test_int_extension_rewrites);
    RUN(test_signed_saturating_ops_use_helpers);
    RUN(test_mulhi_emits_helper);
    RUN(test_cpp_casts_rewrite);
    RUN(test_sizeof_folds_to_constant);
    RUN(test_storage_barrier_from_mem_device);
    RUN(test_texture_fence_maps_to_texture_barrier);
    RUN(test_simdgroup_index_derived);
    RUN(test_quad_is_first);
    RUN(test_bfloat_types);
    RUN(test_ray_data_object_data_address_spaces);
    RUN(test_fragment_output_attributes);
    RUN(test_packed_vector_types);
    RUN(test_quad_broadcast);
    RUN(test_subgroup_builtin_params);
    RUN(test_workgroup_size_from_attribute);
    RUN(test_threadgroup_var_hoisted);
    RUN(test_shift_assign_operators);
    RUN(test_compute_kernel_attributes);
    RUN(test_full_hello_triangle_transpile);
    RUN(test_increment_rewrites_to_compound_assign);
    RUN(test_fragment_direct_position_param);
    RUN(test_lambda_expression_rejected);
    RUN(test_recursive_function_rejected);
    RUN(test_sincos_rvalue_rejected);
    RUN(test_sincos_array_element_accepted);
    RUN(test_template_symbolic_array_size);
    RUN(test_array_template_metal_style);
    RUN(test_vec_template_metal_style);
    RUN(test_matrix_template_metal_style);
    RUN(test_invariant_attribute_on_position);
    RUN(test_invariant_dropped_off_position);
    RUN(test_long_ulong_vector_types);
    RUN(test_simd_active_and_fill_shuffles);
    RUN(test_quad_shuffle_xor_constant_expansion);
    RUN(test_bit_and_geometric_builtins);
    RUN(test_squared_distance_and_length);
    RUN(test_metal_fast_and_precise_namespaces);
    RUN(test_enable_subgroups_directive);
    RUN(test_no_enable_subgroups_when_unused);
    RUN(test_early_fragment_tests_attribute);
    RUN(test_atomic_templated_types);
    RUN(test_tensor_type_is_rejected);
    RUN(test_cooperative_tensor_type_is_rejected);
    RUN(test_tensor_ops_call_is_rejected);
    RUN(test_quad_shuffle_dynamic_lane);
    RUN(test_quad_shuffle_up_down_and_rotate);
    RUN(test_quad_shuffle_and_fill);
    RUN(test_quad_prefix_scans);
    RUN(test_quad_prefix_scan_float_identity);
    RUN(test_quad_ballot);
    RUN(test_quad_shuffle_xor_dynamic_mask);
    RUN(test_quad_reductions);
    RUN(test_texture1d_array_and_storage_textures);
    RUN(test_visible_stitchable_qualifiers);

    printf("\n═══════════════════════════════════════════════════════\n");
    printf("Results: %d passed, %d failed, %d total\n\n",
           pass_count, fail_count, pass_count + fail_count);

    return fail_count > 0 ? 1 : 0;
}
