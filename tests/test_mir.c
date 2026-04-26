// test_msl_mir.c — MIR Emitter Unit Tests
// ──────────────────────────────────────────────────────────────────────────────
// Tests that msl_compile() produces correct WGSL + MIR JSON from MSL source.
// ──────────────────────────────────────────────────────────────────────────────

#include "metal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ── Test framework ───────────────────────────────────────────────────────────

static int tests_passed = 0;
static int tests_failed = 0;

#define TEST(name) \
    static void test_##name(void); \
    static void run_##name(void) { \
        printf("  %-50s", #name); \
        test_##name(); \
        printf(" ✅ PASS\n"); \
        tests_passed++; \
    } \
    static void test_##name(void)

#define ASSERT(cond) do { \
    if (!(cond)) { \
        printf(" ❌ FAIL\n    Assertion failed: %s\n    at %s:%d\n", \
               #cond, __FILE__, __LINE__); \
        tests_failed++; \
        return; \
    } \
} while (0)

#define ASSERT_STR(haystack, needle) do { \
    if (!strstr((haystack), (needle))) { \
        printf(" ❌ FAIL\n    Expected to find: \"%s\"\n    In: %.200s...\n    at %s:%d\n", \
               (needle), (haystack), __FILE__, __LINE__); \
        tests_failed++; \
        return; \
    } \
} while (0)

#define ASSERT_NO_STR(haystack, needle) do { \
    if (strstr((haystack), (needle))) { \
        printf(" ❌ FAIL\n    Expected NOT to find: \"%s\"\n    In: %.200s...\n    at %s:%d\n", \
               (needle), (haystack), __FILE__, __LINE__); \
        tests_failed++; \
        return; \
    } \
} while (0)

// ── Helper: compile and return MIR JSON ──────────────────────────────────────

static MSLResult *compile(const char *msl) {
    MSLResult *r = msl_transpile(msl);
    if (!msl_ok(r)) {
        printf(" ❌ FAIL\n    Compile failed: %s\n", msl_error(r));
        tests_failed++;
    }
    return r;
}

// ═════════════════════════════════════════════════════════════════════════════
// ── Tests ───────────────────────────────────────────────────────────────────
// ═════════════════════════════════════════════════════════════════════════════

TEST(basic_compile) {
    const char *msl =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "struct VertexOut {\n"
        "  float4 position [[position]];\n"
        "  float4 color [[color(0)]];\n"
        "};\n"
        "vertex VertexOut vs_main(uint vid [[vertex_id]]) {\n"
        "  VertexOut out;\n"
        "  return out;\n"
        "}\n"
        "fragment float4 fs_main(VertexOut in [[stage_in]]) {\n"
        "  return in.color;\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT(msl_wgsl(r) != NULL);
    ASSERT(msl_json(r) != NULL);
    ASSERT(msl_wgsl_len(r) > 0);
    ASSERT(msl_json_len(r) > 0);

    // Check WGSL
    ASSERT_STR(msl_wgsl(r), "@vertex");
    ASSERT_STR(msl_wgsl(r), "@fragment");
    ASSERT_STR(msl_wgsl(r), "fn vs_main");
    ASSERT_STR(msl_wgsl(r), "fn fs_main");

    // Check MIR JSON
    ASSERT_STR(msl_json(r), "\"version\":2");
    ASSERT_STR(msl_json(r), "\"vertexEntry\":\"vs_main\"");
    ASSERT_STR(msl_json(r), "\"fragmentEntry\":\"fs_main\"");

    msl_free(r);
}

TEST(struct_extraction) {
    const char *msl =
        "struct VertexOut {\n"
        "  float4 position [[position]];\n"
        "  float3 normal;\n"
        "  float2 uv [[attribute(1)]];\n"
        "};\n"
        "vertex VertexOut v(uint vid [[vertex_id]]) { VertexOut o; return o; }\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);

    // struct name
    ASSERT_STR(msl_json(r), "\"name\":\"VertexOut\"");

    // fields
    ASSERT_STR(msl_json(r), "\"name\":\"position\"");
    ASSERT_STR(msl_json(r), "\"mslType\":\"float4\"");
    ASSERT_STR(msl_json(r), "\"type\":\"vec4f\"");
    ASSERT_STR(msl_json(r), "\"builtin\":\"position\"");

    ASSERT_STR(msl_json(r), "\"name\":\"normal\"");
    ASSERT_STR(msl_json(r), "\"mslType\":\"float3\"");
    ASSERT_STR(msl_json(r), "\"type\":\"vec3f\"");

    ASSERT_STR(msl_json(r), "\"name\":\"uv\"");
    ASSERT_STR(msl_json(r), "\"mslType\":\"float2\"");

    msl_free(r);
}

TEST(vertex_entry_detection) {
    const char *msl =
        "vertex float4 my_vertex(uint vid [[vertex_id]]) {\n"
        "  return float4(0,0,0,1);\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT_STR(msl_json(r), "\"vertexEntry\":\"my_vertex\"");
    ASSERT_STR(msl_json(r), "\"fragmentEntry\":null");
    ASSERT_STR(msl_json(r), "\"computeEntry\":null");

    msl_free(r);
}

TEST(fragment_entry_detection) {
    const char *msl =
        "fragment float4 my_frag() {\n"
        "  return float4(1,0,0,1);\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT_STR(msl_json(r), "\"vertexEntry\":null");
    ASSERT_STR(msl_json(r), "\"fragmentEntry\":\"my_frag\"");

    msl_free(r);
}

TEST(compute_entry_detection) {
    const char *msl =
        "kernel void compute_main(uint gid [[thread_position_in_grid]]) {\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT_STR(msl_json(r), "\"computeEntry\":\"compute_main\"");
    ASSERT_STR(msl_json(r), "\"outputToCanvas\":true");
    ASSERT_STR(msl_json(r), "\"workgroupSize\":[64,1,1]");

    msl_free(r);
}

TEST(embedded_vertices) {
    const char *msl =
        "vertex float4 v(uint vid [[vertex_id]]) {\n"
        "  return float4(0,0,0,1);\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    // Uses vertex_id and no buffer bindings → embedded vertices → no vertex buffer
    ASSERT_STR(msl_json(r), "\"useVertexBuffer\":false");

    msl_free(r);
}

TEST(buffer_binding) {
    const char *msl =
        "struct Uniforms { float4x4 mvp; };\n"
        "vertex float4 v(constant Uniforms &u [[buffer(0)]],\n"
        "               uint vid [[vertex_id]]) {\n"
        "  return float4(0,0,0,1);\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);

    // Buffer binding in function
    ASSERT_STR(msl_json(r), "\"bufferBindings\":[{");
    ASSERT_STR(msl_json(r), "\"index\":0");

    // Global binding
    ASSERT_STR(msl_json(r), "\"bindings\":[{");
    ASSERT_STR(msl_json(r), "\"type\":\"uniform\"");
    ASSERT_STR(msl_json(r), "\"visibility\":\"vertex\"");

    msl_free(r);
}

TEST(texture_binding) {
    const char *msl =
        "fragment float4 f(texture2d<float> tex [[texture(0)]],\n"
        "                  sampler samp [[sampler(1)]]) {\n"
        "  return float4(0,0,0,1);\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);

    // Texture entry
    ASSERT_STR(msl_json(r), "\"textureBindings\":[{");
    ASSERT_STR(msl_json(r), "\"type\":\"texture2d\"");

    // Global textures array
    ASSERT_STR(msl_json(r), "\"textures\":[");
    ASSERT_STR(msl_json(r), "\"type\":\"texture\"");
    ASSERT_STR(msl_json(r), "\"type\":\"sampler\"");
    ASSERT_STR(msl_json(r), "\"dimension\":\"2d\"");

    msl_free(r);
}

TEST(stage_in_vertex_layout) {
    const char *msl =
        "struct VertexIn {\n"
        "  float4 position [[attribute(0)]];\n"
        "  float4 color [[attribute(1)]];\n"
        "};\n"
        "vertex float4 v(VertexIn in [[stage_in]]) {\n"
        "  return in.position;\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);

    // Should have vertex layout
    ASSERT_STR(msl_json(r), "\"vertexLayout\":{");
    ASSERT_STR(msl_json(r), "\"arrayStride\":32");  // 16 + 16
    ASSERT_STR(msl_json(r), "\"stepMode\":\"vertex\"");
    ASSERT_STR(msl_json(r), "\"shaderLocation\":0");
    ASSERT_STR(msl_json(r), "\"shaderLocation\":1");
    ASSERT_STR(msl_json(r), "\"format\":\"float32x4\"");
    ASSERT_STR(msl_json(r), "\"useVertexBuffer\":true");

    msl_free(r);
}

TEST(post_process_detection) {
    const char *msl =
        "vertex float4 vs_main(uint vid [[vertex_id]]) { return float4(0); }\n"
        "fragment float4 fs_main() { return float4(1); }\n"
        "fragment float4 fs_pass1() { return float4(0.5); }\n"
        "fragment float4 fs_pass2() { return float4(0.3); }\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);

    // Main entries
    ASSERT_STR(msl_json(r), "\"vertexEntry\":\"vs_main\"");
    ASSERT_STR(msl_json(r), "\"fragmentEntry\":\"fs_main\"");

    // Post-process passes
    ASSERT_STR(msl_json(r), "\"postProcess\":[{");
    ASSERT_STR(msl_json(r), "\"fragmentEntry\":\"fs_pass1\"");
    ASSERT_STR(msl_json(r), "\"fragmentEntry\":\"fs_pass2\"");
    ASSERT_STR(msl_json(r), "\"label\":\"pass1\"");
    ASSERT_STR(msl_json(r), "\"label\":\"pass2\"");

    msl_free(r);
}

TEST(pipeline_defaults) {
    const char *msl =
        "vertex float4 v(uint vid [[vertex_id]]) { return float4(0); }\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);

    ASSERT_STR(msl_json(r), "\"topology\":\"triangle-list\"");
    ASSERT_STR(msl_json(r), "\"instanceCount\":1");
    ASSERT_STR(msl_json(r), "\"depthStencilEnabled\":false");
    ASSERT_STR(msl_json(r), "\"blendMode\":\"none\"");
    ASSERT_STR(msl_json(r), "\"cullMode\":\"none\"");

    msl_free(r);
}

TEST(full_hello_triangle) {
    const char *msl =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct VertexOut {\n"
        "  float4 position [[position]];\n"
        "  float4 color;\n"
        "};\n"
        "\n"
        "vertex VertexOut vs_main(uint vid [[vertex_id]]) {\n"
        "  float2 positions[3] = { float2(0, 0.5), float2(-0.5, -0.5), float2(0.5, -0.5) };\n"
        "  float3 colors[3] = { float3(1,0,0), float3(0,1,0), float3(0,0,1) };\n"
        "  VertexOut out;\n"
        "  out.position = float4(positions[vid], 0, 1);\n"
        "  out.color = float4(colors[vid], 1);\n"
        "  return out;\n"
        "}\n"
        "\n"
        "fragment float4 fs_main(VertexOut in [[stage_in]]) {\n"
        "  return in.color;\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);

    // WGSL correctness
    ASSERT_STR(msl_wgsl(r), "vec4f");
    ASSERT_STR(msl_wgsl(r), "vec2f");
    ASSERT_STR(msl_wgsl(r), "@vertex");
    ASSERT_STR(msl_wgsl(r), "@fragment");

    // MIR completeness
    ASSERT_STR(msl_json(r), "\"version\":2");
    ASSERT_STR(msl_json(r), "\"vertexEntry\":\"vs_main\"");
    ASSERT_STR(msl_json(r), "\"fragmentEntry\":\"fs_main\"");
    ASSERT_STR(msl_json(r), "\"useVertexBuffer\":false");
    ASSERT_STR(msl_json(r), "\"name\":\"VertexOut\"");
    ASSERT_STR(msl_json(r), "\"builtin\":\"position\"");
    ASSERT_STR(msl_json(r), "\"vertexLayout\":null");
    ASSERT_STR(msl_json(r), "\"computeEntry\":null");

    // Vertex count should be detected from array
    ASSERT_STR(msl_json(r), "\"vertexCount\":3");

    // Print for visual inspection
    printf("\n\n    ── MIR JSON ──────────────────────────\n");
    const char *p = msl_json(r);
    while (*p) {
        printf("    │ ");
        while (*p && *p != '\n') { putchar(*p); p++; }
        if (*p == '\n') { putchar('\n'); p++; }
    }
    printf("    ─────────────────────────────────────\n");

    msl_free(r);
}

TEST(render_passes_default) {
    const char *msl = "vertex float4 v(uint vid [[vertex_id]]) { return float4(0); }\n";
    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT_STR(msl_json(r), "\"renderPasses\":[{\"colorAttachments\":[{");
    ASSERT_STR(msl_json(r), "\"loadOp\":\"clear\"");
    ASSERT_STR(msl_json(r), "\"storeOp\":\"store\"");
    msl_free(r);
}

TEST(no_vertex_buffer_for_embedded) {
    // Vertex that uses vertex_id and has an array — embedded
    const char *msl =
        "vertex float4 v(uint vid [[vertex_id]]) {\n"
        "  float2 p[3] = { float2(0,1), float2(-1,-1), float2(1,-1) };\n"
        "  return float4(p[vid], 0, 1);\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT_STR(msl_json(r), "\"useVertexBuffer\":false");
    ASSERT_STR(msl_json(r), "\"vertexCount\":3");
    msl_free(r);
}

TEST(compute_with_storage_buffer) {
    const char *msl =
        "kernel void k(device float *buf [[buffer(0)]],\n"
        "              uint gid [[thread_position_in_grid]]) {\n"
        "  buf[gid] = 1.0;\n"
        "}\n";

    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT_STR(msl_json(r), "\"computeEntry\":\"k\"");
    ASSERT_STR(msl_json(r), "\"storageBuffers\":[{");
    ASSERT_STR(msl_json(r), "\"binding\":0");
    ASSERT_STR(msl_json(r), "\"type\":\"storage\"");
    msl_free(r);
}

TEST(host_name_attribute_exposes_top_level_field) {
    // [[host_name("vertex_main_v2")]] is a metadata-only attribute (Metal
    // 2.2+). WGSL has no equivalent so it surfaces in JSON as a stable
    // top-level "hostName" plus an entry in "annotations".
    const char *msl =
        "[[host_name(\"vertex_main_v2\")]]\n"
        "vertex float4 vs(uint vid [[vertex_id]]) { return float4(0); }\n";
    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT_STR(msl_json(r), "\"hostName\":\"vertex_main_v2\"");
    ASSERT_STR(msl_json(r), "\"key\":\"host_name\"");
    ASSERT_STR(msl_json(r), "\"value\":\"vertex_main_v2\"");
    msl_free(r);
}

TEST(user_annotation_passes_through_to_json) {
    // [[user_annotation("...")]] is opaque metadata (Metal 4+). Pass it
    // through as a JSON annotation entry — host pipeline tooling decides
    // what to do with it.
    const char *msl =
        "[[user_annotation(\"role:debug-overlay\")]]\n"
        "fragment float4 fs() { return float4(0); }\n";
    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT_STR(msl_json(r), "\"key\":\"user_annotation\"");
    ASSERT_STR(msl_json(r), "\"value\":\"role:debug-overlay\"");
    msl_free(r);
}

TEST(function_groups_joins_multistring_payload) {
    // [[function_groups("a","b")]] takes multiple string args. Pipeline
    // organization metadata; we join with '|' so JSON consumers can split.
    const char *msl =
        "[[function_groups(\"shadow\",\"forward\")]]\n"
        "fragment float4 fs() { return float4(0); }\n";
    MSLResult *r = compile(msl);
    ASSERT(msl_ok(r) == 1);
    ASSERT_STR(msl_json(r), "\"key\":\"function_groups\"");
    ASSERT_STR(msl_json(r), "\"value\":\"shadow|forward\"");
    msl_free(r);
}

// ═════════════════════════════════════════════════════════════════════════════
// ── Main ────────────────────────────────────────────────────────────────────
// ═════════════════════════════════════════════════════════════════════════════

int main(void) {
    printf("\n🔺 MSL MIR Emitter Tests\n");
    printf("═══════════════════════════════════════════════════════\n\n");

    run_basic_compile();
    run_struct_extraction();
    run_vertex_entry_detection();
    run_fragment_entry_detection();
    run_compute_entry_detection();
    run_embedded_vertices();
    run_buffer_binding();
    run_texture_binding();
    run_stage_in_vertex_layout();
    run_post_process_detection();
    run_pipeline_defaults();
    run_full_hello_triangle();
    run_render_passes_default();
    run_no_vertex_buffer_for_embedded();
    run_compute_with_storage_buffer();
    run_host_name_attribute_exposes_top_level_field();
    run_user_annotation_passes_through_to_json();
    run_function_groups_joins_multistring_payload();

    printf("\n═══════════════════════════════════════════════════════\n");
    printf("Results: %d passed, %d failed, %d total\n\n",
           tests_passed, tests_failed, tests_passed + tests_failed);

    return tests_failed > 0 ? 1 : 0;
}
