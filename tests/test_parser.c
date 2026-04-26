// test_msl_parser.c — Unit tests for MSL Parser
// ──────────────────────────────────────────────────────────────────────────────
// Build:  cc -o test_msl_parser test_msl_parser.c msl_parser.c msl_lexer.c -I.
// ──────────────────────────────────────────────────────────────────────────────

#include "parser.h"
#include "lexer.h"
#include <assert.h>
#include <stdio.h>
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
            printf("❌ FAIL: %s:%d: %s != %s (%d != %d)\n", __FILE__,         \
                   __LINE__, #a, #b, (int)(a), (int)(b));                      \
            fail_count++;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

#define ASSERT_STREQ(a, b)                                                     \
    do {                                                                       \
        if (strcmp((a), (b)) != 0) {                                            \
            printf("❌ FAIL: %s:%d: \"%s\" != \"%s\"\n", __FILE__, __LINE__,  \
                   (a), (b));                                                  \
            fail_count++;                                                      \
            return;                                                            \
        }                                                                      \
    } while (0)

// ── Helper: lex + parse ──
static MSLNode *parse_code(const char *code, MSLArena *arena, MSLParser *parser) {
    MSLSource src = {.data = code, .len = strlen(code), .filename = "<test>"};
    MSLTokenStream ts;
    msl_lexer_tokenize(&src, &ts, 1);
    msl_arena_init(arena, 256);
    msl_parser_init(parser, &src, &ts, arena);
    MSLNode *root = msl_parse_program(parser);
    // NOTE: ts is stack-allocated — only valid within this call
    // For tests this is fine since we examine results immediately
    return root;
}

// ── Count children helper ──
static int child_count(MSLNode *n) {
    int c = 0;
    for (MSLNode *ch = n->first_child; ch; ch = ch->next_sibling) c++;
    return c;
}

static MSLNode *nth_child(MSLNode *n, int idx) {
    MSLNode *ch = n->first_child;
    for (int i = 0; i < idx && ch; i++) ch = ch->next_sibling;
    return ch;
}

// ── Tests ────────────────────────────────────────────────────────────────────

TEST(test_empty_program) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code("", &arena, &parser);
    ASSERT_EQ(root->kind, MSL_NODE_PROGRAM);
    ASSERT_EQ(child_count(root), 0);
    ASSERT_EQ(parser.error_count, 0);
    msl_arena_free(&arena);
}

TEST(test_include_directive) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code("#include <metal_stdlib>\n", &arena, &parser);
    ASSERT_EQ(child_count(root), 1);
    ASSERT_EQ(nth_child(root, 0)->kind, MSL_NODE_INCLUDE);
    msl_arena_free(&arena);
}

TEST(test_using_namespace) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code("using namespace metal;\n", &arena, &parser);
    ASSERT_EQ(child_count(root), 1);
    ASSERT_EQ(nth_child(root, 0)->kind, MSL_NODE_USING_NAMESPACE);
    msl_arena_free(&arena);
}

TEST(test_simple_struct) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "struct VertexOut {\n"
        "    float4 position;\n"
        "    float4 color;\n"
        "};\n", &arena, &parser);

    ASSERT_EQ(child_count(root), 1);
    MSLNode *s = nth_child(root, 0);
    ASSERT_EQ(s->kind, MSL_NODE_STRUCT_DECL);
    ASSERT_STREQ(s->data.strct.name, "VertexOut");
    ASSERT_EQ(s->data.strct.field_count, 2);

    MSLNode *f0 = nth_child(s, 0);
    ASSERT_EQ(f0->kind, MSL_NODE_FIELD_DECL);
    ASSERT_STREQ(f0->data.field.type.name, "float4");
    ASSERT_STREQ(f0->data.field.name, "position");

    MSLNode *f1 = nth_child(s, 1);
    ASSERT_STREQ(f1->data.field.type.name, "float4");
    ASSERT_STREQ(f1->data.field.name, "color");

    msl_arena_free(&arena);
}

TEST(test_struct_with_attributes) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "struct VertexOut {\n"
        "    float4 position [[position]];\n"
        "    float4 color [[color(0)]];\n"
        "};\n", &arena, &parser);

    MSLNode *s = nth_child(root, 0);
    ASSERT_EQ(s->data.strct.field_count, 2);

    MSLNode *f0 = nth_child(s, 0);
    assert(f0->data.field.attributes != NULL);
    ASSERT_STREQ(f0->data.field.attributes->name, "position");
    ASSERT_EQ(f0->data.field.attributes->has_index, 0);

    MSLNode *f1 = nth_child(s, 1);
    assert(f1->data.field.attributes != NULL);
    ASSERT_STREQ(f1->data.field.attributes->name, "color");
    ASSERT_EQ(f1->data.field.attributes->has_index, 1);
    ASSERT_EQ(f1->data.field.attributes->index, 0);

    msl_arena_free(&arena);
}

TEST(test_simple_vertex_function) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "vertex float4 vs_main(uint vid [[vertex_id]]) {\n"
        "    return float4(0, 0, 0, 1);\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    ASSERT_EQ(fn->kind, MSL_NODE_FUNC_DECL);
    ASSERT_EQ(fn->data.func.qualifier, MSL_QUAL_VERTEX);
    ASSERT_STREQ(fn->data.func.return_type.name, "float4");
    ASSERT_STREQ(fn->data.func.name, "vs_main");
    ASSERT_EQ(fn->data.func.param_count, 1);

    // Check param: uint vid [[vertex_id]]
    MSLNode *param = nth_child(fn, 0);
    ASSERT_EQ(param->kind, MSL_NODE_PARAM_DECL);
    ASSERT_STREQ(param->data.field.type.name, "uint");
    ASSERT_STREQ(param->data.field.name, "vid");
    assert(param->data.field.attributes != NULL);
    ASSERT_STREQ(param->data.field.attributes->name, "vertex_id");

    // Check body
    MSLNode *body = nth_child(fn, 1);
    ASSERT_EQ(body->kind, MSL_NODE_BLOCK);

    msl_arena_free(&arena);
}

TEST(test_fragment_function) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "fragment float4 fs_main(VertexOut in [[stage_in]]) {\n"
        "    return in.color;\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    ASSERT_EQ(fn->kind, MSL_NODE_FUNC_DECL);
    ASSERT_EQ(fn->data.func.qualifier, MSL_QUAL_FRAGMENT);
    ASSERT_STREQ(fn->data.func.name, "fs_main");

    MSLNode *param = nth_child(fn, 0);
    ASSERT_STREQ(param->data.field.type.name, "VertexOut");
    assert(param->data.field.attributes != NULL);
    ASSERT_STREQ(param->data.field.attributes->name, "stage_in");

    msl_arena_free(&arena);
}

TEST(test_function_with_uniform_param) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "vertex float4 vs(constant Uniforms &u [[buffer(0)]]) {\n"
        "    return float4(0, 0, 0, 1);\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    MSLNode *param = nth_child(fn, 0);
    ASSERT_EQ(param->data.field.type.addr_space, MSL_KW_CONSTANT);
    ASSERT_STREQ(param->data.field.type.name, "Uniforms");
    ASSERT_EQ(param->data.field.type.is_reference, 1);
    assert(param->data.field.attributes != NULL);
    ASSERT_STREQ(param->data.field.attributes->name, "buffer");
    ASSERT_EQ(param->data.field.attributes->index, 0);

    msl_arena_free(&arena);
}

TEST(test_return_expression) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "vertex float4 vs(uint vid [[vertex_id]]) {\n"
        "    return float4(1.0, 0.0, 0.0, 1.0);\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    MSLNode *body = nth_child(fn, 1);
    ASSERT_EQ(body->kind, MSL_NODE_BLOCK);

    MSLNode *ret = nth_child(body, 0);
    ASSERT_EQ(ret->kind, MSL_NODE_RETURN_STMT);

    MSLNode *ctor = nth_child(ret, 0);
    ASSERT_EQ(ctor->kind, MSL_NODE_CONSTRUCTOR_EXPR);
    ASSERT_STREQ(ctor->data.call.callee, "float4");
    ASSERT_EQ(ctor->data.call.arg_count, 4);

    msl_arena_free(&arena);
}

TEST(test_member_access) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    return in.color;\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    MSLNode *body = nth_child(fn, 1);
    MSLNode *ret = nth_child(body, 0);
    MSLNode *member = nth_child(ret, 0);
    ASSERT_EQ(member->kind, MSL_NODE_MEMBER_EXPR);
    ASSERT_STREQ(member->data.member.member, "color");

    msl_arena_free(&arena);
}

TEST(test_var_decl_with_init) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "vertex float4 vs(uint vid [[vertex_id]]) {\n"
        "    float x = 1.0;\n"
        "    return float4(x, 0, 0, 1);\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    MSLNode *body = nth_child(fn, 1);
    MSLNode *var = nth_child(body, 0);
    ASSERT_EQ(var->kind, MSL_NODE_VAR_DECL);
    ASSERT_STREQ(var->data.field.type.name, "float");
    ASSERT_STREQ(var->data.field.name, "x");

    msl_arena_free(&arena);
}

TEST(test_binary_expression) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "vertex float4 vs(uint vid [[vertex_id]]) {\n"
        "    float x = 1.0 + 2.0;\n"
        "    return float4(x, 0, 0, 1);\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    MSLNode *body = nth_child(fn, 1);
    MSLNode *var = nth_child(body, 0);
    // var decl → init child is binary expr
    MSLNode *init = nth_child(var, 0);
    ASSERT_EQ(init->kind, MSL_NODE_BINARY_EXPR);
    ASSERT_EQ(init->data.binary.op, MSL_OP_PLUS);

    msl_arena_free(&arena);
}

TEST(test_array_var_decl) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "vertex float4 vs(uint vid [[vertex_id]]) {\n"
        "    float2 positions[3] = {float2(0, 0.5), float2(-0.5, -0.5), float2(0.5, -0.5)};\n"
        "    return float4(positions[vid], 0, 1);\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    MSLNode *body = nth_child(fn, 1);
    MSLNode *var = nth_child(body, 0);
    ASSERT_EQ(var->kind, MSL_NODE_VAR_DECL);
    ASSERT_EQ(var->data.field.type.is_array, 1);
    ASSERT_EQ(var->data.field.type.array_size, 3);

    // Init → array init
    MSLNode *init = nth_child(var, 0);
    ASSERT_EQ(init->kind, MSL_NODE_ARRAY_INIT);

    msl_arena_free(&arena);
}

TEST(test_if_statement) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "fragment float4 fs(VertexOut in [[stage_in]]) {\n"
        "    if (in.color.x > 0.5) {\n"
        "        return float4(1, 0, 0, 1);\n"
        "    } else {\n"
        "        return float4(0, 0, 1, 1);\n"
        "    }\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    MSLNode *body = nth_child(fn, 1);
    MSLNode *if_stmt = nth_child(body, 0);
    ASSERT_EQ(if_stmt->kind, MSL_NODE_IF_STMT);
    // 3 children: condition, then-block, else-block
    ASSERT_EQ(child_count(if_stmt), 3);

    msl_arena_free(&arena);
}

TEST(test_for_loop) {
    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(
        "kernel void compute(uint gid [[thread_position_in_grid]]) {\n"
        "    for (int i = 0; i < 10; i++) {\n"
        "        break;\n"
        "    }\n"
        "}\n", &arena, &parser);

    MSLNode *fn = nth_child(root, 0);
    ASSERT_EQ(fn->data.func.qualifier, MSL_QUAL_KERNEL);
    MSLNode *body = nth_child(fn, 1);
    MSLNode *loop = nth_child(body, 0);
    ASSERT_EQ(loop->kind, MSL_NODE_FOR_STMT);

    msl_arena_free(&arena);
}

TEST(test_full_hello_triangle) {
    const char *code =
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

    MSLArena arena; MSLParser parser;
    MSLNode *root = parse_code(code, &arena, &parser);

    ASSERT_EQ(parser.error_count, 0);

    // Count top-level items: #include, using, struct, vertex fn, fragment fn
    int count = child_count(root);
    ASSERT_EQ(count, 5);

    // Verify structure
    ASSERT_EQ(nth_child(root, 0)->kind, MSL_NODE_INCLUDE);
    ASSERT_EQ(nth_child(root, 1)->kind, MSL_NODE_USING_NAMESPACE);
    ASSERT_EQ(nth_child(root, 2)->kind, MSL_NODE_STRUCT_DECL);
    ASSERT_EQ(nth_child(root, 3)->kind, MSL_NODE_FUNC_DECL);
    ASSERT_EQ(nth_child(root, 4)->kind, MSL_NODE_FUNC_DECL);

    // Verify functions
    ASSERT_EQ(nth_child(root, 3)->data.func.qualifier, MSL_QUAL_VERTEX);
    ASSERT_STREQ(nth_child(root, 3)->data.func.name, "vs_main");
    ASSERT_EQ(nth_child(root, 4)->data.func.qualifier, MSL_QUAL_FRAGMENT);
    ASSERT_STREQ(nth_child(root, 4)->data.func.name, "fs_main");

    // Print the AST for visual verification
    printf("\n    AST dump:\n");
    msl_ast_print(root, 2);
    printf("    ");

    msl_arena_free(&arena);
}

TEST(test_no_errors_on_clean_parse) {
    MSLArena arena; MSLParser parser;
    parse_code(
        "struct V { float4 p; };\n"
        "vertex V vs(uint i [[vertex_id]]) { V o; return o; }\n",
        &arena, &parser);
    ASSERT_EQ(parser.error_count, 0);
    msl_arena_free(&arena);
}

// ── Main ─────────────────────────────────────────────────────────────────────

int main(void) {
    printf("\n🔺 MSL Parser Tests\n");
    printf("═══════════════════════════════════════════════════════\n\n");

    RUN(test_empty_program);
    RUN(test_include_directive);
    RUN(test_using_namespace);
    RUN(test_simple_struct);
    RUN(test_struct_with_attributes);
    RUN(test_simple_vertex_function);
    RUN(test_fragment_function);
    RUN(test_function_with_uniform_param);
    RUN(test_return_expression);
    RUN(test_member_access);
    RUN(test_var_decl_with_init);
    RUN(test_binary_expression);
    RUN(test_array_var_decl);
    RUN(test_if_statement);
    RUN(test_for_loop);
    RUN(test_full_hello_triangle);
    RUN(test_no_errors_on_clean_parse);

    printf("\n═══════════════════════════════════════════════════════\n");
    printf("Results: %d passed, %d failed, %d total\n\n",
           pass_count, fail_count, pass_count + fail_count);

    return fail_count > 0 ? 1 : 0;
}
