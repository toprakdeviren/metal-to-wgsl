// mir_to_json.c — MIR → JSON Serialization.
//
// Pure serializer for `MIRModule` — no AST walks, no analysis. Every
// shape decision lives in lower/lower.c which produced the MIR.
// Output is a stable schema (`"version": MIR_JSON_SCHEMA_VERSION`) so
// the JavaScript Metal Runtime can lock in its read code.
//
// File layout:
//   - JSON emit primitives (json_emit, json_emit_string, ...)
//   - emit_kv_*    : single key-value emit (always prepends `,`)
//   - emit_*_section : per-top-level-key blob emitters
//   - mir_to_json  : thin orchestrator
//
// The "always prepend comma" convention means callers manually emit
// the opening `{` plus the first key without these helpers; everything
// after gets `emit_kv_str/int/bool`. Cuts ~25 duplicated 2-line
// `json_emit/json_emit_string` pairs out of the file.

#include "mir_to_json.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ─────────────────────────────────────────────────────────────────────────────
// ── Tunables ────────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

#define MIR_JSON_INITIAL_CAP    4096   // first wgsl_buf alloc
#define MIR_JSON_GROW_FALLBACK  1024   // grow when capacity was 0
#define MIR_JSON_FMT_BUF         512   // per-call vsnprintf buffer
#define MIR_JSON_SCHEMA_VERSION    2

// ─────────────────────────────────────────────────────────────────────────────
// ── JSON emit primitives ────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static void json_emit(WGSLBuf *b, const char *s) {
    size_t n = strlen(s);
    while (b->len + n + 1 >= b->capacity) {
        b->capacity = b->capacity ? b->capacity * 2 : MIR_JSON_GROW_FALLBACK;
        b->data = (char *)realloc(b->data, b->capacity);
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void json_emitf(WGSLBuf *b, const char *fmt, ...) {
    char tmp[MIR_JSON_FMT_BUF];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    json_emit(b, tmp);
}

static void json_indent(WGSLBuf *b) {
    for (int i = 0; i < b->indent; i++) json_emit(b, "  ");
}

static void json_nl(WGSLBuf *b) { json_emit(b, "\n"); }

static void json_emit_string(WGSLBuf *b, const char *s) {
    json_emit(b, "\"");
    for (const char *p = s; *p; p++) {
        switch (*p) {
        case '"':  json_emit(b, "\\\""); break;
        case '\\': json_emit(b, "\\\\"); break;
        case '\n': json_emit(b, "\\n");  break;
        case '\r': json_emit(b, "\\r");  break;
        case '\t': json_emit(b, "\\t");  break;
        default:   { char c[2] = {*p, 0}; json_emit(b, c); } break;
        }
    }
    json_emit(b, "\"");
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Key-value helpers (always prepend `,`) ──────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static void emit_kv_str(WGSLBuf *j, const char *key, const char *val) {
    json_emit(j, ",\"");
    json_emit(j, key);
    json_emit(j, "\":");
    json_emit_string(j, val);
}

static void emit_kv_int(WGSLBuf *j, const char *key, int val) {
    json_emitf(j, ",\"%s\":%d", key, val);
}

static void emit_kv_bool(WGSLBuf *j, const char *key, int val) {
    json_emit(j, ",\"");
    json_emit(j, key);
    json_emit(j, "\":");
    json_emit(j, val ? "true" : "false");
}

// `,"key":"val"` if val is non-empty, otherwise `,"key":null`.
static void emit_kv_str_or_null(WGSLBuf *j, const char *key, const char *val) {
    if (val && val[0]) {
        emit_kv_str(j, key, val);
    } else {
        json_emit(j, ",\"");
        json_emit(j, key);
        json_emit(j, "\":null");
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Function annotations ────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// `[[host_name("X")]]` surfaces as a stable top-level `hostName` key
// for host tooling; every other string-valued attribute flows through
// `annotations` verbatim.
static void emit_function_annotations(WGSLBuf *j, const MIRFunction *fn) {
    if (fn->annotation_count == 0) return;
    for (int i = 0; i < fn->annotation_count; i++) {
        if (strcmp(fn->annotations[i].key, "host_name") == 0) {
            emit_kv_str(j, "hostName", fn->annotations[i].value);
            break;
        }
    }
    json_emit(j, ",\"annotations\":[");
    for (int i = 0; i < fn->annotation_count; i++) {
        if (i > 0) json_emit(j, ",");
        json_emit(j, "{\"key\":");
        json_emit_string(j, fn->annotations[i].key);
        emit_kv_str(j, "value", fn->annotations[i].value);
        json_emit(j, "}");
    }
    json_emit(j, "]");
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Section emitters ────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static void emit_structs(WGSLBuf *j, const MIRModule *mod) {
    json_emit(j, "[");
    for (int i = 0; i < mod->struct_count; i++) {
        if (i > 0) json_emit(j, ",");
        json_nl(j);
        json_indent(j);
        const MIRStruct *s = &mod->structs[i];
        json_emit(j, "{\"name\":");
        json_emit_string(j, s->name);
        json_emit(j, ",\"fields\":[");
        for (int fi = 0; fi < s->field_count; fi++) {
            if (fi > 0) json_emit(j, ",");
            const MIRField *f = &s->fields[fi];
            json_emit(j, "{\"name\":");
            json_emit_string(j, f->name);
            emit_kv_str(j, "type",    f->wgslType);
            emit_kv_str(j, "mslType", f->mslType);
            if (f->builtin[0])    emit_kv_str(j, "builtin",  f->builtin);
            if (f->location >= 0) emit_kv_int(j, "location", f->location);
            json_emit(j, "}");
        }
        json_emit(j, "]}");
    }
    if (mod->struct_count > 0) { json_nl(j); json_indent(j); }
    json_emit(j, "]");
}

static void emit_function_buffer_bindings(WGSLBuf *j, const MIRFunction *fn) {
    json_emit(j, ",\"bufferBindings\":[");
    for (int bi = 0; bi < fn->bufferCount; bi++) {
        if (bi > 0) json_emit(j, ",");
        const MIRBufferBinding *b = &fn->bufferBindings[bi];
        json_emitf(j, "{\"index\":%d", b->index);
        emit_kv_str(j, "name",      b->name);
        emit_kv_str(j, "type",      b->type);
        emit_kv_str(j, "addrSpace", b->addrSpace);
        json_emit(j, "}");
    }
    json_emit(j, "]");
}

static void emit_function_texture_bindings(WGSLBuf *j, const MIRFunction *fn) {
    json_emit(j, ",\"textureBindings\":[");
    for (int ti = 0; ti < fn->textureCount; ti++) {
        if (ti > 0) json_emit(j, ",");
        const MIRTextureBinding *t = &fn->textureBindings[ti];
        json_emitf(j, "{\"index\":%d", t->index);
        emit_kv_str(j, "name", t->name);
        emit_kv_str(j, "type", t->type);
        json_emit(j, "}");
    }
    json_emit(j, "]");
}

static void emit_functions(WGSLBuf *j, const MIRModule *mod) {
    json_emit(j, "[");
    for (int i = 0; i < mod->func_count; i++) {
        if (i > 0) json_emit(j, ",");
        json_nl(j);
        json_indent(j);
        const MIRFunction *fn = &mod->functions[i];

        json_emit(j, "{\"name\":");
        json_emit_string(j, fn->name);
        emit_kv_str (j, "qualifier",        fn->qualifier);
        emit_kv_str (j, "returnType",       fn->returnType);
        emit_kv_str (j, "mslReturnType",    fn->mslReturnType);
        emit_kv_bool(j, "usesVertexIndex",   fn->usesVertexIndex);
        emit_kv_bool(j, "usesInstanceIndex", fn->usesInstanceIndex);
        emit_kv_bool(j, "hasStageIn",        fn->hasStageIn);

        // Workgroup size — only meaningful for `kernel`, but emit
        // unconditionally so consumers see a stable shape. Defaults
        // to the per-function defaults set in lower.c when no
        // [[max_total_threads_per_threadgroup(N)]] attribute is given.
        if (strcmp(fn->qualifier, "kernel") == 0) {
            json_emitf(j, ",\"workgroupSize\":[%d,%d,%d]",
                       fn->workgroup_size[0],
                       fn->workgroup_size[1],
                       fn->workgroup_size[2]);
        }

        emit_function_annotations(j, fn);
        emit_function_buffer_bindings(j, fn);
        emit_function_texture_bindings(j, fn);
        json_emit(j, "}");
    }
    if (mod->func_count > 0) { json_nl(j); json_indent(j); }
    json_emit(j, "]");
}

static void emit_bindings(WGSLBuf *j, const MIRModule *mod) {
    json_emit(j, "[");
    for (int i = 0; i < mod->binding_count; i++) {
        if (i > 0) json_emit(j, ",");
        const MIRBinding *b = &mod->bindings[i];
        json_emitf(j, "{\"group\":%d,\"binding\":%d", b->group, b->binding);
        emit_kv_str(j, "type",       b->type);
        emit_kv_str(j, "name",       b->name);
        emit_kv_str(j, "dataType",   b->dataType);
        emit_kv_str(j, "visibility", b->visibility);
        json_emit(j, "}");
    }
    json_emit(j, "]");
}

static void emit_textures(WGSLBuf *j, const MIRModule *mod) {
    json_emit(j, "[");
    for (int i = 0; i < mod->texture_count; i++) {
        if (i > 0) json_emit(j, ",");
        const MIRTexture *t = &mod->textures[i];
        json_emit(j, "{\"name\":");
        json_emit_string(j, t->name);
        emit_kv_int(j, "binding",   t->binding);
        emit_kv_str(j, "dimension", t->dimension);
        emit_kv_str(j, "type",      t->resType);
        // Storage textures additionally carry pixel format + access
        // mode — both required when a WebGPU pipeline declares a
        // storage-texture binding. Sampled textures and samplers omit.
        if (t->pixelFormat[0]) emit_kv_str(j, "format", t->pixelFormat);
        if (t->access[0])      emit_kv_str(j, "access", t->access);
        json_emit(j, "}");
    }
    json_emit(j, "]");
}

static void emit_vertex_layout(WGSLBuf *j, const MIRModule *mod) {
    if (!mod->vertexLayout.has_layout) {
        json_emit(j, "null");
        return;
    }
    json_emitf(j, "{\"arrayStride\":%d,\"stepMode\":\"vertex\",\"attributes\":[",
               mod->vertexLayout.stride);
    for (int i = 0; i < mod->vertexLayout.attr_count; i++) {
        if (i > 0) json_emit(j, ",");
        const MIRVertexAttribute *va = &mod->vertexLayout.attrs[i];
        json_emitf(j, "{\"shaderLocation\":%d,\"offset\":%d",
                   va->shaderLocation, va->offset);
        emit_kv_str(j, "format", va->format);
        json_emit(j, "}");
    }
    json_emit(j, "]}");
}

static void emit_postprocess(WGSLBuf *j, const MIRModule *mod) {
    json_emit(j, "[");
    for (int i = 0; i < mod->pp_count; i++) {
        if (i > 0) json_emit(j, ",");
        const MIRPostProcess *pp = &mod->postProcess[i];
        json_emit(j, "{\"fragmentEntry\":");
        json_emit_string(j, pp->fragmentEntry);
        emit_kv_str(j, "label",     pp->label);
        emit_kv_int(j, "index",     pp->index);
        emit_kv_str(j, "blendMode", "none");
        json_emit(j, "}");
    }
    json_emit(j, "]");
}

// `shader.{vertex,fragment,compute}Entry` — null when unset.
static void emit_shader_section(WGSLBuf *j, const MIRModule *mod) {
    json_emit(j, "{\"vertexEntry\":");
    if (mod->vertexEntry[0]) json_emit_string(j, mod->vertexEntry);
    else                     json_emit(j, "null");
    emit_kv_str_or_null(j, "fragmentEntry", mod->fragmentEntry);
    emit_kv_str_or_null(j, "computeEntry",  mod->computeEntry);
    json_emit(j, "}");
}

// `pipeline.{topology,vertexCount,instanceCount,clearColor,...}`.
static void emit_pipeline_section(WGSLBuf *j, const MIRModule *mod) {
    const MIRPipeline *pl = &mod->pipeline;
    json_emitf(j, "{\"topology\":\"%s\"", pl->topology);
    emit_kv_int (j, "vertexCount",   pl->vertexCount);
    emit_kv_int (j, "instanceCount", pl->instanceCount);
    emit_kv_bool(j, "useVertexBuffer",
                 !mod->isComputeOnly && !mod->usesEmbeddedVertices &&
                 pl->useVertexBuffer);
    json_emitf(j, ",\"clearColor\":[%g,%g,%g,%g]",
               pl->clearColor[0], pl->clearColor[1],
               pl->clearColor[2], pl->clearColor[3]);
    emit_kv_bool(j, "depthStencilEnabled", pl->depthStencilEnabled);
    json_emitf(j, ",\"blendMode\":\"%s\"", pl->blendMode);
    json_emitf(j, ",\"cullMode\":\"%s\"",  pl->cullMode);
    json_emit(j, "}");
}

// Kernel function lookup — used by emit_compute_section to read the
// real workgroup_size instead of hardcoding `[64,1,1]`.
static const MIRFunction *find_kernel_fn(const MIRModule *mod) {
    for (int i = 0; i < mod->func_count; i++) {
        if (strcmp(mod->functions[i].qualifier, "kernel") == 0) {
            return &mod->functions[i];
        }
    }
    return NULL;
}

// `compute.{workgroupSize,dispatchSize,storageBuffers,outputToCanvas}` —
// null when the module doesn't have a kernel entry point.
static void emit_compute_section(WGSLBuf *j, const MIRModule *mod) {
    if (!mod->isComputeOnly && mod->computeEntry[0] == '\0') {
        json_emit(j, "null");
        return;
    }
    const MIRFunction *kernel = find_kernel_fn(mod);
    int wx = kernel ? kernel->workgroup_size[0] : 64;
    int wy = kernel ? kernel->workgroup_size[1] : 1;
    int wz = kernel ? kernel->workgroup_size[2] : 1;

    json_emitf(j, "{\"workgroupSize\":[%d,%d,%d]", wx, wy, wz);
    json_emit(j, ",\"dispatchSize\":null");
    json_emit(j, ",\"storageBuffers\":[");
    int first_sb = 1;
    for (int i = 0; i < mod->binding_count; i++) {
        const MIRBinding *b = &mod->bindings[i];
        if (strcmp(b->type, "storage") != 0) continue;
        if (!first_sb) json_emit(j, ",");
        first_sb = 0;
        json_emitf(j, "{\"binding\":%d", b->binding);
        emit_kv_str(j, "name",     b->name);
        emit_kv_str(j, "dataType", b->dataType);
        json_emit(j, "}");
    }
    json_emit(j, "]");
    emit_kv_bool(j, "outputToCanvas", mod->isComputeOnly);
    json_emit(j, "}");
}

// Default single-pass render config. Every transpiled shader emits
// this; the JS runtime treats it as the fallback when the user doesn't
// override. Hardcoded because metal currently has no surface for
// per-shader render-pass configuration; lift to MIR when that need
// arises.
static void emit_default_render_pass(WGSLBuf *j) {
    json_emit(j,
        "\"renderPasses\":[{"
            "\"colorAttachments\":[{"
                "\"clearColor\":[0,0,0,1],"
                "\"loadOp\":\"clear\","
                "\"storeOp\":\"store\""
            "}],"
            "\"depthAttachment\":null"
        "}]");
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Public API ──────────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

int mir_to_json(const MIRModule *mod, WGSLBuf *out) {
    wgsl_buf_init(out, MIR_JSON_INITIAL_CAP);
    WGSLBuf *j = out;
    j->indent = 1;

    json_emit(j, "{"); json_nl(j);

    json_indent(j);
    json_emitf(j, "\"version\":%d,", MIR_JSON_SCHEMA_VERSION);
    json_nl(j);

    json_indent(j); json_emit(j, "\"shader\":");
    emit_shader_section(j, mod);
    json_emit(j, ","); json_nl(j);

    json_indent(j); json_emit(j, "\"structs\":");
    j->indent++; emit_structs(j, mod); j->indent--;
    json_emit(j, ","); json_nl(j);

    json_indent(j); json_emit(j, "\"functions\":");
    j->indent++; emit_functions(j, mod); j->indent--;
    json_emit(j, ","); json_nl(j);

    json_indent(j); json_emit(j, "\"pipeline\":");
    emit_pipeline_section(j, mod);
    json_emit(j, ","); json_nl(j);

    json_indent(j); json_emit(j, "\"compute\":");
    emit_compute_section(j, mod);
    json_emit(j, ","); json_nl(j);

    json_indent(j); json_emit(j, "\"postProcess\":");
    emit_postprocess(j, mod);
    json_emit(j, ","); json_nl(j);

    json_indent(j); json_emit(j, "\"vertexLayout\":");
    emit_vertex_layout(j, mod);
    json_emit(j, ","); json_nl(j);

    json_indent(j); json_emit(j, "\"bindings\":");
    emit_bindings(j, mod);
    json_emit(j, ","); json_nl(j);

    // Reserved for runtime-side population by the host (e.g. uniform-
    // block introspection). Empty today; consumers can lock in their
    // schema shape without churn later.
    json_indent(j); json_emit(j, "\"uniforms\":[],"); json_nl(j);

    json_indent(j); json_emit(j, "\"textures\":");
    emit_textures(j, mod);
    json_emit(j, ","); json_nl(j);

    // Reserved for inline-sampler-state lowering. `constexpr sampler
    // s(...)` is currently rejected (no WGSL equivalent); if/when we
    // auto-promote them to bindings the generated state lands here.
    json_indent(j); json_emit(j, "\"samplers\":[],"); json_nl(j);

    json_indent(j); emit_default_render_pass(j); json_nl(j);

    json_emit(j, "}");
    return 0;
}
