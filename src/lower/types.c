// msl_types.c — Centralized MSL ↔ WGSL Type Mapping
// ──────────────────────────────────────────────────────────────────────────────
// Every MSL → WGSL name and shape conversion goes through one of the
// helpers in this file. The data lives in static tables grouped by
// concern; the helpers are thin lookups so adding a new type or builtin
// is a one-line table edit.
// ──────────────────────────────────────────────────────────────────────────────

#include "types.h"
#include <stdio.h>
#include <string.h>

// "Drop everything" sentinel for builtin arg-trim policy. Used by
// `msl_builtin_drop_trailing_args` for `atomic_thread_fence`, whose
// MSL signature carries 1-3 extra args (mem_flags, [memory_order,
// [thread_scope]]) that have no WGSL equivalent.
#define MSL_DROP_ALL_ARGS 999

// ─────────────────────────────────────────────────────────────────────────────
// ── Type name mapping ───────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Single source of truth for MSL type name → WGSL type name. Order is
// human-readable (scalars → vectors → matrices → textures → sampler);
// lookup is linear because the table fits in cache and the call is not
// hot enough to justify a hash.
//
// `bfloat` and the `char/uchar/short/ushort` families widen to f32/i32/u32
// because WGSL has no narrower numeric types. `packed_*` is handled by
// prefix-stripping in msl_map_type — not a table entry.
static const struct {
    const char *msl;
    const char *wgsl;
} type_map[] = {
    // ── Scalar types ────────────────────────────────────────────────────────
    { "void",     "void" },
    { "bool",     "bool" },
    { "float",    "f32"  },
    { "half",     "f16"  },
    { "int",      "i32"  },
    { "uint",     "u32"  },
    { "long",     "i64"  },
    { "ulong",    "u64"  },
    { "char",     "i32"  },   // widened — WGSL has no i8
    { "uchar",    "u32"  },
    { "short",    "i32"  },   // widened — WGSL has no i16
    { "ushort",   "u32"  },
    // bfloat (Metal 3.1+) — WGSL has no bf16; widening to f32 is lossy
    // but functional (values get full IEEE 754 precision).
    { "bfloat",   "f32"  },

    // ── C <stdint.h> aliases ────────────────────────────────────────────────
    { "int8_t",   "i32"  },
    { "int16_t",  "i32"  },
    { "int32_t",  "i32"  },
    { "int64_t",  "i64"  },
    { "uint8_t",  "u32"  },
    { "uint16_t", "u32"  },
    { "uint32_t", "u32"  },
    { "uint64_t", "u64"  },
    // ── C <stddef.h> aliases ────────────────────────────────────────────────
    // Both 32-bit on WebGPU's index space.
    { "size_t",    "u32" },
    { "ptrdiff_t", "i32" },

    // ── Float vectors ───────────────────────────────────────────────────────
    { "float2",   "vec2f" },
    { "float3",   "vec3f" },
    { "float4",   "vec4f" },
    // bfloat vectors — widened.
    { "bfloat2",  "vec2f" },
    { "bfloat3",  "vec3f" },
    { "bfloat4",  "vec4f" },

    // ── Half vectors ────────────────────────────────────────────────────────
    { "half2",    "vec2h" },
    { "half3",    "vec3h" },
    { "half4",    "vec4h" },

    // ── Int vectors ─────────────────────────────────────────────────────────
    { "int2",     "vec2i" },
    { "int3",     "vec3i" },
    { "int4",     "vec4i" },

    // ── Uint vectors ────────────────────────────────────────────────────────
    { "uint2",    "vec2u" },
    { "uint3",    "vec3u" },
    { "uint4",    "vec4u" },

    // ── 64-bit int vectors ──────────────────────────────────────────────────
    // WGSL has no standard i64/u64 vec; we emit `vecN<i64>`/`vecN<u64>` to
    // stay consistent with the scalar `long`/`ulong` mapping (also non-
    // standard). Consumers without 64-bit support must reject at emit.
    { "long2",    "vec2<i64>" },
    { "long3",    "vec3<i64>" },
    { "long4",    "vec4<i64>" },
    { "ulong2",   "vec2<u64>" },
    { "ulong3",   "vec3<u64>" },
    { "ulong4",   "vec4<u64>" },

    // ── Bool vectors ────────────────────────────────────────────────────────
    { "bool2",    "vec2<bool>" },
    { "bool3",    "vec3<bool>" },
    { "bool4",    "vec4<bool>" },

    // ── Narrow int vectors (char/uchar/short/ushort) — widened to i32/u32 ──
    { "char2",    "vec2i" },
    { "char3",    "vec3i" },
    { "char4",    "vec4i" },
    { "uchar2",   "vec2u" },
    { "uchar3",   "vec3u" },
    { "uchar4",   "vec4u" },
    { "short2",   "vec2i" },
    { "short3",   "vec3i" },
    { "short4",   "vec4i" },
    { "ushort2",  "vec2u" },
    { "ushort3",  "vec3u" },
    { "ushort4",  "vec4u" },

    // ── Float matrices ──────────────────────────────────────────────────────
    { "float2x2", "mat2x2f" }, { "float2x3", "mat2x3f" }, { "float2x4", "mat2x4f" },
    { "float3x2", "mat3x2f" }, { "float3x3", "mat3x3f" }, { "float3x4", "mat3x4f" },
    { "float4x2", "mat4x2f" }, { "float4x3", "mat4x3f" }, { "float4x4", "mat4x4f" },

    // ── Half matrices ───────────────────────────────────────────────────────
    { "half2x2",  "mat2x2h" }, { "half2x3",  "mat2x3h" }, { "half2x4",  "mat2x4h" },
    { "half3x2",  "mat3x2h" }, { "half3x3",  "mat3x3h" }, { "half3x4",  "mat3x4h" },
    { "half4x2",  "mat4x2h" }, { "half4x3",  "mat4x3h" }, { "half4x4",  "mat4x4h" },

    // ── Texture types ──────────────────────────────────────────────────────
    { "texture1d",           "texture_1d<f32>"   },
    { "texture2d",           "texture_2d<f32>"   },
    { "texture3d",           "texture_3d<f32>"   },
    { "texturecube",         "texture_cube<f32>" },
    { "texture2d_ms",        "texture_multisampled_2d<f32>"       },
    { "texture2d_ms_array",  "texture_multisampled_2d_array<f32>" },
    // Buffer texture (1D linear). WGSL has no dedicated buffer-texture
    // type; texture_1d is the closest analogue (sampler-less in practice,
    // single-axis load). Real MSL buffer textures can exceed 4K elements;
    // host-side fallback to a storage buffer is the right move there.
    { "texture_buffer",      "texture_1d<f32>"        },
    { "texture1d_array",     "texture_1d_array<f32>"   },
    { "texture2d_array",     "texture_2d_array<f32>"   },
    { "texturecube_array",   "texture_cube_array<f32>" },
    { "depth2d",             "texture_depth_2d"               },
    { "depth2d_ms",          "texture_depth_multisampled_2d"  },
    { "depth2d_array",       "texture_depth_2d_array"         },
    { "depthcube",           "texture_depth_cube"             },
    { "depthcube_array",     "texture_depth_cube_array"       },

    // ── Sampler ────────────────────────────────────────────────────────────
    { "sampler",  "sampler" },

    { NULL, NULL }
};

const char *msl_map_type(const char *msl_type) {
    // `packed_floatN` etc. exist purely to control buffer alignment.
    // WGSL has no equivalent; we map to the regular vector type. For
    // 2- and 4-element vectors the layout matches; 3-element vectors
    // gain trailing padding to 16 bytes, so host-side buffer layout
    // must be adjusted accordingly.
    if (strncmp(msl_type, "packed_", 7) == 0) {
        return msl_map_type(msl_type + 7);
    }
    for (int i = 0; type_map[i].msl; i++) {
        if (strcmp(type_map[i].msl, msl_type) == 0) return type_map[i].wgsl;
    }
    // User type (struct, etc.) — keep the name as-is so emit can pass
    // it through verbatim.
    return msl_type;
}

// Type-constructor name resolution. Functionally identical to
// msl_map_type — kept as a separate name so the call site can express
// intent ("constructor disguised as a call") and detect the case via
// `mapped != name`: when the input was a known type, the mapped name
// differs from the callee, and the caller emits a CONSTRUCT MIR node.
const char *msl_map_constructor(const char *name) {
    return msl_map_type(name);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Vertex layout (size + format) ───────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Joint table for `msl_type_size` (byte width) and `msl_vertex_format`
// (WebGPU vertex-format string). `vertex_format == NULL` means the type
// has no direct vertex-format spelling (e.g. `half`, `half3` — WebGPU
// only exposes float16x2 and float16x4).
static const struct {
    const char *msl;
    int         size;
    const char *vertex_format;
} scalar_map[] = {
    { "float",  4,  "float32"   },
    { "float2", 8,  "float32x2" },
    { "float3", 12, "float32x3" },
    { "float4", 16, "float32x4" },
    { "half",   2,  NULL        },
    { "half2",  4,  "float16x2" },
    { "half3",  6,  NULL        },
    { "half4",  8,  "float16x4" },
    { "int",    4,  "sint32"    },
    { "int2",   8,  "sint32x2"  },
    { "int3",   12, "sint32x3"  },
    { "int4",   16, "sint32x4"  },
    { "uint",   4,  "uint32"    },
    { "uint2",  8,  "uint32x2"  },
    { "uint3",  12, "uint32x3"  },
    { "uint4",  16, "uint32x4"  },
    { NULL, 0, NULL }
};

// Default vertex stride / format when the type isn't in the table. Both
// match the historic "vec4-sized fallback" — silent on unknown user
// types, but at least produces a layout that compiles.
#define MSL_DEFAULT_VERTEX_SIZE   16
#define MSL_DEFAULT_VERTEX_FORMAT "float32x4"

int msl_type_size(const char *msl_type) {
    for (int i = 0; scalar_map[i].msl; i++) {
        if (strcmp(scalar_map[i].msl, msl_type) == 0) return scalar_map[i].size;
    }
    return MSL_DEFAULT_VERTEX_SIZE;
}

const char *msl_vertex_format(const char *msl_type) {
    for (int i = 0; scalar_map[i].msl; i++) {
        if (strcmp(scalar_map[i].msl, msl_type) == 0 &&
            scalar_map[i].vertex_format) {
            return scalar_map[i].vertex_format;
        }
    }
    return MSL_DEFAULT_VERTEX_FORMAT;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Storage texture mapping ─────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static const struct {
    const char *msl_access;
    const char *wgsl_access;
} storage_access_map[] = {
    { "write",      "write"      },
    { "read_write", "read_write" },
    { "read",       "read"       },
    { NULL, NULL }
};

static const struct {
    const char *msl_tex;
    const char *wgsl_dim;
} storage_dim_map[] = {
    { "texture1d",        "texture_storage_1d"       },
    { "texture2d",        "texture_storage_2d"       },
    { "texture3d",        "texture_storage_3d"       },
    { "texture1d_array",  "texture_storage_1d_array" },
    { "texture2d_array",  "texture_storage_2d_array" },
    { NULL, NULL }
};

int msl_map_storage_texture(const char *tex_name, const char *access,
                            const char *pixel_format, char *out, int out_sz) {
    if (!access || !access[0]) return 0;

    // Only the write-capable access modes become WGSL storage textures.
    // `access::sample` (default) and read on a sampled texture stay on
    // the regular `texture_Nd<T>` path.
    const char *wgsl_access = NULL;
    for (int i = 0; storage_access_map[i].msl_access; i++) {
        if (strcmp(storage_access_map[i].msl_access, access) == 0) {
            wgsl_access = storage_access_map[i].wgsl_access;
            break;
        }
    }
    if (!wgsl_access) return 0;

    const char *dim = NULL;
    for (int i = 0; storage_dim_map[i].msl_tex; i++) {
        if (strcmp(storage_dim_map[i].msl_tex, tex_name) == 0) {
            dim = storage_dim_map[i].wgsl_dim;
            break;
        }
    }
    if (!dim) return 0;

    const char *fmt = (pixel_format && pixel_format[0]) ? pixel_format
                                                        : "rgba8unorm";
    snprintf(out, out_sz, "%s<%s, %s>", dim, fmt, wgsl_access);
    return 1;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Texture dimension string ────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Note: cube_array and 1d_array historically collapse onto their non-
// array spellings here ("cube" and "1d" respectively). The downstream
// JSON consumer carries layer-count separately, so the dimension string
// itself doesn't need to carry it. Preserved as-is to avoid breaking
// the metadata contract; readers should not infer "no array" from a
// missing `-array` suffix.
static const struct {
    const char *msl_tex;
    const char *dim;
} tex_dim_map[] = {
    { "texturecube",         "cube"     },
    { "texturecube_array",   "cube"     },   // see note above
    { "texture3d",           "3d"       },
    { "texture1d",           "1d"       },
    { "texture1d_array",     "1d"       },   // see note above
    { "texture2d",           "2d"       },
    { "texture2d_array",     "2d-array" },
    { "texture2d_ms",        "2d"       },
    { "texture2d_ms_array",  "2d-array" },
    { "depth2d",             "2d"       },
    { "depth2d_ms",          "2d"       },
    { "depth2d_array",       "2d-array" },
    { "depthcube",           "cube"     },
    { "depthcube_array",     "cube"     },
    { "texture_buffer",      "2d"       },
    { NULL, NULL }
};

const char *msl_tex_dimension(const char *msl_type) {
    for (int i = 0; tex_dim_map[i].msl_tex; i++) {
        if (strcmp(tex_dim_map[i].msl_tex, msl_type) == 0) {
            return tex_dim_map[i].dim;
        }
    }
    return "2d";
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Interpolation attribute mapping ─────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
// MSL fragment-input modifiers → WGSL @interpolate(...) args.
//   `flat`             → @interpolate(flat)
//   `*_perspective`    → @interpolate(perspective, <sampling>)
//   `*_no_perspective` → @interpolate(linear, <sampling>)

const char *msl_map_interpolate(const char *name) {
    if (!name) return NULL;
    if (strcmp(name, "flat") == 0)                    return "flat";
    if (strcmp(name, "center_perspective") == 0)      return "perspective, center";
    if (strcmp(name, "center_no_perspective") == 0)   return "linear, center";
    if (strcmp(name, "centroid_perspective") == 0)    return "perspective, centroid";
    if (strcmp(name, "centroid_no_perspective") == 0) return "linear, centroid";
    if (strcmp(name, "sample_perspective") == 0)      return "perspective, sample";
    if (strcmp(name, "sample_no_perspective") == 0)   return "linear, sample";
    return NULL;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Builtin attribute check ─────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

int msl_is_builtin_attr(const char *name) {
    static const char *builtins[] = {
        "position", "vertex_id", "instance_id", "front_facing", "sample_id",
        "thread_position_in_grid", "thread_position_in_threadgroup",
        "threadgroup_position_in_grid", "threads_per_threadgroup",
        // Fragment / vertex output
        "depth", "sample_mask", "clip_distance",
        NULL
    };
    for (int i = 0; builtins[i]; i++) {
        if (strcmp(name, builtins[i]) == 0) return 1;
    }
    return 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Builtin function table ──────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Single source of truth for "is this a known MSL builtin?", "what's its
// WGSL name?", and "how many trailing args do we drop?". Three helpers
// (`msl_is_builtin_func` / `msl_map_builtin_func` /
// `msl_builtin_drop_trailing_args`) each project this table along one
// axis.
//
// Conventions:
//   - `wgsl == NULL` means the WGSL name matches the MSL name verbatim
//     (e.g. `dot`, `cross`, `mix`).
//   - `drop` is the number of trailing args to strip during lowering;
//     0 by default. `MSL_DROP_ALL_ARGS` means "every arg" (used by
//     atomic_thread_fence whose mem_flags / memory_order / thread_scope
//     args have no WGSL counterpart).
static const struct {
    const char *msl;
    const char *wgsl;
    int         drop;
} builtin_func_table[] = {
    // ── Geometric / math (passthrough names) ────────────────────────────────
    { "normalize",  NULL, 0 }, { "dot",         NULL, 0 },
    { "cross",      NULL, 0 }, { "length",      NULL, 0 },
    { "distance",   NULL, 0 }, { "mix",         NULL, 0 },
    { "clamp",      NULL, 0 }, { "saturate",    NULL, 0 },
    { "step",       NULL, 0 }, { "smoothstep",  NULL, 0 },
    { "sin",        NULL, 0 }, { "cos",         NULL, 0 },
    { "tan",        NULL, 0 }, { "asin",        NULL, 0 },
    { "acos",       NULL, 0 }, { "atan",        NULL, 0 },
    { "atan2",      NULL, 0 }, { "abs",         NULL, 0 },
    { "floor",      NULL, 0 }, { "ceil",        NULL, 0 },
    { "round",      NULL, 0 }, { "fract",       NULL, 0 },
    { "min",        NULL, 0 }, { "max",         NULL, 0 },
    { "pow",        NULL, 0 }, { "sqrt",        NULL, 0 },
    { "exp",        NULL, 0 }, { "exp2",        NULL, 0 },
    { "log",        NULL, 0 }, { "log2",        NULL, 0 },
    { "fma",        NULL, 0 }, { "sign",        NULL, 0 },
    { "trunc",      NULL, 0 }, { "reflect",     NULL, 0 },
    { "refract",    NULL, 0 }, { "determinant", NULL, 0 },
    { "transpose",  NULL, 0 }, { "fwidth",      NULL, 0 },
    { "all",        NULL, 0 }, { "any",         NULL, 0 },
    { "select",     NULL, 0 }, { "modf",        NULL, 0 },
    { "frexp",      NULL, 0 }, { "ldexp",       NULL, 0 },
    // Hyperbolic
    { "sinh",       NULL, 0 }, { "cosh",        NULL, 0 },
    { "tanh",       NULL, 0 }, { "asinh",       NULL, 0 },
    { "acosh",      NULL, 0 }, { "atanh",       NULL, 0 },

    // ── Renamed math / bitwise ──────────────────────────────────────────────
    { "rsqrt",        "inverseSqrt",        0 },
    { "dfdx",         "dpdx",               0 },
    { "dfdy",         "dpdy",               0 },
    { "popcount",     "countOneBits",       0 },
    { "clz",          "countLeadingZeros",  0 },
    { "ctz",          "countTrailingZeros", 0 },
    { "reverse_bits", "reverseBits",        0 },
    { "extract_bits", "extractBits",        0 },
    { "insert_bits",  "insertBits",         0 },
    { "faceforward",  "faceForward",        0 },

    // ── Atomic ops (explicit form: drops memory_order; CAS drops 2) ─────────
    { "atomic_load_explicit",                    "atomicLoad",     1 },
    { "atomic_store_explicit",                   "atomicStore",    1 },
    { "atomic_exchange_explicit",                "atomicExchange", 1 },
    { "atomic_compare_exchange_weak_explicit",   "atomicCompareExchangeWeak", 2 },
    { "atomic_fetch_add_explicit",               "atomicAdd",      1 },
    { "atomic_fetch_sub_explicit",               "atomicSub",      1 },
    { "atomic_fetch_and_explicit",               "atomicAnd",      1 },
    { "atomic_fetch_or_explicit",                "atomicOr",       1 },
    { "atomic_fetch_xor_explicit",               "atomicXor",      1 },
    { "atomic_fetch_min_explicit",               "atomicMin",      1 },
    { "atomic_fetch_max_explicit",               "atomicMax",      1 },
    // Strong CAS — WGSL only has weak. Map both to weak; caller should
    // retry on spurious failure either way.
    { "atomic_compare_exchange_strong_explicit", "atomicCompareExchangeWeak", 2 },

    // ── Atomic non-explicit shortcuts (Metal 2+) ────────────────────────────
    { "atomic_load",                  "atomicLoad",                0 },
    { "atomic_store",                 "atomicStore",               0 },
    { "atomic_exchange",              "atomicExchange",            0 },
    { "atomic_compare_exchange_weak", "atomicCompareExchangeWeak", 0 },
    { "atomic_fetch_add",             "atomicAdd",                 0 },
    { "atomic_fetch_sub",             "atomicSub",                 0 },
    { "atomic_fetch_and",             "atomicAnd",                 0 },
    { "atomic_fetch_or",              "atomicOr",                  0 },
    { "atomic_fetch_xor",             "atomicXor",                 0 },
    { "atomic_fetch_min",             "atomicMin",                 0 },
    { "atomic_fetch_max",             "atomicMax",                 0 },
    { "atomic_compare_exchange_strong", "atomicCompareExchangeWeak", 0 },
    // Thread fence — closest WGSL primitive is workgroupBarrier. Drop
    // every MSL arg (mem_flags / memory_order / thread_scope).
    { "atomic_thread_fence",          "workgroupBarrier",          MSL_DROP_ALL_ARGS },

    // ── Barriers (drop mem_flags arg) ───────────────────────────────────────
    { "threadgroup_barrier", "workgroupBarrier", 1 },
    { "simdgroup_barrier",   "subgroupBarrier",  1 },

    // ── SIMD-group → WGSL subgroup ──────────────────────────────────────────
    { "simd_all",                      "subgroupAll",             0 },
    { "simd_any",                      "subgroupAny",             0 },
    { "simd_ballot",                   "subgroupBallot",          0 },
    { "simd_broadcast",                "subgroupBroadcast",       0 },
    { "simd_broadcast_first",          "subgroupBroadcastFirst",  0 },
    { "simd_is_first",                 "subgroupElect",           0 },
    { "simd_shuffle",                  "subgroupShuffle",         0 },
    { "simd_shuffle_up",               "subgroupShuffleUp",       0 },
    { "simd_shuffle_down",             "subgroupShuffleDown",     0 },
    { "simd_shuffle_xor",              "subgroupShuffleXor",      0 },
    { "simd_sum",                      "subgroupAdd",             0 },
    { "simd_product",                  "subgroupMul",             0 },
    { "simd_min",                      "subgroupMin",             0 },
    { "simd_max",                      "subgroupMax",             0 },
    { "simd_and",                      "subgroupAnd",             0 },
    { "simd_or",                       "subgroupOr",              0 },
    { "simd_xor",                      "subgroupXor",             0 },
    { "simd_prefix_exclusive_sum",     "subgroupExclusiveAdd",    0 },
    { "simd_prefix_inclusive_sum",     "subgroupInclusiveAdd",    0 },
    { "simd_prefix_exclusive_product", "subgroupExclusiveMul",    0 },
    { "simd_prefix_inclusive_product", "subgroupInclusiveMul",    0 },

    // ── Quad-group ──────────────────────────────────────────────────────────
    // Only `quad_broadcast` has a 1:1 WGSL mapping; other quad_* ops are
    // synthesized via helpers in builtins.c.
    { "quad_broadcast", "quadBroadcast", 0 },

    // ── Pack / unpack (Metal 4+) → direct WGSL equivalents ──────────────────
    { "pack_float_to_unorm4x8",    "pack4x8unorm",    0 },
    { "pack_float_to_snorm4x8",    "pack4x8snorm",    0 },
    { "pack_float_to_unorm2x16",   "pack2x16unorm",   0 },
    { "pack_float_to_snorm2x16",   "pack2x16snorm",   0 },
    { "unpack_unorm4x8_to_float",  "unpack4x8unorm",  0 },
    { "unpack_snorm4x8_to_float",  "unpack4x8snorm",  0 },
    { "unpack_unorm2x16_to_float", "unpack2x16unorm", 0 },
    { "unpack_snorm2x16_to_float", "unpack2x16snorm", 0 },

    { NULL, NULL, 0 }
};

// One linear scan, three projections.
static int find_builtin(const char *name) {
    for (int i = 0; builtin_func_table[i].msl; i++) {
        if (strcmp(builtin_func_table[i].msl, name) == 0) return i;
    }
    return -1;
}

int msl_is_builtin_func(const char *name) {
    return find_builtin(name) >= 0;
}

const char *msl_map_builtin_func(const char *name) {
    int i = find_builtin(name);
    if (i < 0) return name;
    return builtin_func_table[i].wgsl ? builtin_func_table[i].wgsl : name;
}

int msl_builtin_drop_trailing_args(const char *msl_name) {
    int i = find_builtin(msl_name);
    return i < 0 ? 0 : builtin_func_table[i].drop;
}
