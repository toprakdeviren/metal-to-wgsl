#pragma once
// msl_types.h — Centralized MSL ↔ WGSL Type Mapping
// ──────────────────────────────────────────────────────────────────────────────
// Single source of truth for type conversion between Metal and WebGPU shading
// languages. Used by both msl_lower.c and mir_to_wgsl.c.
// ──────────────────────────────────────────────────────────────────────────────

/// Map an MSL type name to WGSL equivalent.
/// Returns the input string unchanged for user-defined types (structs).
const char *msl_map_type(const char *msl_type);

/// Map MSL constructor name to WGSL (same as type mapping).
const char *msl_map_constructor(const char *name);

/// Return the byte size of an MSL type (for vertex layout).
int msl_type_size(const char *msl_type);

/// Return the WebGPU vertex format string for an MSL type.
const char *msl_vertex_format(const char *msl_type);

/// Return the texture dimension string for an MSL texture type.
const char *msl_tex_dimension(const char *msl_type);

/// Map a storage texture — Metal's
/// `texture2d<float, access::write, rgba8unorm>` — to WGSL
/// `texture_storage_2d<rgba8unorm, write>`. Writes into `out` and returns
/// non-zero on success. Returns 0 when `access` is empty or not a
/// storage-texture access (caller should fall back to msl_map_type).
int msl_map_storage_texture(const char *tex_name, const char *access,
                            const char *pixel_format, char *out, int out_sz);

/// Check if an attribute name is a builtin (position, vertex_id, etc.).
int msl_is_builtin_attr(const char *name);

/// Check if a function name is a builtin WGSL function.
int msl_is_builtin_func(const char *name);

/// Map an MSL builtin function name to WGSL equivalent.
const char *msl_map_builtin_func(const char *name);

/// MSL builtin drops args in WGSL: barriers drop mem_flags,
/// atomic_*_explicit drops trailing memory_order parameter(s).
/// Returns the number of trailing args to drop, or 0.
int msl_builtin_drop_trailing_args(const char *msl_name);

/// Map an MSL interpolation attribute name (e.g. "flat",
/// "centroid_perspective", "sample_no_perspective") to its WGSL
/// `@interpolate(...)` argument list (e.g. "flat", "perspective, centroid",
/// "linear, sample"). Returns NULL if the name is not an interpolation
/// modifier. The returned pointer is to a static string.
const char *msl_map_interpolate(const char *name);
