// src/lower/builtins.c — MSL builtin → WGSL inline rewrites.
// ──────────────────────────────────────────────────────────────────────────────
// `rewrite_int_extension` maps every MSL stdlib call without a direct
// WGSL builtin to a synthesized MIR tree — algebraic expansions for the
// simple cases (`min3(a,b,c) → min(a, min(b,c))`), helper-function calls
// for the ones that need temporaries (`mulhi`, `__rotate_i32`, the quad
// shuffle family). Helpers go through `mir_require_helper` and are
// emitted once at the top of the WGSL output.
//
// The dispatch is split into one function per logical group so each
// case-list stays under a screenful and the top-level orchestrator
// simply tries each in turn.
//
// ── Operand-duplication caveat ──────────────────────────────────────────────
// Several expansions reference an arg pointer multiple times. The WGSL
// emitter copies the expression text per use, so a side-effecting arg
// (`sub_sat(x++, y)`) will execute the side effect more than once. In
// practice operands are nearly always idents or literals, so this is
// tolerated; per-case comments call out the duplicating ones.
// ──────────────────────────────────────────────────────────────────────────────

#include <string.h>
#include <stdio.h>

#include "private.h"
#include "types.h"

// ─────────────────────────────────────────────────────────────────────────────
// ── Static dispatch tables ──────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Saturating int conversions: `convert_<T>_saturate(x)` clamps x to T's
// range, then converts. Our type system widens char/uchar/short/ushort
// to i32/u32 in WGSL, so the *result* is always i32/u32 — but the
// *clamp range* still depends on the named target.
static const struct {
    const char *callee;
    const char *target;
    double      lo, hi;
} convert_saturate_table[] = {
    { "convert_char_saturate",   "i32", -128.0,           127.0 },
    { "convert_uchar_saturate",  "u32",    0.0,           255.0 },
    { "convert_short_saturate",  "i32", -32768.0,         32767.0 },
    { "convert_ushort_saturate", "u32",    0.0,           65535.0 },
    { "convert_int_saturate",    "i32", -2147483648.0,    2147483647.0 },
    { "convert_uint_saturate",   "u32",    0.0,           4294967295.0 },
    { NULL, NULL, 0, 0 }
};

// Quad reduction operations — 2-swap fold (X axis then Y axis).
// `bin_op` and `fn_op` are mutually exclusive: a row uses one or the
// other depending on whether the reduction is operator-shaped (+ - & |)
// or function-shaped (min/max).
static const struct {
    const char *callee;
    const char *bin_op;     // when non-NULL: emit `(v op swap)`
    const char *fn_op;      // when non-NULL: emit `<fn>(v, swap)`
    int         prec;       // precedence for bin_op (ignored for fn_op)
} quad_reductions[] = {
    { "quad_sum",     "+",  NULL,  PREC_ADDITIVE       },
    { "quad_product", "*",  NULL,  PREC_MULTIPLICATIVE },
    { "quad_and",     "&",  NULL,  PREC_BITWISE_HIGH   },
    { "quad_or",      "|",  NULL,  PREC_BITWISE_LOW    },
    { "quad_xor",     "^",  NULL,  PREC_BITWISE_LOW    },
    { "quad_min",     NULL, "min", 0                   },
    { "quad_max",     NULL, "max", 0                   },
    { NULL, NULL, NULL, 0 }
};

// pack_half_to_<unorm|snorm><N>x<bits>: byte layout is identical to the
// float-input variants because the unorm/snorm encoding doesn't care
// about source precision. We route through the WGSL float-input pack
// builtin via an explicit half-to-float vector cast at the call site.
static const struct {
    const char *callee;
    const char *wgsl_pack;
    const char *vec_cast;       // half-to-float cast applied at call site
} pack_half_table[] = {
    { "pack_half_to_unorm4x8",  "pack4x8unorm",  "vec4f" },
    { "pack_half_to_snorm4x8",  "pack4x8snorm",  "vec4f" },
    { "pack_half_to_unorm2x16", "pack2x16unorm", "vec2f" },
    { "pack_half_to_snorm2x16", "pack2x16snorm", "vec2f" },
    { NULL, NULL, NULL }
};

// unpack_<unorm|snorm><N>x<bits>_to_half: WGSL returns vec<f32>; wrap
// in vec<half> constructor so the result type matches MSL.
static const struct {
    const char *callee;
    const char *wgsl_unpack;
    const char *vec_cast;       // f32-to-half cast around result
} unpack_half_table[] = {
    { "unpack_unorm4x8_to_half",  "unpack4x8unorm",  "vec4h" },
    { "unpack_snorm4x8_to_half",  "unpack4x8snorm",  "vec4h" },
    { "unpack_unorm2x16_to_half", "unpack2x16unorm", "vec2h" },
    { "unpack_snorm2x16_to_half", "unpack2x16snorm", "vec2h" },
    { NULL, NULL, NULL }
};

// ─────────────────────────────────────────────────────────────────────────────
// ── Quad helper utilities ───────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

// Pick the WGSL element type for a quad helper given its first arg, or
// NULL when the type isn't one we support (i32 / u32 / f32). Used by
// every quad rewrite below.
static const char *quad_elem_type(const MIRExpr *a) {
    if (!a || !a->mslType[0]) return NULL;
    const char *wt = msl_map_type(a->mslType);
    if (strcmp(wt, "i32") == 0 ||
        strcmp(wt, "u32") == 0 ||
        strcmp(wt, "f32") == 0) return wt;
    return NULL;
}

// Register `__quad_shuffle_<wt>` once per element type. All other quad
// helpers in this file are built on top of it.
static void require_quad_shuffle(MIRModule *mod, const char *wt) {
    char name[MIR_HELPER_NAME_MAX];
    snprintf(name, sizeof(name), "__quad_shuffle_%s", wt);
    char src[MIR_HELPER_SRC_MAX];
    snprintf(src, sizeof(src),
        "fn __quad_shuffle_%s(v: %s, lane: u32) -> %s {\n"
        "    let me: u32 = subgroup_invocation_id & 3u;\n"
        "    let want: u32 = lane ^ me;\n"
        "    let v1 = quadSwapX(v);\n"
        "    let v2 = quadSwapY(v);\n"
        "    let v3 = quadSwapDiagonal(v);\n"
        "    return select(select(v, v1, want == 1u), "
                         "select(v2, v3, want == 3u), want >= 2u);\n"
        "}", wt, wt, wt);
    mir_require_helper(mod, name, src);
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Group rewrites ──────────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────
// Each `rewrite_<group>` returns a synthesized MIR expression for callees
// in its scope, or NULL otherwise. The top-level dispatcher tries them
// in order; the first non-NULL result wins.

// ── Integer math extensions ─────────────────────────────────────────────────

static MIRExpr *rewrite_int_math(MIRModule *mod, const char *callee,
                                 MIRExpr **args, int argc) {
    // min3(a,b,c) → min(a, min(b, c))
    if (strcmp(callee, "min3") == 0 && argc == 3) {
        return make_builtin_call(mod, "min", args[0],
                                 make_builtin_call(mod, "min", args[1], args[2], NULL),
                                 NULL);
    }
    // max3(a,b,c) → max(a, max(b, c))
    if (strcmp(callee, "max3") == 0 && argc == 3) {
        return make_builtin_call(mod, "max", args[0],
                                 make_builtin_call(mod, "max", args[1], args[2], NULL),
                                 NULL);
    }
    // median3 / fmedian3(a,b,c) → clamp(a, min(b,c), max(b,c))
    if ((strcmp(callee, "median3") == 0 || strcmp(callee, "fmedian3") == 0)
        && argc == 3) {
        return make_builtin_call(mod, "clamp", args[0],
                                 make_builtin_call(mod, "min", args[1], args[2], NULL),
                                 make_builtin_call(mod, "max", args[1], args[2], NULL));
    }
    // length_squared(v) → dot(v, v) — duplicates v.
    if (strcmp(callee, "length_squared") == 0 && argc == 1) {
        return make_builtin_call(mod, "dot", args[0], args[0], NULL);
    }
    // distance_squared(a, b) → dot(a-b, a-b) — duplicates the subtraction.
    if (strcmp(callee, "distance_squared") == 0 && argc == 2) {
        MIRExpr *d1 = make_binop(mod, "-", PREC_ADDITIVE, args[0], args[1]);
        MIRExpr *d2 = make_binop(mod, "-", PREC_ADDITIVE, args[0], args[1]);
        return make_builtin_call(mod, "dot", d1, d2, NULL);
    }
    // abs_diff(a,b) → max(a,b) - min(a,b) — duplicates a and b.
    if (strcmp(callee, "abs_diff") == 0 && argc == 2) {
        return make_binop(mod, "-", PREC_ADDITIVE,
                          make_builtin_call(mod, "max", args[0], args[1], NULL),
                          make_builtin_call(mod, "min", args[0], args[1], NULL));
    }
    // mul24(a,b) → a * b. Modern HW; full 32-bit mul is fine.
    if (strcmp(callee, "mul24") == 0 && argc == 2) {
        return make_binop(mod, "*", PREC_MULTIPLICATIVE, args[0], args[1]);
    }
    // hadd(a,b) → ((a >> 1) + (b >> 1) + ((a & b) & 1)) — duplicates a,b.
    if (strcmp(callee, "hadd") == 0 && argc == 2) {
        MIRExpr *one  = make_int_literal(mod, 1);
        MIRExpr *one2 = make_int_literal(mod, 1);
        MIRExpr *a_sr = make_binop(mod, ">>", PREC_RELATIONAL, args[0], one);
        MIRExpr *b_sr = make_binop(mod, ">>", PREC_RELATIONAL, args[1], one2);
        MIRExpr *anb  = make_binop(mod, "&",  PREC_BITWISE_HIGH, args[0], args[1]);
        MIRExpr *carry= make_binop(mod, "&",  PREC_BITWISE_HIGH, anb,
                                   make_int_literal(mod, 1));
        return make_binop(mod, "+", PREC_ADDITIVE,
                          make_binop(mod, "+", PREC_ADDITIVE, a_sr, b_sr),
                          carry);
    }
    // rhadd(a,b) → ((a >> 1) + (b >> 1) + ((a | b) & 1)) — duplicates a,b.
    if (strcmp(callee, "rhadd") == 0 && argc == 2) {
        MIRExpr *one  = make_int_literal(mod, 1);
        MIRExpr *one2 = make_int_literal(mod, 1);
        MIRExpr *a_sr = make_binop(mod, ">>", PREC_RELATIONAL, args[0], one);
        MIRExpr *b_sr = make_binop(mod, ">>", PREC_RELATIONAL, args[1], one2);
        MIRExpr *aob  = make_binop(mod, "|",  PREC_BITWISE_LOW,  args[0], args[1]);
        MIRExpr *carry= make_binop(mod, "&",  PREC_BITWISE_HIGH, aob,
                                   make_int_literal(mod, 1));
        return make_binop(mod, "+", PREC_ADDITIVE,
                          make_binop(mod, "+", PREC_ADDITIVE, a_sr, b_sr),
                          carry);
    }
    // rotate(v, n) — circular left shift.
    //   u32: (v << n) | (v >> (32 - n))   — inline; duplicates v.
    //   i32: __rotate_i32(v, n)            — helper bitcasts to/from u32.
    if (strcmp(callee, "rotate") == 0 && argc == 2) {
        if (msl_type_is_signed_int(args[0]->mslType)) {
            mir_require_helper(mod, "__rotate_i32",
                "fn __rotate_i32(v: i32, n: i32) -> i32 {\n"
                "    let u: u32 = bitcast<u32>(v);\n"
                "    let k: u32 = bitcast<u32>(n) & 31u;\n"
                "    return bitcast<i32>((u << k) | (u >> (32u - k)));\n"
                "}");
            return make_builtin_call(mod, "__rotate_i32", args[0], args[1], NULL);
        }
        MIRExpr *w     = make_int_literal(mod, 32);
        MIRExpr *left  = make_binop(mod, "<<", PREC_RELATIONAL, args[0], args[1]);
        MIRExpr *right = make_binop(mod, ">>", PREC_RELATIONAL, args[0],
                                    make_binop(mod, "-", PREC_ADDITIVE, w, args[1]));
        return make_binop(mod, "|", PREC_MULTIPLICATIVE, left, right);
    }
    // add_sat(a, b) — saturating add.
    //   u32: a + min(b, U32_MAX - a)   — inline.
    //   i32: __add_sat_i32 helper.
    if (strcmp(callee, "add_sat") == 0 && argc == 2) {
        if (msl_type_is_signed_int(args[0]->mslType)) {
            mir_require_helper(mod, "__add_sat_i32",
                "fn __add_sat_i32(a: i32, b: i32) -> i32 {\n"
                "    let r: i32 = a + b;\n"
                "    // Overflow when a and b share a sign but r has the opposite.\n"
                "    if (((a ^ r) & (b ^ r)) < 0) {\n"
                "        return select(2147483647, -2147483648, a < 0);\n"
                "    }\n"
                "    return r;\n"
                "}");
            return make_builtin_call(mod, "__add_sat_i32", args[0], args[1], NULL);
        }
        MIRExpr *cap     = make_int_literal(mod, 4294967295LL);
        MIRExpr *room    = make_binop(mod, "-", PREC_ADDITIVE, cap, args[0]);
        MIRExpr *clamped = make_builtin_call(mod, "min", args[1], room, NULL);
        return make_binop(mod, "+", PREC_ADDITIVE, args[0], clamped);
    }
    // sub_sat(a, b) — saturating subtract.
    //   u32: a - min(b, a)   — inline.
    //   i32: __sub_sat_i32 helper.
    if (strcmp(callee, "sub_sat") == 0 && argc == 2) {
        if (msl_type_is_signed_int(args[0]->mslType)) {
            mir_require_helper(mod, "__sub_sat_i32",
                "fn __sub_sat_i32(a: i32, b: i32) -> i32 {\n"
                "    let r: i32 = a - b;\n"
                "    // Overflow when a and b have different signs and r's sign\n"
                "    // differs from a's.\n"
                "    if (((a ^ b) & (a ^ r)) < 0) {\n"
                "        return select(2147483647, -2147483648, a < 0);\n"
                "    }\n"
                "    return r;\n"
                "}");
            return make_builtin_call(mod, "__sub_sat_i32", args[0], args[1], NULL);
        }
        MIRExpr *clamped = make_builtin_call(mod, "min", args[1], args[0], NULL);
        return make_binop(mod, "-", PREC_ADDITIVE, args[0], clamped);
    }
    // mulhi(a, b) → __mulhi_u32(a, b). Helper splits each operand into
    // 16-bit halves and recombines — correct for the full u32 range.
    if (strcmp(callee, "mulhi") == 0 && argc == 2) {
        mir_require_helper(mod, "__mulhi_u32",
            "fn __mulhi_u32(a: u32, b: u32) -> u32 {\n"
            "    let al: u32 = a & 0xFFFFu;\n"
            "    let ah: u32 = a >> 16u;\n"
            "    let bl: u32 = b & 0xFFFFu;\n"
            "    let bh: u32 = b >> 16u;\n"
            "    let ll: u32 = al * bl;\n"
            "    let lh: u32 = al * bh;\n"
            "    let hl: u32 = ah * bl;\n"
            "    let hh: u32 = ah * bh;\n"
            "    let mid: u32 = (ll >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);\n"
            "    return hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u);\n"
            "}");
        return make_builtin_call(mod, "__mulhi_u32", args[0], args[1], NULL);
    }
    return NULL;
}

// ── Float math extensions ───────────────────────────────────────────────────

static MIRExpr *rewrite_float_math(MIRModule *mod, const char *callee,
                                   MIRExpr **args, int argc) {
    // expm1(x) → exp(x) - 1.0. Loses precision for small x; functional.
    if (strcmp(callee, "expm1") == 0 && argc == 1) {
        return make_binop(mod, "-", PREC_ADDITIVE,
                          make_builtin_call(mod, "exp", args[0], NULL, NULL),
                          make_float_literal(mod, 1.0));
    }
    // hypot(x, y) → sqrt(x*x + y*y). Not overflow-safe; matches naive impl.
    if (strcmp(callee, "hypot") == 0 && argc == 2) {
        MIRExpr *xx = make_binop(mod, "*", PREC_MULTIPLICATIVE, args[0], args[0]);
        MIRExpr *yy = make_binop(mod, "*", PREC_MULTIPLICATIVE, args[1], args[1]);
        return make_builtin_call(mod, "sqrt",
                                 make_binop(mod, "+", PREC_ADDITIVE, xx, yy),
                                 NULL, NULL);
    }
    // cospi(x) → cos(x*PI), sinpi → sin(x*PI), tanpi → tan(x*PI).
    if ((strcmp(callee, "cospi") == 0 || strcmp(callee, "sinpi") == 0 ||
         strcmp(callee, "tanpi") == 0) && argc == 1) {
        const char *trig = (callee[0] == 'c') ? "cos"
                         : (callee[0] == 's') ? "sin" : "tan";
        return make_builtin_call(mod, trig,
                                 make_binop(mod, "*", PREC_MULTIPLICATIVE, args[0],
                                            make_float_literal(mod, 3.141592653589793)),
                                 NULL, NULL);
    }
    // copysign(x, y) → abs(x) * select(1.0, -1.0, y < 0.0).
    if (strcmp(callee, "copysign") == 0 && argc == 2) {
        MIRExpr *abs_x = make_builtin_call(mod, "abs", args[0], NULL, NULL);
        MIRExpr *cmp   = make_binop(mod, "<", PREC_RELATIONAL, args[1],
                                    make_float_literal(mod, 0.0));
        MIRExpr *sign  = make_builtin_call(mod, "select",
                                           make_float_literal(mod,  1.0),
                                           make_float_literal(mod, -1.0),
                                           cmp);
        return make_binop(mod, "*", PREC_MULTIPLICATIVE, abs_x, sign);
    }
    // fdim(x, y) → max(x - y, 0.0). Positive difference.
    if (strcmp(callee, "fdim") == 0 && argc == 2) {
        return make_builtin_call(mod, "max",
                                 make_binop(mod, "-", PREC_ADDITIVE, args[0], args[1]),
                                 make_float_literal(mod, 0.0),
                                 NULL);
    }
    // rint(x) → round(x). WGSL `round` already rounds-to-nearest-even.
    if (strcmp(callee, "rint") == 0 && argc == 1) {
        return make_builtin_call(mod, "round", args[0], NULL, NULL);
    }
    // log10(x) → log(x) * (1/ln(10)).
    if (strcmp(callee, "log10") == 0 && argc == 1) {
        return make_binop(mod, "*", PREC_MULTIPLICATIVE,
                          make_builtin_call(mod, "log", args[0], NULL, NULL),
                          make_float_literal(mod, 0.4342944819032518));
    }
    // exp10(x) → exp(x * ln(10)).
    if (strcmp(callee, "exp10") == 0 && argc == 1) {
        return make_builtin_call(mod, "exp",
                                 make_binop(mod, "*", PREC_MULTIPLICATIVE, args[0],
                                            make_float_literal(mod, 2.302585092994046)),
                                 NULL, NULL);
    }
    // divide(a, b) → a / b. Just exposes fast divide as a name.
    if (strcmp(callee, "divide") == 0 && argc == 2) {
        return make_binop(mod, "/", PREC_MULTIPLICATIVE, args[0], args[1]);
    }
    // powr(x, y) → pow(x, y). Spec-equivalent when x ≥ 0.
    if (strcmp(callee, "powr") == 0 && argc == 2) {
        return make_builtin_call(mod, "pow", args[0], args[1], NULL);
    }
    // cbrt(x) → sign(x) * pow(abs(x), 1/3) — duplicates x.
    if (strcmp(callee, "cbrt") == 0 && argc == 1) {
        MIRExpr *abs_x = make_builtin_call(mod, "abs",  args[0], NULL, NULL);
        MIRExpr *third = make_float_literal(mod, 1.0/3.0);
        MIRExpr *mag   = make_builtin_call(mod, "pow",  abs_x,   third, NULL);
        MIRExpr *sgn   = make_builtin_call(mod, "sign", args[0], NULL,  NULL);
        return make_binop(mod, "*", PREC_MULTIPLICATIVE, sgn, mag);
    }
    // fmod(x, y) → x % y. WGSL's `%` on floats is the C/MSL fmod semantic.
    if (strcmp(callee, "fmod") == 0 && argc == 2) {
        return make_binop(mod, "%", PREC_MULTIPLICATIVE, args[0], args[1]);
    }
    return NULL;
}

// ── sincos ──────────────────────────────────────────────────────────────────

static MIRExpr *rewrite_sincos(MIRModule *mod, const char *callee,
                               MIRExpr **args, int argc) {
    if (strcmp(callee, "sincos") != 0 || argc != 2) return NULL;

    // Second arg is an out-parameter — must be an addressable storage
    // location. Reject obvious rvalues with a structured diagnostic
    // before WGSL's pointer-type check fires with an opaque message.
    MIRExprKind k = args[1]->kind;
    int is_lvalue = (k == MIR_EXPR_IDENT  ||
                     k == MIR_EXPR_MEMBER ||
                     k == MIR_EXPR_SWIZZLE ||
                     k == MIR_EXPR_INDEX);
    if (!is_lvalue) {
        mir_push_error(mod,
            "sincos: second argument must be an lvalue (variable, "
            "field, or array element) — sincos writes cos(x) to "
            "that location by reference");
        return make_int_literal(mod, 0);
    }
    mir_require_helper(mod, "__sincos",
        "fn __sincos(x: f32, c_out: ptr<function, f32>) -> f32 {\n"
        "    *c_out = cos(x);\n"
        "    return sin(x);\n"
        "}");
    // MSL writes `sincos(x, c)` without explicit &; synthesize the
    // address-of here so the helper receives a function-scope pointer.
    MIRExpr *addr = make_unary(mod, "&", args[1]);
    return make_builtin_call(mod, "__sincos", args[0], addr, NULL);
}

// ── convert_*_saturate (table-driven) ───────────────────────────────────────

static MIRExpr *rewrite_convert_saturate(MIRModule *mod, const char *callee,
                                         MIRExpr **args, int argc) {
    if (argc != 1) return NULL;
    for (int i = 0; convert_saturate_table[i].callee; i++) {
        if (strcmp(callee, convert_saturate_table[i].callee) != 0) continue;
        const char *target = convert_saturate_table[i].target;
        double      lo     = convert_saturate_table[i].lo;
        double      hi     = convert_saturate_table[i].hi;
        // <target>(clamp(x, lo, hi))
        MIRExpr *clamped = make_builtin_call(mod, "clamp", args[0],
                                             make_float_literal(mod, lo),
                                             make_float_literal(mod, hi));
        return make_builtin_call(mod, target, clamped, NULL, NULL);
    }
    return NULL;
}

// ── Relational extensions ───────────────────────────────────────────────────

static MIRExpr *rewrite_relational(MIRModule *mod, const char *callee,
                                   MIRExpr **args, int argc) {
    // isnan(x) → x != x. Only NaN is unequal to itself.
    if (strcmp(callee, "isnan") == 0 && argc == 1) {
        return make_binop(mod, "!=", PREC_BITWISE_HIGH, args[0], args[0]);
    }
    // isinf(x) → abs(x) > 3.4028235e38 (f32 max finite).
    if (strcmp(callee, "isinf") == 0 && argc == 1) {
        return make_binop(mod, ">", PREC_RELATIONAL,
                          make_builtin_call(mod, "abs", args[0], NULL, NULL),
                          make_float_literal(mod, 3.4028234663852886e38));
    }
    // isfinite(x) → (x == x) && (abs(x) <= f32_max) — duplicates x.
    if (strcmp(callee, "isfinite") == 0 && argc == 1) {
        MIRExpr *not_nan = make_binop(mod, "==", PREC_BITWISE_HIGH, args[0], args[0]);
        MIRExpr *bounded = make_binop(mod, "<=", PREC_RELATIONAL,
                                      make_builtin_call(mod, "abs", args[0], NULL, NULL),
                                      make_float_literal(mod, 3.4028234663852886e38));
        return make_binop(mod, "&&", PREC_LOGICAL, not_nan, bounded);
    }
    // not(v) → !v.
    if (strcmp(callee, "not") == 0 && argc == 1) {
        return make_unary(mod, "!", args[0]);
    }
    // isordered(x, y) → (x == x) && (y == y).
    if (strcmp(callee, "isordered") == 0 && argc == 2) {
        MIRExpr *x_ok = make_binop(mod, "==", PREC_BITWISE_HIGH, args[0], args[0]);
        MIRExpr *y_ok = make_binop(mod, "==", PREC_BITWISE_HIGH, args[1], args[1]);
        return make_binop(mod, "&&", PREC_LOGICAL, x_ok, y_ok);
    }
    // isunordered(x, y) → (x != x) || (y != y).
    if (strcmp(callee, "isunordered") == 0 && argc == 2) {
        MIRExpr *x_nan = make_binop(mod, "!=", PREC_BITWISE_HIGH, args[0], args[0]);
        MIRExpr *y_nan = make_binop(mod, "!=", PREC_BITWISE_HIGH, args[1], args[1]);
        return make_binop(mod, "||", PREC_LOGICAL, x_nan, y_nan);
    }
    // signbit(x) → (bitcast<u32>(x) >> 31u) != 0u. Inflate the outer
    // op's precedence so the emitter wraps the shift child.
    if (strcmp(callee, "signbit") == 0 && argc == 1) {
        MIRExpr *bits = make_builtin_call(mod, "bitcast<u32>", args[0], NULL, NULL);
        MIRExpr *top  = make_binop(mod, ">>", PREC_RELATIONAL, bits,
                                   make_int_literal(mod, 31));
        return make_binop(mod, "!=", PREC_MULTIPLICATIVE, top,
                          make_int_literal(mod, 0));
    }
    // isnormal(x) → (x == x) && (abs(x) >= f32_min_normal) && (abs(x) <= f32_max).
    // Duplicates x and abs(x).
    if (strcmp(callee, "isnormal") == 0 && argc == 1) {
        const double fmin = 1.1754943508222875e-38;  // smallest positive normal f32
        const double fmax = 3.4028234663852886e38;
        MIRExpr *not_nan = make_binop(mod, "==", PREC_BITWISE_HIGH, args[0], args[0]);
        MIRExpr *abs_lo  = make_binop(mod, ">=", PREC_RELATIONAL,
                                      make_builtin_call(mod, "abs", args[0], NULL, NULL),
                                      make_float_literal(mod, fmin));
        MIRExpr *abs_hi  = make_binop(mod, "<=", PREC_RELATIONAL,
                                      make_builtin_call(mod, "abs", args[0], NULL, NULL),
                                      make_float_literal(mod, fmax));
        return make_binop(mod, "&&", PREC_LOGICAL,
                          make_binop(mod, "&&", PREC_LOGICAL, not_nan, abs_lo),
                          abs_hi);
    }
    // ilogb(x) → i32((bitcast<u32>(x) >> 23u) & 255u) - 127. Spec-deviant
    // for x=0/Inf/NaN — MSL returns sentinel values we can't cheaply produce.
    if (strcmp(callee, "ilogb") == 0 && argc == 1) {
        MIRExpr *bits    = make_builtin_call(mod, "bitcast<u32>", args[0], NULL, NULL);
        MIRExpr *shifted = make_binop(mod, ">>", PREC_RELATIONAL, bits,
                                      make_int_literal(mod, 23));
        // Inflate `&` precedence above `>>` so the emitter wraps the shift,
        // which WGSL requires when mixing bitwise and shift operators.
        MIRExpr *masked  = make_binop(mod, "&", PREC_MULTIPLICATIVE, shifted,
                                      make_int_literal(mod, 255));
        MIRExpr *as_i32  = make_builtin_call(mod, "i32", masked, NULL, NULL);
        return make_binop(mod, "-", PREC_ADDITIVE, as_i32, make_int_literal(mod, 127));
    }
    return NULL;
}

// ── SIMD-group extensions ───────────────────────────────────────────────────

static MIRExpr *rewrite_simd_group(MIRModule *mod, const char *callee,
                                   MIRExpr **args, int argc) {
    // simd_active_threads_mask() → subgroupBallot(true).x. MSL returns
    // a `simd_vote` (uint64); we narrow to u32 via the first component
    // of the WGSL ballot vec4<u32>.
    if (strcmp(callee, "simd_active_threads_mask") == 0 && argc == 0) {
        MIRExpr *t = alloc_expr(mod, MIR_EXPR_LITERAL_BOOL);
        t->data.bool_val = 1;
        MIRExpr *ballot = make_builtin_call(mod, "subgroupBallot", t, NULL, NULL);
        MIRExpr *m = alloc_expr(mod, MIR_EXPR_MEMBER);
        m->data.member.object = ballot;
        snprintf(m->data.member.member, sizeof(m->data.member.member), "x");
        return m;
    }

    // simd_shuffle_and_fill_up/down(value, fill, delta): out-of-range
    // lanes return `fill` instead of WGSL's implementation-defined edge
    // behavior. Type-parameterized helper (i32/u32/f32).
    if ((strcmp(callee, "simd_shuffle_and_fill_up") == 0 ||
         strcmp(callee, "simd_shuffle_and_fill_down") == 0) && argc == 3) {
        const char *wt = (args[0] && args[0]->mslType[0])
                         ? msl_map_type(args[0]->mslType) : NULL;
        if (!wt) return NULL;
        if (strcmp(wt, "i32") != 0 && strcmp(wt, "u32") != 0 &&
            strcmp(wt, "f32") != 0) return NULL;
        int is_down = strcmp(callee, "simd_shuffle_and_fill_down") == 0;
        char name[MIR_HELPER_NAME_MAX];
        snprintf(name, sizeof(name), "__simd_fill_%s_%s",
                 is_down ? "down" : "up", wt);
        char src[MIR_HELPER_SRC_MAX];
        if (is_down) {
            snprintf(src, sizeof(src),
                "fn %s(v: %s, fill: %s, delta: u32) -> %s {\n"
                "    let target = subgroup_invocation_id + delta;\n"
                "    if (target >= subgroup_size) { return fill; }\n"
                "    return subgroupShuffle(v, target);\n"
                "}", name, wt, wt, wt);
        } else {
            snprintf(src, sizeof(src),
                "fn %s(v: %s, fill: %s, delta: u32) -> %s {\n"
                "    if (delta > subgroup_invocation_id) { return fill; }\n"
                "    return subgroupShuffle(v, subgroup_invocation_id - delta);\n"
                "}", name, wt, wt, wt);
        }
        mir_require_helper(mod, name, src);
        MIRExpr *d_u = make_builtin_call(mod, "u32", args[2], NULL, NULL);
        return make_builtin_call(mod, name, args[0], args[1], d_u);
    }

    // simd_shuffle_rotate_up/down(v, n) — wrap-around variant. Absolute
    // lane shuffle for true rotate semantics; subgroupShuffleUp/Down is
    // lossy at edges.
    if ((strcmp(callee, "simd_shuffle_rotate_up") == 0 ||
         strcmp(callee, "simd_shuffle_rotate_down") == 0) && argc == 2) {
        const char *wt = (args[0] && args[0]->mslType[0])
                         ? msl_map_type(args[0]->mslType) : NULL;
        if (!wt) return NULL;
        if (strcmp(wt, "i32") != 0 && strcmp(wt, "u32") != 0 &&
            strcmp(wt, "f32") != 0) return NULL;
        int is_down = strcmp(callee, "simd_shuffle_rotate_down") == 0;
        char name[MIR_HELPER_NAME_MAX];
        snprintf(name, sizeof(name), "__simd_rotate_%s_%s",
                 is_down ? "down" : "up", wt);
        char src[MIR_HELPER_SRC_MAX];
        if (is_down) {
            snprintf(src, sizeof(src),
                "fn %s(v: %s, n: u32) -> %s {\n"
                "    let target = (subgroup_invocation_id + n) %% subgroup_size;\n"
                "    return subgroupShuffle(v, target);\n"
                "}", name, wt, wt);
        } else {
            snprintf(src, sizeof(src),
                "fn %s(v: %s, n: u32) -> %s {\n"
                "    let m = n %% subgroup_size;\n"
                "    let target = (subgroup_invocation_id + subgroup_size - m) %% subgroup_size;\n"
                "    return subgroupShuffle(v, target);\n"
                "}", name, wt, wt);
        }
        mir_require_helper(mod, name, src);
        MIRExpr *n_u = make_builtin_call(mod, "u32", args[1], NULL, NULL);
        return make_builtin_call(mod, name, args[0], n_u, NULL);
    }
    return NULL;
}

// ── Quad-group extensions ───────────────────────────────────────────────────

static MIRExpr *rewrite_quad_group(MIRModule *mod, const char *callee,
                                   MIRExpr **args, int argc) {
    // quad_broadcast_first(v) → quadBroadcast(v, 0).
    if (strcmp(callee, "quad_broadcast_first") == 0 && argc == 1) {
        return make_builtin_call(mod, "quadBroadcast", args[0],
                                 make_int_literal(mod, 0), NULL);
    }
    // quad_is_first() → (subgroup_invocation_id % 4) == 0. Assumes
    // quads pack within the subgroup at the natural 4-lane stride —
    // holds on every current backend that exposes quads.
    if (strcmp(callee, "quad_is_first") == 0 && argc == 0) {
        MIRExpr *lane = alloc_expr(mod, MIR_EXPR_IDENT);
        snprintf(lane->data.ident.name, sizeof(lane->data.ident.name),
                 "subgroup_invocation_id");
        MIRExpr *mod4 = make_binop(mod, "%", PREC_MULTIPLICATIVE, lane,
                                   make_int_literal(mod, 4));
        return make_binop(mod, "==", PREC_BITWISE_HIGH, mod4,
                          make_int_literal(mod, 0));
    }

    // quad_all/any(v) → v && quadSwapX(v) && quadSwapY(v) && quadSwapDiagonal(v)
    // (or || for `any`). Duplicates v thrice.
    if ((strcmp(callee, "quad_all") == 0 || strcmp(callee, "quad_any") == 0)
        && argc == 1) {
        const char *op = strcmp(callee, "quad_all") == 0 ? "&&" : "||";
        MIRExpr *sx = make_builtin_call(mod, "quadSwapX",        args[0], NULL, NULL);
        MIRExpr *sy = make_builtin_call(mod, "quadSwapY",        args[0], NULL, NULL);
        MIRExpr *sd = make_builtin_call(mod, "quadSwapDiagonal", args[0], NULL, NULL);
        MIRExpr *r = make_binop(mod, op, PREC_LOGICAL, args[0], sx);
        r          = make_binop(mod, op, PREC_LOGICAL, r, sy);
        r          = make_binop(mod, op, PREC_LOGICAL, r, sd);
        return r;
    }

    // quad_shuffle_xor(v, k):
    //   constant k ∈ {1,2,3} → quadSwap{X,Y,Diagonal}   (fast path)
    //   anything else        → __quad_shuffle_xor_<wt>  (helper)
    if (strcmp(callee, "quad_shuffle_xor") == 0 && argc == 2) {
        if (args[1] && args[1]->kind == MIR_EXPR_LITERAL_INT) {
            long long k = args[1]->data.int_val;
            const char *swap = (k == 1) ? "quadSwapX"
                             : (k == 2) ? "quadSwapY"
                             : (k == 3) ? "quadSwapDiagonal"
                             : NULL;
            if (swap) return make_builtin_call(mod, swap, args[0], NULL, NULL);
        }
        const char *wt = quad_elem_type(args[0]);
        if (!wt) return NULL;
        require_quad_shuffle(mod, wt);
        char name[MIR_HELPER_NAME_MAX];
        snprintf(name, sizeof(name), "__quad_shuffle_xor_%s", wt);
        char src[MIR_HELPER_SRC_MAX];
        snprintf(src, sizeof(src),
            "fn %s(v: %s, mask: u32) -> %s {\n"
            "    let me: u32 = subgroup_invocation_id & 3u;\n"
            "    return __quad_shuffle_%s(v, me ^ (mask & 3u));\n"
            "}", name, wt, wt, wt);
        mir_require_helper(mod, name, src);
        MIRExpr *m = make_builtin_call(mod, "u32", args[1], NULL, NULL);
        return make_builtin_call(mod, name, args[0], m, NULL);
    }

    // quad_shuffle(v, lane) — runtime lane selector.
    if (strcmp(callee, "quad_shuffle") == 0 && argc == 2) {
        const char *wt = quad_elem_type(args[0]);
        if (!wt) return NULL;
        require_quad_shuffle(mod, wt);
        char name[MIR_HELPER_NAME_MAX];
        snprintf(name, sizeof(name), "__quad_shuffle_%s", wt);
        MIRExpr *lane_u = make_builtin_call(mod, "u32", args[1], NULL, NULL);
        return make_builtin_call(mod, name, args[0], lane_u, NULL);
    }

    // quad_shuffle_up/down + quad_shuffle_rotate_up/down(v, delta) —
    // MSL leaves out-of-range lanes undefined; we wrap so behavior is
    // deterministic. One helper per (direction, type) pair.
    if ((strcmp(callee, "quad_shuffle_down") == 0 ||
         strcmp(callee, "quad_shuffle_up") == 0 ||
         strcmp(callee, "quad_shuffle_rotate_down") == 0 ||
         strcmp(callee, "quad_shuffle_rotate_up") == 0) && argc == 2) {
        const char *wt = quad_elem_type(args[0]);
        if (!wt) return NULL;
        require_quad_shuffle(mod, wt);
        int is_down = strstr(callee, "down") != NULL;
        char name[MIR_HELPER_NAME_MAX];
        snprintf(name, sizeof(name), "__quad_shuffle_%s_%s",
                 is_down ? "down" : "up", wt);
        char src[MIR_HELPER_SRC_MAX];
        // down: target = (me + delta) & 3
        // up:   target = (me + 4 - (delta & 3)) & 3   — avoids u32 underflow
        if (is_down) {
            snprintf(src, sizeof(src),
                "fn %s(v: %s, delta: u32) -> %s {\n"
                "    let me: u32 = subgroup_invocation_id & 3u;\n"
                "    let target: u32 = (me + delta) & 3u;\n"
                "    return __quad_shuffle_%s(v, target);\n"
                "}", name, wt, wt, wt);
        } else {
            snprintf(src, sizeof(src),
                "fn %s(v: %s, delta: u32) -> %s {\n"
                "    let me: u32 = subgroup_invocation_id & 3u;\n"
                "    let target: u32 = (me + 4u - (delta & 3u)) & 3u;\n"
                "    return __quad_shuffle_%s(v, target);\n"
                "}", name, wt, wt, wt);
        }
        mir_require_helper(mod, name, src);
        MIRExpr *d = make_builtin_call(mod, "u32", args[1], NULL, NULL);
        return make_builtin_call(mod, name, args[0], d, NULL);
    }

    // quad_shuffle_and_fill_up/down(v, fill, delta) — out-of-quad lanes
    // return `fill`. Delta is masked to 0..3 before range-checking.
    if ((strcmp(callee, "quad_shuffle_and_fill_down") == 0 ||
         strcmp(callee, "quad_shuffle_and_fill_up") == 0) && argc == 3) {
        const char *wt = quad_elem_type(args[0]);
        if (!wt) return NULL;
        require_quad_shuffle(mod, wt);
        int is_down = strstr(callee, "down") != NULL;
        char name[MIR_HELPER_NAME_MAX];
        snprintf(name, sizeof(name), "__quad_shuffle_and_fill_%s_%s",
                 is_down ? "down" : "up", wt);
        char src[MIR_HELPER_SRC_MAX];
        if (is_down) {
            snprintf(src, sizeof(src),
                "fn %s(v: %s, fill: %s, delta: u32) -> %s {\n"
                "    let me: u32 = subgroup_invocation_id & 3u;\n"
                "    let d: u32 = delta & 3u;\n"
                "    if (me + d >= 4u) { return fill; }\n"
                "    return __quad_shuffle_%s(v, me + d);\n"
                "}", name, wt, wt, wt, wt);
        } else {
            snprintf(src, sizeof(src),
                "fn %s(v: %s, fill: %s, delta: u32) -> %s {\n"
                "    let me: u32 = subgroup_invocation_id & 3u;\n"
                "    let d: u32 = delta & 3u;\n"
                "    if (d > me) { return fill; }\n"
                "    return __quad_shuffle_%s(v, me - d);\n"
                "}", name, wt, wt, wt, wt);
        }
        mir_require_helper(mod, name, src);
        MIRExpr *d = make_builtin_call(mod, "u32", args[2], NULL, NULL);
        return make_builtin_call(mod, name, args[0], args[1], d);
    }

    // quad_prefix_{inclusive,exclusive}_{sum,product}(v): read all four
    // lane values via __quad_shuffle and fold per-lane with a select tree.
    {
        int is_sum  = strcmp(callee, "quad_prefix_inclusive_sum")     == 0 ||
                      strcmp(callee, "quad_prefix_exclusive_sum")     == 0;
        int is_prod = strcmp(callee, "quad_prefix_inclusive_product") == 0 ||
                      strcmp(callee, "quad_prefix_exclusive_product") == 0;
        if ((is_sum || is_prod) && argc == 1) {
            int is_incl = strstr(callee, "_inclusive_") != NULL;
            const char *wt = quad_elem_type(args[0]);
            if (!wt) return NULL;
            require_quad_shuffle(mod, wt);
            const char *op = is_sum ? "+" : "*";
            const char *identity = is_sum
                ? (strcmp(wt, "f32") == 0 ? "0.0" : "0")
                : (strcmp(wt, "f32") == 0 ? "1.0" : "1");
            char name[MIR_HELPER_NAME_MAX];
            snprintf(name, sizeof(name), "__quad_prefix_%s_%s_%s",
                     is_incl ? "incl" : "excl",
                     is_sum  ? "sum"  : "prod", wt);
            char src[MIR_HELPER_SRC_MAX];
            if (is_incl) {
                snprintf(src, sizeof(src),
                    "fn %s(v: %s) -> %s {\n"
                    "    let me: u32 = subgroup_invocation_id & 3u;\n"
                    "    let v0 = __quad_shuffle_%s(v, 0u);\n"
                    "    let v1 = __quad_shuffle_%s(v, 1u);\n"
                    "    let v2 = __quad_shuffle_%s(v, 2u);\n"
                    "    let v3 = __quad_shuffle_%s(v, 3u);\n"
                    "    let s0 = v0;\n"
                    "    let s1 = v0 %s v1;\n"
                    "    let s2 = v0 %s v1 %s v2;\n"
                    "    let s3 = v0 %s v1 %s v2 %s v3;\n"
                    "    return select(select(s0, s1, me == 1u), "
                                     "select(s2, s3, me == 3u), me >= 2u);\n"
                    "}", name, wt, wt, wt, wt, wt, wt,
                    op, op, op, op, op, op);
            } else {
                snprintf(src, sizeof(src),
                    "fn %s(v: %s) -> %s {\n"
                    "    let me: u32 = subgroup_invocation_id & 3u;\n"
                    "    let v0 = __quad_shuffle_%s(v, 0u);\n"
                    "    let v1 = __quad_shuffle_%s(v, 1u);\n"
                    "    let v2 = __quad_shuffle_%s(v, 2u);\n"
                    "    let s0: %s = %s;\n"
                    "    let s1 = v0;\n"
                    "    let s2 = v0 %s v1;\n"
                    "    let s3 = v0 %s v1 %s v2;\n"
                    "    return select(select(s0, s1, me == 1u), "
                                     "select(s2, s3, me == 3u), me >= 2u);\n"
                    "}", name, wt, wt, wt, wt, wt, wt, identity,
                    op, op, op);
            }
            mir_require_helper(mod, name, src);
            return make_builtin_call(mod, name, args[0], NULL, NULL);
        }
    }

    // quad_ballot(v): 4-bit mask, bit i set iff lane i has v == true.
    if (strcmp(callee, "quad_ballot") == 0 && argc == 1) {
        require_quad_shuffle(mod, "u32");
        mir_require_helper(mod, "__quad_ballot",
            "fn __quad_ballot(v: bool) -> u32 {\n"
            "    let u: u32 = select(0u, 1u, v);\n"
            "    let b0: u32 = __quad_shuffle_u32(u, 0u);\n"
            "    let b1: u32 = __quad_shuffle_u32(u, 1u);\n"
            "    let b2: u32 = __quad_shuffle_u32(u, 2u);\n"
            "    let b3: u32 = __quad_shuffle_u32(u, 3u);\n"
            "    return b0 | (b1 << 1u) | (b2 << 2u) | (b3 << 3u);\n"
            "}");
        return make_builtin_call(mod, "__quad_ballot", args[0], NULL, NULL);
    }

    // quad_active_threads_mask() — 4-bit mask of which lanes in the
    // current quad are active. Wide ballot, shift to quad's base lane,
    // mask the low 4 bits.
    if (strcmp(callee, "quad_active_threads_mask") == 0 && argc == 0) {
        mir_require_helper(mod, "__quad_active_threads_mask",
            "fn __quad_active_threads_mask() -> u32 {\n"
            "    let full = subgroupBallot(true).x;\n"
            "    let base = subgroup_invocation_id & ~3u;\n"
            "    return (full >> base) & 0xfu;\n"
            "}");
        mod->uses_subgroups = 1;
        return make_builtin_call(mod, "__quad_active_threads_mask",
                                 NULL, NULL, NULL);
    }

    // quad_{sum,product,min,max,and,or,xor}(v) — 2-swap reduction:
    //   t = op(v, quadSwapX(v));
    //   r = op(t, quadSwapY(t));
    // Each swap pairs lanes along one axis; after two passes every lane
    // holds the reduction over the full 2x2 quad. Driven by table.
    for (int i = 0; quad_reductions[i].callee; i++) {
        if (strcmp(callee, quad_reductions[i].callee) != 0 || argc != 1) continue;
        const char *bin_op = quad_reductions[i].bin_op;
        const char *fn_op  = quad_reductions[i].fn_op;
        int         prec   = quad_reductions[i].prec;
        MIRExpr *sx = make_builtin_call(mod, "quadSwapX", args[0], NULL, NULL);
        MIRExpr *t  = fn_op
            ? make_builtin_call(mod, fn_op, args[0], sx, NULL)
            : make_binop(mod, bin_op, prec, args[0], sx);
        MIRExpr *sy = make_builtin_call(mod, "quadSwapY", t, NULL, NULL);
        return fn_op
            ? make_builtin_call(mod, fn_op, t, sy, NULL)
            : make_binop(mod, bin_op, prec, t, sy);
    }
    return NULL;
}

// ── Pack / unpack half (Metal 4+) ───────────────────────────────────────────

static MIRExpr *rewrite_pack_unpack(MIRModule *mod, const char *callee,
                                    MIRExpr **args, int argc) {
    if (argc != 1) return NULL;
    for (int i = 0; pack_half_table[i].callee; i++) {
        if (strcmp(callee, pack_half_table[i].callee) != 0) continue;
        MIRExpr *casted = make_builtin_call(mod, pack_half_table[i].vec_cast,
                                            args[0], NULL, NULL);
        return make_builtin_call(mod, pack_half_table[i].wgsl_pack,
                                 casted, NULL, NULL);
    }
    for (int i = 0; unpack_half_table[i].callee; i++) {
        if (strcmp(callee, unpack_half_table[i].callee) != 0) continue;
        MIRExpr *unp = make_builtin_call(mod, unpack_half_table[i].wgsl_unpack,
                                         args[0], NULL, NULL);
        return make_builtin_call(mod, unpack_half_table[i].vec_cast,
                                 unp, NULL, NULL);
    }
    return NULL;
}

// ── Helper-thread / vote queries — no WGSL equivalent ──────────────────────
// Surface as fatal diagnostics instead of silently emitting wrong code.

static MIRExpr *rewrite_no_wgsl_rejects(MIRModule *mod, const char *callee,
                                        MIRExpr **args, int argc) {
    (void)args;
    if ((strcmp(callee, "simd_is_helper_thread") == 0 ||
         strcmp(callee, "quad_is_helper_thread") == 0) && argc == 0) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "%s: WGSL has no shader-side helper-thread observation; "
                 "restructure to avoid relying on this", callee);
        mir_push_error(mod, msg);
        return make_int_literal(mod, 0);
    }
    if (strcmp(callee, "simd_vote") == 0 || strcmp(callee, "quad_vote") == 0) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "%s wrapper type has no WGSL equivalent — use the raw "
                 "u32 bitmask returned by simd_active_threads_mask / "
                 "quad_active_threads_mask", callee);
        mir_push_error(mod, msg);
        return make_int_literal(mod, 0);
    }
    return NULL;
}

// ─────────────────────────────────────────────────────────────────────────────
// ── Top-level dispatch ──────────────────────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

MIRExpr *rewrite_int_extension(MIRModule *mod, const char *callee,
                               MIRExpr **args, int argc) {
    MIRExpr *r;
    if ((r = rewrite_int_math(mod, callee, args, argc)))         return r;
    if ((r = rewrite_float_math(mod, callee, args, argc)))       return r;
    if ((r = rewrite_sincos(mod, callee, args, argc)))           return r;
    if ((r = rewrite_convert_saturate(mod, callee, args, argc))) return r;
    if ((r = rewrite_relational(mod, callee, args, argc)))       return r;
    if ((r = rewrite_simd_group(mod, callee, args, argc)))       return r;
    if ((r = rewrite_quad_group(mod, callee, args, argc)))       return r;
    if ((r = rewrite_pack_unpack(mod, callee, args, argc)))      return r;
    if ((r = rewrite_no_wgsl_rejects(mod, callee, args, argc)))  return r;
    return NULL;
}
