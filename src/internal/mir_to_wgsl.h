#pragma once
// mir_to_wgsl.h — MIR → WGSL Emitter
// ──────────────────────────────────────────────────────────────────────────────
// Emits WGSL source code from a MIRModule (including function bodies).
// This is the future replacement for msl_to_wgsl.c (which walks AST directly).
// ──────────────────────────────────────────────────────────────────────────────

#include "ir.h"
#include "wgsl_buf.h"

/// Emit WGSL from a fully-lowered MIRModule.
/// Returns 0 on success.
int mir_to_wgsl(const MIRModule *mod, WGSLBuf *out);
