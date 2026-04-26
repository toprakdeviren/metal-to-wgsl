#pragma once
// mir_to_json.h — MIR → JSON Serialization
// ──────────────────────────────────────────────────────────────────────────────
// Serializes a MIRModule to JSON for the JavaScript Metal Runtime.
// ──────────────────────────────────────────────────────────────────────────────

#include "ir.h"
#include "wgsl_buf.h"

/// Emit MIR JSON from a MIRModule.
/// Uses WGSLBuf as a generic string buffer for output.
/// Returns 0 on success.
int mir_to_json(const MIRModule *mod, WGSLBuf *out);
