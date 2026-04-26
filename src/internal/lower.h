#pragma once
// msl_lower.h — AST → MIR Lowering
// ──────────────────────────────────────────────────────────────────────────────
// Walks an MSL AST and produces a MIRModule, extracting all pipeline metadata,
// struct definitions, function signatures, resource bindings, and vertex layout.
//
// This is the equivalent of the Swift compiler's ir_builder.c:
//   Swift: AST → IRModule
//   Metal: AST → MIRModule
// ──────────────────────────────────────────────────────────────────────────────

#include "ir.h"
#include "ast.h"

/// Lower an MSL AST program into a MIRModule.
/// The wgsl_code parameter is needed for vertex count detection from array decls.
/// Returns 0 on success, -1 on error.
int msl_lower(const MSLNode *program, const char *wgsl_code, MIRModule *out);

/// Lower function bodies from AST into MIR statements/expressions.
/// Must be called after msl_lower() to populate function body IR.
/// Returns 0 on success, -1 on error.
int msl_lower_bodies(const MSLNode *program, MIRModule *mod);
