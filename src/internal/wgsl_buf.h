#pragma once
// wgsl_buf.h — WGSL Output Buffer
// ──────────────────────────────────────────────────────────────────────────────
// Generic string buffer used for WGSL and JSON output emission.
// ──────────────────────────────────────────────────────────────────────────────

#include <stdlib.h>
#include <string.h>

typedef struct {
    char *data;
    size_t len;
    size_t capacity;
    int indent;         // current indent level
} WGSLBuf;

static inline void wgsl_buf_init(WGSLBuf *b, size_t initial_cap) {
    b->data = (char *)malloc(initial_cap);
    b->data[0] = '\0';
    b->len = 0;
    b->capacity = initial_cap;
    b->indent = 0;
}

static inline void wgsl_buf_free(WGSLBuf *b) {
    if (b->data) { free(b->data); b->data = NULL; }
    b->len = 0;
    b->capacity = 0;
}
