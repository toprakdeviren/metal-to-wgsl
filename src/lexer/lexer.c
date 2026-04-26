// msl_lexer.c — Metal Shading Language Lexer Implementation
// ──────────────────────────────────────────────────────────────────────────────
// Single-pass lexer for MSL.  Handles:
//   - C99 tokens (identifiers, integers, floats, strings, chars, operators)
//   - MSL keywords (vertex, fragment, kernel, device, float4, sampler, ...)
//   - [[ ]] attribute delimiters (MSL_TOK_ATTR_OPEN / MSL_TOK_ATTR_CLOSE)
//   - Preprocessor directives (#include, #define, ...)
//   - C-style comments (// and /* */, with /* */ nesting)
//   - Hex (0x), binary (0b) integer literals  (octal isn't supported —
//     MSL forbids it, and we faithfully treat `0123` as decimal `123`)
//   - Float forms: `1.0`, `.5`, `1.`, `1e10`, `1.0f`, `2h`
//
// The structure is two layers:
//
//   msl_lexer_next() ─ a small switch over the leading char that
//                       dispatches to a focused scan_*() helper, falling
//                       through to scan_operator_or_punct() for the
//                       remainder.
//   scan_*()         ─ each handles one token kind end-to-end and
//                       returns the produced MSLToken.
//
// Recoverable errors (unterminated string/char/comment) are recorded on
// MSLLexer.diags so the lexer can keep producing tokens past the bad one.
// ──────────────────────────────────────────────────────────────────────────────

#include "lexer.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// ── Tunables ─────────────────────────────────────────────────────────────────

#define MSL_TOKEN_INITIAL_CAP    256   // initial token-stream alloc
#define MSL_TOKEN_GROWTH_FALLBACK 64   // first realloc when capacity was 0
#define MSL_TOKEN_TEXT_BUF_SIZE  512   // thread-local buffer for msl_token_text

// ── Position helpers ─────────────────────────────────────────────────────────

static inline char peek(const MSLLexer *l) {
    return (l->pos < l->src->len) ? l->src->data[l->pos] : '\0';
}

static inline char peek_at(const MSLLexer *l, size_t offset) {
    size_t p = l->pos + offset;
    return (p < l->src->len) ? l->src->data[p] : '\0';
}

static inline char advance(MSLLexer *l) {
    char c = peek(l);
    if (c == '\n') {
        l->line++;
        l->col = 1;
    } else {
        l->col++;
    }
    l->pos++;
    return c;
}

static inline int is_ident_start(char c) {
    return isalpha((unsigned char)c) || c == '_';
}

static inline int is_ident_char(char c) {
    return isalnum((unsigned char)c) || c == '_';
}

// ── Diagnostic recording ─────────────────────────────────────────────────────

static void record_diag(MSLLexer *l, uint32_t line, uint32_t col,
                        const char *msg) {
    if (l->diag_count >= MSL_LEXER_MAX_DIAGS) return;
    MSLLexerDiag *d = &l->diags[l->diag_count++];
    d->line = line;
    d->col  = col;
    snprintf(d->message, sizeof(d->message), "%s", msg);
}

// ── Token construction ──────────────────────────────────────────────────────

static MSLToken make_tok(MSLTokenType type, uint32_t pos, uint32_t len,
                         uint32_t line, uint32_t col) {
    MSLToken t = {0};
    t.type = type;
    t.pos  = pos;
    t.len  = len;
    t.line = line;
    t.col  = col;
    return t;
}

// Many scan_* functions follow the same shape: capture the start
// position, run, then mint a token spanning [start, l->pos). This macro
// hides the boilerplate so scanners read top-to-bottom.
#define TOK_FROM(type) make_tok((type), start, (uint32_t)(l->pos - start), line, col)

// ── Keyword lookup ───────────────────────────────────────────────────────────

typedef struct {
    const char *name;
    uint8_t     name_len;   // pre-computed so lookup_keyword skips strlen
    MSLKeyword  kw;
} KWEntry;

#define KW(s, k) { s, (uint8_t)(sizeof(s) - 1), k }

// Grouped by category for human readability. Lookup is linear (small
// table; identifiers that aren't keywords scan the full table once
// regardless). Replace with a perfect hash if profiling ever fingers
// this loop.
static const KWEntry kw_table[] = {
    // GPU function qualifiers
    KW("vertex",          MSL_KW_VERTEX),
    KW("fragment",        MSL_KW_FRAGMENT),
    KW("kernel",          MSL_KW_KERNEL),
    // Address space
    KW("device",          MSL_KW_DEVICE),
    KW("constant",        MSL_KW_CONSTANT),
    KW("thread",          MSL_KW_THREAD),
    KW("threadgroup",     MSL_KW_THREADGROUP),
    KW("ray_data",        MSL_KW_RAY_DATA),
    KW("object_data",     MSL_KW_OBJECT_DATA),
    // Scalar types
    KW("void",            MSL_KW_VOID),
    KW("bool",            MSL_KW_BOOL),
    KW("char",            MSL_KW_CHAR),
    KW("short",           MSL_KW_SHORT),
    KW("int",             MSL_KW_INT),
    KW("uint",            MSL_KW_UINT),
    KW("unsigned",        MSL_KW_UNSIGNED),
    KW("signed",          MSL_KW_SIGNED),
    KW("long",            MSL_KW_LONG),
    KW("ulong",           MSL_KW_ULONG),
    KW("float",           MSL_KW_FLOAT),
    KW("half",            MSL_KW_HALF),
    KW("size_t",          MSL_KW_SIZE_T),
    KW("uchar",           MSL_KW_UCHAR),
    KW("ushort",          MSL_KW_USHORT),
    // Vector types
    KW("bool2",           MSL_KW_BOOL2),
    KW("bool3",           MSL_KW_BOOL3),
    KW("bool4",           MSL_KW_BOOL4),
    KW("char2",           MSL_KW_CHAR2),
    KW("char3",           MSL_KW_CHAR3),
    KW("char4",           MSL_KW_CHAR4),
    KW("short2",          MSL_KW_SHORT2),
    KW("short3",          MSL_KW_SHORT3),
    KW("short4",          MSL_KW_SHORT4),
    KW("int2",            MSL_KW_INT2),
    KW("int3",            MSL_KW_INT3),
    KW("int4",            MSL_KW_INT4),
    KW("uint2",           MSL_KW_UINT2),
    KW("uint3",           MSL_KW_UINT3),
    KW("uint4",           MSL_KW_UINT4),
    KW("half2",           MSL_KW_HALF2),
    KW("half3",           MSL_KW_HALF3),
    KW("half4",           MSL_KW_HALF4),
    KW("float2",          MSL_KW_FLOAT2),
    KW("float3",          MSL_KW_FLOAT3),
    KW("float4",          MSL_KW_FLOAT4),
    // Matrix types
    KW("float2x2",        MSL_KW_FLOAT2X2),
    KW("float2x3",        MSL_KW_FLOAT2X3),
    KW("float2x4",        MSL_KW_FLOAT2X4),
    KW("float3x2",        MSL_KW_FLOAT3X2),
    KW("float3x3",        MSL_KW_FLOAT3X3),
    KW("float3x4",        MSL_KW_FLOAT3X4),
    KW("float4x2",        MSL_KW_FLOAT4X2),
    KW("float4x3",        MSL_KW_FLOAT4X3),
    KW("float4x4",        MSL_KW_FLOAT4X4),
    KW("half2x2",         MSL_KW_HALF2X2),
    KW("half2x3",         MSL_KW_HALF2X3),
    KW("half2x4",         MSL_KW_HALF2X4),
    KW("half3x2",         MSL_KW_HALF3X2),
    KW("half3x3",         MSL_KW_HALF3X3),
    KW("half3x4",         MSL_KW_HALF3X4),
    KW("half4x2",         MSL_KW_HALF4X2),
    KW("half4x3",         MSL_KW_HALF4X3),
    KW("half4x4",         MSL_KW_HALF4X4),
    // Texture / sampler
    KW("texture1d",         MSL_KW_TEXTURE1D),
    KW("texture2d",         MSL_KW_TEXTURE2D),
    KW("texture3d",         MSL_KW_TEXTURE3D),
    KW("texturecube",       MSL_KW_TEXTURECUBE),
    KW("texture2d_ms",      MSL_KW_TEXTURE2D_MS),
    KW("texture1d_array",   MSL_KW_TEXTURE1D_ARRAY),
    KW("texture2d_array",   MSL_KW_TEXTURE2D_ARRAY),
    KW("texturecube_array", MSL_KW_TEXTURECUBE_ARRAY),
    KW("depth2d",           MSL_KW_DEPTH2D),
    KW("depth2d_ms",        MSL_KW_DEPTH2D_MS),
    KW("depth2d_array",     MSL_KW_DEPTH2D_ARRAY),
    KW("depthcube",         MSL_KW_DEPTHCUBE),
    KW("depthcube_array",   MSL_KW_DEPTHCUBE_ARRAY),
    KW("sampler",           MSL_KW_SAMPLER),
    // Control flow
    KW("if",                MSL_KW_IF),
    KW("else",              MSL_KW_ELSE),
    KW("for",               MSL_KW_FOR),
    KW("while",             MSL_KW_WHILE),
    KW("do",                MSL_KW_DO),
    KW("switch",            MSL_KW_SWITCH),
    KW("case",              MSL_KW_CASE),
    KW("default",           MSL_KW_DEFAULT),
    KW("break",             MSL_KW_BREAK),
    KW("continue",          MSL_KW_CONTINUE),
    KW("return",            MSL_KW_RETURN),
    KW("discard_fragment",  MSL_KW_DISCARD_FRAGMENT),
    // Type qualifiers
    KW("const",             MSL_KW_CONST),
    KW("static",            MSL_KW_STATIC),
    KW("constexpr",         MSL_KW_CONSTEXPR),
    KW("inline",            MSL_KW_INLINE),
    KW("volatile",          MSL_KW_VOLATILE),
    // C/C++ declaration
    KW("struct",            MSL_KW_STRUCT),
    KW("class",             MSL_KW_CLASS),
    KW("enum",              MSL_KW_ENUM),
    KW("typedef",           MSL_KW_TYPEDEF),
    KW("using",             MSL_KW_USING),
    KW("namespace",         MSL_KW_NAMESPACE),
    KW("template",          MSL_KW_TEMPLATE),
    KW("typename",          MSL_KW_TYPENAME),
    // Metal specific
    KW("packed",            MSL_KW_PACKED),
    KW("atomic",            MSL_KW_ATOMIC),
    KW("atomic_int",        MSL_KW_ATOMIC_INT),
    KW("atomic_uint",       MSL_KW_ATOMIC_UINT),
};

#undef KW

#define KW_TABLE_SIZE (sizeof(kw_table) / sizeof(kw_table[0]))

// We keep `kw_table` in human-readable categorized order so contributors
// can scan it. Lookup uses a separate first-character bucket index built
// lazily on the first call: each ASCII char maps to a [start, end) slice
// of `kw_bucket_idx` whose entries are indices into kw_table. Buckets
// shrink the per-lookup comparison count from ~100 to typically 3-15.
//
// The index uses uint8_t — make sure we don't outgrow that.
_Static_assert(KW_TABLE_SIZE <= 255,
               "kw bucket index needs widening past uint8_t");

static struct {
    int     ready;                          // initialized?
    uint8_t range[256][2];                  // [first_char] → [start, end)
    uint8_t entry[KW_TABLE_SIZE];           // indices into kw_table,
                                            //   grouped by first char
} kw_buckets;

static void build_kw_buckets(void) {
    int counts[256] = {0};
    for (size_t i = 0; i < KW_TABLE_SIZE; i++) {
        counts[(unsigned char)kw_table[i].name[0]]++;
    }
    int cum = 0;
    for (int c = 0; c < 256; c++) {
        kw_buckets.range[c][0] = (uint8_t)cum;
        cum += counts[c];
        kw_buckets.range[c][1] = (uint8_t)cum;
    }
    int cursor[256];
    for (int c = 0; c < 256; c++) cursor[c] = kw_buckets.range[c][0];
    for (size_t i = 0; i < KW_TABLE_SIZE; i++) {
        unsigned char fc = (unsigned char)kw_table[i].name[0];
        kw_buckets.entry[cursor[fc]++] = (uint8_t)i;
    }
    kw_buckets.ready = 1;
}

static MSLKeyword lookup_keyword(const char *text, size_t len) {
    if (!kw_buckets.ready) build_kw_buckets();
    unsigned char fc = (unsigned char)text[0];
    int s = kw_buckets.range[fc][0];
    int e = kw_buckets.range[fc][1];
    for (int i = s; i < e; i++) {
        const KWEntry *kw = &kw_table[kw_buckets.entry[i]];
        if (kw->name_len == len &&
            memcmp(kw->name, text, len) == 0) {
            return kw->kw;
        }
    }
    return MSL_KW_NONE;
}

// ── Numeric suffix scanning ──────────────────────────────────────────────────
// C99 integer suffixes: u/U and l/L/ll/LL, in either order, each at
// most once. We accept any combination matching that grammar — `0x1ULLLL`
// no longer slips through.
static void scan_int_suffix(MSLLexer *l) {
    int has_u = 0, has_l = 0;
    while (1) {
        char c = peek(l);
        if (!has_u && (c == 'u' || c == 'U')) {
            has_u = 1;
            advance(l);
        } else if (!has_l && (c == 'l' || c == 'L')) {
            has_l = 1;
            advance(l);
            // Allow a second l/L of the *same* case (LL or ll, not Ll/lL).
            if (peek(l) == c) advance(l);
        } else {
            break;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// ── scan_* — one function per token kind ────────────────────────────────────
// ─────────────────────────────────────────────────────────────────────────────

static MSLToken scan_whitespace(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    while (l->pos < l->src->len) {
        char ch = peek(l);
        if (ch != ' ' && ch != '\t' && ch != '\r') break;
        advance(l);
    }
    return TOK_FROM(MSL_TOK_WHITESPACE);
}

static MSLToken scan_newline(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    advance(l);
    return TOK_FROM(MSL_TOK_NEWLINE);
}

static MSLToken scan_line_comment(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    advance(l); advance(l);                       // //
    while (l->pos < l->src->len && peek(l) != '\n') advance(l);
    return TOK_FROM(MSL_TOK_COMMENT);
}

static MSLToken scan_block_comment(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    advance(l); advance(l);                       // /*
    int depth = 1;
    while (l->pos < l->src->len && depth > 0) {
        if (peek(l) == '/' && peek_at(l, 1) == '*') {
            advance(l); advance(l); depth++;
        } else if (peek(l) == '*' && peek_at(l, 1) == '/') {
            advance(l); advance(l); depth--;
        } else {
            advance(l);
        }
    }
    if (depth > 0) {
        record_diag(l, line, col,
                    "unterminated block comment (missing '*/')");
    }
    return TOK_FROM(MSL_TOK_COMMENT);
}

// Preprocessor directives consume the whole logical line, including
// `\`-newline continuations so multi-line macros don't bleed into the
// next token.
static MSLToken scan_preprocessor(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    while (l->pos < l->src->len && peek(l) != '\n') {
        if (peek(l) == '\\' && peek_at(l, 1) == '\n') {
            advance(l); advance(l);
            continue;
        }
        advance(l);
    }
    return TOK_FROM(MSL_TOK_PREPROCESSOR);
}

static MSLToken scan_attr_bracket(MSLLexer *l, MSLTokenType type) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    advance(l); advance(l);
    return make_tok(type, start, 2, line, col);
}

static MSLToken scan_string(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    advance(l);                                    // opening "
    int closed = 0;
    while (l->pos < l->src->len) {
        char ch = peek(l);
        if (ch == '"')  { advance(l); closed = 1; break; }
        if (ch == '\n') break;                     // strings don't span lines
        if (ch == '\\') {
            advance(l);
            if (l->pos < l->src->len) advance(l);  // skip escaped char
            continue;
        }
        advance(l);
    }
    if (!closed) {
        record_diag(l, line, col,
                    "unterminated string literal (missing closing '\"')");
    }
    return TOK_FROM(MSL_TOK_STRING_LIT);
}

static MSLToken scan_char(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    advance(l);                                    // opening '
    int closed = 0;
    if (l->pos < l->src->len && peek(l) != '\'' && peek(l) != '\n') {
        if (peek(l) == '\\') {
            advance(l);
            if (l->pos < l->src->len) advance(l);
        } else {
            advance(l);
        }
    }
    if (peek(l) == '\'') { advance(l); closed = 1; }
    if (!closed) {
        record_diag(l, line, col,
                    "unterminated character literal (missing closing \"'\")");
    }
    return TOK_FROM(MSL_TOK_CHAR_LIT);
}

// Number literal. Enters on a digit OR a `.` followed by a digit (the
// caller has already confirmed one of those holds).
static MSLToken scan_number(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    char c = peek(l);
    int is_float = (c == '.');

    // Hex / binary literal prefixes — disjoint from decimal handling.
    if (c == '0' && (peek_at(l, 1) == 'x' || peek_at(l, 1) == 'X')) {
        advance(l); advance(l);
        while (isxdigit((unsigned char)peek(l))) advance(l);
        scan_int_suffix(l);
        return TOK_FROM(MSL_TOK_INTEGER_LIT);
    }
    if (c == '0' && (peek_at(l, 1) == 'b' || peek_at(l, 1) == 'B')) {
        advance(l); advance(l);
        while (peek(l) == '0' || peek(l) == '1') advance(l);
        scan_int_suffix(l);
        return TOK_FROM(MSL_TOK_INTEGER_LIT);
    }

    // Decimal mantissa.
    while (isdigit((unsigned char)peek(l))) advance(l);

    // Fractional part. Accepts `1.`, `1.0`, and `.5`. A standalone `.`
    // after a digit always means float dot — MSL has no `..` range
    // syntax, so there's no ambiguity.
    if (peek(l) == '.') {
        is_float = 1;
        advance(l);
        while (isdigit((unsigned char)peek(l))) advance(l);
    }

    // Exponent.
    if (peek(l) == 'e' || peek(l) == 'E') {
        is_float = 1;
        advance(l);
        if (peek(l) == '+' || peek(l) == '-') advance(l);
        while (isdigit((unsigned char)peek(l))) advance(l);
    }

    // Suffix. Float (f/h) and integer (u/l) suffixes are mutually
    // exclusive; the leading character picks the branch.
    if (peek(l) == 'f' || peek(l) == 'F' ||
        peek(l) == 'h' || peek(l) == 'H') {
        is_float = 1;
        advance(l);
    } else if (!is_float) {
        scan_int_suffix(l);
    }

    return TOK_FROM(is_float ? MSL_TOK_FLOAT_LIT : MSL_TOK_INTEGER_LIT);
}

static MSLToken scan_identifier(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    while (l->pos < l->src->len && is_ident_char(peek(l))) advance(l);
    uint32_t len = (uint32_t)(l->pos - start);
    MSLKeyword kw = lookup_keyword(l->src->data + start, len);
    if (kw != MSL_KW_NONE) {
        MSLToken t = make_tok(MSL_TOK_KEYWORD, start, len, line, col);
        t.keyword = kw;
        return t;
    }
    return make_tok(MSL_TOK_IDENTIFIER, start, len, line, col);
}

// Multi-char operators, single-char operators, and bare punctuation
// share this scanner. Operators are matched maximally (`<<=` over `<<`
// over `<`); punctuation is the single-byte fallback.
static MSLToken scan_operator_or_punct(MSLLexer *l) {
    uint32_t start = (uint32_t)l->pos, line = l->line, col = l->col;
    char c  = advance(l);
    char c2 = peek(l);
    MSLOpKind op = MSL_OP_NONE;

    switch (c) {
    case '+':
        if      (c2 == '+') { advance(l); op = MSL_OP_INC; }
        else if (c2 == '=') { advance(l); op = MSL_OP_PLUS_ASSIGN; }
        else                {              op = MSL_OP_PLUS; }
        break;
    case '-':
        if      (c2 == '-') { advance(l); op = MSL_OP_DEC; }
        else if (c2 == '=') { advance(l); op = MSL_OP_MINUS_ASSIGN; }
        else if (c2 == '>') { advance(l); op = MSL_OP_ARROW; }
        else                {              op = MSL_OP_MINUS; }
        break;
    case '*':
        if (c2 == '=') { advance(l); op = MSL_OP_STAR_ASSIGN; }
        else           {              op = MSL_OP_STAR; }
        break;
    case '/':
        if (c2 == '=') { advance(l); op = MSL_OP_SLASH_ASSIGN; }
        else           {              op = MSL_OP_SLASH; }
        break;
    case '%':
        if (c2 == '=') { advance(l); op = MSL_OP_MOD_ASSIGN; }
        else           {              op = MSL_OP_PERCENT; }
        break;
    case '&':
        if      (c2 == '&') { advance(l); op = MSL_OP_AND; }
        else if (c2 == '=') { advance(l); op = MSL_OP_AND_ASSIGN; }
        else                {              op = MSL_OP_AMP; }
        break;
    case '|':
        if      (c2 == '|') { advance(l); op = MSL_OP_OR; }
        else if (c2 == '=') { advance(l); op = MSL_OP_OR_ASSIGN; }
        else                {              op = MSL_OP_PIPE; }
        break;
    case '^':
        if (c2 == '=') { advance(l); op = MSL_OP_XOR_ASSIGN; }
        else           {              op = MSL_OP_CARET; }
        break;
    case '~':
        op = MSL_OP_TILDE;
        break;
    case '!':
        if (c2 == '=') { advance(l); op = MSL_OP_NEQ; }
        else           {              op = MSL_OP_BANG; }
        break;
    case '=':
        if (c2 == '=') { advance(l); op = MSL_OP_EQ; }
        else           {              op = MSL_OP_ASSIGN; }
        break;
    case '<':
        if      (c2 == '=') { advance(l); op = MSL_OP_LEQ; }
        else if (c2 == '<') {
            advance(l);
            if (peek(l) == '=') { advance(l); op = MSL_OP_LSHIFT_ASSIGN; }
            else                {              op = MSL_OP_LSHIFT; }
        } else { op = MSL_OP_LT; }
        break;
    case '>':
        if      (c2 == '=') { advance(l); op = MSL_OP_GEQ; }
        else if (c2 == '>') {
            advance(l);
            if (peek(l) == '=') { advance(l); op = MSL_OP_RSHIFT_ASSIGN; }
            else                {              op = MSL_OP_RSHIFT; }
        } else { op = MSL_OP_GT; }
        break;
    case '?':
        op = MSL_OP_QUESTION;
        break;
    case ':':
        if (c2 == ':') { advance(l); op = MSL_OP_SCOPE; }
        else           {              op = MSL_OP_COLON; }
        break;
    case '.':
        op = MSL_OP_DOT;
        break;
    default:
        break;
    }

    if (op != MSL_OP_NONE) {
        MSLToken t = TOK_FROM(MSL_TOK_OPERATOR);
        t.op_kind = op;
        return t;
    }

    // Bare punctuation.
    if (c == '(' || c == ')' || c == '{' || c == '}' ||
        c == '[' || c == ']' || c == ';' || c == ',') {
        return make_tok(MSL_TOK_PUNCT, start, 1, line, col);
    }

    return make_tok(MSL_TOK_UNKNOWN, start, 1, line, col);
}

// ── Lexer init ───────────────────────────────────────────────────────────────

void msl_lexer_init(MSLLexer *l, const MSLSource *src) {
    l->src        = src;
    l->pos        = 0;
    l->line       = 1;
    l->col        = 1;
    l->diag_count = 0;
}

// ── Core: produce next token ─────────────────────────────────────────────────
// Switch on the first byte to dispatch to a focused scan_* helper. Cases
// that fall through (e.g. `/` not followed by `/` or `*`) drop into the
// bottom block, which handles digits, identifiers, and the operator /
// punctuation tail.

MSLToken msl_lexer_next(MSLLexer *l) {
    if (l->pos >= l->src->len) {
        return make_tok(MSL_TOK_EOF, (uint32_t)l->pos, 0, l->line, l->col);
    }

    char c = peek(l);

    switch (c) {
    case ' ': case '\t': case '\r':  return scan_whitespace(l);
    case '\n':                        return scan_newline(l);
    case '#':                         return scan_preprocessor(l);
    case '"':                         return scan_string(l);
    case '\'':                        return scan_char(l);
    case '/':
        if (peek_at(l, 1) == '/') return scan_line_comment(l);
        if (peek_at(l, 1) == '*') return scan_block_comment(l);
        break;                                     // → operator scan
    case '[':
        if (peek_at(l, 1) == '[') return scan_attr_bracket(l, MSL_TOK_ATTR_OPEN);
        break;                                     // → punct
    case ']':
        if (peek_at(l, 1) == ']') return scan_attr_bracket(l, MSL_TOK_ATTR_CLOSE);
        break;                                     // → punct
    case '.':
        if (isdigit((unsigned char)peek_at(l, 1))) return scan_number(l);
        break;                                     // → operator (`.`)
    default:
        break;
    }

    if (isdigit((unsigned char)c))    return scan_number(l);
    if (is_ident_start(c))            return scan_identifier(l);
    return scan_operator_or_punct(l);
}

// ── Bulk tokenize ────────────────────────────────────────────────────────────

int msl_lexer_tokenize(const MSLSource *src, MSLTokenStream *out, int skip_ws) {
    msl_token_stream_init(out, MSL_TOKEN_INITIAL_CAP);
    MSLLexer lex;
    msl_lexer_init(&lex, src);

    for (;;) {
        MSLToken t = msl_lexer_next(&lex);
        if (skip_ws && (t.type == MSL_TOK_WHITESPACE ||
                        t.type == MSL_TOK_NEWLINE ||
                        t.type == MSL_TOK_COMMENT)) {
            if (t.type == MSL_TOK_EOF) break;
            continue;
        }
        msl_token_stream_push(out, t);
        if (t.type == MSL_TOK_EOF) break;
    }
    return 0;
}

// ── Token Stream helpers ─────────────────────────────────────────────────────

void msl_token_stream_init(MSLTokenStream *ts, size_t initial_cap) {
    ts->tokens   = (MSLToken *)malloc(initial_cap * sizeof(MSLToken));
    ts->count    = 0;
    ts->capacity = initial_cap;
}

void msl_token_stream_free(MSLTokenStream *ts) {
    free(ts->tokens);
    ts->tokens   = NULL;
    ts->count    = 0;
    ts->capacity = 0;
}

void msl_token_stream_push(MSLTokenStream *ts, MSLToken tok) {
    if (ts->count >= ts->capacity) {
        ts->capacity = ts->capacity
                          ? ts->capacity * 2
                          : MSL_TOKEN_GROWTH_FALLBACK;
        ts->tokens = (MSLToken *)realloc(ts->tokens,
                                         ts->capacity * sizeof(MSLToken));
    }
    ts->tokens[ts->count++] = tok;
}

// ── Debug helpers ────────────────────────────────────────────────────────────
// Not part of the public API; reachable from internal/token.h for use by
// CLI inspectors and tests. The text helper returns a thread-local copy
// — not reentrant, copy out before the next call if you need persistence.

static _Thread_local char _msl_text_buf[MSL_TOKEN_TEXT_BUF_SIZE];

const char *msl_token_text(const MSLSource *src, const MSLToken *tok) {
    size_t n = tok->len;
    if (n >= sizeof(_msl_text_buf)) n = sizeof(_msl_text_buf) - 1;
    memcpy(_msl_text_buf, src->data + tok->pos, n);
    _msl_text_buf[n] = '\0';
    return _msl_text_buf;
}

const char *msl_token_type_name(MSLTokenType t) {
    switch (t) {
    case MSL_TOK_UNKNOWN:       return "UNKNOWN";
    case MSL_TOK_IDENTIFIER:    return "IDENT";
    case MSL_TOK_KEYWORD:       return "KEYWORD";
    case MSL_TOK_INTEGER_LIT:   return "INT_LIT";
    case MSL_TOK_FLOAT_LIT:     return "FLOAT_LIT";
    case MSL_TOK_STRING_LIT:    return "STRING_LIT";
    case MSL_TOK_CHAR_LIT:      return "CHAR_LIT";
    case MSL_TOK_OPERATOR:      return "OPERATOR";
    case MSL_TOK_PUNCT:         return "PUNCT";
    case MSL_TOK_ATTR_OPEN:     return "ATTR_OPEN";
    case MSL_TOK_ATTR_CLOSE:    return "ATTR_CLOSE";
    case MSL_TOK_PREPROCESSOR:  return "PREPROC";
    case MSL_TOK_COMMENT:       return "COMMENT";
    case MSL_TOK_WHITESPACE:    return "WS";
    case MSL_TOK_NEWLINE:       return "NEWLINE";
    case MSL_TOK_EOF:           return "EOF";
    default:                    return "?";
    }
}

const char *msl_keyword_name(MSLKeyword kw) {
    for (size_t i = 0; i < KW_TABLE_SIZE; i++) {
        if (kw_table[i].kw == kw) return kw_table[i].name;
    }
    return "(none)";
}
