# Makefile — MSL Compiler (Metal Shading Language → WGSL)
# ──────────────────────────────────────────────────────────────────────────────
# Pipeline:  MSL Source → Lexer → Parser → AST → Lower → MIR → WGSL + JSON
# ──────────────────────────────────────────────────────────────────────────────

CC       ?= cc
CFLAGS   := -Wall -Wextra -Wpedantic -std=c11 -g -O2 \
            -Iinclude -Isrc/internal -Isrc/parser -Isrc/preprocess
AR       ?= ar
BUILDDIR := .build

# ── Sources by module ────────────────────────────────────────────────────────
SRCS := src/mir.c \
        src/lexer/lexer.c \
        src/parser/core.c src/parser/helpers.c src/parser/decl.c \
        src/parser/stmt.c src/parser/expr.c \
        src/lower/lower.c src/lower/types.c \
        src/lower/expr.c src/lower/builtins.c \
        src/emit/wgsl.c src/emit/json.c \
        src/preprocess/preprocess.c

LIB_OBJS := $(patsubst src/%.c,$(BUILDDIR)/native/%.o,$(SRCS))
LIB_OUT  := $(BUILDDIR)/libMetal.a
HDRS     := $(wildcard include/*.h) $(wildcard src/internal/*.h) \
            $(wildcard src/parser/private.h) $(wildcard src/lower/private.h)

# ── WASM library build ───────────────────────────────────────────────────────
EMCC      ?= emcc
EMAR      ?= emar
EMRANLIB  ?= emranlib
WASM_DIR  := $(BUILDDIR)/wasm
WASM_OBJS := $(patsubst src/%.c,$(WASM_DIR)/%.o,$(SRCS))
WASM_LIB  := $(WASM_DIR)/libMetal.a

.PHONY: all test clean wasm web

all: $(LIB_OUT)

$(BUILDDIR)/native/%.o: src/%.c $(HDRS) | $(BUILDDIR)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(LIB_OUT): $(LIB_OBJS) | $(BUILDDIR)
	$(AR) rcs $@ $^
	@echo "Built $(LIB_OUT)"

# ── WASM static library (.a) — for linking into msf wasm build ───────────────
wasm: $(WASM_LIB)

$(WASM_DIR)/%.o: src/%.c $(HDRS) | $(BUILDDIR)
	@mkdir -p $(dir $@)
	@printf "  %-7s %s\n" "EMCC" "$<"
	@$(EMCC) -O2 -std=c11 -DNDEBUG -DWASM_BUILD \
		-Iinclude -Isrc/internal -Isrc/parser -Isrc/preprocess \
		-c $< -o $@

$(WASM_LIB): $(WASM_OBJS) | $(BUILDDIR)
	@mkdir -p $(dir $@)
	@printf "  %-7s %s\n" "EMAR" "$(notdir $@)"
	@$(EMAR) rcs $@ $^
	@$(EMRANLIB) $@
	@echo "Built $(WASM_LIB)"

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

# ── Tests ────────────────────────────────────────────────────────────────────

$(BUILDDIR)/test_msl_lexer: tests/test_lexer.c $(SRCS) $(HDRS) | $(BUILDDIR)
	$(CC) $(CFLAGS) -Wno-unused-function tests/test_lexer.c src/lexer/lexer.c src/parser/helpers.c -o $@

$(BUILDDIR)/test_msl_parser: tests/test_parser.c $(SRCS) $(HDRS) | $(BUILDDIR)
	$(CC) $(CFLAGS) tests/test_parser.c src/lexer/lexer.c \
		src/parser/core.c src/parser/helpers.c src/parser/decl.c \
		src/parser/stmt.c src/parser/expr.c -o $@

$(BUILDDIR)/test_msl_to_wgsl: tests/test_to_wgsl.c $(SRCS) $(HDRS) | $(BUILDDIR)
	$(CC) $(CFLAGS) tests/test_to_wgsl.c $(SRCS) -o $@

$(BUILDDIR)/test_msl_mir: tests/test_mir.c $(SRCS) $(HDRS) | $(BUILDDIR)
	$(CC) $(CFLAGS) tests/test_mir.c $(SRCS) -o $@

$(BUILDDIR)/test_msl_editor_api: tests/test_editor_api.c $(SRCS) $(HDRS) | $(BUILDDIR)
	$(CC) $(CFLAGS) tests/test_editor_api.c $(SRCS) -o $@

test: $(BUILDDIR)/test_msl_lexer $(BUILDDIR)/test_msl_parser $(BUILDDIR)/test_msl_to_wgsl $(BUILDDIR)/test_msl_mir $(BUILDDIR)/test_msl_editor_api
	@echo ""
	@$(BUILDDIR)/test_msl_lexer || exit 1
	@$(BUILDDIR)/test_msl_parser || exit 1
	@$(BUILDDIR)/test_msl_to_wgsl || exit 1
	@$(BUILDDIR)/test_msl_mir || exit 1
	@$(BUILDDIR)/test_msl_editor_api || exit 1
	@echo ""
	@echo "All MSL compiler tests passed!"

# ── Web Build (Emscripten JS bundle) ─────────────────────────────────────────
# Produces a self-contained JS+WASM bundle for browser/Node consumers
# (e.g. the miniswift web playground). For linking metal into msf's wasm
# build, use `make wasm` above (which produces libMetal.a).

WEB_OUT  := $(BUILDDIR)/msl_compiler.js
WEB_SRCS := $(SRCS) src/wasm_api.c

WEB_EXPORTS := _msl_compile_wasm,_msl_result_ok,_msl_result_wgsl,_msl_result_wgsl_len,_msl_result_mir,_msl_result_mir_len,_msl_result_error,_msl_result_free,\
_msl_result_diagnostic_count,_msl_result_diagnostic_severity,_msl_result_diagnostic_line,_msl_result_diagnostic_column,_msl_result_diagnostic_end_line,_msl_result_diagnostic_end_column,_msl_result_diagnostic_message,\
_msl_lex_wasm,_msl_semantic_tokens_wasm,_msl_lex_free_wasm,_msl_lex_count,_msl_lex_kind,_msl_lex_offset,_msl_lex_length,_msl_lex_line,_msl_lex_column,\
_malloc,_free

web: | $(BUILDDIR)
	@NODE_JS=$$(command -v node 2>/dev/null); \
	if [ -n "$$NODE_JS" ]; then export EM_NODE_JS="$$NODE_JS"; fi; \
	printf "  %-7s %s\n" "EMCC" "$(WEB_OUT)"; \
	$(EMCC) -O2 -std=c11 -Iinclude -Isrc/internal -Isrc/parser -Isrc/preprocess \
		-sEXPORTED_FUNCTIONS='[$(WEB_EXPORTS)]' \
		-sEXPORTED_RUNTIME_METHODS='["ccall","cwrap","UTF8ToString","stringToUTF8","lengthBytesUTF8","stackAlloc","stackSave","stackRestore"]' \
		-sALLOW_MEMORY_GROWTH=1 \
		-sINITIAL_MEMORY=4194304 \
		-sSTACK_SIZE=524288 \
		-sMODULARIZE=1 \
		-sEXPORT_NAME='MSLCompilerModule' \
		-sENVIRONMENT='web,node' \
		$(WEB_SRCS) -o $(WEB_OUT)
	@ls -lh $(BUILDDIR)/msl_compiler.wasm
	@echo "MSL Compiler Web bundle → $(WEB_OUT)"

clean:
	rm -rf $(BUILDDIR)
