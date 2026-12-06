# Inkling-2-Mini Native Metal 4 Engine (Apple Silicon)
CXX      := clang++
CXXFLAGS := -std=c++20 -O3 -fobjc-arc -ObjC++
FRAMEWORKS := -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics

BUILD_DIR := build
ENGINE_SRC := engine/inkling_metal4.mm
METAL_SRCS := $(wildcard engine/*.metal) engine/gguf.hpp

# Optional llama.cpp location for building libtok_bridge.dylib (GGUF tokenizer FFI)
LLAMA_DIR ?= third_party/llama.cpp
LLAMA_INC ?= $(LLAMA_DIR)/include
LLAMA_LIB ?= $(LLAMA_DIR)/build/bin

.PHONY: all engine cli lib tok-bridge charts test clean help

all: engine

engine: $(BUILD_DIR)/inkling_metal4 $(BUILD_DIR)/libinkling_metal4.dylib

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/inkling_metal4: $(ENGINE_SRC) $(METAL_SRCS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(FRAMEWORKS) $(ENGINE_SRC) -o $@

$(BUILD_DIR)/libinkling_metal4.dylib: $(ENGINE_SRC) $(METAL_SRCS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -shared -fPIC -DINKLING_SHARED_LIB $(FRAMEWORKS) $(ENGINE_SRC) -o $@

# Build the tiny 28-line GGUF tokenizer bridge used by scripts/metal4_server.py
tok-bridge: $(BUILD_DIR)/libtok_bridge.dylib

$(BUILD_DIR)/libtok_bridge.dylib: engine/tok_bridge.cpp | $(BUILD_DIR)
	$(CXX) -std=c++17 -O3 -shared -fPIC \
		-I$(LLAMA_INC) -I$(LLAMA_DIR)/ggml/include \
		-L$(LLAMA_LIB) -Wl,-rpath,$(abspath $(LLAMA_LIB)) \
		engine/tok_bridge.cpp -lllama -o $@

charts:
	python3 scripts/generate_charts.py

test: $(BUILD_DIR)/inkling_metal4
	@if [ ! -f models/inkling-surg-q4_0-outq4_0.gguf ]; then \
		echo "Skipping model test (models/inkling-surg-q4_0-outq4_0.gguf not found). See scripts/quantize_models.sh"; \
	else \
		./$(BUILD_DIR)/inkling_metal4 models/inkling-surg-q4_0-outq4_0.gguf \
			--dspark models/dspark-surg-q4.gguf --nvfp4a \
			--moe-v12-mode 1 --moe-draft-k 3 --n-draft 4 \
			--tree-thresh 1.5 --tree-b-k 1 --gen 256; \
	fi

clean:
	rm -f $(BUILD_DIR)/inkling_metal4 $(BUILD_DIR)/libinkling_metal4.dylib

help:
	@echo "Targets:"
	@echo "  make                 Build native CLI (build/inkling_metal4) and shared library (build/libinkling_metal4.dylib)"
	@echo "  make tok-bridge      Build GGUF tokenizer bridge (set LLAMA_DIR=/path/to/llama.cpp)"
	@echo "  make test            Run quick CLI bit-exactness smoke test (requires models/)"
	@echo "  make charts          Regenerate all publication charts in docs/assets/"
	@echo "  make clean           Remove compiled engine binaries"
