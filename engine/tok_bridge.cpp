#include "llama.h"
#include <cstdio>
#include <cstring>

extern "C" {
void* tok_open(const char* gguf_path) {
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model* m = llama_model_load_from_file(gguf_path, mp);
    return (void*)m;
}

void tok_close(void* handle) {
    if (handle) llama_model_free((llama_model*)handle);
}

int32_t tok_encode(void* handle, const char* text, int32_t text_len, int32_t* out, int32_t max_out) {
    const llama_vocab* v = llama_model_get_vocab((llama_model*)handle);
    return llama_tokenize(v, text, text_len, out, max_out, false, true);
}

int32_t tok_piece(void* handle, int32_t tok, char* buf, int32_t buf_len, int special) {
    const llama_vocab* v = llama_model_get_vocab((llama_model*)handle);
    return llama_token_to_piece(v, tok, buf, buf_len, 0, special != 0);
}
}
