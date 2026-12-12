#include "llama-cpp.h"
#include "llama-ext.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"

#include <cmath>
#include <cstring>
#include <map>
#include <utility>
#include <vector>

static std::vector<float> decode(llama_context * ctx, int n_tokens, llama_pos pos) {
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx));
    for (int i = 0; i < n_tokens; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, i + 1);
        GGML_ASSERT(idx >= 0);
        const llama_pos token_pos = pos + i;
        GGML_ASSERT(llama_batch_ext_set_pos(batch.get(), idx, &token_pos));
        GGML_ASSERT(llama_batch_ext_set_output_logits(batch.get(), idx, i == n_tokens - 1));
    }
    GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    const float * logits = llama_get_logits_ith(ctx, -1);
    GGML_ASSERT(logits);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    return { logits, logits + n_vocab };
}

static void check_logits(const std::vector<float> & expected, const std::vector<float> & actual) {
    GGML_ASSERT(expected.size() == actual.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        GGML_ASSERT(std::abs(expected[i] - actual[i]) <= 1e-5f);
    }
}

static ggml_tensor * tensor_storage(ggml_tensor * tensor) {
    return tensor->view_src ? tensor->view_src : tensor;
}

static void check_cache(llama_context * ctx, size_t n_producers) {
    auto * mem = dynamic_cast<llama_memory_hybrid *>(llama_get_memory(ctx));
    GGML_ASSERT(mem);
    auto * kv = mem->get_mem_attn();
    GGML_ASSERT(kv->get_layer_ids().size() == n_producers);

    ggml_cgraph * gf = llama_graph_reserve(ctx, 8, 1, 1);
    GGML_ASSERT(gf);
    std::map<ggml_tensor *, int> kv_writes;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op == GGML_OP_SET_ROWS) {
            ggml_tensor * dst = tensor_storage(node->src[2]);
            if (std::strncmp(dst->name, "cache_k_l", 9) == 0 || std::strncmp(dst->name, "cache_v_l", 9) == 0) {
                ++kv_writes[dst];
            }
        }
    }
    GGML_ASSERT(kv_writes.size() == 2*n_producers);
    for (const auto & write : kv_writes) {
        GGML_ASSERT(write.second == 1);
    }
}

int main(int argc, char ** argv) {
    GGML_ASSERT(argc == 2);
    llama_backend_init();
    {
        llama_model_ptr model(llama_model_load_from_file(argv[1], llama_model_default_params()));
        GGML_ASSERT(model);
        auto params = llama_context_default_params();
        params.n_ctx = 128;
        params.n_batch = 32;
        params.n_ubatch = 32;
        params.n_threads = params.n_threads_batch = 2;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

        for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
            params.type_k = params.type_v = type;
            const auto make_context = [&](const std::vector<int32_t> & map) {
                auto mapped = params;
                mapped.kv_map = map.data();
                mapped.n_kv_map = map.size();
                return llama_context_ptr(llama_init_from_model(model.get(), mapped));
            };

            llama_context_ptr baseline = make_context({});
            GGML_ASSERT(baseline);
            check_cache(baseline.get(), 4);
            auto * memory = static_cast<llama_memory_hybrid *>(llama_get_memory(baseline.get()));
            const auto recurrent = memory->get_mem_recr()->memory_breakdown();
            const auto prompt_logits = decode(baseline.get(), 8, 0);
            const auto next_logits = decode(baseline.get(), 1, 8);

            llama_context_ptr other_map = make_context({0, 1, 1, 0});
            GGML_ASSERT(other_map);
            const std::pair<std::vector<int32_t>, size_t> cases[] = {
                { {0, 1, 2, 3}, 4 },
                { {0, 0, 2, 2}, 2 },
                { {0, 1, 0, 1}, 2 },
                { {0, 0, 0, 0}, 1 },
            };
            for (const auto & [map, n_producers] : cases) {
                llama_context_ptr ctx = make_context(map);
                GGML_ASSERT(ctx);
                check_cache(ctx.get(), n_producers);
                auto * mem = static_cast<llama_memory_hybrid *>(llama_get_memory(ctx.get()));
                GGML_ASSERT(mem->get_mem_recr()->memory_breakdown() == recurrent);

                const auto actual_prompt = decode(ctx.get(), 8, 0);
                std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 0));
                GGML_ASSERT(!state.empty());
                GGML_ASSERT(llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) == state.size());
                GGML_ASSERT(llama_state_seq_set_data(other_map.get(), state.data(), state.size(), 0) == 0);
                if (n_producers != 4) {
                    GGML_ASSERT(llama_state_seq_set_data(baseline.get(), state.data(), state.size(), 0) == 0);
                }
                const auto actual_next = decode(ctx.get(), 1, 8);
                llama_memory_clear(llama_get_memory(ctx.get()), true);
                GGML_ASSERT(llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 0) == state.size());
                check_logits(actual_next, decode(ctx.get(), 1, 8));
                if (n_producers == 4) {
                    check_logits(prompt_logits, actual_prompt);
                    check_logits(next_logits, actual_next);
                }
            }
        }

        for (const std::vector<int32_t> & map : { std::vector<int32_t>{0}, {0, 1, 2, 4}, {0, 2, 2, 3}, {0, 0, 1, 3} }) {
            params.kv_map = map.data();
            params.n_kv_map = map.size();
            GGML_ASSERT(!llama_context_ptr(llama_init_from_model(model.get(), params)));
        }
    }
    llama_backend_free();
    return 0;
}
