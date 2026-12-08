// llama.cpp's MTP drafter logits, the reference of larch-model's `qwen4_mtp_matches_llama_cpp`:
//   llama-mtp <gguf> <anchor> <token>...
// The target runs the tokens; the model's MTP block (an MTP context, as llama.cpp's draft-mtp
// speculation makes one) then runs one batch pairing position 0 with a zero hidden state and each
// position p after it with the target's h_nextn row p - 1, the anchor last, then one chained step (the
// anchor's greedy guess, the block's own h_nextn). Prints one JSON line: anchor, guess, tokens and
// both steps' logits (step1, step2). CPU only, one thread.
#include "llama.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

using json = nlohmann::ordered_json;

// One batch of `toks` at positions from `pos0`, each with its state row (none where `states` is
// empty), logits for the last.
static bool process(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0,
                    const std::vector<std::vector<float>> & states) {
    llama_batch_ext * b = llama_batch_ext_init(ctx);
    for (size_t i = 0; i < toks.size(); i++) {
        const int32_t   idx = llama_batch_ext_add_token(b, 0, toks[i]);
        const llama_pos pos = pos0 + (llama_pos) i;
        bool            ok  = idx >= 0 && llama_batch_ext_set_pos(b, idx, &pos) &&
                  llama_batch_ext_set_output_logits(b, idx, i + 1 == toks.size());
        if (ok && !states.empty()) {
            ok = llama_batch_ext_set_embd_state(b, idx, llama_embd{ states[i].data(), 1, states[i].size() });
        }
        if (!ok) {
            llama_batch_ext_free(b);
            return false;
        }
    }
    const bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0;
    llama_batch_ext_free(b);
    return ok;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: llama-mtp <gguf> <anchor> <token>...\n");
        return 2;
    }
    llama_backend_init();
    auto mp         = llama_model_default_params();
    mp.load_mtp     = true;
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) {
        return 1;
    }
    const llama_token        anchor = atoi(argv[2]);
    std::vector<llama_token> toks;
    for (int i = 3; i < argc; i++) {
        toks.push_back(atoi(argv[i]));
    }
    auto cp            = llama_context_default_params();
    cp.n_ctx           = 512;
    cp.n_batch         = 512;
    cp.n_ubatch        = 512;
    cp.n_threads       = 1;
    cp.n_threads_batch = 1;
    llama_context * tgt = llama_init_from_model(m, cp);
    // Every row's h_nextn, whatever rows have logits.
    llama_set_embeddings_nextn(tgt, true, false);
    if (!tgt || !process(tgt, toks, 0, {})) {
        fprintf(stderr, "the target's batch failed\n");
        return 1;
    }
    const int                       w     = llama_model_n_embd_out(m);
    const int                       vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
    std::vector<std::vector<float>> h(toks.size() + 1, std::vector<float>(w, 0.0f));
    for (size_t i = 0; i < toks.size(); i++) {
        const float * e = llama_get_embeddings_nextn_ith(tgt, (int32_t) i);
        h[i + 1].assign(e, e + w);
    }
    auto dp      = cp;
    dp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
    dp.ctx_other = tgt;
    dp.n_rs_seq  = 0;
    llama_context * dft = llama_init_from_model(m, dp);
    if (!dft) {
        fprintf(stderr, "no MTP context\n");
        return 1;
    }
    llama_set_embeddings_nextn(dft, true, true);
    std::vector<llama_token> first = toks;
    first.push_back(anchor);
    if (!process(dft, first, 0, h)) {
        fprintf(stderr, "the MTP batch failed\n");
        return 1;
    }
    const float *            l = llama_get_logits_ith(dft, -1);
    const std::vector<float> step1(l, l + vocab);
    const float *            e = llama_get_embeddings_nextn_ith(dft, -1);
    const std::vector<float> h1(e, e + w);
    llama_token              guess = 0;
    for (int i = 1; i < vocab; i++) {
        guess = step1[i] > step1[guess] ? i : guess;
    }
    if (!process(dft, { guess }, (llama_pos) first.size(), { h1 })) {
        fprintf(stderr, "the chained MTP step failed\n");
        return 1;
    }
    l = llama_get_logits_ith(dft, -1);
    json out = {
        { "anchor", anchor }, { "guess", guess }, { "tokens", toks },
        { "step1", step1 },   { "step2", std::vector<float>(l, l + vocab) },
    };
    std::cout << out.dump() << "\n";
    llama_free(dft);
    llama_free(tgt);
    llama_model_free(m);
    return 0;
}
