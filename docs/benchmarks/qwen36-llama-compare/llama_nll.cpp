// llama-mesh-nll: the negative log likelihood of the next token over token-id texts, in the way of the ring's quality check
// (crates/mesh-model/examples/qwen36-quality-check.rs): one forward pass over the whole text (no BOS added, positions 0..n-1), the logits of position r give
// the likelihood of token r+1, log-sum-exp in double over the float logits, the mean over the n-1 positions of a text, the mean over all positions of all texts.
// Built into llama.cpp's tree as tools/mesh-nll (llama_build.sh); not part of llama.cpp.
//
//   llama-mesh-nll -m MODEL.gguf -t THREADS --texts FILE [--max-tokens N] [--out FILE.json]
// FILE: one text a line, token ids separated by spaces.
// Output: one JSON line per text {"text":k,"tokens":n,"positions":n-1,"nll_sum":..,"nll_mean":..,"top1_hit":..,"seconds":..} and one {"all":{...}}.
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#pragma GCC diagnostic ignored "-Wdeprecated-declarations"

static double log_sum_exp(const float * row, int n) {
    double top = row[0];
    for (int i = 1; i < n; i++) {
        top = std::max(top, (double) row[i]);
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += std::exp((double) row[i] - top);
    }
    return top + std::log(sum);
}

int main(int argc, char ** argv) {
    std::string model_path, texts_path, out_path;
    int threads = 4;
    int max_tokens = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value after %s\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "-m") model_path = next();
        else if (a == "-t") threads = atoi(next().c_str());
        else if (a == "--texts") texts_path = next();
        else if (a == "--max-tokens") max_tokens = atoi(next().c_str());
        else if (a == "--out") out_path = next();
        else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (model_path.empty() || texts_path.empty()) {
        fprintf(stderr, "usage: llama-mesh-nll -m MODEL.gguf -t THREADS --texts FILE [--max-tokens N] [--out FILE]\n");
        return 2;
    }
    std::vector<std::vector<llama_token>> texts;
    {
        std::ifstream in(texts_path);
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream ss(line);
            std::vector<llama_token> ids;
            long v;
            while (ss >> v) {
                ids.push_back((llama_token) v);
            }
            if (max_tokens > 0 && (int) ids.size() > max_tokens) {
                ids.resize(max_tokens);
            }
            if (ids.size() >= 2) {
                texts.push_back(ids);
            }
        }
    }
    if (texts.empty()) {
        fprintf(stderr, "no text of two tokens or more in %s\n", texts_path.c_str());
        return 2;
    }
    size_t longest = 0;
    for (auto & t : texts) longest = std::max(longest, t.size());

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) longest;
    cp.n_batch = (uint32_t) longest;
    cp.n_ubatch = (uint32_t) longest;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "cannot make a context\n");
        return 1;
    }
    std::vector<std::string> lines;
    double total = 0.0;
    size_t positions = 0, hits = 0;
    for (size_t k = 0; k < texts.size(); k++) {
        const auto & ids = texts[k];
        const int n = (int) ids.size();
        for (llama_token t : ids) {
            if (t < 0 || t >= n_vocab) {
                fprintf(stderr, "text %zu has a token beyond the vocabulary (%d of %d)\n", k, t, n_vocab);
                return 1;
            }
        }
        auto began = std::chrono::steady_clock::now();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; i++) {
            batch.token[i] = ids[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        batch.n_tokens = n;
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "llama_decode failed on text %zu\n", k);
            return 1;
        }
        double sum = 0.0;
        size_t hit = 0;
        for (int r = 0; r + 1 < n; r++) {
            const float * row = llama_get_logits_ith(ctx, r);
            if (!row) {
                fprintf(stderr, "no logits at position %d of text %zu\n", r, k);
                return 1;
            }
            sum += log_sum_exp(row, n_vocab) - (double) row[ids[r + 1]];
            int best = 0;
            for (int j = 1; j < n_vocab; j++) {
                if (row[j] > row[best]) best = j;
            }
            hit += (best == ids[r + 1]);
        }
        llama_batch_free(batch);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        char buf[512];
        snprintf(buf, sizeof buf, "{\"text\":%zu,\"tokens\":%d,\"positions\":%d,\"nll_sum\":%.9g,\"nll_mean\":%.9g,\"top1_hit\":%.6g,\"seconds\":%.3f}", k, n, n - 1, sum, sum / (n - 1), (double) hit / (n - 1), seconds);
        lines.push_back(buf);
        total += sum;
        positions += n - 1;
        hits += hit;
    }
    char buf[512];
    snprintf(buf, sizeof buf, "{\"all\":{\"texts\":%zu,\"positions\":%zu,\"nll_sum\":%.9g,\"nll_mean\":%.9g,\"top1_hit\":%.6g,\"vocab\":%d,\"threads\":%d}}", texts.size(), positions, total, total / positions, (double) hits / positions, n_vocab, threads);
    lines.push_back(buf);
    for (auto & l : lines) printf("%s\n", l.c_str());
    if (!out_path.empty()) {
        std::ofstream out(out_path);
        for (auto & l : lines) out << l << "\n";
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
