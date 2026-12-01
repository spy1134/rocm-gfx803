// tdump: evaluates one chunk of a llama-perplexity KL-divergence reference file the way llama-perplexity does
// (same tokens, BOS in front, logits for the second half) and writes chosen intermediate tensors at chosen token
// positions, so the CPU and the GPU backend can be compared tensor by tensor.
//
//   TDUMP_REF=ref.bin TDUMP_CHUNK=c TDUMP_POS=p1,p2,.. TDUMP_NAMES=l_out,attn_out,.. TDUMP_OUT=file
//   tdump <usual llama arguments: -m, -c 2048, -b, -ub, -dev, -t ...>
//
// A tensor is captured when its name equals an entry of TDUMP_NAMES or starts with "<entry>-" (per-layer
// names). For each captured tensor and position the slice along the token dimension is written as f32:
//   record: u32 name_len, name, i32 pos, i32 n, f32[n]
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct dump_state {
    std::vector<std::string> names;
    std::vector<int> pos;
    int n_tokens = 0;
    int first = 0;
    int n_ubatch = 0;
    int ubatch = -1;
    FILE * out = nullptr;
    std::vector<uint8_t> buf;
};

static bool wanted(const dump_state & st, const char * name) {
    for (const auto & n : st.names) {
        if (n == name) return true;
        if (strncmp(name, n.c_str(), n.size()) == 0 && name[n.size()] == '-') return true;
    }
    return false;
}

static float to_f32(const uint8_t * p, ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32: return *(const float *) p;
        case GGML_TYPE_F16: return ggml_fp16_to_fp32(*(const ggml_fp16_t *) p);
        case GGML_TYPE_BF16: return ggml_bf16_to_fp32(*(const ggml_bf16_t *) p);
        case GGML_TYPE_I32: return (float) *(const int32_t *) p;
        default: return 0.0f;
    }
}

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto & st = *(dump_state *) ud;
    // the first layer's input norm runs once per ubatch and marks where the next ubatch starts
    if (strcmp(t->name, "attn_norm-0") == 0) {
        if (!ask) st.ubatch++;
        if (!wanted(st, t->name)) return true;
    }
    if (!wanted(st, t->name)) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_BF16) return true;

    // token dimension: the highest one equal to the batch size, or to the number of outputs (last layer)
    // (every ubatch at or after the first output position is all outputs, so a pruned tensor has the same rows)
    int td = -1;
    const int off = st.ubatch * st.n_ubatch;
    for (int d = 3; d >= 0 && td < 0; --d) if (t->ne[d] == st.n_ubatch) td = d;
    if (td < 0) return true;

    const size_t nbytes = ggml_nbytes(t);
    st.buf.resize(nbytes);
    ggml_backend_tensor_get(t, st.buf.data(), 0, nbytes);

    for (int p : st.pos) {
        const int64_t ti = p - off;
        if (ti < 0 || ti >= t->ne[td]) continue;
        std::vector<float> v;
        int64_t idx[4];
        for (idx[3] = 0; idx[3] < (td == 3 ? 1 : t->ne[3]); ++idx[3])
        for (idx[2] = 0; idx[2] < (td == 2 ? 1 : t->ne[2]); ++idx[2])
        for (idx[1] = 0; idx[1] < (td == 1 ? 1 : t->ne[1]); ++idx[1])
        for (idx[0] = 0; idx[0] < (td == 0 ? 1 : t->ne[0]); ++idx[0]) {
            int64_t j[4] = { idx[0], idx[1], idx[2], idx[3] };
            j[td] = ti;
            const size_t o = j[0]*t->nb[0] + j[1]*t->nb[1] + j[2]*t->nb[2] + j[3]*t->nb[3];
            v.push_back(to_f32(st.buf.data() + o, t->type));
        }
        const uint32_t nl = strlen(t->name);
        const int32_t pp = p, n = (int32_t) v.size();
        fwrite(&nl, 4, 1, st.out); fwrite(t->name, 1, nl, st.out);
        fwrite(&pp, 4, 1, st.out); fwrite(&n, 4, 1, st.out); fwrite(v.data(), 4, v.size(), st.out);
    }
    return true;
}

static std::vector<std::string> split(const char * s) {
    std::vector<std::string> r; std::stringstream ss(s ? s : ""); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) r.push_back(x);
    return r;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) return 1;

    dump_state st;
    st.names = split(getenv("TDUMP_NAMES"));
    for (auto & p : split(getenv("TDUMP_POS"))) st.pos.push_back(atoi(p.c_str()));
    const int chunk = atoi(getenv("TDUMP_CHUNK") ? getenv("TDUMP_CHUNK") : "0");
    st.out = fopen(getenv("TDUMP_OUT"), "wb");
    if (!st.out) { fprintf(stderr, "TDUMP_OUT\n"); return 1; }

    std::ifstream in(getenv("TDUMP_REF"), std::ios::binary);
    char magic[8]; uint32_t n_ctx; int n_vocab, n_chunk;
    in.read(magic, 8); in.read((char *) &n_ctx, 4); in.read((char *) &n_vocab, 4); in.read((char *) &n_chunk, 4);
    if (!in || memcmp(magic, "_logits_", 8) != 0 || chunk >= n_chunk) { fprintf(stderr, "bad ref\n"); return 1; }
    std::vector<llama_token> tokens(n_ctx);
    in.seekg(20 + (size_t) chunk * n_ctx * 4);
    in.read((char *) tokens.data(), n_ctx * 4);

    params.cb_eval = cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;
    params.n_ctx = n_ctx;
    params.n_batch = std::max<int>(params.n_batch, n_ctx);

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_context * ctx = init->context();
    const llama_vocab * vocab = llama_model_get_vocab(init->model());
    if (!ctx) return 1;

    st.n_tokens = n_ctx;
    st.n_ubatch = llama_n_ubatch(ctx);
    if (st.first % st.n_ubatch != 0) { fprintf(stderr, "ubatch must divide n_ctx/2\n"); return 1; }
    st.first = n_ctx / 2;
    if (llama_vocab_get_add_bos(vocab)) tokens[0] = llama_vocab_bos(vocab);

    common_batch batch(ctx);
    for (int k = 0; k < (int) n_ctx; ++k) batch.add(tokens[k], k, 0, k >= st.first);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { fprintf(stderr, "decode failed\n"); return 1; }
    llama_synchronize(ctx);

    // final logits at the requested positions, as "logits"
    for (int p : st.pos) {
        if (p < st.first) continue;
        const float * lg = llama_get_logits_ith(ctx, p);
        const uint32_t nl = 6; const int32_t pp = p, n = n_vocab;
        fwrite(&nl, 4, 1, st.out); fwrite("logits", 1, 6, st.out);
        fwrite(&pp, 4, 1, st.out); fwrite(&n, 4, 1, st.out); fwrite(lg, 4, n_vocab, st.out);
    }
    fclose(st.out);
    fprintf(stderr, "tdump done\n");
    return 0;
}
