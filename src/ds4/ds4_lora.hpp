// src/ds4/ds4_lora.hpp - a multi-rank LoRA adapter for DeepSeek-V4.1-Flash: llama.cpp's GGUF adapter format
// (convert_lora_to_gguf.py's), read once at load and applied as a delta on the writes it names.
//
// The format (the same one src/core/glm_lora.cu reads for the GLM engine, and llama.cpp's llama_adapter_lora):
//   general.type "adapter", adapter.type "lora", adapter.lora.alpha; per target tensor, two factors such that the
//   target weight W acts as  W + scale * B A,  with  scale = user_scale * (alpha > 0 ? alpha / rank : 1):
//     <base>.lora_a   GGUF dims [in][r]        (dim 0 fastest: A row-major [r][in])
//     <base>.lora_b   GGUF dims [r][out]       (dim 0 fastest: B row-major [out][r])
//   one rank for the whole adapter (llama.cpp holds one rank per adapter); the targets this engine applies:
//     blk.N.attn_output_b.weight    the attention's output projection   (in = o_groups * o_lora_rank, out = dim)
//     blk.N.ffn_down_shexp.weight   the shared expert's down            (in = moe_intermediate_size, out = dim)
//   blk.N.ffn_down_exps.weight (the routed experts' down) is refused: their deltas need each expert's own swiglu row,
//   and the routed experts run inside the EXL3 / MXFP4 expert kernels, which do not hand those rows back.  A target
//   the file does not name is simply not applied - a partial adapter is fine, unlike --ablate's whole-model one.
//
// The delta runs on the same activation the engine feeds the base matmul (F32 on the token path, the FP16 rows on the
// chunked prompt path), so each write moves by the direction the adapter learned on top of the engine's own rounding
// of the base GEMM.  Under tensor parallelism every member applies its share of the inputs (the same [w0, w0 + wd)
// split mat() gives the base matrix) and the all-reduce sums the shares, as it sums the base's.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/f16_bits.hpp"

namespace strata::ds4::lora {

constexpr int kMaxRank = 32;   // the rank the kernels' shared reduce is sized for

// one target's factors, host F32: A [r][in], B [out][r] (the engine uploads them and keeps these for the CPU lane)
struct Target {
    bool has = false;
    std::vector<float> a, b;
    int in = 0, out = 0;
};

struct LayerTargets {
    Target attn;   // blk.N.attn_output_b.weight
    Target sh;     // blk.N.ffn_down_shexp.weight
};

// the geometry the targets must fit (Geo's fields the loader checks against)
struct Geo {
    int dim = 0;    // the hidden size: every target's out
    int nl = 0;     // the trunk's layers
    int o_in = 0;   // o_groups * o_lora_rank: attn_output_b's in
    int ff = 0;     // moe_intermediate_size: ffn_down_shexp's in
};

struct Adapter {
    bool active = false;
    int rank = 0;
    float scale = 1.0f;             // user_scale * (alpha > 0 ? alpha / rank : 1)
    std::string file;
    std::vector<LayerTargets> layers;   // sized nl, indexed by absolute layer
    std::string what;                   // the start-up line describing it
};

// the F32 (or F16) tensor `name`, widened to F32; its first `want` values (0: all)
inline bool read_float(const GgufFile& g, const std::string& path, const std::string& name, uint64_t want,
                       std::vector<float>& out, std::string& err) {
    const strata::TensorInfo* t = g.find(name);
    if (t == nullptr) { err = path + ": no " + name; return false; }
    if (t->type != 0 && t->type != 1) { err = path + ": " + name + " is not F32 or F16"; return false; }
    const uint64_t cap = want != 0 ? (1ull << 32) : (1ull << 22);
    uint64_t n = 1;
    for (uint64_t d : t->shape) {
        if (d == 0 || d > cap || n > cap / d) { err = path + ": " + name + " has an odd size"; return false; }
        n *= d;
    }
    if (want != 0) {
        if (n < want) { err = path + ": " + name + " has an odd size"; return false; }
        n = want;
    }
    const uint64_t size = g.file_size(), data = g.data_start(), bytes = n * (t->type == 0 ? 4 : 2);
    if (data > size || t->offset > size - data || bytes > size - data - t->offset) {
        err = path + ": " + name + " lies outside the file";
        return false;
    }
    out.resize((size_t) n);
    const uint8_t* p = g.tensor_data(*t);
    if (t->type == 0) {
        std::memcpy(out.data(), p, (size_t) bytes);
    } else {
        const uint16_t* h = (const uint16_t*) p;
        for (uint64_t i = 0; i < n; ++i) out[i] = strata::kernels::f32_from_f16(h[i]);
    }
    return true;
}

/// The adapter of `path` into `out`: every target's factors checked against `g`, the rank taken from the first and
/// held for the rest, `user_scale` (0: 1) multiplied by llama.cpp's alpha / rank factor.  An adapter for more layers
/// than the model has, a target that does not fit its site, a second rank, a non-finite factor or a routed-experts
/// target is refused before anything reaches the GPU.
inline bool load(const std::string& path, const Geo& g, float user_scale, Adapter& out, std::string& err) {
    out = Adapter{};
    out.file = path;
    try {
        GgufFile gf(path);
        const MetaValue* type = gf.get("general.type");
        if (type == nullptr || type->s != "adapter") {
            err = path + ": general.type is not \"adapter\" (this is a LoRA GGUF)";
            return false;
        }
        const MetaValue* at = gf.get("adapter.type");
        if (at == nullptr || at->s != "lora") {
            err = path + ": adapter.type is not \"lora\"";
            return false;
        }
        const MetaValue* arch = gf.get("general.architecture");
        if (arch == nullptr || arch->s != "deepseek41") {
            err = path + ": general.architecture is not \"deepseek41\" (this is not a DeepSeek-V4.1 adapter)";
            return false;
        }
        double alpha = 0.0;
        if (const MetaValue* al = gf.get("adapter.lora.alpha")) {
            if (!al->is_num() || !std::isfinite(al->num()) || al->num() < 0.0 || al->num() > 1e6) {
                err = path + ": adapter.lora.alpha is not a finite number in [0, 1e6]";
                return false;
            }
            alpha = al->num();
        }
        out.layers.assign((size_t) g.nl, LayerTargets{});

        struct Pair { const strata::TensorInfo* a; const strata::TensorInfo* b; int il; int which; };
        std::vector<Pair> pairs;
        int rank = 0;
        for (const strata::TensorInfo& t : gf.tensors()) {
            if (t.name.size() <= 7 || t.name.compare(t.name.size() - 7, 7, ".lora_a") != 0) continue;
            const std::string base = t.name.substr(0, t.name.size() - 7);
            if (base.rfind("blk.", 0) != 0) { err = path + ": " + t.name + " is not a blk.N target"; return false; }
            const size_t dot = base.find('.', 4);
            if (dot == std::string::npos) { err = path + ": malformed tensor name " + t.name; return false; }
            const int il = std::atoi(base.c_str() + 4);
            if (il < 0 || il >= g.nl) {
                err = path + ": " + t.name + ": layer " + std::to_string(il) + " is out of range (0.." +
                      std::to_string(g.nl - 1) + ")";
                return false;
            }
            const std::string rest = base.substr(dot + 1);
            int which = -1;
            if (rest == "attn_output_b.weight") which = 0;
            else if (rest == "ffn_down_shexp.weight") which = 1;
            else if (rest == "ffn_down_exps.weight")
                which = 2;   // refused below, with the reason
            if (which < 0) {
                err = path + ": " + t.name + ": unsupported target " + rest +
                      " (this engine applies attn_output_b and ffn_down_shexp only)";
                return false;
            }
            const strata::TensorInfo* b = gf.find(base + ".lora_b");
            if (b == nullptr) { err = path + ": " + base + " has no .lora_b"; return false; }
            if (b->shape.size() != t.shape.size() || b->shape.size() < 2 || b->shape[0] != t.shape[1]) {
                err = path + ": " + base + ".lora_b does not match .lora_a (GGUF dims [in][r] and [r][out])";
                return false;
            }
            if (t.shape[1] > (uint64_t) kMaxRank) {
                err = path + ": " + t.name + " has rank " + std::to_string(t.shape[1]) + ", past the supported " +
                      std::to_string(kMaxRank);
                return false;
            }
            if (rank == 0) rank = (int) t.shape[1];
            else if (rank != (int) t.shape[1]) {
                err = path + ": " + t.name + " has rank " + std::to_string(t.shape[1]) + " but the adapter's rank is " +
                      std::to_string(rank) + " (one rank per adapter, as llama.cpp requires)";
                return false;
            }
            pairs.push_back({&t, b, il, which});
        }
        if (pairs.empty()) { err = path + ": holds no .lora_a tensors"; return false; }

        const float scale = user_scale > 0.0f ? user_scale : 1.0f;
        const float eff = scale * (alpha > 0.0 ? (float) (alpha / (double) rank) : 1.0f);
        for (const Pair& pr : pairs) {
            Target* dst = nullptr;
            int want_in = 0;
            if (pr.which == 0) { dst = &out.layers[(size_t) pr.il].attn; want_in = g.o_in; }
            else if (pr.which == 1) { dst = &out.layers[(size_t) pr.il].sh; want_in = g.ff; }
            else {
                err = path + ": blk." + std::to_string(pr.il) + ".ffn_down_exps.weight: the routed experts' down is "
                      "not applied here (their deltas need each expert's swiglu row, which the expert kernels do not "
                      "hand back) - drop that target or take the adapter to an engine that applies it";
                return false;
            }
            if (pr.a->shape.size() != 2 || pr.b->shape.size() != 2) {
                err = path + ": " + pr.a->name + " must be 2-D (a routed expert's would be 3-D)";
                return false;
            }
            const int in = (int) pr.a->shape[0], r = (int) pr.a->shape[1], o = (int) pr.b->shape[1];
            if (in != want_in || o != g.dim) {
                err = path + ": " + pr.a->name + " is " + std::to_string(in) + "x" + std::to_string(o) + " but the "
                      + (pr.which == 0 ? "attention's output projection" : "shared expert's down") + " of layer " +
                      std::to_string(pr.il) + " is " + std::to_string(want_in) + "x" + std::to_string(g.dim);
                return false;
            }
            std::vector<float> a, b;
            if (!read_float(gf, path, pr.a->name, 0, a, err)) return false;
            if (!read_float(gf, path, pr.b->name, 0, b, err)) return false;
            if (a.size() != (size_t) r * in || b.size() != (size_t) o * r) {
                err = path + ": " + pr.a->name + " holds " + std::to_string(a.size()) + " values, not rank " +
                      std::to_string(r) + " x " + std::to_string(in);
                return false;
            }
            for (float v : a)
                if (!std::isfinite(v)) { err = path + ": " + pr.a->name + " holds a non-finite value"; return false; }
            for (float v : b)
                if (!std::isfinite(v)) { err = path + ": " + pr.b->name + " holds a non-finite value"; return false; }
            dst->has = true;
            dst->a = std::move(a);
            dst->b = std::move(b);
            dst->in = in;
            dst->out = o;
        }
        out.active = true;
        out.rank = rank;
        out.scale = eff;
        int na = 0, ns = 0;
        for (const LayerTargets& l : out.layers) { na += l.attn.has ? 1 : 0; ns += l.sh.has ? 1 : 0; }
        char buf[256];
        std::snprintf(buf, sizeof buf, "rank %d, scale %.4g (alpha %.4g), %d attention + %d shared-expert targets",
                      rank, eff, alpha, na, ns);
        out.what = "ds4: lora: " + path + " " + buf;
        return true;
    } catch (const std::exception& e) {   // GgufFile refuses a malformed header by throwing
        err = path + ": " + e.what();
        return false;
    }
}

}  // namespace strata::ds4::lora
