// src/gc4/gc4_main.cpp - maya-gc4: GigaChat 4 as Maya's control-vector engine (tools/cvec_create.py's CVEXTRACT host),
// and in practice any architecture llama.cpp itself serves, since the forward pass, its tokenizer and its chat
// template are llama.cpp's - the PR that added GigaChat 4 (ggml-org/llama.cpp#32767) plus its control-vector and
// `cb_eval` machinery, which is the same interface `llama-ablate-capture` uses for its per-layer dumps.
//
// WHY THIS IS A THIN LAYER AND NOT A MAYA KERNEL ENGINE.  GigaChat 4 (37B-A4B) is a hybrid: 24 GatedDeltaNet
// (recurrent) layers + 8 MLA attention layers, 192 routed experts (8 used, 1 shared) with a sigmoid gate, a gated
// RMSNorm, SwiGLU clamping and YaRN rope.  That graph is the model's, not this repo's - and a control vector needs
// the model's OWN residual stream, so re-deriving it would be a second implementation to keep in parity.  What
// Maya's creation pipeline needs is exactly three things: (a) the per-layer residual at the last prompt token, (b)
// the same file format llama.cpp reads, and (c) the ability to load one back and generate.  All three are llama.cpp's
// already, so this engine links its shared libraries and speaks Maya's serve protocol on top:
//
//   maya-gc4 --serve --pack <model.gguf> [llama.cpp args]
//       READY <n_embd> <n_layers>                                 (n_layers = the trunk, MTP/NextN blocks excluded)
//       CVEXTRACT <file> <id,id,...>                              -> CVOK <n_tokens> <file> | ERR ...
//       CVEXTRACT_CHAT <file> <0|1> <b64 content>                 -> CVOK ... (applies the model's chat template first)
//       TOKENIZE_CHAT <0|1> <b64 content>                         -> TOK <id,id,...> (debugging the prompt assembly)
//       PROMPT_CHAT <0|1> <b64 content>                           -> PROMPT <b64 text> (the templated prompt, as debug)
//       GEN_CHAT <0|1> <n_predict> <b64 content>                  -> GEN <b64 text> then GENOK <n>
//       QUIT
//   0|1 is the thinking regime: 1 = reasoning=true, 0 = reasoning=false, as the model's own chat template defines it.
//
// CVEXTRACT's file is (n_layers + 1) x n_embd F32, the same rows tools/cvec_create.py already reads for maya-ds4:
// row 0 the last token's input embedding, row l + 1 its residual after the 0-based layer l.  A loaded control vector
// (--control-vector / --control-vector-scaled, llama.cpp's own loader) is cleared for the run and put back after, so
// the extraction is always the stock model's.  GEN_CHAT keeps them on, which is how a vector pair is checked.
//
// The vectors this engine writes are llama.cpp's format by construction: general.architecture "controlvector" plus
// direction.<l> F32 [n_embd] (the same loader common_control_vector_load reads and `llama-cli` takes), so a pair made
// here is loadable by maya-ds4/maya, maya-gc4 and vanilla llama.cpp --control-vector alike.

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ------------------------------------------------------------------------------------------------ base64
// (the serve protocol's content fields are base64: a prompt is one line, and it is UTF-8 text)
static std::string b64_encode(const std::string& s) {
    static const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((s.size() + 2) / 3 * 4);
    for (size_t i = 0; i < s.size(); i += 3) {
        const uint32_t a = (uint8_t) s[i];
        const uint32_t b = i + 1 < s.size() ? (uint8_t) s[i + 1] : 0;
        const uint32_t c = i + 2 < s.size() ? (uint8_t) s[i + 2] : 0;
        const uint32_t v = (a << 16) | (b << 8) | c;
        out += t[(v >> 18) & 63];
        out += t[(v >> 12) & 63];
        out += i + 1 < s.size() ? t[(v >> 6) & 63] : '=';
        out += i + 2 < s.size() ? t[v & 63] : '=';
    }
    return out;
}

static bool b64_decode(const std::string& s, std::string& out) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    out.clear();
    out.reserve(s.size() / 4 * 3);
    uint32_t v = 0;
    int n = 0;
    for (char c : s) {
        if (c == '=') break;
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        const int d = val(c);
        if (d < 0) return false;
        v = (v << 6) | (uint32_t) d;
        if (++n == 4) {
            out += (char) ((v >> 16) & 255);
            out += (char) ((v >> 8) & 255);
            out += (char) (v & 255);
            v = 0;
            n = 0;
        }
    }
    if (n == 2) {
        out += (char) ((v >> 4) & 255);
    } else if (n == 3) {
        out += (char) ((v >> 10) & 255);
        out += (char) ((v >> 2) & 255);
    } else if (n != 0) {
        return false;
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ capture
// The scheduler's eval callback (`common_params::cb_eval`, ggml_backend_sched_set_eval_callback) is asked about every
// tensor of the graph before it runs and called back after: ask=true selects row 0's tensor and every l_out-<l>, and
// the copy takes the LAST token's row - the one a control vector steers - exactly as llama-ablate-capture does.
struct capture {
    int n_layer = 0;
    int n_embd = 0;
    std::vector<float> row;   // (n_layer + 1) * n_embd
    std::vector<char> seen;   // per row
};

static int row_of(const char* name, const capture& st) {
    if (std::strcmp(name, "model.input_embed") == 0 || std::strcmp(name, "inp_embd") == 0) return 0;
    if (std::strncmp(name, "l_out-", 6) == 0) {
        char* end = nullptr;
        const long il = std::strtol(name + 6, &end, 10);
        if (end != name + 6 && *end == '\0' && il >= 0 && il < st.n_layer) return (int) il + 1;
    }
    return -1;
}

static bool capture_cb(struct ggml_tensor* t, bool ask, void* user_data) {
    auto* st = (capture*) user_data;
    const int idx = row_of(t->name, *st);
    if (ask) return idx >= 0;
    if (idx < 0) return true;
    if (t->ne[0] != st->n_embd || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) {
        std::fprintf(stderr, "maya-gc4: capture %s: type %s ne %lld (expected %d F32/F16)\n", t->name,
                     ggml_type_name(t->type), (long long) t->ne[0], st->n_embd);
        return false;
    }
    const size_t offset = (t->ne[1] - 1) * t->nb[1] + (t->ne[2] - 1) * t->nb[2] + (t->ne[3] - 1) * t->nb[3];
    float* dst = st->row.data() + (size_t) idx * st->n_embd;
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, dst, offset, st->n_embd * sizeof(float));
    } else {
        std::vector<ggml_fp16_t> tmp(st->n_embd);
        ggml_backend_tensor_get(t, tmp.data(), offset, st->n_embd * sizeof(ggml_fp16_t));
        for (int i = 0; i < st->n_embd; ++i) dst[i] = ggml_fp16_to_fp32(tmp[i]);
    }
    st->seen[idx] = 1;
    return true;
}

// ------------------------------------------------------------------------------------------------ engine
static capture g_cap;
static struct llama_model* g_model = nullptr;
static struct llama_context* g_ctx = nullptr;
static common_chat_templates_ptr g_tmpls;
static common_control_vector_data g_cvec;
static int g_cvec_first = 0;
static int g_cvec_last = 0;

// the control vectors are a context property (llama_set_adapter_cvec); clearing and re-applying is how CVEXTRACT
// stays the stock model's while GEN_CHAT keeps them
static void cvec_set(bool on) {
    if (g_cvec.n_embd <= 0) return;
    llama_set_adapter_cvec(g_ctx, on ? g_cvec.data.data() : nullptr, on ? g_cvec.data.size() : 0, g_cvec.n_embd,
                           on ? g_cvec_first : 0, on ? g_cvec_last : 0);
}

// the model's own chat template (as llama.cpp applies it in llama-cli/llama-server: `<s>` is stripped, the
// tokenizer adds the BOS), for one user message with a generation prompt
static bool chat_prompt(bool think, const std::string& content, std::string& prompt, std::string& err) {
    common_chat_msg msg;
    msg.role = "user";
    msg.content = content;
    common_chat_templates_inputs in;
    in.messages = {msg};
    in.add_generation_prompt = true;
    in.use_jinja = true;
    // GigaChat 4's template spells the regime `reasoning` (default true); llama.cpp passes chat_template_kwargs
    // through as JSON, so "false" is the boolean the template tests - not the string.
    in.chat_template_kwargs["reasoning"] = think ? "true" : "false";
    common_chat_params out;
    try {
        out = common_chat_templates_apply(g_tmpls.get(), in);
    } catch (const std::exception& e) {
        err = std::string("chat template: ") + e.what();
        return false;
    }
    prompt = out.prompt.str();
    if (prompt.empty()) { err = "the chat template produced an empty prompt"; return false; }
    return true;
}

static bool chat_ids(bool think, const std::string& content, std::vector<llama_token>& ids, std::string& err) {
    std::string prompt;
    if (!chat_prompt(think, content, prompt, err)) return false;
    ids = common_tokenize(g_ctx, prompt, true, true);
    if (ids.empty()) {
        err = "the prompt tokenized to nothing";
        return false;
    }
    return true;
}

static bool extract(const std::vector<llama_token>& ids, const std::string& file, std::string& err) {
    if (ids.empty()) { err = "no tokens"; return false; }
    const bool had = g_cvec.n_embd > 0;
    if (had) cvec_set(false);   // the capture is the stock model's, as maya-ds4's CVEXTRACT is
    llama_memory_clear(llama_get_memory(g_ctx), true);
    std::fill(g_cap.row.begin(), g_cap.row.end(), 0.0f);
    std::fill(g_cap.seen.begin(), g_cap.seen.end(), 0);
    std::vector<llama_token> toks = ids;
    if (llama_decode(g_ctx, llama_batch_get_one(toks.data(), (int32_t) toks.size()))) {
        if (had) cvec_set(true);
        err = "decode failed";
        return false;
    }
    llama_synchronize(g_ctx);
    if (had) cvec_set(true);
    for (int i = 0; i <= g_cap.n_layer; ++i) {
        if (g_cap.seen[i]) continue;
        err = i == 0 ? "the input embedding tensor (model.input_embed / inp_embd) was not captured"
                     : "l_out-" + std::to_string(i - 1) + " was not captured (architecture without per-layer l_out?)";
        return false;
    }
    FILE* f = std::fopen(file.c_str(), "wb");
    if (f == nullptr) { err = "cannot open " + file; return false; }
    const size_t wrote = std::fwrite(g_cap.row.data(), sizeof(float), g_cap.row.size(), f);
    std::fclose(f);
    if (wrote != g_cap.row.size()) { err = "short write to " + file; return false; }
    return true;
}

static bool gen_chat(bool think, int n_predict, const std::string& content, std::string& text, std::string& err) {
    std::vector<llama_token> ids;
    if (!chat_ids(think, content, ids, err)) return false;
    llama_memory_clear(llama_get_memory(g_ctx), true);
    std::vector<llama_token> toks = ids;
    if (llama_decode(g_ctx, llama_batch_get_one(toks.data(), (int32_t) toks.size()))) {
        err = "prompt decode failed";
        return false;
    }
    const llama_vocab* vocab = llama_model_get_vocab(g_model);
    const llama_token eos = llama_vocab_eos(vocab);
    llama_sampler* smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    text.clear();
    for (int i = 0; i < n_predict; ++i) {
        const llama_token id = llama_sampler_sample(smpl, g_ctx, -1);
        if (id == eos) break;
        text += common_token_to_piece(vocab, id, true);
        llama_token one = id;
        if (llama_decode(g_ctx, llama_batch_get_one(&one, 1))) { err = "token decode failed"; break; }
    }
    llama_sampler_free(smpl);
    return true;
}

// ------------------------------------------------------------------------------------------------ CLI
static std::string pick_pack(const std::string& pack) {
    // a file is the GGUF itself (tools/cvec_create.py's --pack); a directory is searched for its single *.gguf
    std::error_code ec;
    if (fs::is_regular_file(pack, ec)) return pack;
    if (fs::is_directory(pack, ec)) {
        std::vector<std::string> hits;
        for (const auto& e : fs::directory_iterator(pack, ec)) {
            if (e.path().extension() == ".gguf") hits.push_back(e.path().string());
        }
        if (hits.size() == 1) return hits[0];
    }
    return pack;
}

static void usage(const char* argv0) {
    std::fprintf(stderr,
                 "maya-gc4 --pack <model.gguf> --serve [llama.cpp args]\n"
                 "  maya-gc4 --pack <dir|gguf> --serve       Maya's serve protocol (CVEXTRACT, GEN_CHAT, ...)\n"
                 "  maya-gc4 --pack <dir|gguf>               <n_embd> <n_layers> and exit (a geometry check)\n"
                 "  --control-vector / --control-vector-scaled / --control-vector-layer-range   llama.cpp's own\n"
                 "  -c N, -ngl N, -ot exps=CPU ...           llama.cpp's own (a 37B-A4B Q4 in one 24 GB card needs\n"
                 "                                           the experts on the CPU: -ot exps=CPU)\n"
                 "tools/cvec_create.py drives it; see docs/CVECTOR.md.\n");
    (void) argv0;
}

int main(int argc, char** argv) {
    bool serve_mode = false;
    std::string pack;
    std::vector<char*> rest;
    rest.push_back(argv[0]);
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve") {
            serve_mode = true;
        } else if (a == "--pack" && i + 1 < argc) {
            pack = argv[++i];
        } else if (a.rfind("--pack=", 0) == 0) {
            pack = a.substr(7);
        } else if (a == "--help" || a == "-h") {
            usage(argv[0]);
            return 0;
        } else {
            rest.push_back(argv[i]);
        }
    }
    if (pack.empty()) {
        usage(argv[0]);
        return 1;
    }

    // `--pack` is this engine's name for the model (tools/cvec_create.py's spelling); llama.cpp's parser insists on
    // -m, so it is handed one - a directory is resolved to its single .gguf first
    const std::string model_path = pick_pack(pack);
    std::vector<std::string> args;
    args.reserve(rest.size() + 2);
    args.push_back(rest[0]);
    bool has_m = false;
    for (size_t i = 1; i < rest.size(); ++i) {
        const std::string a = rest[i];
        if (a == "-m" || a == "--model" || a.rfind("--model=", 0) == 0) has_m = true;
    }
    if (!has_m) {
        args.push_back("-m");
        args.push_back(model_path);
    }
    for (size_t i = 1; i < rest.size(); ++i) args.push_back(rest[i]);
    std::vector<char*> argv2;
    argv2.reserve(args.size());
    for (auto& s : args) argv2.push_back(s.data());

    common_params params;
    common_init();
    if (!common_params_parse((int) argv2.size(), argv2.data(), params, LLAMA_EXAMPLE_COMMON)) return 1;
    params.model.path = model_path;
    if (params.n_ctx <= 0) params.n_ctx = 4096;   // (GigaChat 4's trained context is 1M; extraction needs a prompt)
    params.warmup = false;

    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = capture_cb;
    params.cb_eval_user_data = &g_cap;
    auto init = common_init_from_params(params);
    g_model = init->model();
    g_ctx = init->context();
    if (g_model == nullptr || g_ctx == nullptr) {
        std::fprintf(stderr, "maya-gc4: model/context init failed\n");
        init->reset_samplers();
        init.reset();
        llama_backend_free();
        return 1;
    }

    g_cap.n_layer = (int) llama_model_n_layer(g_model);
    g_cap.n_embd = (int) llama_model_n_embd(g_model);
    g_cap.row.assign((size_t) (g_cap.n_layer + 1) * g_cap.n_embd, 0.0f);
    g_cap.seen.assign((size_t) g_cap.n_layer + 1, 0);
    g_tmpls = common_chat_templates_init(g_model, params.chat_template);

    if (!params.control_vectors.empty()) {
        // common_init_from_params already applied them; reload here only to keep the host copy for
        // CVEXTRACT's clear/re-apply (the loader resolves the range to llama.cpp's default 1 .. n_layer)
        g_cvec = common_control_vector_load(params.control_vectors, g_cap.n_layer);
        g_cvec_first = params.control_vector_layer_start > 0 ? params.control_vector_layer_start : 1;
        g_cvec_last = params.control_vector_layer_end > 0 ? params.control_vector_layer_end : g_cap.n_layer;
    }

    std::fprintf(stderr, "maya-gc4: %d layers, %d dim, %d steered%s\n", g_cap.n_layer, g_cap.n_embd,
                 g_cvec.n_embd > 0 ? (int) (g_cvec.data.size() / (size_t) g_cvec.n_embd) : 0,
                 g_cvec.n_embd > 0 ? "" : " (no control vector)");

    if (!serve_mode) {
        std::printf("%d %d\n", g_cap.n_embd, g_cap.n_layer);
        g_tmpls.reset();
        init.reset();
        llama_backend_free();
        return 0;
    }

    std::printf("READY %d %d\n", g_cap.n_embd, g_cap.n_layer);
    std::fflush(stdout);
    std::fprintf(stderr,
                 "maya gc4 serve: CVEXTRACT <file> <ids>; CVEXTRACT_CHAT <file> <0|1> <b64>; TOKENIZE_CHAT <0|1> "
                 "<b64>; PROMPT_CHAT <0|1> <b64>; GEN_CHAT <0|1> <n> <b64>; QUIT\n");

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "QUIT") break;

        if (line.rfind("CVEXTRACT ", 0) == 0) {
            const size_t sp = line.find(' ', 10);
            std::string file = sp == std::string::npos ? "" : line.substr(10, sp - 10);
            std::vector<llama_token> ids;
            bool bad = file.empty() || sp == std::string::npos;
            for (size_t i = sp + 1; !bad && i < line.size(); ++i) {
                if (line[i] == ' ') continue;
                if (!std::isdigit((unsigned char) line[i]) && line[i] != ',') { bad = true; break; }
            }
            if (!bad) {
                size_t start = sp + 1;
                while (start <= line.size()) {
                    const size_t comma = line.find(',', start);
                    const std::string one = line.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                    if (!one.empty()) ids.push_back((llama_token) std::strtoll(one.c_str(), nullptr, 10));
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
            }
            std::string err;
            if (bad || ids.empty()) {
                std::printf("ERR malformed CVEXTRACT line: CVEXTRACT <file> <id,id,...>\n");
            } else if (extract(ids, file, err)) {
                std::printf("CVOK %zu %s\n", ids.size(), file.c_str());
            } else {
                std::printf("ERR CVEXTRACT %s\n", err.c_str());
            }
            std::fflush(stdout);
            continue;
        }

        if (line.rfind("CVEXTRACT_CHAT ", 0) == 0) {
            const size_t sp1 = line.find(' ', 15);
            const std::string file = sp1 == std::string::npos ? "" : line.substr(15, sp1 - 15);
            const size_t sp2 = sp1 == std::string::npos ? std::string::npos : line.find(' ', sp1 + 1);
            const std::string think = sp2 == std::string::npos ? "" : line.substr(sp1 + 1, sp2 - sp1 - 1);
            std::string content;
            std::string err;
            bool ok = !file.empty() && !think.empty() && sp2 != std::string::npos &&
                      b64_decode(line.substr(sp2 + 1), content);
            if (!ok) {
                std::printf("ERR malformed CVEXTRACT_CHAT line\n");
            } else {
                std::vector<llama_token> ids;
                if (!chat_ids(think != "0", content, ids, err)) {
                    std::printf("ERR CVEXTRACT_CHAT %s\n", err.c_str());
                } else if (extract(ids, file, err)) {
                    std::printf("CVOK %zu %s\n", ids.size(), file.c_str());
                } else {
                    std::printf("ERR CVEXTRACT_CHAT %s\n", err.c_str());
                }
            }
            std::fflush(stdout);
            continue;
        }

        if (line.rfind("TOKENIZE_CHAT ", 0) == 0) {
            const size_t sp = line.find(' ', 14);
            const std::string think = sp == std::string::npos ? "" : line.substr(14, sp - 14);
            std::string content, err;
            std::vector<llama_token> ids;
            if (sp == std::string::npos || think.empty() || !b64_decode(line.substr(sp + 1), content) ||
                !chat_ids(think != "0", content, ids, err)) {
                std::printf("ERR TOKENIZE_CHAT %s\n", err.empty() ? "malformed line" : err.c_str());
            } else {
                std::string out = "TOK";
                for (llama_token id : ids) { out += ' '; out += std::to_string((long long) id); }
                std::printf("%s\n", out.c_str());
            }
            std::fflush(stdout);
            continue;
        }

        if (line.rfind("PROMPT_CHAT ", 0) == 0) {
            const size_t sp = line.find(' ', 12);
            const std::string think = sp == std::string::npos ? "" : line.substr(12, sp - 12);
            std::string content, prompt, err;
            if (sp == std::string::npos || think.empty() || !b64_decode(line.substr(sp + 1), content) ||
                !chat_prompt(think != "0", content, prompt, err)) {
                std::printf("ERR PROMPT_CHAT %s\n", err.empty() ? "malformed line" : err.c_str());
            } else {
                std::printf("PROMPT %s\n", b64_encode(prompt).c_str());
            }
            std::fflush(stdout);
            continue;
        }

        if (line.rfind("GEN_CHAT ", 0) == 0) {
            const size_t sp1 = line.find(' ', 9);
            const size_t sp2 = sp1 == std::string::npos ? std::string::npos : line.find(' ', sp1 + 1);
            const std::string think = sp1 == std::string::npos ? "" : line.substr(9, sp1 - 9);
            const std::string nstr = sp2 == std::string::npos ? "" : line.substr(sp1 + 1, sp2 - sp1 - 1);
            std::string content, err;
            bool ok = sp2 != std::string::npos && !think.empty() && !nstr.empty() &&
                      b64_decode(line.substr(sp2 + 1), content);
            if (!ok) {
                std::printf("ERR malformed GEN_CHAT line\n");
            } else {
                const int n = (int) std::strtol(nstr.c_str(), nullptr, 10);
                std::string text;
                if (!gen_chat(think != "0", n, content, text, err)) {
                    std::printf("ERR GEN_CHAT %s\n", err.c_str());
                } else {
                    std::printf("GEN %s\n", b64_encode(text).c_str());
                    std::printf("GENOK %d\n", n);
                }
            }
            std::fflush(stdout);
            continue;
        }

        std::printf("ERR unsupported command '%s' (CVEXTRACT, CVEXTRACT_CHAT, TOKENIZE_CHAT, PROMPT_CHAT, GEN_CHAT, "
                    "QUIT)\n",
                    line.substr(0, line.find(' ')).c_str());
        std::fflush(stdout);
    }

    g_tmpls.reset();
    init.reset();
    llama_backend_free();
    return 0;
}
