#include "bench_loader.hpp"
#include "comm.cuh"
#include "cublas_helpers.cuh"
#include "model.hpp"
#include "server.hpp"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

void write_outputs_json(const std::string& path,
                        const std::vector<i2m::BenchPrompt>& short_p,
                        const i2m::GenMetrics& short_m,
                        const std::vector<i2m::BenchPrompt>* long_p = nullptr,
                        const i2m::GenMetrics* long_m = nullptr) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Failed to open output dump file: " + path);
    auto write_list = [&](const std::vector<i2m::BenchPrompt>& ps, const i2m::GenMetrics& gm) {
        ofs << "[\n";
        for (size_t i = 0; i < gm.outputs.size(); ++i) {
            ofs << "    {\"id\": \"" << ps[i].id << "\", \"output_token_ids\": [";
            for (size_t j = 0; j < gm.outputs[i].size(); ++j) {
                if (j) ofs << ",";
                ofs << gm.outputs[i][j];
            }
            ofs << "]}";
            if (i + 1 < gm.outputs.size()) ofs << ",";
            ofs << "\n";
        }
        ofs << "  ]";
    };
    ofs << "{\n  \"short_ctx\": ";
    write_list(short_p, short_m);
    if (long_p && long_m) {
        ofs << ",\n  \"long_ctx\": ";
        write_list(*long_p, *long_m);
    }
    ofs << "\n}\n";
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--serve")
            return i2m::run_server(i2m::parse_server_args(argc, argv));
    std::string model_dir = "/home/jonathan/.cache/i2m-simple/models/Inkling-2-Mini";
    std::string prompts_path = "bench/prompts_8.json";
    std::string suite_name = "short";
    std::string mode = "tp2"; // single | dp2 | tp2
    std::string dump_out;
    int dev0 = 0, dev1 = 1, dev2 = 2, dev3 = 0;
    int het_split = 7, pair2_tree_size = 0;
    int max_tokens = 512;
    int top_l = 64;
    int tree_size = 5;
    int tail_tree_size = 16;
    float tree_tau = 1.0f;
    float tree_urgency = -1.0f;
    bool gpu_loop = true;
    int gpu_chunk = 8;
    int warmup = 1;
    int iters = 3;
    int num_prompts = 8;
    bool use_dspark = true;
    i2m::SpecMode spec_mode = i2m::SpecMode::DSpark;
    std::string draft_model_dir;
    int dfly2_gamma = 7;
    bool det_w2 = true;
    bool moe_bf16 = true;
    bool sconv_vec4 = true;
    int short_splits = 0, tail_max_a = 0, ar_blocks = 24;
    bool precomp_bank = true;
    bool fuse_wo_sconv = false;
    bool also_long0_check = false;
    bool profile = false;
    std::string dp_prefill = "auto";
    bool want_dp_prefill = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing arg for " + a);
            return argv[++i];
        };
        if (a == "--model") model_dir = next();
        else if (a == "--prompts") prompts_path = next();
        else if (a == "--suite") suite_name = next();
        else if (a == "--mode") mode = next();
        else if (a == "--dev0") dev0 = std::stoi(next());
        else if (a == "--dev1") dev1 = std::stoi(next());
        else if (a == "--dev2") dev2 = std::stoi(next());
        else if (a == "--dev3") dev3 = std::stoi(next());
        else if (a == "--het-split") het_split = std::stoi(next());
        else if (a == "--pair2-tree-size") pair2_tree_size = std::stoi(next());
        else if (a == "--max-tokens") max_tokens = std::stoi(next());
        else if (a == "--top-l") top_l = std::stoi(next());
        else if (a == "--tree-size") tree_size = std::stoi(next());
        else if (a == "--tail-tree-size") tail_tree_size = std::stoi(next());
        else if (a == "--tree-tau") tree_tau = std::stof(next());
        else if (a == "--tree-urgency") tree_urgency = std::stof(next());
        else if (a == "--gpu-loop") { auto v=next(); if(v!="0" && v!="1") throw std::runtime_error("--gpu-loop expects 0 or 1"); gpu_loop=(v=="1"); }
        else if (a == "--gpu-chunk") gpu_chunk=std::stoi(next());
        else if (a == "--warmup") warmup = std::stoi(next());
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--num-prompts") num_prompts = std::stoi(next());
        else if (a == "--fuse-wo-sconv") { auto v=next(); if(v!="0" && v!="1") throw std::runtime_error("--fuse-wo-sconv expects 0 or 1"); fuse_wo_sconv=(v=="1"); }
        else if (a == "--precomp-bank") { auto v=next(); if(v!="0" && v!="1") throw std::runtime_error("--precomp-bank expects 0 or 1"); precomp_bank=(v=="1"); }
        else if (a == "--ar-blocks") ar_blocks = std::stoi(next());
        else if (a == "--short-splits") short_splits = std::stoi(next());
        else if (a == "--tail-max-a") tail_max_a = std::stoi(next());
        else if (a == "--sconv-vec4") { auto v=next(); if(v!="0" && v!="1") throw std::runtime_error("--sconv-vec4 expects 0 or 1"); sconv_vec4=(v=="1"); }
        else if (a == "--moe-bf16") { auto v=next(); if(v!="0" && v!="1") throw std::runtime_error("--moe-bf16 expects 0 or 1"); moe_bf16=(v=="1"); }
        else if (a == "--det-w2") { auto v=next(); if(v!="0" && v!="1") throw std::runtime_error("--det-w2 expects 0 or 1"); det_w2=(v=="1"); }
        else if (a == "--dp-prefill") { dp_prefill=next(); if(dp_prefill!="auto" && dp_prefill!="0" && dp_prefill!="1") throw std::runtime_error("--dp-prefill expects auto, 0 or 1"); }
        else if (a == "--dspark") { use_dspark = (std::stoi(next()) != 0); spec_mode = use_dspark ? i2m::SpecMode::DSpark : i2m::SpecMode::None; }
        else if (a == "--speculative") {
            auto v=next();
            if(v=="none") spec_mode=i2m::SpecMode::None;
            else if(v=="dspark") spec_mode=i2m::SpecMode::DSpark;
            else if(v=="dfly2") spec_mode=i2m::SpecMode::DFly2;
            else if(v=="dflash2") spec_mode=i2m::SpecMode::DFlash2;
            else { std::cerr << "--speculative expects none, dspark, or dfly2\n"; return 2; }
            use_dspark=spec_mode==i2m::SpecMode::DSpark;
        }
        else if (a == "--draft-model-dir") draft_model_dir=next();
        else if (a == "--gamma") dfly2_gamma=std::clamp(std::stoi(next()),1,7);
        else if (a == "--dump-out") dump_out = next();
        else if (a == "--also-long0") also_long0_check = true;
        else if (a == "--profile") profile = true;
        else {
            std::cerr << "Unknown arg: " << a << "\n";
            return 2;
        }
    }

    if (spec_mode == i2m::SpecMode::DFly2 || spec_mode == i2m::SpecMode::DFlash2) {
        if(draft_model_dir.empty()) { std::cerr << "linear speculative mode requires --draft-model-dir\n"; return 2; }
        if(mode!="single" && mode!="tp2") { std::cerr << "DFly2 requires --mode single or tp2\n"; return 2; }
    }
    if (gpu_chunk < 1 || gpu_chunk > 16) { std::cerr << "Invalid gpu chunk\n"; return 2; }
    if ((ar_blocks != 16 && ar_blocks != 24 && ar_blocks != 32) || (short_splits != 0 && short_splits != 3 && short_splits != 4) || tail_max_a < 0) { std::cerr << "Invalid short splits or tail threshold\n"; return 2; }
    if (dp_prefill == "1" && mode != "tp2") throw std::runtime_error("--dp-prefill requires --mode tp2");
    if ((tree_size != 1 && (tree_size < 2 || tree_size > 16)) || tail_tree_size < 2 || tail_tree_size > 16 || !std::isfinite(tree_tau) || tree_tau <= 0 || !std::isfinite(tree_urgency) || (tree_urgency < 0 && tree_urgency != -1)) { std::cerr << "Invalid tree size or temperature\n"; return 2; }

    if (top_l != 0 && top_l != 64 && top_l != 128 && top_l != 256) { std::cerr << "Invalid top-l (expected 0, 64, 128, or 256)\n"; return 2; }

    auto suite = i2m::load_bench_prompts(prompts_path);
    auto active_prompts = (suite_name == "long") ? suite.long_ctx : suite.short_ctx;
    if (num_prompts < static_cast<int>(active_prompts.size())) {
        active_prompts.resize(num_prompts);
    }

    if (mode == "het4" && (het_split <= 0 || het_split >= static_cast<int>(active_prompts.size()) ||
        (pair2_tree_size != 0 && (pair2_tree_size < 1 || pair2_tree_size > 16)) ||
        dev0 == dev1 || dev0 == dev2 || dev0 == dev3 || dev1 == dev2 || dev1 == dev3 || dev2 == dev3)) {
        std::cerr << "Invalid het4 split, tree size, or duplicate device\n"; return 2;
    }
    if (!pair2_tree_size) pair2_tree_size = active_prompts.size() - het_split <= 4 ? 16 : 8;

    int max_seq_len = (suite_name == "long" || also_long0_check) ? 6144 : 2048;
    int max_tok = (suite_name == "long" || also_long0_check) ? 4608 : 2048;
    int total_prompt_tokens = 0;
    for (const auto& prompt : active_prompts) total_prompt_tokens += static_cast<int>(prompt.token_ids.size());
    int max_b = (mode == "dp2") ? std::max(1, num_prompts / 2) : num_prompts;

    double t_load0 = i2m::now_ms();
    i2m::DualGpuComm comm, comm23;
    comm.ar_blocks = comm23.ar_blocks = ar_blocks;
    i2m::Inkling2Worker w0, w1, w2, w3, dp0, dp1;
    for (auto* w : {&w0, &w1, &w2, &w3, &dp0, &dp1}) {
        w->spec_mode=spec_mode; w->draft_model_dir=draft_model_dir; w->dfly2_gamma=dfly2_gamma;
    }
    w0.markov_top_l = w1.markov_top_l = w2.markov_top_l = w3.markov_top_l = top_l;
    w0.short_splits = w1.short_splits = w2.short_splits = w3.short_splits = short_splits;
    w0.tail_max_a = w1.tail_max_a = w2.tail_max_a = w3.tail_max_a = tail_max_a;
    w0.sconv_vec4 = w1.sconv_vec4 = w2.sconv_vec4 = w3.sconv_vec4 = sconv_vec4;
    w0.moe_bf16 = w1.moe_bf16 = w2.moe_bf16 = w3.moe_bf16 = moe_bf16;
    w0.det_w2 = w1.det_w2 = w2.det_w2 = w3.det_w2 = det_w2;
    w0.precomp_bank = w1.precomp_bank = w2.precomp_bank = w3.precomp_bank = precomp_bank;
    w0.fuse_wo_sconv = w1.fuse_wo_sconv = w2.fuse_wo_sconv = w3.fuse_wo_sconv = fuse_wo_sconv;

    for (auto* w : {&w0, &w1, &w2, &w3, &dp0, &dp1}) { w->gpu_loop=gpu_loop; w->gpu_chunk=gpu_chunk; }
    if (mode == "single") {
        w0.init(model_dir, dev0, 1, 0, nullptr, max_b, max_seq_len, max_tok);
    } else if (mode == "dp2") {
        std::thread t1([&]() { w1.init(model_dir, dev1, 1, 0, nullptr, max_b, max_seq_len, max_tok); });
        w0.init(model_dir, dev0, 1, 0, nullptr, max_b, max_seq_len, max_tok);
        t1.join();
    } else if (mode == "tp2") {
        comm.init(dev0, dev1, static_cast<size_t>(max_tok) * 2304 * sizeof(__nv_bfloat16));
        std::fprintf(stderr, "TP=2 DualGpuComm initialized (p2p=%d) on devices %d,%d\n",
                     comm.p2p_enabled ? 1 : 0, dev0, dev1);
        std::thread t1([&]() { w1.init(model_dir, dev1, 2, 1, &comm, max_b, max_seq_len, max_tok); });
        w0.init(model_dir, dev0, 2, 0, &comm, max_b, max_seq_len, max_tok);
        t1.join();
        bool enough_memory = true;
        if (dp_prefill != "0" && (dp_prefill == "1" || (active_prompts.size() >= 2 && total_prompt_tokens > max_tok))) {
            for (int dev : {dev0, dev1}) {
                size_t free_bytes = 0, total_bytes = 0;
                CUDA_CHECK(cudaSetDevice(dev));
                CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
                enough_memory &= free_bytes >= 28ull * 1000 * 1000 * 1000;
            }
            if (dp_prefill == "1" && (!comm.p2p_enabled || !enough_memory))
                throw std::runtime_error("--dp-prefill requires bidirectional P2P and 28 GB free per GPU");
            want_dp_prefill = comm.p2p_enabled && enough_memory;
        }
        if (dp_prefill == "auto" && !want_dp_prefill)
            std::fprintf(stderr, "DP prefill auto: using TP2 prefill\n");
        if (want_dp_prefill) {
            dp0.markov_top_l = dp1.markov_top_l = top_l;
            dp0.moe_bf16 = dp1.moe_bf16 = moe_bf16;
            dp0.sconv_vec4 = dp1.sconv_vec4 = sconv_vec4;
            dp0.short_splits = dp1.short_splits = short_splits;
            dp0.tail_max_a = dp1.tail_max_a = tail_max_a;
            dp0.det_w2 = dp1.det_w2 = det_w2;
            dp0.precomp_bank = dp1.precomp_bank = precomp_bank;
            dp0.fuse_wo_sconv = dp1.fuse_wo_sconv = fuse_wo_sconv;
            std::thread tdp([&]() { dp1.init(model_dir, dev1, 1, 0, nullptr, 1, max_seq_len, max_tok); });
            dp0.init(model_dir, dev0, 1, 0, nullptr, 1, max_seq_len, max_tok);
            tdp.join();
        }
    } else if (mode == "het4") {
        const int b2 = static_cast<int>(active_prompts.size()) - het_split;
        const int tok2 = suite_name == "long" ? 4608 : 2048;
        const int seq2 = suite_name == "long" ? 6144 : 2048;
        comm.init(dev0, dev1, static_cast<size_t>(max_tok) * 2304 * sizeof(__nv_bfloat16));
        comm23.init(dev2, dev3, static_cast<size_t>(tok2) * 2304 * sizeof(__nv_bfloat16));
        std::fprintf(stderr, "het4 comm: pair1 p2p=%d pair2 p2p=%d\n", comm.p2p_enabled, comm23.p2p_enabled);
        std::thread t1([&]() { w1.init(model_dir, dev1, 2, 1, &comm, het_split, max_seq_len, max_tok); });
        std::thread t2([&]() { w2.init(model_dir, dev2, 2, 0, &comm23, b2, seq2, tok2); });
        std::thread t3([&]() { w3.init(model_dir, dev3, 2, 1, &comm23, b2, seq2, tok2); });
        w0.init(model_dir, dev0, 2, 0, &comm, het_split, max_seq_len, max_tok);
        t1.join(); t2.join(); t3.join();
    } else {
        std::cerr << "Invalid mode: " << mode << "\n";
        return 2;
    }
    double load_s = (i2m::now_ms() - t_load0) / 1000.0;
    std::fprintf(stderr, "Loaded Inkling-2-Mini (mode=%s dspark=%d spec=%s) in %.2fs\n",
                 mode.c_str(), use_dspark ? 1 : 0,
                 spec_mode==i2m::SpecMode::DFly2 ? "dfly2" : spec_mode==i2m::SpecMode::DFlash2 ? "dflash2" : spec_mode==i2m::SpecMode::DSpark ? "dspark" : "none", load_s);

    auto run_once = [&](const std::vector<i2m::BenchPrompt>& ps, int ntok) -> i2m::GenMetrics {
        if (mode == "single") return w0.generate_batch(ps, ntok, use_dspark, tree_size, tail_tree_size, tree_tau, tree_urgency);
        if (mode == "dp2") return i2m::generate_batch_dp2(w0, w1, ps, ntok, use_dspark, tree_size, tail_tree_size, tree_tau, tree_urgency);
        if (mode == "het4") return i2m::generate_batch_het4(w0, w1, w2, w3, ps, het_split, ntok, use_dspark, tree_size, pair2_tree_size, tail_tree_size, tree_tau, tree_urgency);
        return i2m::generate_batch_tp2(w0, w1, ps, ntok, use_dspark, tree_size, tail_tree_size, tree_tau, tree_urgency, want_dp_prefill ? &dp0 : nullptr, want_dp_prefill ? &dp1 : nullptr);
    };

    for (int w = 0; w < warmup; ++w) {
        (void)run_once(active_prompts, std::min(max_tokens, 32));
    }

    if (profile) {
        w0.prof.enabled = true;
        w0.prof.reset();
    }

    std::vector<double> decode_tps_list, e2e_tps_list, ttft_list, accept_list;
    i2m::GenMetrics last_gm;
    for (int it = 0; it < iters; ++it) {
        if (profile && it == iters - 1) w0.prof.reset();
        last_gm = run_once(active_prompts, max_tokens);
        double decode_toks = static_cast<double>(active_prompts.size()) * (max_tokens - 1);
        double e2e_toks = static_cast<double>(active_prompts.size()) * max_tokens;
        double d_tps = decode_toks / (last_gm.decode_ms / 1000.0);
        double e_tps = e2e_toks / (last_gm.total_ms / 1000.0);
        decode_tps_list.push_back(d_tps);
        e2e_tps_list.push_back(e_tps);
        ttft_list.push_back(last_gm.prefill_ms);
        accept_list.push_back(last_gm.mean_accept_len);
        std::fprintf(stderr,
                     "iter %d: e2e=%.1f tok/s | decode=%.1f tok/s (%.1f/stream) | ttft=%.1f ms | decode_ms=%.1f ms | accept=%.2f | decode_steps=%d | useful_tokens_per_call=%.6f\n",
                     it, e_tps, d_tps, d_tps / active_prompts.size(), last_gm.prefill_ms, last_gm.decode_ms, last_gm.mean_accept_len,
                     last_gm.decode_steps, last_gm.decode_steps ? decode_toks / last_gm.decode_steps : 0.0);
    }

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    double med_decode = median(decode_tps_list);
    double med_e2e = median(e2e_tps_list);
    double med_ttft = median(ttft_list);
    double med_acc = median(accept_list);

    std::printf("METRIC decode_agg_tok_s=%.3f\n", med_decode);
    std::printf("METRIC e2e_agg_tok_s=%.3f\n", med_e2e);
    std::printf("METRIC per_stream_tok_s=%.3f\n", med_decode / active_prompts.size());
    std::printf("METRIC ttft_ms=%.3f\n", med_ttft);
    std::printf("METRIC mean_accept_len=%.3f\n", med_acc);
    std::printf("METRIC load_s=%.3f\n", load_s);

    if (profile) {
        const auto& P = w0.prof;
        double sum = P.attn_res_ms + P.loop_ctrl_ms + P.attn_proj_ms + P.sconv_ms +
                     P.attn_core_ms + P.moe_ms + P.allreduce_ms + P.lm_head_ms +
                     P.dspark_ctx_ms + P.dspark_draft_ms + P.dfly2_draft_ms + P.dfly2_verify_ms + P.dflash2_draft_ms;
        auto pct = [&](double v) { return sum > 0.0 ? (100.0 * v / sum) : 0.0; };
        std::fprintf(stderr,
            "PROFILE (rank0, last iter, calls=%d, sum=%.1f ms):\n"
            "  moe          : %7.1f ms (%4.1f%%)\n"
            "  attn_core    : %7.1f ms (%4.1f%%)\n"
            "  attn_proj    : %7.1f ms (%4.1f%%)\n"
            "  sconv        : %7.1f ms (%4.1f%%)\n"
            "  attn_res     : %7.1f ms (%4.1f%%)\n"
            "  loop_ctrl    : %7.1f ms (%4.1f%%)\n"
            "  allreduce    : %7.1f ms (%4.1f%%)\n"
            "  lm_head      : %7.1f ms (%4.1f%%)\n"
            "  dspark_ctx   : %7.1f ms (%4.1f%%)\n"
            "  dspark_draft : %7.1f ms (%4.1f%%)\n"
            "  dfly2_draft  : %7.1f ms (%4.1f%%)\n"
            "  dfly2_verify : %7.1f ms (%4.1f%%)\n"
            "  dflash2_draft: %7.1f ms (%4.1f%%)\n",
            P.calls, sum,
            P.moe_ms, pct(P.moe_ms),
            P.attn_core_ms, pct(P.attn_core_ms),
            P.attn_proj_ms, pct(P.attn_proj_ms),
            P.sconv_ms, pct(P.sconv_ms),
            P.attn_res_ms, pct(P.attn_res_ms),
            P.loop_ctrl_ms, pct(P.loop_ctrl_ms),
            P.allreduce_ms, pct(P.allreduce_ms),
            P.lm_head_ms, pct(P.lm_head_ms),
            P.dspark_ctx_ms, pct(P.dspark_ctx_ms),
            P.dspark_draft_ms, pct(P.dspark_draft_ms),
            P.dfly2_draft_ms, pct(P.dfly2_draft_ms),
            P.dfly2_verify_ms, pct(P.dfly2_verify_ms),
            P.dflash2_draft_ms, pct(P.dflash2_draft_ms));
    }

    if (!dump_out.empty()) {
        if (also_long0_check && suite_name == "short" && !suite.long_ctx.empty()) {
            std::vector<i2m::BenchPrompt> l0 = {suite.long_ctx[0]};
            i2m::GenMetrics lm = (mode == "dp2" || mode == "single")
                ? w0.generate_batch(l0, 64, use_dspark, tree_size, tail_tree_size, tree_tau, tree_urgency)
                : i2m::generate_batch_tp2(w0, w1, l0, 64, use_dspark, tree_size, tail_tree_size, tree_tau, tree_urgency);
            write_outputs_json(dump_out, active_prompts, last_gm, &l0, &lm);
        } else {
            write_outputs_json(dump_out, active_prompts, last_gm);
        }
    }

    w0.destroy();
    if (mode != "single") w1.destroy();
    if (mode == "het4") { w2.destroy(); w3.destroy(); comm23.destroy(); }
    if (mode == "tp2" || mode == "het4") comm.destroy();
    return 0;
}
