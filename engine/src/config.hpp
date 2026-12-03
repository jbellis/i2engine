#pragma once

#include "json_minimal.hpp"

#include <array>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace i2m {

struct ModelConfig {
    // Text config
    int hidden_size = 2304;
    int num_hidden_layers = 24;
    int vocab_size = 201024;
    int unpadded_vocab_size = 200058;
    int eos_token_id = 200006;

    int num_attention_heads = 24;
    int num_key_value_heads = 8;
    int head_dim = 128;
    int d_rel = 16;
    int rel_extent = 1024;
    int sliding_window_size = 1024;
    int sconv_kernel_size = 4;

    float rms_norm_eps = 1e-6f;
    float qk_l2_clip_threshold = 22.627416997969522f;
    float rel_l2_clip_threshold = 8.0f;
    float log_scaling_n_floor = 8192.0f;
    float log_scaling_alpha = 0.1f;
    float final_logit_softcapping = 30.0f;

    int n_layers_per_attn_res_block = 6;
    bool attn_res_normalize_values = true;

    // MoE
    int n_routed_experts = 128;
    int num_experts_per_tok = 8;
    int intermediate_size = 1152;
    float mlp_gate_softcap = 4.0f;
    float mlp_up_softcap = 25.0f;
    float route_scale = 8.0f;

    // Loop
    int core_start = 6;
    int core_end = 18;
    int num_passes = 3;
    int gate_rank = 64;

    // Layer types
    std::array<bool, 24> is_local_layer{};
    std::array<bool, 24> is_nvfp4_layer{};

    // MTP / DSpark
    int mtp_hidden_size = 2304;
    int mtp_num_layers = 3;
    int mtp_num_attention_heads = 24;
    int mtp_num_key_value_heads = 8;
    int mtp_head_dim = 128;
    int mtp_intermediate_size = 9216;
    float mtp_rope_theta = 1000000.0f;
    int mtp_sliding_window_size = 1024;
    int mtp_block_size = 8;
    int mtp_markov_rank = 256;
    std::array<bool, 3> mtp_is_local_layer{true, false, true};
    std::vector<int> mtp_target_layer_ids{5, 23, 41, 48};

    int total_visits() const {
        return core_start + (core_end - core_start) * num_passes + (num_hidden_layers - core_end);
    }

    static ModelConfig load(const std::string& model_dir) {
        std::ifstream ifs(model_dir + "/config.json");
        if (!ifs) throw std::runtime_error("Failed to open config.json in " + model_dir);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        JsonValue root = parse_json(ss.str());
        const JsonValue& tc = root.at("text_config");

        ModelConfig cfg;
        cfg.eos_token_id = static_cast<int>(root.at("eos_token_id").as_int());
        cfg.hidden_size = static_cast<int>(tc.at("hidden_size").as_int());
        cfg.num_hidden_layers = static_cast<int>(tc.at("num_hidden_layers").as_int());
        cfg.vocab_size = static_cast<int>(tc.at("vocab_size").as_int());
        cfg.unpadded_vocab_size = static_cast<int>(tc.at("unpadded_vocab_size").as_int());
        cfg.num_attention_heads = static_cast<int>(tc.at("num_attention_heads").as_int());
        cfg.num_key_value_heads = static_cast<int>(tc.at("num_key_value_heads").as_int());
        cfg.head_dim = static_cast<int>(tc.at("head_dim").as_int());
        cfg.d_rel = static_cast<int>(tc.at("d_rel").as_int());
        cfg.rel_extent = static_cast<int>(tc.at("rel_extent").as_int());
        cfg.sliding_window_size = static_cast<int>(tc.at("sliding_window_size").as_int());
        cfg.sconv_kernel_size = static_cast<int>(tc.at("sconv_kernel_size").as_int());
        cfg.rms_norm_eps = static_cast<float>(tc.at("rms_norm_eps").as_double());
        cfg.qk_l2_clip_threshold = static_cast<float>(tc.at("qk_l2_clip_threshold").as_double());
        cfg.rel_l2_clip_threshold = static_cast<float>(tc.at("rel_l2_clip_threshold").as_double());
        cfg.log_scaling_n_floor = static_cast<float>(tc.at("log_scaling_n_floor").as_double());
        cfg.log_scaling_alpha = static_cast<float>(tc.at("log_scaling_alpha").as_double());
        cfg.final_logit_softcapping = static_cast<float>(tc.at("final_logit_softcapping").as_double());
        cfg.n_layers_per_attn_res_block = static_cast<int>(tc.at("n_layers_per_attn_res_block").as_int());
        cfg.attn_res_normalize_values = tc.at("attn_res_normalize_values").as_bool();

        cfg.n_routed_experts = static_cast<int>(tc.at("n_routed_experts").as_int());
        cfg.num_experts_per_tok = static_cast<int>(tc.at("num_experts_per_tok").as_int());
        cfg.intermediate_size = static_cast<int>(tc.at("intermediate_size").as_int());
        cfg.mlp_gate_softcap = static_cast<float>(tc.at("mlp_gate_softcap").as_double());
        cfg.mlp_up_softcap = static_cast<float>(tc.at("mlp_up_softcap").as_double());
        cfg.route_scale = static_cast<float>(tc.at("route_scale").as_double());

        const JsonValue& lc = tc.at("loop_config");
        cfg.core_start = static_cast<int>(lc.at("core_start").as_int());
        cfg.core_end = static_cast<int>(lc.at("core_end").as_int());
        cfg.num_passes = static_cast<int>(lc.at("num_passes").as_int());
        cfg.gate_rank = static_cast<int>(lc.at("gate_rank").as_int());

        cfg.is_local_layer.fill(false);
        for (const auto& lid : tc.at("local_layer_ids").as_array()) {
            int i = static_cast<int>(lid.as_int());
            if (i >= 0 && i < 24) cfg.is_local_layer[i] = true;
        }
        for (int i = 0; i < 24; ++i) {
            cfg.is_nvfp4_layer[i] = (i < 20);
        }

        if (root.contains("mtp_config")) {
            const JsonValue& mc = root.at("mtp_config");
            cfg.mtp_hidden_size = static_cast<int>(mc.at("hidden_size").as_int());
            cfg.mtp_num_layers = static_cast<int>(mc.at("num_hidden_layers").as_int());
            cfg.mtp_num_attention_heads = static_cast<int>(mc.at("num_attention_heads").as_int());
            cfg.mtp_num_key_value_heads = static_cast<int>(mc.at("num_key_value_heads").as_int());
            cfg.mtp_head_dim = static_cast<int>(mc.at("head_dim").as_int());
            cfg.mtp_intermediate_size = static_cast<int>(mc.at("intermediate_size").as_int());
            cfg.mtp_rope_theta = static_cast<float>(mc.at("rope_theta").as_double());
            cfg.mtp_sliding_window_size = static_cast<int>(mc.at("sliding_window_size").as_int());
            cfg.mtp_block_size = static_cast<int>(mc.at("block_size").as_int());
            cfg.mtp_markov_rank = static_cast<int>(mc.at("markov_rank").as_int());
            cfg.mtp_is_local_layer.fill(false);
            for (const auto& lid : mc.at("local_layer_ids").as_array()) {
                int i = static_cast<int>(lid.as_int());
                if (i >= 0 && i < 3) cfg.mtp_is_local_layer[i] = true;
            }
            cfg.mtp_target_layer_ids.clear();
            for (const auto& tid : mc.at("target_layer_ids").as_array()) {
                cfg.mtp_target_layer_ids.push_back(static_cast<int>(tid.as_int()));
            }
        }
        return cfg;
    }
};

} // namespace i2m
