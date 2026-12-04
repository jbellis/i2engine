#pragma once

#include <string>
#include <vector>

namespace i2m {
struct ServerConfig {
    std::string socket;
    std::string model = "/home/jonathan/.cache/i2m-simple/models/Inkling-2-Mini";
    int tp = 2;
    std::vector<int> devices{1, 3};
    int max_batch = 24;
    int max_context = 131072;
    int prefill_chunk = 2048;
    float gpu_mem_util = 0.88f;
    float gpu_reserve_gb = -1.0f;
    float cpu_kv_gb = 24.0f;
    int cpu_tail_slots = 128;
    std::string disk_kv_dir;
    float disk_kv_gb = 0.0f;
    int disk_tail_slots = 0;
    std::string speculative = "dfly2";
    std::string draft_model_dir;
    int gamma = 7;
    int tree_size = 5;
    float tree_tau = 1.0f;
};

std::string resolve_dfly2_model_dir(const std::string& model_dir);

// Parses only the serving command line; throws on malformed input.
ServerConfig parse_server_args(int argc, char** argv);
int run_server(const ServerConfig& config);
}
