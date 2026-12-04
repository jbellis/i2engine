#pragma once

#include <string>
#include <array>
#include <stdexcept>
#include <vector>

namespace i2m {
struct JssaConfig {
    std::string basis;
    std::array<int, 8> budgets{2048,2048,2048,2048,2048,2048,2048,2048};
    int min_far = 8192;
    bool explicit_budgets = false;
    static int integer(const std::string& s) {
        size_t n = 0; int v = std::stoi(s, &n);
        if (n != s.size()) throw std::runtime_error("invalid JSSA integer: " + s);
        return v;
    }
    static int budget(const std::string& s) {
        int v = integer(s);
        if (v < 0 || v % 16) throw std::runtime_error("JSSA budgets must be non-negative multiples of 16");
        return v;
    }
    bool parse(const std::string& arg, const std::string& value) {
        if (arg == "--jssa-basis") basis = value;
        else if (arg == "--jssa-budget") { int v = budget(value); if (!explicit_budgets) budgets.fill(v); }
        else if (arg == "--jssa-budgets") {
            size_t start = 0;
            for (int i=0; i<8; ++i) {
                size_t end = value.find(',', start);
                if ((i < 7 && end == std::string::npos) || (i == 7 && end != std::string::npos)) throw std::runtime_error("expected eight JSSA budgets");
                budgets[i] = budget(value.substr(start, end-start)); start = end + 1;
            }
            explicit_budgets = true;
        } else if (arg == "--jssa-min-far") { min_far = integer(value); if (min_far < 0) throw std::runtime_error("invalid JSSA min far"); }
        else return false;
        return true;
    }
    bool enabled() const { for (int v : budgets) if (v > 0 && !basis.empty()) return true; return false; }
};
struct ServerConfig {
    JssaConfig jssa;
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
    int tree_size = 5;
    float tree_tau = 1.0f;
};

// Parses only the serving command line; throws on malformed input.
ServerConfig parse_server_args(int argc, char** argv);
int run_server(const ServerConfig& config);
}
