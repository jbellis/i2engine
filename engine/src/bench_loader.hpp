#pragma once

#include "json_minimal.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace i2m {

struct BenchPrompt {
    std::string id;
    std::vector<int32_t> token_ids;
};

struct BenchSuite {
    std::string model_path;
    int32_t eos_token_id = 200006;
    std::vector<BenchPrompt> short_ctx;
    std::vector<BenchPrompt> long_ctx;
};

inline BenchSuite load_bench_prompts(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Failed to open prompts file: " + path);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    JsonValue root = parse_json(ss.str());

    BenchSuite suite;
    suite.model_path = root.at("model").as_string();
    suite.eos_token_id = static_cast<int32_t>(root.at("eos_token_id").as_int());

    auto parse_list = [](const JsonArray& arr) {
        std::vector<BenchPrompt> out;
        out.reserve(arr.size());
        for (const auto& item : arr) {
            BenchPrompt p;
            p.id = item.at("id").as_string();
            for (const auto& tid : item.at("token_ids").as_array()) {
                p.token_ids.push_back(static_cast<int32_t>(tid.as_int()));
            }
            out.push_back(std::move(p));
        }
        return out;
    };

    suite.short_ctx = parse_list(root.at("short_ctx").as_array());
    suite.long_ctx = parse_list(root.at("long_ctx").as_array());
    return suite;
}

} // namespace i2m
