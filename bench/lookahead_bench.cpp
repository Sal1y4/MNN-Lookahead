#include <llm/llm.hpp>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif
using Clock = std::chrono::steady_clock;
using namespace MNN::Transformer;

static long long peakKiB() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        return counters.PeakWorkingSetSize / 1024;
    return -1;
#else
    struct rusage u{};
    if (getrusage(RUSAGE_SELF, &u)) return -1;
#ifdef __APPLE__
    return u.ru_maxrss / 1024;
#else
    return u.ru_maxrss;
#endif
#endif
}

struct FirstWrite : std::stringbuf {
    Clock::time_point first{};
    std::streamsize xsputn(const char* s, std::streamsize n) override {
        if (n > 0 && first == Clock::time_point{}) first = Clock::now();
        return std::stringbuf::xsputn(s, n);
    }
};

int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "lookahead_bench config.json prompts.tsv ar|fixed|adaptive|feedback draft_len threads max_tokens\n";
        return 2;
    }
    const std::string mode(argv[3]);
    int draft = std::atoi(argv[4]), threads = std::atoi(argv[5]), limit = std::atoi(argv[6]);
    if ((mode != "ar" && mode != "fixed" && mode != "adaptive" && mode != "feedback") ||
        draft < 1 || draft > 16 || threads < 1 || limit < 1) return 2;
    std::ifstream cases(argv[2]);
    std::unique_ptr<Llm, decltype(&Llm::destroy)> model(Llm::createLLM(argv[1]), Llm::destroy);
    if (!model || !cases) return 3;
    std::ostringstream cfg;
    cfg << "{\"backend_type\":\"cpu\",\"sampler_type\":\"greedy\",\"reuse_kv\":false,"
        << "\"lookup_file\":\"\",\"ngram_update\":false,\"thread_num\":" << threads
        << ",\"draft_predict_length\":" << draft
        << ",\"lookahead_trace\":true,\"lookahead_adaptive\":" << (mode == "adaptive" || mode == "feedback" ? "true" : "false")
        << ",\"lookahead_feedback\":" << (mode == "feedback" ? "true" : "false")
        << ",\"speculative_type\":\"" << (mode == "ar" ? "" : "lookahead") << "\"}";
    if (!model->set_config(cfg.str()) || !model->load()) return 4;
    std::string line;
    int rows = 0;
    while (std::getline(cases, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        auto sep = line.find('\t');
        if (sep == std::string::npos || !sep || sep+1 == line.size()) return 5;
        const auto name = line.substr(0, sep);
        if (name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos) return 5;
        std::string prompt = line.substr(sep+1);
        for (size_t pos = 0; (pos = prompt.find("\\n", pos)) != std::string::npos; ++pos)
            prompt.replace(pos, 2, "\n");
        model->reset();
        auto ids = model->tokenizer_encode(prompt);
        FirstWrite buffer;
        std::ostream stream(&buffer);
        auto start = Clock::now();
        model->response(ids, &stream, "", limit);
        auto stop = Clock::now();
        auto ctx = model->getContext();
        const bool eos = ctx->status == LlmStatus::NORMAL_FINISHED;
        const auto& generated = ctx->output_tokens;
        if (generated.empty() || (!eos && ctx->status != LlmStatus::MAX_TOKENS_FINISHED)) return 6;
        // Validate the public contract outside the timed interval. A terminal ID
        // is visible in history, but contributes neither text nor an input KV row.
        std::string decoded;
        for (size_t i = 0; i < generated.size() - (eos ? 1 : 0); ++i)
            decoded += model->tokenizer_decode(generated[i]);
        auto history = ids;
        history.insert(history.end(), generated.begin(), generated.end());
        const bool consistent = ctx->generate_str == decoded && buffer.str() == decoded &&
            ctx->history_tokens == history && ctx->gen_seq_len == static_cast<int>(generated.size()) &&
            ctx->all_seq_len == static_cast<int>(history.size()) - (eos ? 1 : 0) &&
            (eos || ctx->gen_seq_len == limit);
        auto us = [start](Clock::time_point t) { return std::chrono::duration_cast<std::chrono::microseconds>(t-start).count(); };
        std::cout << "\nRESULT {\"case\":\"" << name << "\",\"mode\":\"" << mode
                  << "\",\"threads\":" << threads << ",\"draft\":" << draft
                  << ",\"limit\":" << limit << ",\"prompt_tokens\":" << ids.size()
                  << ",\"eos\":" << (eos ? "true" : "false")
                  << ",\"consistent\":" << (consistent ? "true" : "false")
                  << ",\"wall_us\":" << us(stop) << ",\"decode_us\":" << ctx->decode_us
                  << ",\"ttft_us\":" << (buffer.first == Clock::time_point{} ? -1 : us(buffer.first))
                  << ",\"peak_kib\":" << peakKiB() << ",\"ids\":[";
        for (size_t i = 0; i < ctx->output_tokens.size(); ++i)
            std::cout << (i ? "," : "") << ctx->output_tokens[i];
        std::cout << "]}" << std::endl;
        if (!consistent) return 8;
        ++rows;
    }
    return rows ? 0 : 7;
}
