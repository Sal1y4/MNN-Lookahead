// Opt-in regression probe for the pinned Qwen3-0.6B "code" continuation.
// Run via tests/context.py to verify stream, history, EOS, padding, and resume invariants.
#include <llm/llm.hpp>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace MNN::Transformer;

int main(int argc, char** argv) {
    const std::string test = argc == 4 ? argv[3] : "";
    if (test != "text" && test != "chunk" && test != "resume" && test != "first" && test != "middle") {
        std::cerr << "usage: context config.json prompts.tsv text|chunk|resume|first|middle\n";
        return 1;
    }
    std::ifstream cases(argv[2]);
    std::string line, prompt;
    while (std::getline(cases, line)) {
        if (line.compare(0, 5, "code\t") != 0) continue;
        if (line.back() == '\r') line.pop_back();
        prompt = line.substr(5);
        for (size_t i = 0; (i = prompt.find("\\n", i)) != std::string::npos; ++i)
            prompt.replace(i, 2, "\n");
        break;
    }
    if (prompt.empty()) {
        std::cerr << "missing code fixture\n";
        return 1;
    }

    const bool chunk = test == "chunk";
    const bool resume = test == "resume";
    const int stopId = resume ? 262 : (test == "first" ? 284 : (test == "middle" ? 15 : -1));
    const bool eos = stopId >= 0;
    const int limit = chunk ? 1 : (eos ? 4 : 24);
    const int body = test == "first" ? 0 : (test == "middle" ? 2 : limit);
    std::vector<int> reference;
    bool failed = false;
    for (const std::string mode : {"ar", "fixed", "adaptive", "feedback"}) {
        std::unique_ptr<Llm, decltype(&Llm::destroy)> llm(Llm::createLLM(argv[1]), Llm::destroy);
        std::ostringstream cfg;
        cfg << R"({"backend_type":"cpu","thread_num":4,"sampler_type":"greedy","reuse_kv":false,)"
            << R"("draft_predict_length":3,"ngram_update":false,"lookup_file":"","lookahead_trace":true,)"
            << (test == "middle" ? R"("ngram_match_maxlen":9,)" : "")
            << (test == "first" ? R"("ngram_match_maxlen":0,)" : "")
            << (chunk ? R"("chunk_limits":[1,4,64],)" : "")
            << R"("lookahead_adaptive":)" << (mode == "adaptive" || mode == "feedback" ? "true" : "false")
            << R"(,"lookahead_feedback":)" << (mode == "feedback" ? "true" : "false")
            << R"(,"speculative_type":")" << (mode == "ar" ? "" : "lookahead") << "\"}";
        if (!llm || !llm->set_config(cfg.str()) || !llm->load()) return 1;
        const auto input = llm->tokenizer_encode(prompt);
        std::ostringstream stream;
        llm->response(input, &stream, "<END>", limit);
        const auto* ctx = llm->getContext();
        const bool atLimit = ctx->status == LlmStatus::MAX_TOKENS_FINISHED &&
                             ctx->output_tokens.size() == static_cast<size_t>(limit);
        if (resume && atLimit) llm->generate(1);
        if (eos) llm->generate(1); // stopping twice must not duplicate the marker
        const auto ids = ctx->output_tokens;
        if (mode == "ar") reference = ids;
        std::string decoded;
        for (int id : ids) {
            if (id != stopId) decoded += llm->tokenizer_decode(id);
        }
        auto history = input;
        history.insert(history.end(), ids.begin(), ids.end());
        // EOS has no KV row. A mid-block stop leaves two uncommitted rows
        // until the next forward consumes KVMeta::remove.
        const size_t kv = input.size() + body;
        const size_t pending = test == "middle" && mode != "ar" ? 2 : 0;
        const bool stopOK = eos ? (ctx->status == LlmStatus::NORMAL_FINISHED &&
            ids.size() == static_cast<size_t>(body + 1) && ids.back() == stopId) : atLimit;
        bool ok = (!resume || atLimit) && stopOK && ids == reference &&
            ctx->gen_seq_len == static_cast<int>(ids.size()) && ctx->history_tokens == history &&
            ctx->all_seq_len == static_cast<int>(kv) && llm->getCurrentHistory() == kv + pending &&
            stream.str() == decoded + (eos ? "<END>" : "") && ctx->generate_str == decoded;
        std::cout << (ok ? "PASS " : "FAIL ") << mode << " tokens=" << ids.size()
                  << " first=" << (ids.empty() ? -1 : ids.front()) << " exact=" << (ids == reference)
                  << " bytes(decoded,stream,context)=" << decoded.size() << "," << stream.str().size()
                  << "," << ctx->generate_str.size() << " gen=" << ctx->gen_seq_len
                  << " all=" << ctx->all_seq_len << " kv=" << llm->getCurrentHistory()
                  << " status=" << static_cast<int>(ctx->status) << std::endl;
        failed |= !ok;
        if (test == "text" || resume || test == "middle") {
            // Reuse the same model after a reset. Also compare 4+1 to a
            // single call of 5 and check the API when there is no output stream.
            llm->reset();
            llm->response(input, nullptr, "", resume ? 5 : limit);
            const bool silent = ctx->output_tokens == ids && ctx->generate_str == decoded &&
                ctx->history_tokens == history && ctx->all_seq_len == static_cast<int>(kv) &&
                ctx->gen_seq_len == static_cast<int>(ids.size());
            std::cout << (silent ? "PASS " : "FAIL ") << mode << " no-stream" << std::endl;
            failed |= !silent;
        }
        if (test == "text") {
            llm->reset();
            llm->response(input, nullptr, "", 0);
            for (int i = 0; i < limit; ++i) llm->generate(1);
            const bool incremental = ctx->output_tokens == ids && ctx->generate_str == decoded &&
                ctx->history_tokens == history && llm->getCurrentHistory() == kv;
            std::cout << (incremental ? "PASS " : "FAIL ") << mode << " single-step" << std::endl;
            failed |= !incremental;
        }
    }
    return failed ? 2 : 0;
}
