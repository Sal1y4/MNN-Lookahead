// A forced-prefix diagnostic. This uses forward() and eraseHistory() directly
// so that candidate selection and sampling cannot change the replayed prefix.
#include <llm/llm.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>
using namespace MNN::Transformer;

using Row = std::vector<float>;
static Row row(MNN::Express::VARP logits, int i, int rows) {
    if (!logits.get() || !logits->getInfo() || logits->getInfo()->dim.empty()) std::exit(3);
    int n = logits->getInfo()->dim.back();
    const auto ptr = logits->readMap<float>();
    if (!ptr || n < 2 || logits->getInfo()->size != rows * n) std::exit(3);
    return Row(ptr + i * n, ptr + (i + 1) * n);
}

static void report(const char* path, const char* position, const Row& scores, const Row& reference) {
    if (reference.size() != scores.size()) std::exit(4);
    int best = -1, second = -1;
    float delta = 0;
    for (int i = 0; i < static_cast<int>(scores.size()); ++i) {
        if (!std::isfinite(scores[i])) std::exit(4);
        delta = std::max(delta, std::abs(scores[i] - reference[i]));
        if (best < 0 || scores[i] > scores[best]) {
            second = best;
            best = i;
        } else if (second < 0 || scores[i] > scores[second]) {
            second = i;
        }
    }
    std::printf("%s %s top1=%d top2=%d gap=%.8f max_abs_vs_serial=%.8f\n",
                path, position, best, second, scores[best] - scores[second], delta);
}

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    std::unique_ptr<Llm, decltype(&Llm::destroy)> llm(Llm::createLLM(argv[1]), Llm::destroy);
    if (!llm || !llm->set_config(R"({"backend_type":"cpu","thread_num":4,"sampler_type":"greedy","reuse_kv":false,"speculative_type":"lookahead","draft_predict_length":3})") ||
        !llm->load()) return 2;
    auto prompt = llm->tokenizer_encode("Write a short email to the engineering team about the next release.\nSubject:");
    // First 23 output IDs of the WSL block AR warmup. Use the same inputs
    // even under normal precision. The probe compares logits, not model quality.
    const std::vector<int> ids = {9295,17381,5549,271,13048,7909,3554,40,3900,419,374,
                                 264,1661,6638,311,2647,498,389,279,1790,4879,13,358};
    auto match = std::search(prompt.begin(), prompt.end(), ids.begin()+18, ids.begin()+21);
    if (match == prompt.end() || prompt.end()-match < 5) return 2;
    Row firstRef, lastRef;
    for (const std::string path : {"serial","full","pair","rollback","zero_tail"}) {
        llm->reset();
        llm->response(prompt, nullptr, "", 1);
        if (llm->getContext()->output_tokens != std::vector<int>{ids[0]}) return 3;
        for (int i = 1; i < 19; ++i)
            if (!llm->forward(std::vector<int>{ids[i]}).get()) return 3;
        Row first, last;
        if (path == "serial") {
            for (int i = 19; i < 23; ++i) {
                last = row(llm->forward(std::vector<int>{ids[i]}), 0, 1);
                if (i == 19) first = last;
            }
            firstRef = first;
            lastRef = last;
        } else {
            std::vector<int> block(ids.begin()+19, ids.end());
            if (path == "pair") {
                // Same two useful rows as rollback, no extra tail and no erase.
                block.resize(2);
            } else if (path != "full") {
                block[2] = path == "rollback" ? match[3] : 0;
                block[3] = path == "rollback" ? match[4] : 0;
            }
            auto logits = llm->forward(block);
            first = row(logits, 0, block.size());
            if (path == "full") {
                last = row(logits, 3, 4);
            } else {
                if (path != "pair") llm->eraseHistory(prompt.size() + 21, 0);
                for (int i = 21; i < 23; ++i)
                    last = row(llm->forward(std::vector<int>{ids[i]}), 0, 1);
            }
        }
        if (llm->getCurrentHistory() != prompt.size()+ids.size() ||
            llm->getContext()->all_seq_len != static_cast<int>(prompt.size()+ids.size())) return 5;
        report(path.c_str(), "predict[20]", first, firstRef);
        report(path.c_str(), "predict[23]", last, lastRef);
    }
}
