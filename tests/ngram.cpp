// Incremental updates must index the newly committed suffix, including tokens
// that cross the prompt boundary. Exercise both MNN selection rules.
#include "ngram.hpp"
#include <cassert>
#include <cstdio>

using namespace MNN::Transformer;

template<class Value>
static void check(int maxKey) {
    ngram_cache<Value> live;
    std::vector<int> history;
    for (const auto& chunk : std::vector<std::vector<int>>{{8}, {2, 0, 9}, {8, 2}, {0, 9, 8, 2}}) {
        history.insert(history.end(), chunk.begin(), chunk.end());
        ngram_cache_update(live, 1, maxKey, history, chunk.size());
        ngram_cache<Value> rebuilt;
        ngram_cache_update(rebuilt, 1, maxKey, history, history.size());
        assert(live == rebuilt);
    }
    std::vector<int> drafts{2};
    const std::vector<int> prefix{8};
    int matched = ngram_cache_search(live, 1, maxKey, prefix, drafts, 4, MatchStrictLevel::LOW_LEVEL);
    assert(matched == std::min(maxKey, 2));
    assert(drafts == std::vector<int>({2, 0, 9, 8})); // 0 is a real token
    drafts = {999};
    assert(ngram_cache_search(live, 1, maxKey, {}, drafts, 4, MatchStrictLevel::LOW_LEVEL) == 0);
    assert(drafts.size() == 1);
}

int main() {
    for (int maxKey : {1, 4, MNN_NGRAM_KEY_MAX}) {
        check<ngram_value>(maxKey);
        check<ngram_ordered_value>(maxKey);
    }
    std::puts("PASS ngram: short history, incremental vs rebuild, both rules, token zero");
}
