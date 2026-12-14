#ifndef MNN_LOOKAHEAD_GATE_HPP
#define MNN_LOOKAHEAD_GATE_HPP

#include <cstdint>
namespace MNN {
namespace Transformer {

// Keep two-token matches separate from longer, more selective suffixes.
class LookaheadGate {
    struct Bucket {
        int samples = 0;
        int emitted = 0;
        int skip = 0;
        int64_t cost = 0;
    };
    Bucket mStats[2];
    // Bounded, request-local predictor. Tags make collisions cold misses.
    struct Prediction {
        int token = -1;
        bool hit = false;
    };
    Prediction mRecent[64];
    int64_t mSingleUs = 0;
public:
    void recordFirst(int proposed, int actual) {
        if (proposed < 0 || actual < 0) return;
        auto& p = mRecent[proposed % 64];
        p.token = proposed;
        p.hit = proposed == actual;
    }
    bool allow(int matched, int candidates, int first = -1) {
        // A skipped block still gives us the true next token from single-step decode.
        if (matched == 1 && first >= 0 && candidates > 0) {
            const auto& p = mRecent[first % 64];
            return p.token == first && p.hit;
        }
        // A unigram (often whitespace or punctuation) is too weak to pay for a full block.
        if (matched < 2 || candidates < 1) return false;
        auto& b = mStats[matched > 2];
        if (b.skip == 0) return true;
        --b.skip;
        return false;
    }

    void observe(int matched, bool speculative, int emitted, int64_t us) {
        if (us <= 0 || emitted <= 0) return;
        if (!speculative) {
            mSingleUs = mSingleUs ? (mSingleUs * 3 + us) / 4 : us;
            return;
        }
        if (matched < 2) return; // feedback probes do not train the bigram bucket
        auto& b = mStats[matched > 2];
        b.cost += us;
        b.emitted += emitted;
        if (++b.samples < 2) return;
        // Two complete misses are stronger evidence than a noisy wall-clock sample.
        bool losing = b.emitted == b.samples && (!mSingleUs || b.cost > mSingleUs * b.emitted);
        b = Bucket{};
        b.skip = losing ? 2 : 0;
    }
};

} // namespace Transformer
} // namespace MNN
#endif
