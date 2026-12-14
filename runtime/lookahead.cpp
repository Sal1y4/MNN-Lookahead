//
//  lookahead.cpp
//
//  Created by MNN on 2025/04/09.
//

#include "ngram.hpp"
#include "lookahead_gate.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include "lookahead.hpp"
#include "generate.hpp"


using namespace MNN::Express;
namespace MNN {
namespace Transformer {

LookaheadGeneration::LookaheadGeneration(Llm* llm, std::shared_ptr<LlmContext> context, std::shared_ptr<LlmConfig> config) : Generation(llm, context) {
    mNgramKeyMaxLen = config->ngram_match_maxlen();
    if (mNgramKeyMaxLen < 1 || mNgramKeyMaxLen > MNN_NGRAM_KEY_MAX) {
        MNN_PRINT("Warning: clamping ngram_match_maxlen to [1, %d]\n", MNN_NGRAM_KEY_MAX);
        mNgramKeyMaxLen = std::max(1, std::min(mNgramKeyMaxLen, MNN_NGRAM_KEY_MAX));
    }
    auto strictness = config->draft_match_strictness();
    mStrictLevel = MatchStrictLevel::LOW_LEVEL;
    if(strictness == "high") {
        mStrictLevel = MatchStrictLevel::HIGH_LEVEL;
    } else if(strictness == "medium") {
        mStrictLevel = MatchStrictLevel::MEDIUM_LEVEL;
    } else if(strictness == "low"){
        mStrictLevel = MatchStrictLevel::LOW_LEVEL;
    } else {
        MNN_PRINT("Warning: draft_match_strictness value set error!, use default param instead\n");
    }
    
    auto selectRule = config->draft_selection_rule();
    mSelectRule = NgramSelectRule::FreqxLen_RULE;
    if(selectRule == "fcfs") {
        mSelectRule = NgramSelectRule::FCFS_RULE;
    } else if(selectRule == "freqxlen"){
        mSelectRule = NgramSelectRule::FreqxLen_RULE;
    } else {
        MNN_PRINT("Warning: draft_selection_rule value set error!, use default param instead\n");
    }
    mUpdateNgram = config->ngram_update();
}

void LookaheadGeneration::generate(GenerationParams& param) {
    using Clock = std::chrono::steady_clock;
    const int limit = param.max_new_tokens;
    if (limit <= 0) return;
    // An oversized draft can never fit the remaining output budget.
    const int width = mLlm->mDraftLength > 0 && mLlm->mDraftLength < limit
                    ? mLlm->mDraftLength + 1 : 1;
    const bool adaptive = mLlm->mConfig->config_.value("lookahead_adaptive", false);
    const bool feedback = adaptive && mLlm->mConfig->config_.value("lookahead_feedback", false);
    const bool trace = mLlm->mConfig->config_.value("lookahead_trace", false);
    const bool freq = mSelectRule == NgramSelectRule::FreqxLen_RULE;
    LookaheadGate gate;
    int rounds = 0, batches = 0, skipped = 0, candidates = 0, accepted = 0, pad = 0, removed = 0;
    int64_t lookupUs = 0, forwardUs = 0, verifyUs = 0;
    int len = 0;
    ngram_cache<ngram_value> counts;
    ngram_cache<ngram_ordered_value> ordered;
    auto index = [&](const std::vector<int>& ids, int added) {
        if (freq) ngram_cache_update(counts, 1, mNgramKeyMaxLen, ids, added);
        else ngram_cache_update(ordered, 1, mNgramKeyMaxLen, ids, added);
    };
    // generate(1) callers should not rebuild the entire prompt index at each step.
    const bool canBatch = width > 1 && width <= limit &&
                          (mLlm->mBlockSize == 0 || width <= mLlm->mBlockSize);
    if (canBatch) {
        index(mContext->history_tokens, mContext->history_tokens.size());
        const auto path = mLlm->mConfig->lookup_file();
        if (!path.empty() && path.back() != '/' && path.back() != '\\') {
            std::ifstream file(path);
            if (file) {
                std::stringstream buffer;
                buffer << file.rdbuf();
                const auto ids = mLlm->tokenizer_encode(buffer.str());
                index(ids, ids.size());
            }
        }
    }

    // One commit path for current tokens, verified candidates and stop IDs.
    // Never call a user stream while holding the context mutex.
    auto emit = [&](int token, const std::string& text, bool eos) {
        {
            std::lock_guard<std::mutex> lock(mContext->mutex);
            mContext->history_tokens.push_back(token);
            mContext->output_tokens.push_back(token);
            if (!eos) mContext->generate_str += text;
        }
        mLlm->updateContext(0, 1);
        ++len;
        if (mContext->os) *mContext->os << (eos ? mContext->end_with : text) << std::flush;
    };
    auto interrupted = [&]() {
        return mContext->status == LlmStatus::USER_CANCEL ||
               mContext->status == LlmStatus::INTERNAL_ERROR ||
               mContext->status == LlmStatus::TIMEOUT;
    };
    // Both prefill and a resumed call may point into a multi-row logits tensor.
    // At a budget boundary the next row has deliberately not been sampled yet.
    if (param.outputs.empty() || !param.outputs[0].get()) {
        mContext->status = LlmStatus::INTERNAL_ERROR;
        return;
    }
    mContext->current_token = mLlm->sample(param.outputs[0], param.validLogitStart, param.validLogitSize);
    std::vector<int> drafts;
    if (canBatch) drafts.reserve(width);
    while (len < limit && !interrupted()) {
        if (param.timeout_ms > 0 && (mContext->prefill_us + mContext->decode_us) / 1000 >= param.timeout_ms) {
            mContext->status = LlmStatus::TIMEOUT;
            break;
        }
        MNN::Timer timer;
        const int current = mContext->current_token;
        if (current < 0) {
            mContext->status = LlmStatus::INTERNAL_ERROR;
            break;
        }
        if (mLlm->is_stop(current)) {
            if (!interrupted()) emit(current, "", true);
            break;
        }
        const auto text = mLlm->tokenizer_decode(current);
        drafts.clear();
        drafts.push_back(current);
        const auto begin = trace ? Clock::now() : Clock::time_point{};
        int matched = 0;
        if (canBatch && limit - len >= width) {
            const bool punctuation = text == "," || text == "." || text == ":" || text == ";" ||
                text == "、" || text == "，" || text == "。" || text == "：" || text == "；";
            const auto level = punctuation ? MatchStrictLevel::HIGH_LEVEL : mStrictLevel;
            matched = freq
                ? ngram_cache_search(counts, 1, mNgramKeyMaxLen, mContext->history_tokens, drafts, width, level)
                : ngram_cache_search(ordered, 1, mNgramKeyMaxLen, mContext->history_tokens, drafts, width, level);
        }
        const int proposed = static_cast<int>(drafts.size()) - 1;
        const int first = proposed ? drafts[1] : -1;
        if (proposed && adaptive && !gate.allow(matched, proposed, feedback ? first : -1)) {
            drafts.resize(1);
            ++skipped;
        }
        const int valid = static_cast<int>(drafts.size());
        if (valid > 1) {
            ++batches;
            candidates += proposed;
            pad += width - valid;
            drafts.resize(width, 0);
        }
        const int sent = static_cast<int>(drafts.size());
        const auto afterLookup = trace ? Clock::now() : Clock::time_point{};
        emit(current, text, false);
        if (interrupted()) break;
        const auto start = (adaptive || trace) ? Clock::now() : Clock::time_point{};
        auto outputs = mLlm->forwardVec(drafts);
        if (outputs.empty() || !outputs[0].get() || !outputs[0]->getInfo() ||
            outputs[0]->getInfo()->dim.empty()) {
            if (!interrupted()) mContext->status = LlmStatus::INTERNAL_ERROR;
            break;
        }
        const auto afterForward = trace ? Clock::now() : Clock::time_point{};
        auto logits = outputs[0];
        const auto info = logits->getInfo();
        const int vocab = info->dim.back();
        // chunk_limits may append rows *after* the actual verification block.
        const int endRow = param.validLogitSize ? param.validLogitStart + param.validLogitSize : info->size;
        if (vocab <= 0 || endRow > info->size || endRow / vocab < sent || endRow % vocab != 0) {
            mLlm->mMeta->remove = sent;
            mContext->status = LlmStatus::INTERNAL_ERROR;
            break;
        }
        int committed = 1;
        bool stop = false;
        while (!interrupted()) {
            const int offset = endRow - (sent - committed + 1) * vocab;
            if (len == limit) {
                // Preserve the last committed token for stoped(). The next generate()
                // will sample this row once, even if its prediction is EOS.
                param.validLogitStart = offset;
                param.validLogitSize = vocab;
                break;
            }
            const int next = mLlm->sample(logits, offset, vocab);
            if (interrupted()) break;
            if (next < 0) {
                mContext->status = LlmStatus::INTERNAL_ERROR;
                break;
            }
            if (feedback && committed == 1 && matched == 1 && proposed)
                gate.recordFirst(first, next);
            mContext->current_token = next;
            if (mLlm->is_stop(next)) {
                if (!interrupted()) emit(next, "", true);
                stop = true;
                break;
            }
            // A padding row must never become a candidate, even when next == 0.
            if (committed == valid || next != drafts[committed]) break;
            ++committed;
            emit(next, mLlm->tokenizer_decode(next), false);
        }
        const auto end = (adaptive || trace) ? Clock::now() : Clock::time_point{};
        if (adaptive) {
            gate.observe(matched, sent > 1, committed,
                         std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
        }
        if (trace) {
            ++rounds;
            accepted += committed - 1;
            removed += sent - committed;
            lookupUs += std::chrono::duration_cast<std::chrono::microseconds>(afterLookup - begin).count();
            forwardUs += std::chrono::duration_cast<std::chrono::microseconds>(afterForward - start).count();
            verifyUs += std::chrono::duration_cast<std::chrono::microseconds>(end - afterForward).count();
        }
        mLlm->mMeta->remove = sent - committed;
        mLlm->updateContext(committed, 0);
        if (!stop && !interrupted() && mUpdateNgram && canBatch && limit - len >= width)
            index(mContext->history_tokens, committed);
        mContext->decode_us += timer.durationInUs();
        if (stop) break;
    }
    if (trace) {
        std::printf("LA_TRACE %d %d %d %d %d %d %d %lld %lld %lld\n", rounds, batches, skipped, candidates,
                    accepted, pad, removed, (long long)lookupUs, (long long)forwardUs, (long long)verifyUs);
    }
    if (len == limit && !interrupted() && mContext->status != LlmStatus::NORMAL_FINISHED)
        mContext->status = LlmStatus::MAX_TOKENS_FINISHED;
}

} // namespace Transformer
} // namespace MNN
