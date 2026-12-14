#include "lookahead_gate.hpp"
#include <cassert>
#include <cstdio>
using MNN::Transformer::LookaheadGate;

int main() {
    LookaheadGate gate;
    assert(!gate.allow(0, 0));
    assert(!gate.allow(1, 3));
    assert(gate.allow(2, 3));
    gate.observe(0, false, 1, 100);
    gate.observe(2, true, 1, 180);
    assert(gate.allow(2, 3));
    gate.observe(2, true, 1, 180);
    for (int i=0; i<2; ++i) {
        assert(gate.allow(3, 3));
        assert(!gate.allow(2, 3));
    }
    assert(gate.allow(2, 3));
    gate.observe(2, true, 4, 170);
    gate.observe(2, true, 3, 180);
    assert(gate.allow(2, 3));
    gate.observe(2, true, 1, 70);
    gate.observe(2, true, 1, 70);
    assert(gate.allow(2, 3));
    LookaheadGate cold;
    cold.observe(4, true, 1, 150);
    cold.observe(3, true, 1, 150);
    assert(!cold.allow(4, 1));
    LookaheadGate next;
    assert(next.allow(2, 2));
    next.observe(2, true, 4, 110);
    next.observe(2, true, 1, 120);
    assert(next.allow(2, 1));
    LookaheadGate feedback;
    assert(!feedback.allow(1, 3, 7));
    feedback.recordFirst(7, 7);
    assert(feedback.allow(1, 3, 7));
    assert(!feedback.allow(1, 3)); // V2 unchanged
    assert(!feedback.allow(1, 3, 71));
    feedback.recordFirst(71, 71);
    assert(!feedback.allow(1, 3, 7));
    feedback.recordFirst(71, 9);
    assert(!feedback.allow(1, 3, 71));
    feedback.observe(1, true, 1, 200);
    feedback.observe(1, true, 1, 200);
    assert(feedback.allow(2, 3));
    std::puts("PASS: cost, backoff, retry, independent buckets, reset, cold start");
}
