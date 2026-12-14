#include "models/inkling2/loopmax_verify_plan.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <random>

using namespace basalt::models::inkling2;
using namespace basalt::models::inkling2::loopmax;

namespace {
void check(bool ok, const char* name, int line) {
    if (ok) return;
    std::cerr << "line " << line << ": " << name << '\n';
    std::exit(1);
}
#define CHECK(expr) check(static_cast<bool>(expr), #expr, __LINE__)
}

int main() {
    Geometry g;
    g.n_layers = 24;
    g.loop_start = 6;
    g.loop_end = 18;
    g.loop_passes = 3;
    g.visits = loop_visits(24, 6, 18, 3);
    auto slots = final_core_slots(g);
    CHECK(slots && slots->size() == 12);
    for (int i = 0; i < 12; ++i) CHECK((*slots)[i] == 36 + i);
    auto bad = g;
    bad.visits[0].slot = bad.visits[1].slot;
    CHECK(!final_core_slots(bad));
    bad = g;
    bad.visits.erase(bad.visits.begin() + 41);
    CHECK(!final_core_slots(bad));
    bad = g;
    bad.loop_passes = 1;
    CHECK(!final_core_slots(bad));

    const std::array<int32_t, 4> in0{0, 1, 2, 99}, out0{1, 2, 3, 100};
    const std::array<int32_t, 2> in1{3, 4}, out1{4, 5}, wrong_anchor{9, 4};
    std::array<Block, 2> blocks{{{in0, out0, 2}, {in1, out1, 0}}};
    const auto valid = plan(blocks, 99, 20);
    CHECK(valid && valid->tokens == (std::vector<int32_t>{1, 2, 3, 4, 5}));
    CHECK(valid->rows == (std::vector<std::pair<size_t, size_t>>{{0,0},{0,1},{0,2},{1,0},{1,1}}));
    CHECK(plan(blocks, 2, 20)->tokens == (std::vector<int32_t>{1, 2}));
    CHECK(plan(blocks, 99, 0)->tokens.empty());
    CHECK(plan(blocks, 99, 4)->tokens.size() == 4);
    blocks[1].inputs = wrong_anchor;
    CHECK(plan(blocks, 99, 20)->tokens.size() == 3);
    blocks[1].inputs = in1;
    blocks[0].shallow_matches = 1;
    CHECK(plan(blocks, 99, 20)->tokens.size() == 3);
    blocks[0].shallow_matches = 4;
    CHECK(!plan(blocks, 99, 20));
    blocks[0].shallow_matches = 0;
    blocks[0].picks = {};
    CHECK(!plan(blocks, 99, 20));

    std::mt19937 rng(20261213);
    for (int trial = 0; trial < 1000; ++trial) {
        std::array<int32_t, 4> inputs{0, 1, 2, 3};
        const size_t mismatch = 1 + rng() % 3;
        inputs[mismatch] = 9;
        std::array<int32_t, 4> picks{};
        for (size_t i = 0; i < inputs.size(); ++i) picks[i] = inputs[i] + 1;
        const std::array<Block, 1> single{{{inputs, picks, 0}}};
        const size_t budget = rng() % 5;
        const auto kept = plan(single, 99, budget);
        CHECK(kept);
        CHECK(kept->tokens.size() == std::min(mismatch, budget));
        CHECK(kept->rows.size() == kept->tokens.size());
        for (size_t i = 0; i < kept->tokens.size(); ++i) CHECK(kept->tokens[i] == int32_t(i + 1));
    }
}
