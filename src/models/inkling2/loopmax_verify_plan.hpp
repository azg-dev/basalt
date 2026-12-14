// Experimental host-side commit planner for greedy chained windows. No runtime caller yet.
#pragma once

#include "models/inkling2/pack.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace basalt::models::inkling2::loopmax {

// Resolve the last core pass by layer, not by walk order or cache-slot arithmetic.
inline std::optional<std::vector<int>> final_core_slots(const Geometry& g) {
    if (g.loop_passes < 2 || g.loop_start < 0 || g.loop_end <= g.loop_start || g.loop_end > g.n_layers ||
        static_cast<size_t>(g.loop_end - g.loop_start) > g.visits.size()) return std::nullopt;
    std::vector<int> slots(static_cast<size_t>(g.loop_end - g.loop_start), -1);
    std::vector<bool> seen(g.visits.size());
    for (const Visit& v : g.visits) {
        if (v.slot < 0 || static_cast<size_t>(v.slot) >= seen.size() || seen[v.slot]) return std::nullopt;
        seen[v.slot] = true;
        if (v.layer >= g.loop_start && v.layer < g.loop_end && v.pass == g.loop_passes - 1) {
            int& slot = slots[v.layer - g.loop_start];
            if (slot != -1) return std::nullopt;
            slot = v.slot;
        }
    }
    if (std::find(slots.begin(), slots.end(), -1) != slots.end()) return std::nullopt;
    return slots;
}

struct Block {
    // Inputs: anchor then draft IDs. picks[i] is the full target's greedy next token after inputs[i].
    std::span<const int32_t> inputs, picks;
    size_t shallow_matches = 0;  // number of drafts kept by the shallow stage when constructing the next block
};
struct Commit {
    std::vector<int32_t> tokens;
    std::vector<std::pair<size_t, size_t>> rows;  // (block, row) whose input-side KV/state could be retained
};

inline std::optional<Commit> plan(std::span<const Block> blocks, int32_t eos, size_t budget) {
    for (const auto& b : blocks)
        if (b.inputs.empty() || b.picks.size() != b.inputs.size() || b.shallow_matches >= b.inputs.size())
            return std::nullopt;
    Commit r;
    if (blocks.empty() || blocks.front().inputs.front() == eos) return r;
    for (size_t k = 0; k < blocks.size() && r.tokens.size() < budget; ++k) {
        const auto& b = blocks[k];
        size_t matches = 0;
        while (matches + 1 < b.inputs.size() && b.picks[matches] == b.inputs[matches + 1]) ++matches;
        for (size_t i = 0; i <= matches; ++i) {
            r.rows.emplace_back(k, i);
            r.tokens.push_back(b.picks[i]);
            if (b.picks[i] == eos || r.tokens.size() == budget) return r;
        }
        // The following full-target results correspond to the provisional prefix only if both boundaries agree.
        if (k + 1 < blocks.size() && (matches != b.shallow_matches ||
                                    b.picks[matches] != blocks[k + 1].inputs.front())) break;
    }
    return r;
}

}  // namespace basalt::models::inkling2::loopmax
