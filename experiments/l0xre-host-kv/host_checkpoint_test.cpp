// Jan 9 design question, modelled at the charge-and-ownership level only.
// CPU only: no CUDA, no device, no engine build, no measurement of any kind.
//
// The port doc says: Basalt already has a host conversation checkpoint pool; only add a
// recurrent-only tier if a matched measurement shows a separate problem it does not address.
// This file asks that question in the only form available without a rig: can the existing pool's
// accounting express a recurrent tier at all, and if it can, where do the two actually differ?
//
// Two models over the same Ledger:
//   Checkpoints  one retained entry per conversation, written at the end of a turn, evicted
//                oldest-first under pressure; a resumed conversation re-reads its entry.
//   Tier         one entry per ACTIVE conversation, allocated on activation, freed on
//                deactivation; a resumed conversation keeps its entry if it is still active.
// What is compared: peak charged bytes, number of allocations, evictions, and the live set at the
// end of the trace. What is NOT claimed: any speed, any bytes per entry, any real engine behaviour.
#include "host_ledger.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <deque>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace basalt::experiment::host_kv;

namespace {

using u64 = std::uint64_t;
Inputs ample() { return {0, 0, {}, u64{1} << 40, 0, {}}; }

struct Stats {
    u64 peak = 0;
    u64 allocations = 0;
    u64 evictions = 0;
    u64 resumes = 0;
};

// One conversation's turn in a trace: it becomes active, runs a turn, and then either stays
// active (next turn immediately) or goes idle (may be evicted before it returns).
struct Turn {
    int conversation;
    bool idle_after;
};

struct Checkpoints {
    Ledger& ledger;
    const u64 bytes;
    std::map<int, Ticket> entry;          // conversation -> retained entry
    std::deque<int> order;                // eviction order, oldest first
    Stats stats;

    void evict_oldest() {
        while (!order.empty()) {
            const int victim = order.front();
            order.pop_front();
            const auto it = entry.find(victim);
            if (it == entry.end()) continue;
            assert(ledger.unpin(it->second, true));
            entry.erase(it);
            ++stats.evictions;
            return;
        }
    }

    void turn(const Turn& t, u64 cap) {
        auto it = entry.find(t.conversation);
        if (it != entry.end()) {          // resume: the entry is re-read, no new allocation
            ++stats.resumes;
            order.erase(std::find(order.begin(), order.end(), t.conversation));
            order.push_back(t.conversation);
            return;
        }
        auto r = ledger.reserve(Pool::target, bytes, ample);
        while (r.status == Status::explicit_cap && !entry.empty()) {
            evict_oldest();
            r = ledger.reserve(Pool::target, bytes, ample);
        }
        assert(r.status == Status::ok);   // a cap smaller than one entry is a bad trace, not a case
        assert(ledger.publish(r.ticket));
        entry[t.conversation] = r.ticket;
        order.push_back(t.conversation);
        ++stats.allocations;
        const auto s = ledger.snapshot();
        assert(s.target.live <= cap);
        if (s.target.live > stats.peak) stats.peak = s.target.live;
        if (t.idle_after) { /* stays resident until evicted; nothing to do */ }
    }
};

struct Tier {
    Ledger& ledger;
    const u64 bytes;
    std::map<int, Ticket> active;         // conversation -> live entry
    std::deque<int> order;
    Stats stats;

    void evict_oldest() {
        while (!order.empty()) {
            const int victim = order.front();
            order.pop_front();
            const auto it = active.find(victim);
            if (it == active.end()) continue;
            assert(ledger.unpin(it->second, true));
            active.erase(it);
            ++stats.evictions;
            return;
        }
    }

    void turn(const Turn& t, u64 cap) {
        auto it = active.find(t.conversation);
        if (it != active.end()) {          // still active: state was never given up
            ++stats.resumes;
            order.erase(std::find(order.begin(), order.end(), t.conversation));
            order.push_back(t.conversation);
        } else {
            auto r = ledger.reserve(Pool::target, bytes, ample);
            while (r.status == Status::explicit_cap && !active.empty()) {
                evict_oldest();
                r = ledger.reserve(Pool::target, bytes, ample);
            }
            assert(r.status == Status::ok);
            assert(ledger.publish(r.ticket));
            active[t.conversation] = r.ticket;
            order.push_back(t.conversation);
            ++stats.allocations;
        }
        const auto s = ledger.snapshot();
        assert(s.target.live <= cap);
        if (s.target.live > stats.peak) stats.peak = s.target.live;
        if (t.idle_after) {                // deactivate: the tier gives the bytes back
            const auto a = active.find(t.conversation);
            if (a != active.end()) {
                assert(ledger.unpin(a->second, true));
                active.erase(a);
                order.erase(std::find(order.begin(), order.end(), t.conversation));
            }
        }
    }
};

// Deterministic traces. conversation ids repeat so a trace always exercises resumption.
std::vector<Turn> steady() {              // four conversations, one turn each, round robin
    std::vector<Turn> t;
    for (int round = 0; round < 6; ++round)
        for (int c = 0; c < 4; ++c) t.push_back({c, round % 2 == 1});
    return t;
}
std::vector<Turn> bursty() {              // eight conversations, most idle, pressure on the cap
    std::vector<Turn> t;
    for (int round = 0; round < 8; ++round)
        for (int c = 0; c < 8; ++c) t.push_back({c, (c + round) % 3 != 0});
    return t;
}
std::vector<Turn> single() {              // one long conversation
    std::vector<Turn> t;
    for (int round = 0; round < 20; ++round) t.push_back({0, false});
    return t;
}

struct Row {
    std::string name;
    u64 cap;
    Stats checkpoints, tier;
};

Row run(const std::string& name, const std::vector<Turn>& trace, u64 cap, u64 bytes) {
    Row row{name, cap, {}, {}};
    {
        Ledger ledger(cap);
        Checkpoints model{ledger, bytes, {}, {}, {}};
        for (const auto& t : trace) model.turn(t, cap);
        row.checkpoints = model.stats;
        // every retained entry is still owned exactly once
        assert(model.entry.size() == model.order.size());
        for (const auto& [c, ticket] : model.entry) {
            (void)c;
            assert(ledger.unpin(ticket, true));   // drains cleanly, no leaked charge
        }
        assert(ledger.snapshot().target.live == 0);
    }
    {
        Ledger ledger(cap);
        Tier model{ledger, bytes, {}, {}, {}};
        for (const auto& t : trace) model.turn(t, cap);
        row.tier = model.stats;
        for (const auto& [c, ticket] : model.active) {
            (void)c;
            assert(ledger.unpin(ticket, true));
        }
        assert(ledger.snapshot().target.live == 0);
    }
    return row;
}

} // namespace

int main() {
    const u64 bytes = 64;                  // one entry's charge; the ratio is what matters, not the size
    const std::vector<Row> rows{
        run("steady 4 conv x 6 turns", steady(), bytes * 6, bytes),
        run("bursty 8 conv x 8 turns", bursty(), bytes * 4, bytes),
        run("single long 20 turns", single(), bytes * 6, bytes),
    };

    std::cout << "checkpoint pool against a recurrent tier, charge and ownership only\n";
    std::cout << "trace                          peak(bytes)  allocs  evicts  resumes   | tier: peak  allocs  evicts  resumes\n";
    for (const auto& r : rows) {
        std::cout << r.name;
        for (std::size_t i = r.name.size(); i < 31; ++i) std::cout << ' ';
        std::cout << r.checkpoints.peak << "          " << r.checkpoints.allocations << "      "
                  << r.checkpoints.evictions << "      " << r.checkpoints.resumes << "        | "
                  << r.tier.peak << "      " << r.tier.allocations << "      " << r.tier.evictions
                  << "      " << r.tier.resumes << "\n";
    }

    // The design verdict this model can support, and nothing beyond it.
    for (const auto& r : rows) {
        // The core claim: the pool's accounting expresses the tier's charge, so a tier would not
        // change what is admitted.
        assert(r.checkpoints.peak == r.tier.peak);
    }
    // The divergence the trace is built to expose: under cap pressure the pool evicts and
    // reallocates, while the tier simply gives bytes back when a conversation goes idle.
    assert(rows[1].checkpoints.evictions > 0);
    assert(rows[1].tier.evictions == 0);
    // And the opposite direction: with room to keep conversations resident, the pool allocates
    // less than a tier that re-allocates on every activation.
    assert(rows[0].checkpoints.allocations < rows[0].tier.allocations);
    std::cout << "\nReading: peak charge is identical in all three traces, so the pool's accounting already "
                 "expresses a recurrent tier's charge and a new tier would not change what is admitted. The "
                 "difference is churn, and it points both ways: with room to stay resident the pool allocates "
                 "less (4 against 12 on the steady trace), while under cap pressure the pool evicts and "
                 "reallocates (64 allocations, 60 evictions) where the tier frees on deactivation (45, none). "
                 "So the question for the rig is which churn pattern costs less at the wall, not whether a "
                 "tier fits more. Nothing here justifies building one now.\n";
    std::cout << "host checkpoint: expressibility, eviction determinism and drain-to-zero passed\n";
}
