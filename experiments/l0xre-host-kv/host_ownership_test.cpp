// Offline ownership trace for the L0xRE host-KV admission prototype (Jan 2 carry-forward gate).
// No CUDA, no device, no engine build: this exercises the ledger's bookkeeping only.
//
// What it proves, on the CPU:
//  1. every ticket has exactly one owner (a target slot, a draft slot, or an MTP ring), never two;
//  2. first and later target slots take distinct tickets and cannot cross-charge one another;
//  3. two MTP ring stores stay separate: unpinning one leaves the other's live bytes untouched;
//  4. a failed map or free leaves the ledger as it was: retained bytes stay charged until cleanup
//     completes, a retained entry cannot be published, and cleanup releases exactly once;
//  5. under a randomized interleaving the cap invariant holds at every step and the ledger drains to zero.
#include "host_ledger.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <vector>

using namespace basalt::experiment::host_kv;

namespace {

Inputs ample() { return {0, 0, {}, 1u << 20, 32, {}}; }

struct Tally {
    std::uint64_t admitted = 0, denied = 0, published = 0, freed = 0, failed_alloc = 0, failed_free = 0;
};
Tally g_tally;


enum class Kind { target_slot, draft_slot, mtp_ring };
struct Owner {
    Kind kind;
    int index;
    bool operator<(const Owner& o) const {
        if (kind != o.kind) return static_cast<int>(kind) < static_cast<int>(o.kind);
        return index < o.index;
    }
    bool operator==(const Owner& o) const { return kind == o.kind && index == o.index; }
};

Pool pool_of(Kind k) { return k == Kind::draft_slot ? Pool::draft : Pool::target; }

enum class Phase { reserved, live, cleanup_pending };

// The caller-side bookkeeping the runtime patch will need: which owner holds which ticket, and
// where each ticket is in its lifetime. The ledger itself knows none of this.
struct Book {
    Ledger& ledger;
    const std::uint64_t cap;
    std::map<Ticket, Owner> owner_of;
    std::map<Ticket, Phase> phase_of;
    std::map<Owner, std::set<Ticket>> tickets_of;

    void check_invariants() const {
        const auto s = ledger.snapshot();
        const auto charged = s.target.live + s.target.pending + s.draft.live + s.draft.pending;
        assert(charged <= cap);
        assert(s.peak_charged <= cap);
        std::size_t counted = 0;
        for (const auto& [owner, tickets] : tickets_of) {
            for (const auto t : tickets) {
                const auto it = owner_of.find(t);
                assert(it != owner_of.end());
                assert(it->second == owner);
                ++counted;
            }
        }
        assert(counted == owner_of.size());
        for (const auto& [t, p] : phase_of) {
            (void)p;
            assert(owner_of.count(t) == 1);
        }
    }

    Reservation take(Owner owner, std::uint64_t bytes) {
        const auto r = ledger.reserve(pool_of(owner.kind), bytes, ample);
        if (r.status == Status::ok && r.ticket != 0) {
            assert(owner_of.count(r.ticket) == 0);
            owner_of[r.ticket] = owner;
            phase_of[r.ticket] = Phase::reserved;
            tickets_of[owner].insert(r.ticket);
        }
        check_invariants();
        return r;
    }

    bool publish(Ticket t) {
        const bool ok = ledger.publish(t);
        if (ok) phase_of[t] = Phase::live;
        check_invariants();
        return ok;
    }

    void unpin(Owner owner, Ticket t, bool free_succeeded) {
        const bool ok = ledger.unpin(t, free_succeeded);
        assert(ok);
        if (free_succeeded) {
            phase_of.erase(t);
            owner_of.erase(t);
            tickets_of[owner].erase(t);
        }
        check_invariants();
    }

    void failed_allocation(Ticket t, bool cleanup_complete) {
        const bool ok = ledger.failed_allocation(t, cleanup_complete);
        assert(ok);
        if (cleanup_complete) {
            forget(t);
        } else {
            phase_of[t] = Phase::cleanup_pending;
        }
        check_invariants();
    }

    void finish_failed_cleanup(Ticket t) {
        const bool ok = ledger.finish_failed_cleanup(t);
        assert(ok);
        forget(t);
        check_invariants();
    }

    void forget(Ticket t) {
        const auto it = owner_of.find(t);
        if (it != owner_of.end()) {
            tickets_of[it->second].erase(t);
            owner_of.erase(it);
        }
        phase_of.erase(t);
    }

    void drain() {
        std::vector<Ticket> all;
        all.reserve(owner_of.size());
        for (const auto& [t, p] : owner_of) { (void)p; all.push_back(t); }
        for (const auto t : all) {
            const auto ph = phase_of[t];
            if (ph == Phase::reserved) {
                if (ledger.publish(t)) phase_of[t] = Phase::live;
            }
            if (phase_of[t] == Phase::live) {
                if (ledger.unpin(t, true)) forget(t);
            } else if (phase_of[t] == Phase::cleanup_pending) {
                if (ledger.finish_failed_cleanup(t)) forget(t);
            }
        }
        check_invariants();
    }
};

const Owner kFirstTarget{Kind::target_slot, 0};
const Owner kLaterTarget{Kind::target_slot, 1};
const Owner kThirdTarget{Kind::target_slot, 2};
const Owner kDraft{Kind::draft_slot, 0};
const Owner kRingA{Kind::mtp_ring, 0};
const Owner kRingB{Kind::mtp_ring, 1};

// 2. First and later target slots take distinct tickets; a later slot cannot borrow the first's charge.
void first_and_later_slots() {
    Ledger ledger(100);
    Book book{ledger, 100, {}, {}, {}};
    const auto first = book.take(kFirstTarget, 60);
    assert(first.status == Status::ok && first.ticket != 0);
    assert(book.publish(first.ticket));
    const auto later = book.take(kLaterTarget, 40);
    assert(later.status == Status::ok);
    assert(later.ticket != first.ticket);
    const auto third = book.take(kThirdTarget, 1);
    assert(third.status == Status::explicit_cap && third.ticket == 0);
    assert(book.publish(later.ticket));
    auto s = ledger.snapshot();
    assert(s.target.live == 100 && s.target.pending == 0);
    book.unpin(kFirstTarget, first.ticket, true);
    const auto again = book.take(kThirdTarget, 60);
    assert(again.status == Status::ok);
    assert(book.publish(again.ticket));
    book.unpin(kLaterTarget, later.ticket, true);
    book.unpin(kThirdTarget, again.ticket, true);
    s = ledger.snapshot();
    assert(s.target.live == 0 && s.target.pending == 0);
}

// 3. Two MTP ring stores stay separate.
void distinct_rings() {
    Ledger ledger(100);
    Book book{ledger, 100, {}, {}, {}};
    const auto a = book.take(kRingA, 30);
    const auto b = book.take(kRingB, 30);
    assert(a.status == Status::ok && b.status == Status::ok && a.ticket != b.ticket);
    assert(book.publish(a.ticket) && book.publish(b.ticket));
    assert(ledger.snapshot().target.live == 60);
    book.unpin(kRingA, a.ticket, true);
    assert(ledger.snapshot().target.live == 30);
    assert(book.tickets_of[kRingB].count(b.ticket) == 1);
    book.unpin(kRingB, b.ticket, true);
    assert(ledger.snapshot().target.live == 0);
}

// 4. Failed map or free: the ledger rolls back exactly, and a retained entry cannot be published.
void failed_cleanup_paths() {
    Ledger ledger(100);
    Book book{ledger, 100, {}, {}, {}};
    const auto a = book.take(kLaterTarget, 40);
    assert(book.publish(a.ticket));
    const auto b = book.take(kThirdTarget, 30);
    book.failed_allocation(b.ticket, false);
    auto s = ledger.snapshot();
    assert(s.target.pending == 30 && s.target.allocation_failures == 1);
    assert(!ledger.publish(b.ticket));
    assert(ledger.snapshot().target.pending == 30);
    book.finish_failed_cleanup(b.ticket);
    s = ledger.snapshot();
    assert(s.target.pending == 0 && s.target.live == 40);
    assert(!ledger.finish_failed_cleanup(b.ticket));
    book.unpin(kLaterTarget, a.ticket, false);
    s = ledger.snapshot();
    assert(s.target.live == 40 && s.target.unpin_failures == 1);
    book.unpin(kLaterTarget, a.ticket, true);
    s = ledger.snapshot();
    assert(s.target.live == 0 && s.target.unpin_failures == 1);
    assert(s.peak_charged == 70);
}

// 1 and 5. Randomized interleaving over five owners, with injected failures, drained at the end.
void randomized_interleaving() {
    std::mt19937_64 rng(20270102u);
    const std::vector<Owner> owners{kFirstTarget, kLaterTarget, kThirdTarget, kDraft, kRingA, kRingB};
    for (int round = 0; round < 200; ++round) {
        Ledger ledger(160);
        Book book{ledger, 160, {}, {}, {}};
        for (int step = 0; step < 150; ++step) {
            const auto owner = owners[static_cast<std::size_t>(rng() % owners.size())];
            auto& tickets = book.tickets_of[owner];
            std::vector<Ticket> pickable(tickets.begin(), tickets.end());
            const auto op = rng() % 100;
            if (pickable.empty() || op < 45) {
                const std::uint64_t bytes = 1 + (rng() % 40);
                const auto r = book.take(owner, bytes);
                if (r.status == Status::ok) {
                    ++g_tally.admitted;
                    if ((rng() % 4) != 0) { if (book.publish(r.ticket)) ++g_tally.published; }
                } else {
                    ++g_tally.denied;
                }
            } else {
                const Ticket t = pickable[static_cast<std::size_t>(rng() % pickable.size())];
                const Phase ph = book.phase_of[t];
                const auto which = rng() % 100;
                if (ph == Phase::reserved) {
                    if (which < 50) { if (book.publish(t)) ++g_tally.published; }
                    else if (which < 80) { book.failed_allocation(t, true); ++g_tally.failed_alloc; }
                    else { book.failed_allocation(t, false); book.finish_failed_cleanup(t); ++g_tally.failed_alloc; }
                } else if (ph == Phase::live) {
                    if (which < 70) { book.unpin(owner, t, true); ++g_tally.freed; }
                    else if (which < 85) { book.unpin(owner, t, false); ++g_tally.failed_free; }
                    else { book.unpin(owner, t, true); ++g_tally.freed; }
                } else {
                    book.finish_failed_cleanup(t);
                }
            }
            book.check_invariants();
        }
        book.drain();
        const auto s = ledger.snapshot();
        assert(s.target.pending == 0 && s.draft.pending == 0);
        assert(s.target.live == 0 && s.draft.live == 0);
    }
}

} // namespace

int main() {
    first_and_later_slots();
    distinct_rings();
    failed_cleanup_paths();
    randomized_interleaving();
    // Non-vacuity: the randomized trace must actually reach each path, or a green run proves nothing.
    assert(g_tally.admitted > 1000 && g_tally.denied > 50 && g_tally.published > 500);
    assert(g_tally.freed > 500 && g_tally.failed_alloc > 20 && g_tally.failed_free > 20);
    std::cout << "host ownership trace passed; randomized trace reached: admitted " << g_tally.admitted
              << ", denied " << g_tally.denied << ", published " << g_tally.published << ", freed " << g_tally.freed
              << ", failed alloc " << g_tally.failed_alloc << ", failed free " << g_tally.failed_free << "\n";
}
