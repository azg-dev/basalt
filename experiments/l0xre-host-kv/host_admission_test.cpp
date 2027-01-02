// Rejected-cap behaviour and transparency for the L0xRE host-KV admission prototype.
// CPU only: no CUDA, no device, no engine build.
//
// The README's Jan 2 gate says a rejected cap case is its own behaviour test, not a throughput zero.
// This file pins what a rejection must look like, and that an unbounded cap changes nothing.
//
// Rejection must be atomic, local, distinguishable and stateless:
//   1. a rejected reservation charges nothing and returns no ticket;
//   2. an already admitted slot keeps working when a later slot is refused;
//   3. each reason comes back as its own status, so the engine can say why instead of emitting a
//      zero-token answer, and the reasons have a fixed precedence;
//   4. repeated rejections leak nothing;
//   5. two requests racing for the last bytes grant exactly one;
//   6. a rejection never enters the peak-charged figure;
//   7. the boundary is exact: the remaining capacity fits, one byte more does not;
//   8. an overflowing request is a rejection, not a crash.
// Transparency: with a cap that cannot bind, every reservation is admitted with its own bytes, in
// order, with no denials. That is the precondition for a single-GPU A/B: if the policy changes
// admission when it is not supposed to, any measured difference is confounded by the policy.
#include "host_ledger.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

using namespace basalt::experiment::host_kv;

namespace {

using u64 = std::uint64_t;
constexpr auto kMax = std::numeric_limits<u64>::max();

Inputs ample() { return {0, 0, {}, kMax, 0, {}}; }
Inputs tight_ram() { return {0, 0, {}, 40, 0, {}}; }        // 40 bytes available, no reserve
Inputs tight_pin() { return {0, 0, {}, kMax, 0, u64{10}}; } // 10 bytes of pin allowance
Inputs no_ram() { return {0, 0, {}, std::nullopt, 0, {}}; }

bool same(const Snapshot& a, const Snapshot& b) {
    return a.peak_charged == b.peak_charged && a.target.pending == b.target.pending &&
           a.target.live == b.target.live && a.target.peak_live == b.target.peak_live &&
           a.target.denied == b.target.denied && a.target.allocation_failures == b.target.allocation_failures &&
           a.target.unpin_failures == b.target.unpin_failures && a.draft.pending == b.draft.pending &&
           a.draft.live == b.draft.live && a.draft.peak_live == b.draft.peak_live &&
           a.draft.denied == b.draft.denied && a.draft.allocation_failures == b.draft.allocation_failures &&
           a.draft.unpin_failures == b.draft.unpin_failures;
}

// 1. A rejection charges nothing, returns no ticket, and counts as a denial only.
void rejection_is_atomic() {
    Ledger ledger(u64{100});
    const auto before = ledger.snapshot();
    const auto r = ledger.reserve(Pool::target, u64{101}, ample);
    assert(r.status == Status::explicit_cap && r.ticket == 0);
    const auto after = ledger.snapshot();
    assert(after.target.denied == before.target.denied + 1);
    assert(after.target.pending == before.target.pending && after.target.live == before.target.live);
    assert(after.peak_charged == before.peak_charged);
    assert(after.target.allocation_failures == before.target.allocation_failures);
}

// 2. A rejection is local: the admitted slot keeps its charge and still publishes and frees.
void rejection_is_local() {
    Ledger ledger(u64{100});
    const auto first = ledger.reserve(Pool::target, u64{60}, ample);
    assert(first.status == Status::ok && first.ticket != 0);
    const auto second = ledger.reserve(Pool::target, u64{41}, ample);
    assert(second.status == Status::explicit_cap && second.ticket == 0);
    assert(ledger.publish(first.ticket));               // the admitted slot is untouched
    auto s = ledger.snapshot();
    assert(s.target.live == 60 && s.target.pending == 0 && s.target.denied == 1);
    assert(ledger.unpin(first.ticket, true));
    s = ledger.snapshot();
    assert(s.target.live == 0);
}

// 3. Reasons are distinguishable, with a fixed precedence: cap, then RAM, then pin allowance.
void reasons_are_distinguishable() {
    Ledger ledger(u64{100});
    // cap wins over everything else when both would refuse
    assert(ledger.reserve(Pool::target, u64{101}, tight_ram).status == Status::explicit_cap);
    assert(ledger.reserve(Pool::target, u64{101}, tight_pin).status == Status::explicit_cap);
    assert(ledger.reserve(Pool::target, u64{101}, no_ram).status == Status::explicit_cap);
    // under the cap: RAM headroom, then pin allowance, then no reading at all
    assert(ledger.reserve(Pool::target, u64{41}, tight_ram).status == Status::ram_headroom);
    assert(ledger.reserve(Pool::target, u64{40}, tight_ram).status == Status::ok); // exactly fits
    assert(ledger.reserve(Pool::draft, u64{11}, tight_pin).status == Status::pin_allowance);
    assert(ledger.reserve(Pool::draft, u64{1}, no_ram).status == Status::unavailable_ram);
    const auto s = ledger.snapshot();
    assert(s.target.denied == 4 && s.draft.denied == 2);
    assert(s.target.pending == 40 && s.draft.pending == 0);
}

// 4. Repeated rejections are stateless: nothing accumulates but the denial count.
void rejections_leak_nothing() {
    Ledger ledger(u64{100});
    const auto before = ledger.snapshot();
    for (int i = 0; i < 100; ++i) {
        const auto r = ledger.reserve(Pool::target, u64{101}, ample);
        assert(r.status == Status::explicit_cap && r.ticket == 0);
    }
    auto after = ledger.snapshot();
    assert(after.target.denied == before.target.denied + 100);
    auto expected = before;
    expected.target.denied = after.target.denied;
    assert(same(expected, after));      // every other field is exactly as it was
    assert(after.target.pending == 0 && after.target.live == 0 && after.peak_charged == 0);
}

// 5. Two requests racing for the last bytes grant exactly one, and charge exactly that one.
void race_for_the_last_bytes() {
    for (int round = 0; round < 200; ++round) {
        Ledger ledger(u64{100});
        std::vector<Reservation> got(2);
        std::vector<std::thread> clients;
        for (int i = 0; i < 2; ++i) {
            clients.emplace_back([&, i] { got[static_cast<std::size_t>(i)] = ledger.reserve(Pool::target, u64{60}, ample); });
        }
        for (auto& t : clients) t.join();
        const int ok = static_cast<int>((got[0].status == Status::ok) + (got[1].status == Status::ok));
        assert(ok == 1);
        const auto s = ledger.snapshot();
        assert(s.target.pending == 60 && s.target.denied == 1 && s.peak_charged == 60);
    }
}

// 6 and 7. Exact boundary, and a rejection never becomes the peak.
void boundary_and_peak() {
    Ledger ledger(u64{100});
    const auto a = ledger.reserve(Pool::target, u64{60}, ample);
    assert(a.status == Status::ok && ledger.publish(a.ticket));
    assert(ledger.snapshot().peak_charged == 60);
    assert(ledger.reserve(Pool::target, u64{41}, ample).status == Status::explicit_cap);
    assert(ledger.snapshot().peak_charged == 60);       // the refused 41 never counted
    const auto b = ledger.reserve(Pool::target, u64{40}, ample); // exactly the remaining 40
    assert(b.status == Status::ok);
    assert(ledger.snapshot().peak_charged == 100);
    assert(ledger.reserve(Pool::target, u64{1}, ample).status == Status::explicit_cap);
}

// 8. An overflowing request is a rejection, not a crash, and charges nothing.
void overflow_is_a_rejection() {
    Ledger ledger(kMax);
    const auto first = ledger.reserve(Pool::target, u64{1}, ample);   // 1 byte charged
    assert(first.status == Status::ok && first.ticket != 0);
    const auto before = ledger.snapshot();
    // live (1) plus this request (max) cannot be represented: a rejection, not a wrap-around
    const auto r = ledger.reserve(Pool::target, kMax, ample);
    assert(r.status == Status::arithmetic_overflow && r.ticket == 0);
    const auto s = ledger.snapshot();
    assert(s.target.pending == before.target.pending && s.target.live == before.target.live);
    assert(s.target.denied == before.target.denied + 1);
    assert(ledger.reserve(Pool::target, u64{0}, ample).ticket == 0);   // zero bytes stays a no-op
    assert(ledger.snapshot().target.denied == before.target.denied + 1);
}

// Transparency: an unbounded cap admits everything, with the request's own bytes, in order.
void unbounded_cap_changes_nothing() {
    Ledger ledger(kMax / 4);
    const std::vector<u64> sizes{1, 60, 40, 7, 999, 1, 250000, 3};
    std::vector<Ticket> tickets;
    u64 expected = 0;
    for (const auto bytes : sizes) {
        const auto r = ledger.reserve(Pool::target, bytes, ample);
        assert(r.status == Status::ok && r.ticket != 0);
        tickets.push_back(r.ticket);
        expected += bytes;
    }
    for (std::size_t i = 1; i < tickets.size(); ++i) assert(tickets[i] > tickets[i - 1]); // order kept
    const auto s = ledger.snapshot();
    assert(s.target.pending == expected && s.target.denied == 0 && s.target.live == 0);
    assert(s.peak_charged == expected);
    for (const auto t : tickets) assert(ledger.publish(t));
    const auto live = ledger.snapshot();
    assert(live.target.live == expected && live.target.pending == 0);
    for (const auto t : tickets) assert(ledger.unpin(t, true));
    const auto done = ledger.snapshot();
    assert(done.target.live == 0 && done.target.pending == 0 && done.target.denied == 0);
}

} // namespace

int main() {
    rejection_is_atomic();
    rejection_is_local();
    reasons_are_distinguishable();
    rejections_leak_nothing();
    race_for_the_last_bytes();
    boundary_and_peak();
    overflow_is_a_rejection();
    unbounded_cap_changes_nothing();
    std::cout << "host admission: rejection is atomic, local, distinguishable and stateless; "
                 "200 last-byte races granted exactly one; exact boundary held; unbounded cap admitted "
                 "everything in order\n";
}
