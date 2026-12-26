#include "host_ledger.hpp"
#include <atomic>
#include <cassert>
#include <iostream>
#include <thread>
#include <vector>

using namespace basalt::experiment::host_kv;
static Inputs ample() { return {0, 0, {}, 1024, 32, {}}; }

int main() {
    Ledger l(100);
    assert(l.reserve(Pool::target, 0, ample).ticket == 0);
    auto a = l.reserve(Pool::target, 60, ample);
    assert(a.status == Status::ok && a.ticket && l.snapshot().target.pending == 60);
    assert(l.reserve(Pool::draft, 41, ample).status == Status::explicit_cap);
    assert(l.publish(a.ticket) && !l.publish(a.ticket));
    auto b = l.reserve(Pool::draft, 40, ample);
    assert(b.status == Status::ok && b.ticket != a.ticket);
    assert(l.failed_allocation(b.ticket, false) && l.snapshot().draft.pending == 40);
    assert(l.reserve(Pool::target, 1, ample).status == Status::explicit_cap);
    assert(!l.publish(b.ticket) && !l.failed_allocation(b.ticket, true));
    assert(l.finish_failed_cleanup(b.ticket) && !l.finish_failed_cleanup(b.ticket));
    assert(l.unpin(a.ticket, false) && l.snapshot().target.live == 60);
    assert(l.reserve(Pool::draft, 41, ample).status == Status::explicit_cap);
    assert(l.unpin(a.ticket, true) && !l.unpin(a.ticket, true));
    auto t = l.snapshot();
    assert(t.target.live == 0 && t.draft.pending == 0 && t.peak_charged == 100);
    assert(t.target.peak_live == 60 && t.target.unpin_failures == 1 && t.draft.denied == 2 && t.draft.allocation_failures == 1);

    Ledger ram(1000);
    const auto ram_limit = [] { return Inputs{0, 0, {}, 100, 20, {}}; };
    const auto pin_limit = [] { return Inputs{0, 0, {}, 100, 20, 65}; };
    a = ram.reserve(Pool::target, 60, ram_limit);
    assert(ram.reserve(Pool::target, 21, ram_limit).status == Status::ram_headroom);
    assert(ram.reserve(Pool::draft, 6, pin_limit).status == Status::pin_allowance);
    assert(ram.publish(a.ticket));
    assert(ram.reserve(Pool::draft, 65, pin_limit).status == Status::ok); // current readings already reflect live
    const auto no_ram = [] { return Inputs{0, 0, {}, {}, 0, {}}; };
    assert(ram.reserve(Pool::target, 1, no_ram).status == Status::unavailable_ram);

    for (int repetition = 0; repetition < 64; ++repetition) {
        Ledger concurrent(100);
        std::atomic<int> admitted{0};
        std::vector<std::thread> clients;
        for (int i = 0; i < 8; ++i) clients.emplace_back([&, i] {
            auto x = concurrent.reserve(i % 2 == 0 ? Pool::target : Pool::draft, 25, ample);
            if (x.status == Status::ok) { assert(concurrent.publish(x.ticket)); ++admitted; }
        });
        for (auto& th : clients) th.join();
        t = concurrent.snapshot();
        assert(admitted == 4 && t.peak_charged == 100 && t.target.live + t.draft.live == 100);
    }
    for (int i = 0; i < 1000; ++i) {
        auto x = l.reserve(Pool::target, 100, ample);
        assert(x.status == Status::ok);
        if (i % 2 == 0) assert(l.publish(x.ticket) && l.unpin(x.ticket, true));
        else assert(l.failed_allocation(x.ticket, true));
    }
    t = l.snapshot();
    assert(t.target.pending == 0 && t.target.live == 0 && t.target.peak_live == 100);
    std::cout << "host ledger: lifecycle, failure retention, caps, 64 contention rounds and 1000 churn cycles passed\n";
}
