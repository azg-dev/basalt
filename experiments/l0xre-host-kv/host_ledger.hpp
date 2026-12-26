#pragma once

#include "host_budget.hpp"
#include <map>
#include <mutex>

namespace basalt::experiment::host_kv {

enum class Pool : unsigned { target, draft };
using Ticket = std::uint64_t;
struct Counts {
    std::uint64_t pending = 0, live = 0, peak_live = 0;
    std::uint64_t denied = 0, allocation_failures = 0, unpin_failures = 0;
};
struct Snapshot {
    std::uint64_t peak_charged = 0; // maximum simultaneous live plus reserved, not a driver RSS measure
    Counts target{}, draft{};
};
struct Reservation {
    Status status;
    Ticket ticket; // zero on denial or zero-byte no-op
};

// An offline model for the direct QSA backing pool only. It does not own CUDA pointers.
// A failed pin rolls back only once cleanup is known complete. A failed free must remain charged.
class Ledger {
public:
    explicit Ledger(std::uint64_t cap): cap_(cap) {}

    // The provider is called under the lock, must not re-enter, and reports available RAM and optional
    // remaining pin allowance now, not total physical memory. Pending bytes may already be reflected
    // in the driver sample while a pin is being published, so counting them here is conservative.
    template<class ReadLimits>
    Reservation reserve(Pool pool, std::uint64_t bytes, ReadLimits read_limits) {
        std::lock_guard<std::mutex> lock(mu_);
        auto& c = counters(pool);
        if (bytes == 0) return {Status::ok, 0};
        auto in = read_limits();
        const auto pending = snap_.target.pending + snap_.draft.pending;
        const auto live = snap_.target.live + snap_.draft.live;
        in.live_kv_bytes = live + pending;
        in.live_other_kv_bytes = 0;
        in.absolute_kv_cap = cap_;
        if (in.current_ram_available) in.current_ram_available = minus_floor(*in.current_ram_available, pending);
        if (in.remaining_pin_allowance) in.remaining_pin_allowance = minus_floor(*in.remaining_pin_allowance, pending);
        const auto d = assess(in, {{bytes, 1}});
        if (d.status != Status::ok || next_ == 0) {
            bump(c.denied);
            return {d.status == Status::ok ? Status::arithmetic_overflow : d.status, 0};
        }
        const auto id = next_;
        items_.emplace(id, Entry{pool, bytes, Phase::reserved});
        ++next_;
        c.pending += bytes;
        const auto charge = live + pending + bytes;
        if (snap_.peak_charged < charge) snap_.peak_charged = charge;
        return {Status::ok, id};
    }

    bool publish(Ticket id) { // only after pin and mapping succeed
        std::lock_guard<std::mutex> lock(mu_);
        const auto i = items_.find(id);
        if (i == items_.end() || i->second.phase != Phase::reserved) return false;
        auto& e = i->second;
        auto& c = counters(e.pool);
        c.pending -= e.bytes;
        c.live += e.bytes;
        if (c.peak_live < c.live) c.peak_live = c.live;
        e.phase = Phase::live;
        return true;
    }

    bool failed_allocation(Ticket id, bool cleanup_complete) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto i = items_.find(id);
        if (i == items_.end() || i->second.phase != Phase::reserved) return false;
        auto& c = counters(i->second.pool);
        bump(c.allocation_failures);
        if (cleanup_complete) {
            c.pending -= i->second.bytes;
            items_.erase(i);
        } else {
            i->second.phase = Phase::cleanup_pending;
        }
        return true;
    }

    bool finish_failed_cleanup(Ticket id) { // only after the retained pin was freed
        std::lock_guard<std::mutex> lock(mu_);
        const auto i = items_.find(id);
        if (i == items_.end() || i->second.phase != Phase::cleanup_pending) return false;
        counters(i->second.pool).pending -= i->second.bytes;
        items_.erase(i);
        return true;
    }

    bool unpin(Ticket id, bool success) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto i = items_.find(id);
        if (i == items_.end() || i->second.phase != Phase::live) return false;
        auto& c = counters(i->second.pool);
        if (success) {
            c.live -= i->second.bytes;
            items_.erase(i);
        } else {
            bump(c.unpin_failures);
        }
        return true;
    }

    Snapshot snapshot() const {
        std::lock_guard<std::mutex> lock(mu_);
        return snap_;
    }

private:
    enum class Phase { reserved, live, cleanup_pending };
    struct Entry { Pool pool; std::uint64_t bytes; Phase phase; };
    static std::uint64_t minus_floor(std::uint64_t n, std::uint64_t sub) { return n > sub ? n - sub : 0; }
    static void bump(std::uint64_t& n) { if (n != std::numeric_limits<std::uint64_t>::max()) ++n; }
    Counts& counters(Pool p) { return p == Pool::target ? snap_.target : snap_.draft; }
    const std::uint64_t cap_;
    mutable std::mutex mu_;
    Snapshot snap_{};
    std::map<Ticket, Entry> items_;
    Ticket next_ = 1;
};
} // namespace basalt::experiment::host_kv
