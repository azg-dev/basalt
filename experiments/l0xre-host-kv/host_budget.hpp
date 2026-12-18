#pragma once

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>

namespace basalt::experiment::host_kv {

// Bytes per complete backing allocation, including that allocation's format-specific
// padding. Count only simultaneous new allocations; current is an existing total.
struct AllocationClass {
    std::uint64_t bytes;
    std::uint64_t copies;
};

constexpr std::optional<std::uint64_t> total(std::initializer_list<AllocationClass> classes) {
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t sum = 0;
    for (const auto [bytes, copies] : classes) {
        if (bytes != 0 && copies > (max - sum) / bytes) return std::nullopt;
        sum += bytes * copies;
    }
    return sum;
}

enum class Status { ok, arithmetic_overflow, explicit_cap, ram_headroom, pin_allowance, unavailable_ram };

struct Inputs {
    std::uint64_t live_kv_bytes;             // already pinned in this engine's KV backing pool
    std::uint64_t live_other_kv_bytes;       // non-pinned KV included in the same configured cap
    std::optional<std::uint64_t> absolute_kv_cap;
    std::optional<std::uint64_t> current_ram_available; // OS/cgroup RAM remaining now, not the physical total
    std::uint64_t ram_reserve;
    std::optional<std::uint64_t> remaining_pin_allowance; // driver/platform remaining, not the total quota
};

struct Decision {
    Status status;
    std::uint64_t new_kv_bytes;
    std::uint64_t new_pin_bytes;
};

// A pure preflight, neither a reservation nor a claim a pin will succeed. Current memory
// readings already account for live allocations, so don't charge them twice there.
constexpr Decision assess(Inputs in, std::initializer_list<AllocationClass> new_pinned,
                         std::initializer_list<AllocationClass> new_pageable = {}) {
    const auto pin = total(new_pinned);
    const auto pag = total(new_pageable);
    if (!pin || !pag) return {Status::arithmetic_overflow, 0, 0};
    const auto added = total({{*pin, 1}, {*pag, 1}});
    const auto aggregate = total({{in.live_kv_bytes, 1}, {in.live_other_kv_bytes, 1}, {*pin, 1}, {*pag, 1}});
    if (!added || !aggregate) return {Status::arithmetic_overflow, 0, 0};
    auto out = Decision{Status::ok, *added, *pin};
    if (in.absolute_kv_cap && *aggregate > *in.absolute_kv_cap) out.status = Status::explicit_cap;
    else if (*added && !in.current_ram_available) out.status = Status::unavailable_ram;
    else if (*added && (*in.current_ram_available < in.ram_reserve ||
                        *added > *in.current_ram_available - in.ram_reserve)) out.status = Status::ram_headroom;
    else if (in.remaining_pin_allowance && *pin > *in.remaining_pin_allowance) out.status = Status::pin_allowance;
    return out;
}

} // namespace basalt::experiment::host_kv
