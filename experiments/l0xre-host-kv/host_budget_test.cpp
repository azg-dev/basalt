#include "host_budget.hpp"
#include <cstdlib>
#include <iostream>
using namespace basalt::experiment::host_kv;

int main() {
    unsigned n = 0;
    auto check = [&](bool passed) {
        if (!passed) { std::cerr << "failed case " << (n + 1) << '\n'; std::exit(1); }
        ++n;
    };
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    check(total({{8, 4}, {4, 1}}) == 36);
    check(total({{0, max}}) == 0);
    check(!total({{max, 2}}));
    check(!total({{max, 1}, {1, 1}}));
    const Inputs exact{30, 10, 100, 75, 15, 42};
    auto ok = assess(exact, {{7, 6}}, {{18, 1}});
    check(ok.status == Status::ok && ok.new_kv_bytes == 60 && ok.new_pin_bytes == 42);
    check(assess(exact, {{43, 1}}, {{18, 1}}).status == Status::explicit_cap);
    check(assess(exact, {{43, 1}}, {{17, 1}}).status == Status::pin_allowance);
    check(assess({30, 10, 200, 74, 15, 42}, {{42, 1}}, {{18, 1}}).status == Status::ram_headroom);
    check(assess({0, 0, {}, 10, 15, {}}, {{1, 1}}).status == Status::ram_headroom);
    check(assess({0, 0, {}, {}, 0, {}}, {{1, 1}}).status == Status::unavailable_ram);
    check(assess({0, 0, 0, {}, 0, 0}, {}).status == Status::ok);
    check(assess({1, 0, {}, max, 0, {}}, {{max, 1}}).status == Status::arithmetic_overflow);
    check(assess({0, 0, {}, max, 0, {}}, {{max, 1}}, {{1, 1}}).status == Status::arithmetic_overflow);
    check(assess({0, 0, {}, max, 0, {}}, {{1, 1}}).status == Status::ok);
    std::cout << n << " host budget cases passed (CPU only)\n";
}
