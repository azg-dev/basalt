// tests/program/nonfinite_guard_test.cpp - the decision a step makes when its logits carry no finite value: sample,
// retry with the state dropped, or fail (no GPU).
#include "basalt/program/nonfinite_guard.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-88s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
const float kNaN = std::numeric_limits<float>::quiet_NaN();
const float kInf = std::numeric_limits<float>::infinity();
}  // namespace

int main() {
    using basalt::program::check_logits;
    using basalt::program::NonfiniteVerdict;

    const std::vector<float> good = {1.5f, -2.0f, 0.0f, 3.25f};
    auto r = check_logits(good.data(), good.size(), 1);
    check(r.verdict == NonfiniteVerdict::ok && r.nonfinite == 0, "all finite: sample as usual");

    const std::vector<float> one_nan = {1.5f, kNaN, 0.5f};
    r = check_logits(one_nan.data(), one_nan.size(), 1);
    check(r.verdict == NonfiniteVerdict::ok && r.nonfinite == 1 && r.first == 1,
          "one NaN beside finite values: still sample, and it is reported");
    check(std::string(r.why).find("never picks") != std::string::npos, "and the reason says the sampler skips it");

    const std::vector<float> one_inf = {kInf, -1.0f};
    r = check_logits(one_inf.data(), one_inf.size(), 0);
    check(r.verdict == NonfiniteVerdict::ok && r.nonfinite == 1, "an infinity beside a finite value: sample");

    const std::vector<float> all_bad = {kNaN, -kInf, kNaN, kInf};
    r = check_logits(all_bad.data(), all_bad.size(), 1);
    check(r.verdict == NonfiniteVerdict::retry && r.nonfinite == 4 && r.first == 0,
          "nothing finite with a retry left: drop the state and read again");

    r = check_logits(all_bad.data(), all_bad.size(), 0);
    check(r.verdict == NonfiniteVerdict::fail, "nothing finite and no retry left: fail, do not write a token");
    check(std::string(r.why).find("no retry left") != std::string::npos, "the failure says why");

    const std::vector<float> all_inf = {-kInf, -kInf};
    r = check_logits(all_inf.data(), all_inf.size(), 0);
    check(r.verdict == NonfiniteVerdict::fail, "every logit -inf: fail, that is not a choice either");

    r = check_logits(nullptr, 0, 1);
    check(r.verdict == NonfiniteVerdict::fail, "an empty head result: fail rather than retry forever");

    std::printf(g_fail == 0 ? "nonfinite_guard_test: all ok\n" : "nonfinite_guard_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
