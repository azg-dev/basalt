// basalt/program/nonfinite_guard.hpp - what to do when a step's logits come back with no finite value in them.
//
// The sampler already refuses a NaN or -inf logit: neither wins a `>`, so a token that is not finite is never picked
// (src/kernels/cuda/sampler.cu). That is the right rule per logit and it is why a single bad value costs nothing. It
// says nothing about the case where every logit is bad, which is what a poisoned prompt state looks like: the head
// reads garbage, the sampler returns its sentinel, and the caller writes a token nobody chose. Halcyon's #879/#963
// guard calls that out and retries once with the bad state dropped (PolyStrata's Mode B). This is that decision as a
// pure function, so the decode loop can make it without the GPU and a test can pin it.
#pragma once

#include <cstddef>

namespace basalt::program {

enum class NonfiniteVerdict {
    ok,      ///< at least one finite logit: sample as usual
    retry,   ///< no finite logit and a retry is left: drop the step's state and read the prompt again
    fail,    ///< no finite logit and no retry left: report an error instead of writing a token nobody chose
};

struct NonfiniteCheck {
    NonfiniteVerdict verdict = NonfiniteVerdict::ok;
    size_t nonfinite = 0;   ///< how many logits were NaN or infinite
    size_t first = 0;       ///< the index of the first one, for the message; 0 when there is none
    const char* why = "";   ///< one line, ready for the log
};

/// Decides a step from its logits. `retries_left` is what the caller has already budgeted for this request (one is
/// what halcyon uses: the same prompt read again with the poisoned state dropped, which is enough for a bad KV row and
/// not for a bad weight).
inline NonfiniteCheck check_logits(const float* logits, size_t n, int retries_left) {
    NonfiniteCheck r;
    if (n == 0) {
        r.verdict = NonfiniteVerdict::fail;
        r.why = "no logits: the head returned nothing";
        return r;
    }
    size_t finite = 0;
    bool seen = false;
    for (size_t i = 0; i < n; ++i) {
        const float x = logits[i];
        // NaN fails every comparison, and an infinity is not a value the sampler may pick.
        const bool ok = x == x && x != __builtin_inff() && x != -__builtin_inff();
        if (ok) {
            ++finite;
            continue;
        }
        ++r.nonfinite;
        if (!seen) {
            r.first = i;
            seen = true;
        }
    }
    if (finite > 0) {
        r.verdict = NonfiniteVerdict::ok;
        if (r.nonfinite > 0) r.why = "some logits are not finite; the sampler never picks them";
        return r;
    }
    if (retries_left > 0) {
        r.verdict = NonfiniteVerdict::retry;
        r.why = "no finite logit: the step's state is dropped and the prompt read again";
        return r;
    }
    r.verdict = NonfiniteVerdict::fail;
    r.why = "no finite logit and no retry left: the head produced nothing a sampler could pick";
    return r;
}

}  // namespace basalt::program
