// Personal-fork experiment policy; kept CUDA-free so its decision table is host-testable.
#pragma once

#include <cstddef>
#include <string_view>

namespace basalt::models::mistral5 {

enum class PeerPrefillExperiment { off, early, late };

constexpr PeerPrefillExperiment peer_prefill_experiment(std::string_view value) {
    if (value == "early") return PeerPrefillExperiment::early;
    if (value == "late") return PeerPrefillExperiment::late;
    return PeerPrefillExperiment::off;
}

inline constexpr int kPeerAsymMaxRows = 1024;
inline constexpr int kPeerHostMaxReadRows = 24576;

constexpr bool use_x4_prompt_width(bool requested, std::size_t peers, bool supported, bool p2p,
                                   int main_sms, int peer_sms, int read_rows) {
    // SM counts are only a conservative asymmetry heuristic, not a measure of effective PCIe width or speed.
    return requested && peers == 1 && supported && !p2p && peer_sms > 0 && main_sms > 2ll * peer_sms &&
           read_rows > 0 && read_rows <= kPeerHostMaxReadRows;
}

}  // namespace basalt::models::mistral5
