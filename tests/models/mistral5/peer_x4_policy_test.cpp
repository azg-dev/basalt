#include "models/mistral5/peer_x4_policy.hpp"

using namespace basalt::models::mistral5;

static_assert(peer_prefill_experiment("") == PeerPrefillExperiment::off);
static_assert(peer_prefill_experiment("off") == PeerPrefillExperiment::off);
static_assert(peer_prefill_experiment("early") == PeerPrefillExperiment::early);
static_assert(peer_prefill_experiment("late") == PeerPrefillExperiment::late);
static_assert(peer_prefill_experiment("1") == PeerPrefillExperiment::off);
static_assert(peer_prefill_experiment("late ") == PeerPrefillExperiment::off);
static_assert(use_x4_prompt_width(true, 1, true, false, 170, 36, 16384));
static_assert(use_x4_prompt_width(true, 1, true, false, 170, 36, 24576));
static_assert(!use_x4_prompt_width(true, 1, true, false, 170, 36, 24577));
static_assert(!use_x4_prompt_width(true, 1, true, false, 170, 36, 0));
static_assert(!use_x4_prompt_width(true, 1, true, false, 170, 0, 16384));
static_assert(!use_x4_prompt_width(true, 1, true, false, 72, 36, 16384));
static_assert(!use_x4_prompt_width(true, 0, true, false, 170, 36, 16384));
static_assert(!use_x4_prompt_width(true, 2, true, false, 170, 36, 16384));
static_assert(!use_x4_prompt_width(true, 1, true, true, 170, 36, 16384));
static_assert(!use_x4_prompt_width(true, 1, false, false, 170, 36, 16384));
static_assert(!use_x4_prompt_width(false, 1, true, false, 170, 36, 16384));

int main() {}
