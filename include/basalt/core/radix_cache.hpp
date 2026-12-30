// basalt/core/radix_cache.hpp - a token-trie of cached prefixes, shared between conversations.
//
// --prompt-cache keeps whole conversation checkpoints: a request is reused only when it matches a parked conversation
// from its first token. An agent loop breaks that in three ordinary ways. A tool call is rewritten with the same
// meaning (a JSON argument reordered), a system or developer message is edited, and a branch is retried from an earlier
// turn. Each one changes the tokens after a point the conversation had already paid for, so the whole checkpoint is
// dropped and the prompt is read again.
//
// This holds the same checkpoints, keyed by their tokens in a radix tree instead of by conversation. A node is one span
// of tokens and the payload saved at its end; a node may have several children, so branches share everything above the
// point they differ. A lookup returns the longest prefix the tree holds and the payload at it, which is what a request
// re-prefills from, and turn boundaries are kept on the nodes so a caller can cut back whole turns.
//
// Pure CPU: no device, no locking, no allocation beyond the nodes and a vector of token spans. The caller owns the
// payloads (a ConversationCheckpoint and the KV that goes with it) and passes its own id.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace basalt::core {

/// What a lookup found: the tokens the tree holds from the start of the request, the payload saved there (kNoPayload
/// when the node has none) and the payload at the deepest ancestor that has one, which is what a caller can resume from.
struct RadixMatch {
    size_t length = 0;              ///< tokens matched from the request's first token
    int32_t payload = -1;           ///< the payload saved at exactly `length`, or -1
    int32_t resume = -1;            ///< the payload at `length` or the deepest ancestor with one, or -1
    size_t resume_length = 0;       ///< the tokens that payload covers
    size_t turn_ends = 0;           ///< turn boundaries at or before `length`
};

/// One cached prefix: a token span, the payload saved at its end, and when it was last used.
struct RadixEntry {
    int32_t payload = -1;
    size_t length = 0;              ///< tokens from the request's first token to the end of this node's span
    uint64_t last_use = 0;
    size_t bytes = 0;               ///< what the caller says the payload costs, for eviction
};

class RadixCache {
public:
    static constexpr int32_t kNoPayload = -1;

    RadixCache() = default;
    explicit RadixCache(size_t byte_budget) : budget_(byte_budget) {}

    /// The longest prefix of `ids` the tree holds. Does not change the tree and does not touch a payload's age.
    RadixMatch match(const int32_t* ids, size_t n) const;

    /// `match`, then the deepest payload at or before the start of the last `turns` turn boundaries: a branch retried
    /// from an earlier turn resumes there instead of at the rewritten tail. `turns` 0 is the same as `match`.
    RadixMatch rewind(const int32_t* ids, size_t n, size_t turns) const;

    /// Saves `payload` for `ids`. `turn_ends` are the token offsets, ascending, where a turn ends (the first token of
    /// the next turn); the last entry may be `n`. Returns the node's entry; an existing node at the same place keeps
    /// its position and takes the new payload.
    RadixEntry insert(const int32_t* ids, size_t n, int32_t payload, size_t bytes,
                      const std::vector<size_t>& turn_ends = {});

    /// Marks a payload as used now, so eviction takes the least recently used first. Returns false when no node holds it.
    bool touch(int32_t payload);

    /// Drops the least recently used payloads until the total is at or under the budget. A payload at a node that has
    /// children stays: its tokens are a prefix other entries still need.
    size_t evict();

    /// Forgets everything. The caller still owns the payloads it saved.
    void clear();

    size_t payload_bytes() const { return payload_bytes_; }
    size_t payloads() const;
    size_t nodes() const { return nodes_.size(); }
    /// Tokens the tree can serve from the first token, the longest path.
    size_t depth() const;

private:
    struct Node {
        std::vector<int32_t> tokens;         ///< this node's span
        std::map<int32_t, int32_t> children; ///< first token of a child's span -> child
        std::vector<size_t> turn_ends;       ///< absolute offsets inside this span where a turn ends
        int32_t payload = kNoPayload;
        size_t bytes = 0;
        uint64_t last_use = 0;
        int32_t parent = -1;
        size_t length = 0;                   ///< tokens from the root to the end of this span
    };

    int32_t find_child(int32_t node, int32_t first) const;
    int32_t split(int32_t node, size_t at);
    RadixMatch walk(const int32_t* ids, size_t n, size_t limit, std::vector<size_t>* turns_out) const;
    size_t depth_of(int32_t node) const { return node < 0 ? 0 : nodes_[(size_t) node].length; }

    std::vector<Node> nodes_;
    std::map<int32_t, int32_t> payload_node_;   ///< payload -> node
    size_t budget_ = 0;
    size_t payload_bytes_ = 0;
    uint64_t clock_ = 0;
};

}  // namespace basalt::core
