// src/core/radix_cache.cpp - see basalt/core/radix_cache.hpp.
#include "basalt/core/radix_cache.hpp"

#include <algorithm>
#include <limits>

namespace basalt::core {

namespace {
constexpr int32_t kNone = -1;
}

int32_t RadixCache::find_child(int32_t node, int32_t first) const {
    const auto& kids = nodes_[(size_t) node].children;
    const auto it = kids.find(first);
    return it == kids.end() ? kNone : it->second;
}

size_t RadixCache::payloads() const {
    size_t n = 0;
    for (const Node& x : nodes_) n += x.payload != kNoPayload ? 1 : 0;
    return n;
}

size_t RadixCache::depth() const {
    size_t d = 0;
    for (const Node& x : nodes_) d = std::max(d, x.length);
    return d;
}

void RadixCache::clear() {
    nodes_.clear();
    nodes_.push_back(Node{});
    payload_node_.clear();
    payload_bytes_ = 0;
    clock_ = 0;
}

// Splits `node` so its first `at` tokens become a node of their own, the middle, which takes the old node's place in
// its parent and keeps the tail as its only child. The payload stays on the tail: its tokens did not change.
int32_t RadixCache::split(int32_t node, size_t at) {
    const size_t base = nodes_[(size_t) node].length - nodes_[(size_t) node].tokens.size();
    std::vector<int32_t> tail(nodes_[(size_t) node].tokens.begin() + (std::ptrdiff_t) at,
                              nodes_[(size_t) node].tokens.end());
    const int32_t parent = nodes_[(size_t) node].parent;
    std::vector<size_t> moved;
    std::vector<size_t> kept;
    for (size_t t : nodes_[(size_t) node].turn_ends) (t <= base + at ? kept : moved).push_back(t);
    const int32_t first_tail = tail.front();

    Node middle;
    middle.tokens.assign(nodes_[(size_t) node].tokens.begin(), nodes_[(size_t) node].tokens.begin() + (std::ptrdiff_t) at);
    middle.parent = parent;
    middle.length = base + at;
    middle.turn_ends = std::move(kept);
    middle.children[first_tail] = node;

    nodes_[(size_t) node].tokens = std::move(tail);
    nodes_[(size_t) node].parent = (int32_t) nodes_.size();
    nodes_[(size_t) node].turn_ends = std::move(moved);
    nodes_.push_back(std::move(middle));
    const int32_t mid = (int32_t) nodes_.size() - 1;
    if (parent >= 0) nodes_[(size_t) parent].children[nodes_[(size_t) mid].tokens.front()] = mid;
    return mid;
}

// Walks the tree along `ids`, stopping at `limit` tokens or where the tree stops agreeing with the request. Returns the
// match and, when `turns_out` is given, every turn boundary it passed.
RadixMatch RadixCache::walk(const int32_t* ids, size_t n, size_t limit, std::vector<size_t>* turns_out) const {
    RadixMatch m;
    if (nodes_.empty()) return m;
    const size_t stop = std::min(n, limit);
    int32_t cur = 0;
    size_t i = 0;
    int32_t resume = kNoPayload;
    size_t resume_length = 0;
    size_t turns = 0;
    while (i < stop) {
        const int32_t child = find_child(cur, ids[i]);
        if (child < 0) break;
        const Node& c = nodes_[(size_t) child];
        size_t k = 0;
        while (k < c.tokens.size() && i + k < stop && c.tokens[k] == ids[i + k]) ++k;
        for (size_t t : c.turn_ends) {
            if (t > i + k) break;
            ++turns;
            if (turns_out != nullptr) turns_out->push_back(t);
        }
        i += k;
        cur = child;
        if (k < c.tokens.size()) break;   // the request leaves the tree inside this span
        if (c.payload != kNoPayload) {
            resume = c.payload;
            resume_length = c.length;
        }
    }
    m.length = i;
    m.turn_ends = turns;
    const Node& at = nodes_[(size_t) cur];
    if (at.payload != kNoPayload && at.length == i) {
        m.payload = at.payload;
        m.resume = at.payload;
        m.resume_length = at.length;
    } else {
        m.payload = kNoPayload;
        m.resume = resume;
        m.resume_length = resume_length;
    }
    return m;
}

RadixMatch RadixCache::match(const int32_t* ids, size_t n) const { return walk(ids, n, n, nullptr); }

RadixMatch RadixCache::rewind(const int32_t* ids, size_t n, size_t turns) const {
    std::vector<size_t> ends;
    const RadixMatch m = walk(ids, n, n, &ends);
    if (turns == 0) return m;
    // The turn the request is in starts at the last boundary before its end (or at 0); `turns` 1 cuts back to that
    // start, 2 to the one before it, and so on. Fewer starts than turns asked for means nothing is kept.
    std::vector<size_t> starts;
    for (size_t b : ends)
        if (b < m.length) starts.push_back(b);
    const size_t cut = starts.size() < turns ? 0 : starts[starts.size() - turns];
    RadixMatch r = walk(ids, n, cut, nullptr);
    r.length = std::min(r.length, cut);
    r.turn_ends = (size_t) std::count_if(ends.begin(), ends.end(), [cut](size_t b) { return b <= cut; });
    return r;
}

RadixEntry RadixCache::insert(const int32_t* ids, size_t n, int32_t payload, size_t bytes,
                              const std::vector<size_t>& turn_ends) {
    RadixEntry out;
    if (nodes_.empty()) nodes_.push_back(Node{});
    if (n == 0 || payload == kNoPayload) return out;

    int32_t cur = 0;
    size_t i = 0;
    while (i < n) {
        const int32_t child = find_child(cur, ids[i]);
        if (child < 0) break;
        const Node& c = nodes_[(size_t) child];
        size_t k = 0;
        while (k < c.tokens.size() && i + k < n && c.tokens[k] == ids[i + k]) ++k;
        if (k == c.tokens.size()) {
            i += k;
            cur = child;
            continue;
        }
        cur = split(child, k);   // the middle holds what both agree on; the request continues from there
        i += k;
        break;
    }

    int32_t node = cur;
    if (i < n) {
        Node leaf;
        leaf.tokens.assign(ids + i, ids + n);
        leaf.parent = cur;
        leaf.length = n;
        for (size_t t : turn_ends)
            if (t > i && t <= n) leaf.turn_ends.push_back(t);
        node = (int32_t) nodes_.size();
        nodes_.push_back(std::move(leaf));
        nodes_[(size_t) cur].children[ids[i]] = node;
    } else {
        std::vector<size_t>& have = nodes_[(size_t) node].turn_ends;
        for (size_t t : turn_ends)
            if (t == n && std::find(have.begin(), have.end(), t) == have.end()) have.push_back(t);
        std::sort(have.begin(), have.end());
    }

    // One payload per node, one node per payload: a payload saved again elsewhere leaves its old node.
    if (nodes_[(size_t) node].payload != kNoPayload) {
        payload_bytes_ -= nodes_[(size_t) node].bytes;
        payload_node_.erase(nodes_[(size_t) node].payload);
    }
    const auto old = payload_node_.find(payload);
    if (old != payload_node_.end() && old->second != node) {
        Node& was = nodes_[(size_t) old->second];
        payload_bytes_ -= was.bytes;
        was.payload = kNoPayload;
        was.bytes = 0;
    }
    Node& now = nodes_[(size_t) node];
    now.payload = payload;
    now.bytes = bytes;
    now.last_use = ++clock_;
    payload_node_[payload] = node;
    payload_bytes_ += bytes;

    if (budget_ > 0 && payload_bytes_ > budget_) evict();

    out.payload = payload;
    out.length = nodes_[(size_t) node].length;
    out.last_use = nodes_[(size_t) node].last_use;
    out.bytes = nodes_[(size_t) node].bytes;
    return out;
}

bool RadixCache::touch(int32_t payload) {
    const auto it = payload_node_.find(payload);
    if (it == payload_node_.end()) return false;
    nodes_[(size_t) it->second].last_use = ++clock_;
    return true;
}

size_t RadixCache::evict() {
    size_t dropped = 0;
    while (payload_bytes_ > budget_) {
        // A payload whose node has children stays: those tokens are the prefix its children are reached through.
        int32_t victim = kNone;
        uint64_t oldest = std::numeric_limits<uint64_t>::max();
        for (size_t k = 0; k < nodes_.size(); ++k) {
            const Node& x = nodes_[k];
            if (x.payload == kNoPayload || !x.children.empty()) continue;
            if (x.last_use < oldest) {
                oldest = x.last_use;
                victim = (int32_t) k;
            }
        }
        if (victim == kNone) break;   // nothing left that may go
        Node& v = nodes_[(size_t) victim];
        payload_bytes_ -= v.bytes;
        payload_node_.erase(v.payload);
        v.payload = kNoPayload;
        v.bytes = 0;
        ++dropped;
    }
    return dropped;
}

}  // namespace basalt::core
