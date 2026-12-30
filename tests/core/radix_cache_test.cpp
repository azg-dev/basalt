// tests/core/radix_cache_test.cpp - the token trie behind shared prefixes: a split where two requests diverge, the
// longest match, a rewind to a turn boundary, LRU eviction that keeps a prefix others are reached through, and the
// reuse an agent loop gets out of it against whole-conversation matching (no GPU).
#include "basalt/core/radix_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-96s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

std::vector<int32_t> seq(int32_t from, size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = from + (int32_t) i;
    return v;
}

std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
}  // namespace

int main() {
    using basalt::core::RadixCache;
    using basalt::core::RadixMatch;

    // ---- a split where two requests diverge, and the longest match on each
    {
        RadixCache c;
        const std::vector<int32_t> a = seq(1, 100);            // turn 1: 100 tokens
        const std::vector<int32_t> b = cat(a, seq(101, 50));   // turn 2 continues it: 150
        const std::vector<int32_t> c2 = cat(a, seq(201, 30));  // the same turn 2, a different answer: 130
        const std::vector<int32_t> d = cat(seq(1, 60), seq(901, 5));  // a tool result rewritten inside turn 1: 65

        check(c.match(a.data(), a.size()).length == 0, "an empty cache matches nothing");
        check(c.match(a.data(), a.size()).resume == RadixCache::kNoPayload, "an empty cache has nothing to resume");

        c.insert(a.data(), a.size(), 1, 1000, {a.size()});
        RadixMatch m = c.match(a.data(), a.size());
        check(m.length == 100 && m.payload == 1 && m.resume == 1 && m.resume_length == 100,
              "the first conversation matches whole, with its own payload");
        check(m.turn_ends == 1, "its one turn boundary is counted");
        check(c.nodes() == 2 && c.depth() == 100, "root plus one span of 100 tokens");

        c.insert(b.data(), b.size(), 2, 1000, {a.size(), b.size()});
        m = c.match(b.data(), b.size());
        check(m.length == 150 && m.payload == 2 && m.turn_ends == 2, "a longer conversation matches whole, two turns");
        check(c.match(a.data(), a.size()).payload == 1, "the shorter one still matches its own payload");
        check(c.nodes() == 3, "a continuation appends one span, no split");

        c.insert(c2.data(), c2.size(), 3, 1000, {a.size(), c2.size()});
        m = c.match(c2.data(), c2.size());
        check(m.length == 130 && m.payload == 3, "a branch under the same turn 1 matches its own payload");
        check(c.nodes() == 4, "a second branch under turn 1 is one more span");
        check(c.match(b.data(), b.size()).length == 150, "the first branch is untouched");

        c.insert(d.data(), d.size(), 4, 1000, {});
        check(c.match(d.data(), d.size()).length == 65 && c.match(d.data(), d.size()).payload == 4,
              "a rewrite inside turn 1 matches up to where it diverges and carries its own payload");
        m = c.match(d.data(), d.size());
        check(m.resume == 4, "a full match resumes from its own payload");
        const std::vector<int32_t> e = cat(seq(1, 60), seq(950, 5));   // the same rewrite, never saved
        m = c.match(e.data(), e.size());
        check(m.length == 60 && m.resume == RadixCache::kNoPayload,
              "an unsaved request after the same rewrite matches 60 tokens and has no payload to resume from");
        check(c.nodes() == 6, "the split made a middle span, the old tail, and the new branch");
        check(c.match(a.data(), a.size()).length == 100 && c.match(a.data(), a.size()).payload == 1,
              "the split left turn 1's payload where it was");
    }

    // ---- a rewind to a turn boundary: drop the turn the request is in, or more
    {
        RadixCache c;
        const std::vector<int32_t> a = seq(1, 100);
        const std::vector<int32_t> b = cat(a, seq(101, 50));
        c.insert(a.data(), a.size(), 1, 1000, {100});
        c.insert(b.data(), b.size(), 2, 1000, {100, 150});

        RadixMatch r = c.rewind(b.data(), b.size(), 1);
        check(r.length == 100 && r.payload == 1, "rewind 1 from the end of turn 2 resumes at the end of turn 1");
        r = c.rewind(b.data(), b.size(), 2);
        check(r.length == 0 && r.resume == RadixCache::kNoPayload, "rewind 2 from two turns keeps nothing");
        r = c.rewind(a.data(), a.size(), 1);
        check(r.length == 0, "rewind 1 from a one-turn conversation keeps nothing");

        // a request that stops in the middle of turn 2: the last full boundary is still the place to resume
        const std::vector<int32_t> half = cat(a, seq(101, 20));
        r = c.rewind(half.data(), half.size(), 1);
        check(r.length == 100 && r.payload == 1, "rewind 1 from inside turn 2 resumes at the end of turn 1");
        r = c.rewind(half.data(), half.size(), 0);
        check(r.length == 120 && r.resume == 1, "rewind 0 is the plain match: 120 tokens, resumable at 100");
    }

    // ---- eviction: least recently used first, and never a payload whose tokens lead to another
    {
        RadixCache c(250);
        const std::vector<int32_t> p1 = {10}, p2 = {20}, p3 = {30}, p4 = {40};
        c.insert(p1.data(), 1, 1, 100);
        c.insert(p2.data(), 1, 2, 100);
        check(c.payloads() == 2 && c.payload_bytes() == 200, "two payloads inside the budget");
        c.insert(p3.data(), 1, 3, 100);
        check(c.payloads() == 2 && c.payload_bytes() == 200, "the third over the budget evicts the least recently used");
        check(c.match(p1.data(), 1).payload == RadixCache::kNoPayload, "the oldest is the one that went");
        check(c.match(p2.data(), 1).payload == 2 && c.match(p3.data(), 1).payload == 3, "the newer two stayed");

        check(c.touch(2), "a payload that was used is found");
        check(!c.touch(99), "an id nobody saved is not");
        c.insert(p4.data(), 1, 4, 100);
        check(c.match(p2.data(), 1).payload == 2, "a touched payload outlives one inserted after it");
        check(c.match(p3.data(), 1).payload == RadixCache::kNoPayload, "the untouched older one went");
        check(c.match(p4.data(), 1).payload == 4, "the newest stayed");
    }

    // a payload on a node with children is the way to those children: it stays, and its prefix is still resumable
    {
        RadixCache c(1000);
        const std::vector<int32_t> a = seq(1, 100);
        const std::vector<int32_t> b = cat(a, seq(101, 50));
        c.insert(a.data(), a.size(), 1, 1000, {100});
        c.insert(b.data(), b.size(), 2, 1000, {100, 150});
        check(c.payloads() == 1 && c.payload_bytes() == 1000, "over the budget, the childless tail went and the prefix stayed");
        RadixMatch m = c.match(b.data(), b.size());
        check(m.length == 150 && m.payload == RadixCache::kNoPayload && m.resume == 1 && m.resume_length == 100,
              "the long conversation resumes from the prefix that is still held");
    }

    // ---- what an agent loop gets out of it, against matching whole conversations
    {
        RadixCache c(1u << 20);
        const std::vector<int32_t> header = seq(1000, 20);
        std::vector<std::vector<int32_t>> requests;
        std::vector<int32_t> convo = header;
        for (int turn = 0; turn < 12; ++turn) {
            convo = cat(convo, seq(2000 + 100 * turn, 30));
            requests.push_back(convo);   // the request as sent this turn
            convo.back() = -1 - turn;    // the tool result replaces the last placeholder before the next turn
        }
        size_t exact_read = 0, radix_read = 0, exact_reused = 0, radix_reused = 0;
        std::vector<std::vector<int32_t>> seen;
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto& q = requests[i];
            size_t reuse = 0;
            for (const auto& s : seen) {   // whole-conversation matching: only an identical request is reused
                if (s.size() == q.size() && std::equal(s.begin(), s.end(), q.begin())) reuse = q.size();
            }
            exact_read += q.size() - reuse;
            exact_reused += reuse;
            const RadixMatch m = c.match(q.data(), q.size());
            radix_read += q.size() - m.length;
            radix_reused += m.length;
            seen.push_back(q);
            std::vector<size_t> ends;
            for (size_t t = header.size(); t < q.size(); t += 30) ends.push_back(t);
            c.insert(q.data(), q.size(), (int32_t) i, 4096, ends);
        }
        check(exact_reused == 0, "a loop that rewrites one token per turn reuses nothing whole-conversation");
        check(radix_reused * 100 >= (radix_reused + radix_read) * 80,
              "the trie reuses at least 80% of the tokens the loop would read again");
        check(radix_read * 4 < exact_read, "and reads less than a quarter of what the exact match reads");
    }

    std::printf(g_fail == 0 ? "radix_cache_test: all ok\n" : "radix_cache_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
