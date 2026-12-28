#pragma once
#include "core/py_str.h"
#include "core/unicode_categ.h"
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <string_view>

namespace crispnlp {
inline std::string arabic_unpointed(const std::string & s) {
    std::string result;
    for (auto c : py_str::from_utf8(s)) {
        if (core_unicode::category(c) == core_unicode::CAT_M || c == 0x640) continue;
        py_str::append_utf8(result, c == 0x671 ? 0x627 : c);
    }
    return result;
}

// Distinguish vocalized inflections even when their normalized form is
// identical. Share patterns across stems, keeping affix letters at the edges.
inline void arabic_vocalization(std::vector<std::string> & x, const std::u32string & raw) {
    std::u32string shape, edges;
    bool pointed = false;
    for (auto c : raw) {
        bool mark = core_unicode::category(c) == core_unicode::CAT_M;
        pointed |= mark;
        shape += mark ? c : U'#';
        edges += mark || std::u32string_view(U"اأإآوتنيهةمس").find(c) != std::u32string_view::npos ? c : U'#';
    }
    if (!pointed) return;
    auto first = py_str::to_utf8(raw.substr(0, 2));
    x.push_back("v:" + py_str::to_utf8(shape));
    x.push_back("vA:" + py_str::to_utf8(edges));
    x.push_back("vP:" + first + py_str::to_utf8(shape));
    for (size_t n = 2; n <= 6 && n <= raw.size(); ++n) {
        auto ending = py_str::to_utf8(raw.substr(raw.size() - n));
        x.push_back("vB:" + first + ":" + ending);
        x.push_back("vE:" + py_str::to_utf8(edges.substr(edges.size() - n)));
        x.push_back("vS:" + py_str::to_utf8(edges.substr(0, n)));
    }
}

// Align consonants by longest common subsequence. A script copies positions
// from the input or inserts literal letters, including internal weak letters.
class ArabicPatterns {
    using Word = std::u32string;
    using Script = std::vector<int>;
    std::map<std::string, std::map<Script, size_t>> counts;
    static Script align(const Word & form, const Word & head) {
        int lengths[49][49]{};
        for (size_t i = form.size(); i-- > 0;)
            for (size_t j = head.size(); j-- > 0;)
                lengths[i][j] =
                    form[i] == head[j] ? 1 + lengths[i + 1][j + 1] : std::max(lengths[i + 1][j], lengths[i][j + 1]);
        if (lengths[0][0] < 2) return {};
        Script result;
        for (size_t i = 0, j = 0; j < head.size();) {
            if (i < form.size() && form[i] == head[j]) {
                result.push_back(int(i++));
                ++j;
            } else if (i < form.size() && lengths[i + 1][j] >= lengths[i][j + 1])
                ++i;
            else
                result.push_back(-1 - int(head[j++]));
        }
        return result;
    }
    static std::vector<std::string> keys(const std::string & raw, const Word & form, const std::string & pos) {
        Word vowels, affixes, weak;
        for (auto c : py_str::from_utf8(raw)) {
            if (c == 0x640) continue;
            bool mark = core_unicode::category(c) == core_unicode::CAT_M;
            vowels += mark ? c : U'#';
            weak += mark || std::u32string_view(U"اأإآوىيةءؤئ").find(c) != Word::npos ? c : U'#';
            affixes += mark || std::u32string_view(U"اأإآوىيةءؤئتنسمل").find(c) != Word::npos ? c : U'#';
        }
        auto first = py_str::to_utf8(form.substr(0, 1)), last = py_str::to_utf8(form.substr(form.size() - 1));
        auto shape = py_str::to_utf8(vowels), pattern = py_str::to_utf8(weak);
        std::string prefix = std::to_string(form.size()) + ":";
        auto all = prefix + py_str::to_utf8(affixes);
        prefix += pos + ":";
        return { prefix + "a" + all,          "*" + all,           prefix + "w" + pattern, prefix + "f" + first + shape,
                 prefix + "l" + last + shape, prefix + "v" + shape };
    }

public:
    void observe(const std::string & raw, const std::string & pos, const std::string & lemma) {
        auto form = py_str::from_utf8(arabic_unpointed(raw)), head = py_str::from_utf8(lemma);
        if (form.size() > 48 || head.size() > 48) return;
        auto script = align(form, head);
        if (script.empty()) return;
        for (auto & k : keys(raw, form, pos)) ++counts[k][script];
    }
    std::string predict(const std::string & raw, const std::string & pos) const {
        auto base = arabic_unpointed(raw);
        if (base.empty()) return raw;
        auto form = py_str::from_utf8(base);
        auto patterns = keys(raw, form, pos);
        std::map<Script, int64_t> votes;
        const int importance[] = { 16, 12, 8, 5, 5, 3 };
        for (size_t i = 0; i < patterns.size(); ++i) {
            auto it = counts.find(patterns[i]);
            if (it == counts.end()) continue;
            size_t total = 0;
            for (auto & entry : it->second) total += entry.second;
            for (auto & [script, n] : it->second) votes[script] += 1000 * importance[i] * n / (total + 1);
        }
        if (votes.empty()) return base;
        auto winner =
            std::max_element(votes.begin(), votes.end(), [](auto & a, auto & b) { return a.second < b.second; });
        Word head;
        for (auto instruction : winner->first)
            head += instruction < 0 ? char32_t(-1 - instruction) : form.at(instruction);
        return py_str::to_utf8(head);
    }
};
} // namespace crispnlp
