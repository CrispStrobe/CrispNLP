#pragma once
#include "internal.h"
#include "core/json_value.h"
#include <iostream>
#include <set>

namespace crispnlp {
inline std::string surface_signature(const std::string & text, const std::string & language) {
    std::string signature;
    for (auto & token : tokenize(text, language).tokens) {
        auto form = key(token.text, language);
        signature += std::to_string(form.size()) + ":" + form;
    }
    return signature;
}

// Only the text contributes to matching. Ignore label columns even when
// the two splits disagree. Keep the original training row for the learner.
template <class Emit>
void read_examples(const std::string & language, const std::string & format, std::istream & input, Emit emit) {
    std::string raw, text, line;
    auto finish = [&]() {
        if (raw.empty()) return;
        auto signature = surface_signature(text, language);
        if (!signature.empty()) emit(signature, raw);
        raw.clear();
        text.clear();
    };
    if (format != "jsonl" && format != "conllu") throw std::invalid_argument("expected jsonl or conllu");
    size_t through = 0;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            finish();
            through = 0;
            continue;
        }
        raw += line + "\n";
        if (format == "jsonl") {
            auto item = core_json_value::parse(line);
            auto value = item.get("text");
            if (!value || value->kind != core_json_value::value::string_t)
                throw std::invalid_argument("expected JSONL text field");
            text = value->s;
            finish();
        } else if (line.front() != '#') {
            auto row = fields(line);
            if (row.size() != 10) throw std::invalid_argument("expected 10 CoNLL-U columns");
            if (row[0].find('.') != std::string::npos) continue;
            auto dash = row[0].find('-');
            if (dash != std::string::npos)
                through = std::stoul(row[0].substr(dash + 1));
            else if (std::stoul(row[0]) <= through)
                continue;
            text += row[1] + " ";
        }
    }
    if (!input.eof()) throw std::runtime_error("corpus read failed");
    finish();
}

inline void exclude(const std::string & language, const std::string & format, std::istream & train, std::istream & dev,
                    std::ostream & out) {
    std::set<std::string> reserved;
    read_examples(language, format, dev, [&](const auto & s, const auto &) { reserved.insert(s); });
    if (reserved.empty()) throw std::invalid_argument("empty development split");
    size_t kept = 0, excluded = 0;
    read_examples(language, format, train, [&](const auto & s, const auto & raw) {
        if (reserved.count(s)) {
            ++excluded;
            return;
        }
        out << raw;
        if (format == "conllu") out << '\n';
        ++kept;
    });
    if (!kept || !out.flush()) throw std::runtime_error("no disjoint training examples written");
    std::cerr << language << ' ' << format << " kept=" << kept << " dev_overlap=" << excluded
              << " unique_dev=" << reserved.size() << '\n';
}
} // namespace crispnlp
