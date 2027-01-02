#include "component_pos.h"
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

namespace crispnlp {
using namespace std;
namespace {
using Rules = map<string, bool>;
using Example = ComponentPos::Example;

string header(const string & lang) {
    if (lang != "ar" && lang != "he") throw invalid_argument("component POS requires Arabic or Hebrew");
    return "CrispNLP-component-pos-1\t" + lang;
}

// Compare whole partitions before consulting either tag. In particular a
// restored letter, a projected article or an absent tag cannot shift a vote.
template <class Visit>
void proposals(const Document & doc, const vector<Component> & parts, Visit visit) {
    for (size_t first = 0; first < parts.size();) {
        size_t begin = first, i = parts[begin].token;
        while (first < parts.size() && parts[first].token == i) ++first;
        const auto & group = doc.words.at(i);
        if (group.size() != first - begin) continue;
        bool same = true;
        for (size_t j = 0; j < group.size(); ++j)
            if (group[j].form != parts[begin + j].text) same = false;
        if (!same) continue;
        const auto & t = doc.native.tokens[i];
        for (size_t j = 0; j < group.size(); ++j) {
            const auto & part = parts[begin + j];
            const auto & old = part.upos;
            const auto & word = group[j];
            const auto & pos = word.upos;
            if (old == pos || !word.dictionary_tag || old.empty() || old == "_" || old == "PUNCT" ||
                old == "SYM" || old == "PROPN" || pos.empty() || pos == "_" || pos == "PUNCT" ||
                pos == "SYM" || pos == "X") continue;
            const string pair = old + ">" + pos;
            const string role = group.size() == 1 ? "single" : !j ? "first" : j + 1 == group.size() ? "last" : "middle";
            vector<string> keys{pair + "/form/" + part.text, pair + "/dep/" + t.dep,
                                pair + "/role/" + role, pair};
            if (any_of(keys.begin(), keys.end(), [](const auto & key) {
                return key.size() > 4096 || key.find_first_of("\r\n\t") != string::npos;
            })) continue;
            visit(begin + j, pos, keys);
        }
    }
}

bool choose(const Rules & rules, const vector<string> & keys) {
    for (const auto & k : keys) {
        auto it = rules.find(k);
        if (it != rules.end()) return it->second;
    }
    return false;
}

// Specific contexts with enough examples can veto a more general rule.
// Neutral examples count toward support but give neither tag a win.
Rules calibrate(const vector<Example> & data, int support, bool detailed, size_t skip) {
    struct Count { int total = 0, net = 0; };
    map<string, Count> counts;
    for (const auto & e : data) {
        if (e.fold == skip) continue;
        for (const auto & k : e.keys) {
            if (!detailed && k != e.keys.back()) continue;
            auto & c = counts[k];
            ++c.total;
            c.net += e.change;
        }
    }
    Rules rules;
    for (const auto & [k, c] : counts)
        if (c.total >= support) rules.emplace(k, c.net >= 3 && 4LL * c.net >= c.total);
    return rules;
}
} // namespace

void ComponentPos::collect(const Document & doc, const Labels & gold, size_t fold, vector<Example> & data) {
    auto parts = doc.components(ComponentMode::LearnedSplits);
    proposals(doc, parts, [&](size_t i, const string & pos, const vector<string> & keys) {
        const auto & p = parts[i];
        auto it = gold.find({p.start_byte, p.end_byte});
        if (it != gold.end()) data.push_back({keys, int(pos == it->second) - int(p.upos == it->second), fold});
    });
}

void ComponentPos::fit(const string & lang, const vector<Example> & data, ostream & out) {
    int best = 0;
    Rules selected;
    for (int support : {8, 4}) {
        for (bool detailed : {false, true}) {
            array<int, 2> net{};
            for (size_t fold = 0; fold < 2; ++fold) {
                auto rules = calibrate(data, support, detailed, fold);
                for (const auto & e : data)
                    if (e.fold == fold && choose(rules, e.keys)) net[fold] += e.change;
            }
            cerr << "component-pos " << support << ' ' << detailed << ' ' << net[0] << ' ' << net[1] << '\n';
            if (net[0] >= 0 && net[1] >= 0 && net[0] + net[1] > best) {
                best = net[0] + net[1];
                selected = calibrate(data, support, detailed, 2);
            }
        }
    }
    out << header(lang) << '\n';
    for (const auto & [key, use] : selected) out << (use ? "+" : "-") << '\t' << key << '\n';
    out << "END\n";
}

void ComponentPos::load(const string & lang, istream & in) {
    string line;
    if (!getline(in, line) || line != header(lang)) throw invalid_argument("wrong component POS model header");
    Rules loaded;
    while (getline(in, line)) {
        if (line == "END") {
            if (in.peek() != istream::traits_type::eof() || in.bad()) break;
            rules.swap(loaded);
            return;
        }
        if (line.size() < 5 || line.size() > 4098 || (line[0] != '+' && line[0] != '-') || line[1] != '\t' ||
            line.find_first_of("\t\r", 2) != string::npos || line.find('>', 3) == string::npos ||
            !loaded.emplace(line.substr(2), line[0] == '+').second) break;
    }
    throw invalid_argument("invalid or incomplete component POS model");
}

void ComponentPos::apply(const Document & doc, vector<Component> & parts) const {
    if (rules.empty()) return;
    proposals(doc, parts, [&](size_t i, const string & pos, const vector<string> & keys) {
        if (choose(rules, keys)) parts[i].upos = pos;
    });
}
} // namespace crispnlp
