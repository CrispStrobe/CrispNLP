#include "internal.h"
#include "core/py_str.h"
#include "core/unicode_categ.h"
#include <algorithm>
#include <charconv>
#include <limits>
#include <set>
#include <string_view>

namespace crispnlp {
using namespace std;
namespace {
// Raw forms preserve breathing, accent and case. A normalized lookup
// can still recover a reading after the POS model makes a mistake.
vector<string> lemma_keys(const Example & e, const string & normalized) {
    return { "R:" + e.pos + ":" + e.form, "W:" + e.pos + ":" + normalized, "A:" + e.form, "N:" + normalized };
}
vector<pair<string, size_t>> endings(const u32string & w, const string & pos) {
    vector<pair<string, size_t>> result;
    for (size_t n = min<size_t>(8, w.size()); n >= 1; --n)
        if (n < w.size()) result.emplace_back("S:" + pos + ":" + py_str::to_utf8(w.substr(w.size() - n)), n);
    return result;
}
// Distinguish vocalized inflections even when their normalized form is
// identical. Share patterns across stems, keeping affix letters at the edges.
void vocalization(vector<string> & x, const u32string & raw) {
    u32string shape, edges;
    bool pointed = false;
    for (auto c : raw) {
        bool mark = core_unicode::category(c) == core_unicode::CAT_M;
        pointed |= mark;
        shape += mark ? c : U'#';
        edges += mark || u32string_view(U"اأإآوتنيهةمس").find(c) != u32string_view::npos ? c : U'#';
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

vector<string> attributes(const Example & e, const string & lang) {
    auto form = key(e.form, lang);
    auto left = key(e.left, lang), right = key(e.right, lang);
    vector<string> x{ "p" + e.pos,
                      "w" + form,
                      "r" + e.form,
                      "t" + e.pos + ":" + form,
                      "l" + left,
                      "n" + right,
                      "b" + e.prev + ":" + e.pos,
                      "L" + left + ":" + e.pos,
                      "R" + right + ":" + e.pos,
                      "B" + left + ":" + form,
                      "D" + form + ":" + right };
    auto raw = py_str::from_utf8(e.form);
    if (lang == "ar") vocalization(x, raw);
    auto w = py_str::from_utf8(form);
    for (size_t n = 1; n <= 5 && n <= w.size(); ++n) {
        auto suffix = py_str::to_utf8(w.substr(w.size() - n));
        x.push_back("s" + suffix);
        x.push_back("c" + e.pos + ":" + suffix);
        if (n <= 3) {
            x.push_back("a" + py_str::to_utf8(w.substr(0, n)));
            x.push_back("g" + left + ":" + suffix);
        }
    }
    for (size_t n = 1; n <= 5 && n <= raw.size(); ++n) x.push_back("u" + py_str::to_utf8(raw.substr(raw.size() - n)));
    return x;
}

struct Weight {
    int64_t weight = 0, sum = 0, last = 0;
    void change(int64_t step, int delta) {
        sum += (step - last) * weight;
        last = step;
        weight += delta;
    }
};
// Intern long feature bundles once. Within a token the hot loop only
// adds integer weights. Missing classes stay out of the competition.
using Trainer = map<string, map<size_t, Weight>>;
template <class Table, class Value>
size_t choose(const Table & weights, const vector<string> & x, const vector<string> & labels, Value value) {
    constexpr auto missing = numeric_limits<int64_t>::min();
    vector<int64_t> scores(labels.size(), missing);
    for (const auto & name : x) {
        auto row = weights.find(name);
        if (row == weights.end()) continue;
        for (auto & [id, w] : row->second) {
            if (scores[id] == missing) scores[id] = 0;
            scores[id] += value(w);
        }
    }
    size_t winner = labels.size();
    for (size_t id = 0; id < scores.size(); ++id) {
        if (scores[id] == missing) continue;
        if (winner == labels.size() || scores[id] > scores[winner] ||
            (scores[id] == scores[winner] && labels[id] < labels[winner]))
            winner = id;
    }
    return winner;
}
template <class T> T integer(const string & s) {
    T v{};
    auto end = s.data() + s.size();
    auto r = from_chars(s.data(), end, v);
    if (r.ec != errc{} || r.ptr != end) throw invalid_argument("invalid split model number");
    return v;
}
// Inputs are surface words only. Keep the supervised POS field out of both
// the lexical features and the context at training and inference.
vector<string> pos_attributes(const string & lang, const string & raw, const string & left, const string & right) {
    auto word = key(raw, lang), l = key(left, lang), r = key(right, lang);
    vector<string> x{
        "bias", "w" + word, "r" + raw, "l" + l, "n" + r, "b" + l + ":" + word, "d" + word + ":" + r, "p" + l + ":" + r
    };
    auto text = py_str::from_utf8(word), original = py_str::from_utf8(raw);
    for (size_t n = 1; n <= 5 && n <= text.size(); ++n) {
        auto suffix = py_str::to_utf8(text.substr(text.size() - n));
        x.push_back("s" + suffix);
        if (n <= 3) {
            x.push_back("a" + py_str::to_utf8(text.substr(0, n)));
            x.push_back("L" + l + ":" + suffix);
            x.push_back("R" + r + ":" + suffix);
        }
    }
    for (size_t n = 1; n <= 4 && n <= original.size(); ++n)
        x.push_back("u" + py_str::to_utf8(original.substr(original.size() - n)));
    if (lang == "ar") vocalization(x, original);
    auto prev = py_str::from_utf8(l), next = py_str::from_utf8(r);
    for (size_t n = 1; n <= 2; ++n) {
        if (prev.size() >= n) x.push_back("P" + py_str::to_utf8(prev.substr(prev.size() - n)));
        if (next.size() >= n) x.push_back("N" + py_str::to_utf8(next.substr(0, n)));
    }
    return x;
}

void fit_classifier(const vector<Example> & samples, const vector<vector<string>> & x, ostream & out, bool pos) {
    // Lazy averaged multiclass perceptron. The lemma is deliberately
    // absent from the input, so training never sees a privileged lemma.
    set<string> names;
    for (auto & e : samples) names.insert(pos ? e.pos : e.feats);
    vector<string> labels(names.begin(), names.end());
    Trainer weights;
    int64_t step = 0;
    for (int pass = 0; pass < 5; ++pass) {
        for (size_t i = 0; i < samples.size(); ++i) {
            size_t gold =
                lower_bound(labels.begin(), labels.end(), pos ? samples[i].pos : samples[i].feats) - labels.begin();
            auto guess = choose(weights, x[i], labels, [](const Weight & w) { return w.weight; });
            if (guess != gold)
                for (auto & name : x[i]) {
                    weights[name][gold].change(step, 1);
                    if (guess != labels.size()) weights[name][guess].change(step, -1);
                }
            ++step;
        }
    }
    for (auto & [name, row] : weights)
        for (auto & [label, w] : row) {
            w.change(step, 0);
            if (w.sum) out << "F\t" << name << '\t' << labels[label] << '\t' << w.sum << '\n';
        }
    if (!out) throw runtime_error("cannot write split model");
}
} // namespace

void fit_split(const string & lang, const vector<Example> & samples, ostream & out) {
    using Change = pair<size_t, string>;
    map<string, map<Change, size_t>> counts;
    vector<vector<string>> x;
    for (auto & e : samples) {
        for (auto & name : lemma_keys(e, key(e.form, lang))) ++counts[name][{ 0, e.lemma }];
        auto w = py_str::from_utf8(e.form), l = py_str::from_utf8(e.lemma);
        size_t common = 0;
        while (common < w.size() && common < l.size() && w[common] == l[common]) ++common;
        Change edit{ w.size() - common, py_str::to_utf8(l.substr(common)) };
        for (auto & [name, length] : endings(w, e.pos))
            if (common >= 2 && edit.first <= length) ++counts[name][edit];
        x.push_back(attributes(e, lang));
    }
    out << "CrispNLP-split-1\t" << lang << '\n';
    for (auto & [name, options] : counts) {
        auto best = options.begin();
        size_t total = 0;
        for (auto it = options.begin(); it != options.end(); ++it) {
            total += it->second;
            if (it->second > best->second) best = it;
        }
        if (name[0] == 'S' && (best->second < 3 || best->second * 4 < total * 3)) continue;
        if (best->second * 2 <= total) continue;
        out << "L\t" << name << '\t' << best->first.first << '\t' << best->first.second << '\n';
    }
    fit_classifier(samples, x, out, false);
}

void fit_pos(const string & lang, const vector<Example> & samples, ostream & out) {
    vector<vector<string>> x;
    for (const auto & e : samples) x.push_back(pos_attributes(lang, e.form, e.left, e.right));
    out << "CrispNLP-pos-1\t" << lang << '\n';
    fit_classifier(samples, x, out, true);
}
string SplitModel::tag(const string & lang, const string & form, const string & left, const string & right) const {
    auto id = choose(features, pos_attributes(lang, form, left, right), labels, [](int64_t w) { return w; });
    return id < labels.size() ? labels[id] : string{};
}

void SplitModel::load(istream & in) {
    string line;
    map<string, size_t> ids;
    while (getline(in, line)) {
        auto f = fields(line);
        if (f.size() == 4 && !f[1].empty()) {
            if (f[0] == "L" && f[1].size() > 2 && f[1][1] == ':' && string("RWANS").find(f[1][0]) != string::npos) {
                auto remove = integer<size_t>(f[2]);
                if ((f[1][0] == 'S' ? remove <= 8 : remove == 0 && !f[3].empty()) &&
                    lemmas.emplace(f[1], Edit{ remove, f[3] }).second)
                    continue;
            } else if (f[0] == "F" && !f[2].empty()) {
                auto weight = integer<int64_t>(f[3]);
                auto [it, inserted] = ids.emplace(f[2], labels.size());
                if (inserted) labels.push_back(f[2]);
                if (weight >= -(1LL << 55) && weight <= (1LL << 55) &&
                    features[f[1]].emplace(it->second, weight).second)
                    continue;
            }
        }
        throw invalid_argument("bad split model row");
    }
    if (!in.eof() || features.empty()) throw invalid_argument("incomplete split model");
}
Reading SplitModel::predict(const string & lang, const Example & e) const {
    if (e.pos.empty() || e.pos == "_" || e.pos == "PUNCT" || e.pos == "SYM") return {};
    Reading r;
    auto id = choose(features, attributes(e, lang), labels, [](int64_t w) { return w; });
    if (id < labels.size()) r.feats = labels[id];
    for (auto & name : lemma_keys(e, key(e.form, lang))) {
        auto found = lemmas.find(name);
        if (found == lemmas.end()) continue;
        r.lemma = found->second.append;
        r.source = "split-form";
        return r;
    }
    auto word = py_str::from_utf8(e.form);
    for (auto & [name, length] : endings(word, e.pos)) {
        auto found = lemmas.find(name);
        if (found == lemmas.end()) continue;
        auto & edit = found->second;
        if (edit.remove > length) throw invalid_argument("invalid split edit");
        r.lemma = py_str::to_utf8(word.substr(0, word.size() - edit.remove)) + edit.append;
        r.source = "split-suffix";
        return r;
    }
    if (!r.feats.empty()) r.source = "split-features";
    return r;
}
} // namespace crispnlp
