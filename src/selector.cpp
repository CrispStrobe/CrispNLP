#include "selector.h"
#include "internal.h"
#include "core/py_str.h"
#include <algorithm>
#include <charconv>
#include <iostream>

namespace crispnlp {
using namespace std;
namespace {
template <class T> T integer(const string & s) {
    T n{};
    auto end = s.data() + s.size();
    auto result = from_chars(s.data(), end, n);
    if (result.ec != errc{} || result.ptr != end) throw invalid_argument("invalid selector integer");
    return n;
}
struct ExampleRow {
    int label;
    Selector::Features keys;
};

void read_fold(const string & lang, istream & in, vector<ExampleRow> & examples) {
    string line;
    if (!getline(in, line) || line != "CrispNLP-choices-1\t" + lang)
        throw invalid_argument("wrong selector fold header");
    while (getline(in, line)) {
        if (line == "END" && in.peek() == EOF && in.eof()) return;
        auto f = fields(line);
        if (f.size() < 2 || f.size() > 128 || (f[0] != "1" && f[0] != "-1"))
            throw invalid_argument("invalid selector example");
        ExampleRow ex{ f[0] == "1" ? 1 : -1, {} };
        for (size_t i = 1; i < f.size(); ++i) ex.keys.push_back(integer<uint64_t>(f[i]));
        examples.push_back(move(ex));
    }
    throw invalid_argument("incomplete selector fold");
}
struct Weight {
    int64_t value = 0, total = 0, last = 0;
    void change(int64_t step, int delta) {
        total += (step - last) * value;
        value += delta;
        last = step;
    }
};
} // namespace

Selector::Features Selector::features(const Document & doc, size_t i, size_t begin, size_t end,
                                      const Analysis & proposal, size_t choices) {
    Features keys;
    auto add = [&](const string & feature) {
        uint64_t hash = 14695981039346656037ull;
        for (unsigned char c : feature) hash = (hash ^ c) * 1099511628211ull;
        keys.push_back(hash);
    };
    auto & old = doc.readings[i];
    auto & token = doc.native.tokens[i];
    auto & pos = doc.upos(i);
    auto feat = old.feats.empty() ? "_" : old.feats;
    auto diff = string(pos == proposal.pos ? "-" : "P") + (old.lemma == proposal.lemma ? "-" : "L") +
                (feat == proposal.feats ? "-" : "F");
    auto tags = pos + ">" + proposal.pos;
    auto count = proposal.count == 1 ? "1" : proposal.count <= 4 ? "2" : proposal.count <= 16 ? "5" : "17";
    auto alternatives = choices == 1 ? "1" : choices == 2 ? "2" : "3+";
    auto native = string(pos == token.pos ? "p" : "-") + (proposal.pos == token.pos ? "j" : "-");
    add("bias");
    add("change:" + diff);
    add("tags:" + tags);
    add("source:" + old.source);
    add("tag-native:" + tags + ":" + token.pos);
    add("native:" + native);
    add("left:" + (i == begin ? "^" : doc.native.tokens[i - 1].text));
    add("right:" + (i + 1 == end ? "$" : doc.native.tokens[i + 1].text));
    add("pos:" + pos);
    add("new:" + proposal.pos);
    add("form:" + token.text);
    add("old-feats:" + feat);
    add("new-feats:" + proposal.feats);
    add("features:" + feat + ">" + proposal.feats);
    add("lemmas:" + old.lemma + ">" + proposal.lemma);
    for (auto & item :
         { string("count:") + count, string("choices:") + alternatives, "source:" + old.source, "word:" + token.text,
           "tags:" + tags, "native:" + native,
           string("copy:") + (old.lemma == token.text ? "y" : "n") + (proposal.lemma == token.text ? "y" : "n") }) {
        add(diff + ":" + item);
        add(string(alternatives) + ":" + item);
    }
    auto word = py_str::from_utf8(token.text);
    for (size_t n = 1; n <= 3 && n <= word.size(); ++n)
        add(diff + ":ending:" + py_str::to_utf8(word.substr(word.size() - n)));
    return keys;
}

bool Selector::accept(const Features & features) const {
    int64_t score = 0;
    for (auto key : features) {
        auto it = weights.find(key);
        if (it != weights.end()) score += it->second;
    }
    return score > 0;
}

void train_selector(const string & lang, istream & first, istream & second, ostream & out) {
    vector<ExampleRow> examples;
    read_fold(lang, first, examples);
    auto split = examples.size();
    read_fold(lang, second, examples);
    if (!split || split == examples.size()) throw invalid_argument("both folds need informative choices");
    // Score only contrasts for which exactly one complete reading was right.
    map<uint64_t, Weight> weights;
    size_t wins = 0;
    for (auto & ex : examples) {
        if (ex.label > 0) ++wins;
        for (auto key : ex.keys) weights.try_emplace(key);
    }
    int64_t step = 0;
    for (int pass = 0; pass < 8; ++pass) {
        for (auto & ex : examples) {
            int64_t score = 0;
            for (auto key : ex.keys) score += weights.at(key).value;
            if (ex.label * score <= int64_t(ex.keys.size()))
                for (auto key : ex.keys) weights.at(key).change(step, ex.label);
            ++step;
        }
    }
    cerr << "choices fold0=" << split << " fold1=" << examples.size() - split << " joint=" << wins
         << " earlier=" << examples.size() - wins << '\n';
    out << "CrispNLP-selector-1\t" << lang << '\n';
    for (auto & [key, w] : weights) {
        w.change(step, 0);
        if (w.total) out << "W\t" << key << '\t' << w.total << '\n';
    }
    out << "END\n";
    if (!out) throw runtime_error("cannot write selector");
}

void Selector::load(const string & lang, istream & in) {
    string line;
    if (!getline(in, line) || line != "CrispNLP-selector-1\t" + lang) throw invalid_argument("wrong selector header");
    while (getline(in, line)) {
        if (line == "END" && !weights.empty() && in.peek() == EOF && in.eof()) return;
        auto f = fields(line);
        if (f.size() != 3 || f[0] != "W") throw invalid_argument("invalid selector row");
        auto key = integer<uint64_t>(f[1]);
        auto value = integer<int64_t>(f[2]);
        if (!value || value < -(1LL << 48) || value > (1LL << 48) || !weights.emplace(key, value).second)
            throw invalid_argument("invalid selector weight");
    }
    throw invalid_argument("incomplete selector");
}
} // namespace crispnlp
