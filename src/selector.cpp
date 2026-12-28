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
// A zero score for retaining the earlier reading is the reference class.
struct ExampleRow {
    size_t label;
    vector<vector<size_t>> alternatives;
};
using Index = unordered_map<uint64_t, size_t>;

void read_fold(const string & lang, istream & in, vector<ExampleRow> & examples, Index & ids, bool rank) {
    string line;
    if (!getline(in, line) || line != "CrispNLP-choices-2\t" + lang)
        throw invalid_argument("wrong selector fold header");
    while (getline(in, line)) {
        if (line == "END" && in.peek() == EOF && in.eof()) return;
        auto f = fields(line);
        if (f.size() < 2 || f.size() > 128 || (f[0] != "R" && f[0] != "1" && f[0] != "-1"))
            throw invalid_argument("invalid selector example");
        if (rank != (f[0] == "R")) continue;
        auto intern = [&](const string & text) {
            return ids.emplace(integer<uint64_t>(text), ids.size()).first->second;
        };
        ExampleRow ex{ 0, { {} } };
        if (rank) {
            if (f.size() < 3 || f.size() > 50) throw invalid_argument("invalid ranking choices");
            ex.label = integer<size_t>(f[1]);
            if (ex.label > f.size() - 2) throw invalid_argument("unknown ranking label");
            for (size_t j = 2; j < f.size(); ++j) {
                auto & keys = ex.alternatives.emplace_back();
                size_t start = 0;
                for (;;) {
                    auto end = f[j].find(',', start);
                    if (keys.size() >= 128) throw invalid_argument("too many ranking features");
                    keys.push_back(intern(f[j].substr(start, end - start)));
                    if (end == string::npos) break;
                    start = end + 1;
                }
            }
        } else {
            ex.label = f[0] == "1";
            auto & keys = ex.alternatives.emplace_back();
            for (size_t j = 1; j < f.size(); ++j) keys.push_back(intern(f[j]));
        }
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
                                      const Analysis & proposal, size_t choices, const Analysis * winner) {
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
    // Rank against the discrete joint path. The pairwise model uses the GGUF vote.
    auto & reference = winner ? winner->pos : token.pos;
    auto agreement = string(pos == reference ? "p" : "-") + (proposal.pos == reference ? "j" : "-");
    add("bias");
    add("change:" + diff);
    add("tags:" + tags);
    add("source:" + old.source);
    add(string(winner ? "tag-joint:" : "tag-native:") + tags + ":" + reference);
    add("native:" + agreement);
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
           "tags:" + tags, "native:" + agreement,
           string("copy:") + (old.lemma == token.text ? "y" : "n") + (proposal.lemma == token.text ? "y" : "n") }) {
        add(diff + ":" + item);
        add(string(alternatives) + ":" + item);
    }
    auto word = py_str::from_utf8(token.text);
    for (size_t n = 1; n <= 3 && n <= word.size(); ++n)
        add(diff + ":ending:" + py_str::to_utf8(word.substr(word.size() - n)));
    if (winner) {
        string selected = winner == &proposal ? "winner" : "alternate";
        add(selected);
        add(selected + ":" + diff);
        add(selected + ":" + tags);
        add(selected + ":" + agreement);
        add(selected + ":" + count);
        add(selected + ":" + alternatives);
        add(selected + ":" + old.source);
        auto & tokens = doc.native.tokens;
        string left = i == begin ? "^" : doc.upos(i - 1), right = i + 1 == end ? "$" : doc.upos(i + 1);
        add("lpos:" + tags + ":" + left);
        add("rpos:" + tags + ":" + right);
        add("lf:" + proposal.feats + ":" + left);
        add("rf:" + proposal.feats + ":" + right);
        add("trigram:" + left + ":" + proposal.pos + ":" + right);
        add("lfw:" + proposal.feats + ":" + (i == begin ? "^" : tokens[i - 1].text));
        add("rfw:" + proposal.feats + ":" + (i + 1 == end ? "$" : tokens[i + 1].text));
        add("wf:" + proposal.feats + ":" + token.text);
        add("wp:" + proposal.pos + ":" + token.text);
    }
    return keys;
}

bool Selector::same(const Document & doc, size_t i, const Analysis & choice) {
    auto & old = doc.readings[i];
    return doc.upos(i) == choice.pos && old.lemma == choice.lemma &&
           (old.feats == choice.feats || (old.feats.empty() && choice.feats == "_"));
}

const Analysis * Selector::choose(const Document & doc, size_t i, size_t begin, size_t end, const Analysis & winner,
                                  const vector<Analysis> & choices) const {
    int64_t best = 0;
    const Analysis * decision = nullptr;
    for (auto & choice : choices) {
        if (!rank && &choice != &winner) continue;
        if (rank && same(doc, i, choice)) continue;
        int64_t score = 0;
        for (auto key : features(doc, i, begin, end, choice, choices.size(), rank ? &winner : nullptr)) {
            auto it = weights.find(key);
            if (it != weights.end()) score += it->second;
        }
        if (score > best) {
            best = score;
            decision = &choice;
        }
    }
    return decision;
}

void train_selector(const string & lang, istream & first, istream & second, ostream & out, bool rank) {
    vector<ExampleRow> examples;
    Index ids;
    read_fold(lang, first, examples, ids, rank);
    auto split = examples.size();
    read_fold(lang, second, examples, ids, rank);
    if (!split || split == examples.size()) throw invalid_argument("both folds need informative choices");
    vector<Weight> weights(ids.size());
    size_t wins = count_if(examples.begin(), examples.end(), [](auto & ex) { return ex.label != 0; });
    int64_t step = 0;
    for (int pass = 0; pass < 8; ++pass) {
        for (auto & ex : examples) {
            // Margin-rescaled perceptron. Ties favor the rival during fitting.
            auto & options = ex.alternatives;
            size_t best = 0;
            int64_t maximum = 0;
            for (size_t j = 0; j < options.size(); ++j) {
                int64_t score = j == ex.label ? 0 : int64_t(options[1].size());
                for (auto key : options[j]) score += weights[key].value;
                if (!j || score > maximum || (score == maximum && best == ex.label)) {
                    maximum = score;
                    best = j;
                }
            }
            if (best != ex.label) {
                for (auto key : options[ex.label]) weights[key].change(step, 1);
                for (auto key : options[best]) weights[key].change(step, -1);
            }
            ++step;
        }
    }
    cerr << (rank ? "ranking" : "choices") << " fold0=" << split << " fold1=" << examples.size() - split
         << " alternatives=" << wins << " earlier=" << examples.size() - wins << '\n';
    out << (rank ? "CrispNLP-rank-2\t" : "CrispNLP-selector-1\t") << lang << '\n';
    map<uint64_t, int64_t> output;
    for (auto & [key, index] : ids) {
        auto & w = weights[index];
        w.change(step, 0);
        if (w.total) output.emplace(key, w.total);
    }
    if (output.empty()) throw runtime_error("no selector weights");
    for (auto & [key, value] : output) out << "W\t" << key << '\t' << value << '\n';
    out << "END\n";
    if (!out) throw runtime_error("cannot write selector");
}

void Selector::load(const string & lang, istream & in) {
    string line;
    if (!getline(in, line)) throw invalid_argument("missing selector header");
    rank = line == "CrispNLP-rank-2\t" + lang;
    if (!rank && line != "CrispNLP-selector-1\t" + lang) throw invalid_argument("wrong selector header");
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
