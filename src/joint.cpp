#include "joint.h"
#include "internal.h"
#include "core/py_str.h"
#include <algorithm>
#include <charconv>
#include <limits>
#include <tuple>

namespace crispnlp {
using namespace std;
namespace {
using Key = uint64_t;
using Lexicon = map<string, vector<Analysis>>;
using Triple = tuple<string, string, string>;
constexpr size_t max_choices = 48;

// Stable 64-bit feature identifiers keep the sparse model portable.
Key hash_text(const string & s) {
    Key h = 14695981039346656037ull;
    for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
    return h;
}
Key pair_key(Key x, Key y) {
    return (x * 0x9e3779b97f4a7c15ull) ^ y;
}
template <class T> T integer(const string & s) {
    T n{};
    auto end = s.data() + s.size();
    auto result = from_chars(s.data(), end, n);
    if (result.ec != errc{} || result.ptr != end) throw invalid_argument("invalid joint model integer");
    return n;
}
struct JointToken {
    const string * form;
    const vector<Analysis> * choices;
    string majority;
    WordRole role = WordRole::None;
    size_t size() const { return choices ? choices->size() : 1; }
};
// A portable ending rewrites the suffix and copies at least one
// Unicode scalar. A form contributes only one vote per distinct reading.
Lexicon learn_endings(const Lexicon & lex) {
    map<string, map<Triple, size_t>> counts;
    for (auto & [form, tags] : lex) {
        auto w = py_str::from_utf8(form);
        for (auto & tag : tags) {
            auto lemma = py_str::from_utf8(tag.lemma);
            for (size_t n = 1; n <= 5 && n < w.size(); ++n) {
                auto keep = w.size() - n;
                if (lemma.size() < keep || lemma.compare(0, keep, w, 0, keep) != 0 || lemma.size() - keep > 5) continue;
                auto tail = py_str::to_utf8(w.substr(keep));
                ++counts[tail][{ tag.pos, py_str::to_utf8(lemma.substr(keep)), tag.feats }];
            }
        }
    }
    Lexicon endings;
    for (auto & [tail, entries] : counts) {
        vector<Analysis> options;
        size_t support = 0;
        for (auto & [key, n] : entries) {
            if (n < 2) continue;
            auto & [pos, end, features] = key;
            options.push_back({ pos, end, features, n });
            support += n;
        }
        if (support < 6) continue;
        stable_sort(options.begin(), options.end(), [](auto & a, auto & b) { return a.count > b.count; });
        if (options.size() > 6) options.resize(6);
        endings.emplace(tail, move(options));
    }
    return endings;
}
JointToken token(const Lexicon & lex, const Lexicon & endings, const string & form, bool enabled,
                 vector<Analysis> & generated, bool fit = false) {
    JointToken missing{ &form, nullptr, "?" };
    if (!enabled) return missing;
    auto it = lex.find(form);
    if (!endings.empty() && (it == lex.end() || (fit && it->second.size() == 1 && it->second[0].count == 1))) {
        auto w = py_str::from_utf8(form);
        if (w.size() < 2) return missing;
        for (size_t n = min<size_t>(5, w.size() - 1); n > 0; --n) {
            auto rules = endings.find(py_str::to_utf8(w.substr(w.size() - n)));
            if (rules == endings.end()) continue;
            auto stem = py_str::to_utf8(w.substr(0, w.size() - n));
            for (auto & rule : rules->second)
                generated.push_back({ rule.pos, stem + rule.lemma, rule.feats, rule.count });
            return { &form, &generated, generated.front().pos };
        }
        return missing;
    }
    if (it == lex.end()) return missing;
    auto & choices = it->second;
    auto top = max_element(choices.begin(), choices.end(), [](auto & a, auto & b) { return a.count < b.count; });
    return { &form, &choices, top->pos };
}
vector<Key> evidence(const vector<JointToken> & s, size_t i) {
    string boundary = "#";
    JointToken edge{ &boundary, nullptr, boundary };
    auto & l = i ? s[i - 1] : edge;
    auto & r = i + 1 < s.size() ? s[i + 1] : edge;
    auto & ll = i > 1 ? s[i - 2] : edge;
    auto & rr = i + 2 < s.size() ? s[i + 2] : edge;
    auto & w = *s[i].form;
    vector<Key> x;
    auto add = [&](const string & name) { x.push_back(hash_text(name)); };
    if (s[i].role != WordRole::None) {
        auto role = [](const JointToken & t) { return to_string(static_cast<int>(t.role)); };
        auto p = "@" + role(s[i]) + ":";
        add(p);
        add(p + "w" + w);
        add(p + "l" + *l.form);
        add(p + "r" + *r.form);
        add(p + "t" + l.majority + ":" + r.majority);
        add(p + "g" + role(l) + ":" + role(r));
        add(p + "a" + role(l) + ":" + w);
        add(p + "b" + role(r) + ":" + w);
    }
    add("bias");
    add("w" + w);
    add("l" + *l.form);
    add("r" + *r.form);
    add("L" + *ll.form);
    add("R" + *rr.form);
    add("a" + *l.form + ":" + w);
    add("b" + w + ":" + *r.form);
    add("c" + *l.form + ":" + *r.form);
    add("d" + l.majority);
    add("e" + r.majority);
    add("f" + l.majority + ":" + r.majority);
    add("g" + ll.majority + ":" + l.majority);
    add("h" + r.majority + ":" + rr.majority);
    add("i" + l.majority + ":" + w);
    add("j" + r.majority + ":" + w);
    auto raw = py_str::from_utf8(w), left = py_str::from_utf8(*l.form), right = py_str::from_utf8(*r.form);
    for (size_t n = 1; n <= 3; ++n) {
        if (raw.size() >= n) {
            auto tail = py_str::to_utf8(raw.substr(raw.size() - n));
            add("s" + tail);
            add("p" + py_str::to_utf8(raw.substr(0, n)));
            add("u" + l.majority + ":" + tail);
            add("v" + r.majority + ":" + tail);
        }
        if (left.size() >= n) add("x" + py_str::to_utf8(left.substr(left.size() - n)));
        if (right.size() >= n) add("y" + py_str::to_utf8(right.substr(right.size() - n)));
    }
    return x;
}

// Every state is one attested triple. The feature references are interned
// once for fitting. At inference they refer directly to the loaded weights.
template <class Id> struct State {
    vector<Id> local;
    vector<vector<Id>> incoming;
};
template <class Id> using Lattice = vector<vector<State<Id>>>;
template <class Id, class Index> Lattice<Id> compile(const vector<JointToken> & sentence, Index index) {
    Lattice<Id> graph(sentence.size());
    for (size_t i = 0; i < sentence.size(); ++i) {
        auto & t = sentence[i];
        auto & states = graph[i];
        states.resize(t.size());
        if (!t.choices) continue;
        vector<Key> x;
        if (t.size() > 1) x = evidence(sentence, i);
        for (size_t j = 0; j < t.size(); ++j) {
            auto & a = (*t.choices)[j];
            auto & state = states[j];
            if (t.size() > 1) {
                auto & top = *max_element(t.choices->begin(), t.choices->end(),
                                          [](auto & u, auto & v) { return u.count < v.count; });
                size_t bucket = 0;
                for (auto n = a.count; n > 1; n >>= 1) ++bucket;
                string frequency = to_string(bucket) + (a.count == top.count ? "*" : "");
                auto tag = hash_text("P" + a.pos);
                auto bundle = hash_text("B" + a.pos + ":" + a.feats);
                auto lemma = hash_text("M" + a.lemma);
                auto identity = hash_text(a.lemma == *t.form ? "copy" : "edit");
                for (auto key : x) {
                    state.local.push_back(index(pair_key(key, tag)));
                    state.local.push_back(index(pair_key(key, bundle)));
                    state.local.push_back(index(pair_key(key, lemma)));
                    state.local.push_back(index(pair_key(key, identity)));
                }
                state.local.push_back(index(hash_text("N" + frequency)));
                state.local.push_back(index(hash_text("F" + frequency + ":" + a.pos)));
            }
            if (!i || !sentence[i - 1].choices || (t.size() == 1 && sentence[i - 1].size() == 1)) continue;
            for (auto & b : *sentence[i - 1].choices) {
                auto & arc = state.incoming.emplace_back();
                auto pos = b.pos + ":" + a.pos;
                arc.push_back(index(hash_text("T" + pos)));
                arc.push_back(index(hash_text("A" + pos + ":" + b.feats + ":" + a.feats)));
                arc.push_back(index(hash_text("B" + pos + ":" + b.feats)));
                arc.push_back(index(hash_text("C" + pos + ":" + a.feats)));
                arc.push_back(index(hash_text("D" + pos + ":" + *t.form)));
                arc.push_back(index(hash_text("E" + pos + ":" + *sentence[i - 1].form)));
                arc.push_back(index(hash_text("G" + b.lemma + ":" + a.lemma)));
            }
        }
    }
    return graph;
}

template <class Id, class Score> vector<size_t> decode(const Lattice<Id> & graph, Score score) {
    vector<size_t> path(graph.size());
    if (path.empty()) return path;
    vector<vector<size_t>> back(graph.size());
    vector<int64_t> last{ 0 };
    for (size_t i = 0; i < graph.size(); ++i) {
        vector<int64_t> next(graph[i].size(), numeric_limits<int64_t>::min());
        back[i].resize(next.size());
        for (size_t j = 0; j < next.size(); ++j) {
            auto & state = graph[i][j];
            for (size_t k = 0; k < last.size(); ++k) {
                auto value = last[k];
                if (!state.incoming.empty())
                    for (auto id : state.incoming[k]) value += score(id);
                if (value > next[j]) {
                    next[j] = value;
                    back[i][j] = k;
                }
            }
            for (auto id : state.local) next[j] += score(id);
        }
        // All transitions are finite. Recenter to bound scores on long input.
        auto peak = *max_element(next.begin(), next.end());
        for (auto & value : next) value -= peak;
        last = move(next);
    }
    path.back() = max_element(last.begin(), last.end()) - last.begin();
    for (size_t i = path.size() - 1; i > 0; --i) path[i - 1] = back[i][path[i]];
    return path;
}
struct Weight {
    int64_t value = 0, total = 0, last = 0;
    void change(int64_t now, int delta) {
        total += (now - last) * value;
        value += delta;
        last = now;
    }
};
struct ExamplePath {
    Lattice<size_t> graph;
    vector<size_t> gold;
};
} // namespace

void JointModel::fit(const string & lang, const vector<JointSentence> & data, ostream & out, bool suffixes) {
    map<string, map<Triple, size_t>> counts;
    for (auto & s : data)
        for (auto & w : s)
            if (!w.pos.empty()) ++counts[w.form][{ w.pos, w.lemma, w.feats }];
    out << (suffixes ? "CrispNLP-joint-suffix-1\t" : "CrispNLP-joint-1\t") << lang << '\n';
    for (auto & [form, tags] : counts) {
        if (tags.size() > max_choices) continue;
        for (auto & [triple, n] : tags) {
            auto & [pos, lemma, feats] = triple;
            dictionary[form].push_back({ pos, lemma, feats, n });
            out << "R\t" << form << '\t' << pos << '\t' << lemma << '\t' << feats << '\t' << n << '\n';
        }
    }
    if (suffixes) endings = learn_endings(dictionary);
    unordered_map<Key, size_t> ids;
    vector<Weight> params;
    auto intern = [&](Key key) {
        auto [it, inserted] = ids.emplace(key, ids.size());
        if (inserted) params.emplace_back();
        return it->second;
    };
    vector<ExamplePath> examples;
    for (auto & s : data) {
        vector<JointToken> tokens;
        vector<vector<Analysis>> generated(s.size());
        vector<size_t> gold;
        bool ambiguous = false;
        for (auto & w : s) {
            auto & t =
                tokens.emplace_back(token(dictionary, endings, w.form, !w.pos.empty(), generated[tokens.size()], true));
            size_t label = 0;
            if (t.choices) {
                auto & choices = *t.choices;
                while (label < choices.size()) {
                    auto & a = choices[label];
                    if (a.pos == w.pos && a.lemma == w.lemma && a.feats == w.feats) break;
                    ++label;
                }
                if (label == choices.size()) {
                    // A singleton whose gold analysis is absent supplies
                    // surface context only. Never inject an oracle candidate.
                    t = { &w.form, nullptr, "?" };
                    label = 0;
                } else if (t.size() > 1)
                    ambiguous = true;
            }
            t.role = w.role;
            gold.push_back(label);
        }
        if (ambiguous) examples.push_back({ compile<size_t>(tokens, intern), move(gold) });
    }
    int64_t step = 0;
    for (int pass = 0; pass < 6; ++pass)
        for (auto & example : examples) {
            auto & graph = example.graph;
            auto & gold = example.gold;
            auto path = decode(graph, [&](size_t id) { return params[id].value; });
            for (size_t i = 0; i < graph.size(); ++i) {
                auto adjust = [&](const vector<size_t> & seq, int delta) {
                    auto & state = graph[i][seq[i]];
                    if (gold[i] != path[i])
                        for (auto id : state.local) params[id].change(step, delta);
                    if (!state.incoming.empty())
                        for (auto id : state.incoming[seq[i - 1]]) params[id].change(step, delta);
                };
                if (gold[i] != path[i] || (i && gold[i - 1] != path[i - 1])) {
                    adjust(gold, 1);
                    adjust(path, -1);
                }
            }
            ++step;
        }
    vector<Key> keys(params.size());
    for (auto & [key, index] : ids) keys[index] = key;
    for (size_t i = 0; i < keys.size(); ++i) {
        params[i].change(step, 0);
        if (params[i].total) out << "W\t" << keys[i] << '\t' << params[i].total << '\n';
    }
    out << "END\n";
    if (!out || dictionary.empty()) throw runtime_error("no joint model written");
}

void JointModel::load(const string & lang, istream & in) {
    string line;
    if (!getline(in, line)) throw invalid_argument("missing joint model header");
    bool suffixes = line == "CrispNLP-joint-suffix-1\t" + lang;
    if (!suffixes && line != "CrispNLP-joint-1\t" + lang) throw invalid_argument("wrong joint model header");
    while (getline(in, line)) {
        if (line == "END" && !dictionary.empty() && in.peek() == EOF && in.eof()) {
            if (suffixes) endings = learn_endings(dictionary);
            return;
        }
        auto f = fields(line);
        if (f.size() == 6 && f[0] == "R" && !f[1].empty() && !f[2].empty() && f[2] != "_" && f[2] != "PUNCT" &&
            f[2] != "SYM" && !f[3].empty() && f[3] != "_" && !f[4].empty()) {
            auto n = integer<size_t>(f[5]);
            auto & choices = dictionary[f[1]];
            if (!n || choices.size() >= max_choices) throw invalid_argument("invalid joint candidate count");
            if (!choices.empty()) {
                auto & last = choices.back();
                if (tie(last.pos, last.lemma, last.feats) >= tie(f[2], f[3], f[4]))
                    throw invalid_argument("unordered joint entries");
            }
            choices.push_back({ f[2], f[3], f[4], n });
        } else if (f.size() == 3 && f[0] == "W") {
            auto value = integer<int64_t>(f[2]);
            if (value < -(1LL << 42) || value > (1LL << 42) || !weights.emplace(integer<Key>(f[1]), value).second)
                throw invalid_argument("invalid joint weight");
        } else
            throw invalid_argument("invalid joint model row");
    }
    throw invalid_argument("incomplete joint model");
}

void JointModel::apply(Document & doc, size_t begin, size_t end, bool retag, const Filter & accept,
                       const vector<WordRole> & roles) const {
    vector<JointToken> sentence;
    vector<vector<Analysis>> generated(end - begin);
    for (size_t i = begin; i < end; ++i) {
        auto & pos = doc.upos(i);
        sentence.push_back(token(dictionary, endings, doc.native.tokens[i].text,
                                 doc.readings[i].source != "native" && pos != "PUNCT" && pos != "SYM",
                                 generated[i - begin]));
        if (!roles.empty()) sentence.back().role = roles.at(i - begin);
    }
    auto graph = compile<int64_t>(sentence, [&](Key key) {
        auto it = weights.find(key);
        return it == weights.end() ? int64_t{} : it->second;
    });
    auto path = decode(graph, [](int64_t w) { return w; });
    // Score all choices against the same immutable earlier sentence as in training.
    vector<const Analysis *> decisions(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        if (!sentence[i].choices) continue;
        auto & a = sentence[i].choices->at(path[i]);
        auto & r = doc.readings[begin + i];
        if (retag && doc.upos(begin + i) == a.pos && r.lemma == a.lemma) continue;
        decisions[i] = accept ? accept(begin + i, a, *sentence[i].choices) : &a;
    }
    for (size_t i = 0; i < decisions.size(); ++i) {
        auto selected = decisions[i];
        if (!selected) continue;
        auto & a = sentence[i].choices->at(path[i]);
        auto & r = doc.readings[begin + i];
        r.upos = selected->pos;
        r.feats = selected->feats;
        r.lemma = selected->lemma;
        if (selected != &a) {
            r.source = "joint-ranked";
            continue;
        }
        r.source = !generated[i].empty() ? "joint-suffix" : sentence[i].size() > 1 ? "joint-sequence" : "joint-form";
    }
}
} // namespace crispnlp
