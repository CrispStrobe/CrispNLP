#include "context.h"
#include "internal.h"
#include "core/py_str.h"
#include <algorithm>
#include <charconv>
#include <limits>
#include <set>
#include <sstream>

namespace crispnlp {
using namespace std;
namespace {
string lex(const ContextWord & w) {
    return w.pos + ":" + w.form;
}
string tail(const u32string & w, size_t n) {
    return py_str::to_utf8(w.substr(w.size() > n ? w.size() - n : 0));
}

// Only surface forms and tags enter these features. Inputs never include
// a neighbor's reference bundle, a lemma, or a reference dependency.
vector<string> attributes(const ContextSentence & s, size_t i, const string & lang, bool wide) {
    const ContextWord bound{ "", "#", "" };
    auto & w = s[i];
    auto & l = i ? s[i - 1] : bound;
    auto & r = i + 1 < s.size() ? s[i + 1] : bound;
    auto & ll = i > 1 ? s[i - 2] : bound;
    auto & rr = i + 2 < s.size() ? s[i + 2] : bound;
    auto word = key(w.form, lang);
    auto raw = py_str::from_utf8(w.form), norm = py_str::from_utf8(word);
    auto left = py_str::from_utf8(l.form), right = py_str::from_utf8(r.form);
    auto p = w.pos + ":", e = tail(raw, 2);
    vector<string> f{ "p" + p,
                      "w" + word,
                      "r" + w.form,
                      "t" + lex(w),
                      "a" + p + l.pos,
                      "b" + p + r.pos,
                      "c" + p + l.pos + ":" + r.pos,
                      "d" + p + ll.pos + ":" + l.pos,
                      "e" + p + r.pos + ":" + rr.pos,
                      "l" + l.form,
                      "n" + r.form,
                      "L" + p + l.form,
                      "R" + p + r.form,
                      "D" + p + ll.form,
                      "E" + p + rr.form,
                      "B" + l.form + ":" + w.form,
                      "C" + w.form + ":" + r.form,
                      "F" + l.form + ":" + r.form,
                      "H" + l.form + ":" + e,
                      "I" + r.form + ":" + e,
                      "J" + l.pos + ":" + w.form,
                      "K" + r.pos + ":" + w.form };
    for (size_t n = 1; n <= 5 && n <= raw.size(); ++n) {
        auto end = tail(raw, n);
        f.push_back("s" + end);
        f.push_back("S" + p + end);
        if (n <= 3) {
            f.push_back("P" + p + py_str::to_utf8(raw.substr(0, n)));
            f.push_back("T" + l.pos + ":" + end);
            f.push_back("U" + r.pos + ":" + end);
        }
    }
    for (size_t n = 1; n <= 4 && n <= norm.size(); ++n) f.push_back("m" + p + tail(norm, n));
    for (size_t n = 1; n <= 3; ++n) {
        if (left.size() >= n) {
            f.push_back("x" + p + tail(left, n));
            f.push_back("X" + tail(left, n) + ":" + e);
        }
        if (right.size() >= n) {
            f.push_back("y" + p + tail(right, n));
            f.push_back("Y" + tail(right, n) + ":" + e);
        }
    }
    if (wide) {
        // Skip over modifiers to find local prepositions and predicates.
        // Include both directions for languages with different word order.
        for (int dir : { -1, 1 }) {
            string side = dir < 0 ? "-" : "+";
            bool verb = false, adp = false;
            for (size_t n = 1; n <= 6; ++n) {
                if (dir < 0 ? i < n : i + n >= s.size()) break;
                auto & other = s[dir < 0 ? i - n : i + n];
                if (other.pos == "PUNCT") break;
                if (n >= 2 && n <= 4) {
                    auto distance = side + to_string(n);
                    f.push_back(distance + p + other.form);
                    f.push_back(distance + other.pos + ":" + e);
                    f.push_back(distance + other.form + ":" + w.form);
                }
                if ((!adp && other.pos == "ADP") || (!verb && (other.pos == "VERB" || other.pos == "AUX"))) {
                    auto link = side + other.pos + ":" + other.form + ":";
                    f.push_back(link + p);
                    f.push_back(link + e);
                    f.push_back(link + w.form);
                    if (other.pos == "ADP")
                        adp = true;
                    else
                        verb = true;
                }
            }
        }
        f.push_back("2L" + ll.form + ":" + l.form + ":" + p);
        f.push_back("2R" + r.form + ":" + rr.form + ":" + p);
        f.push_back("2C" + ll.form + ":" + r.form + ":" + e);
        f.push_back("2D" + l.form + ":" + rr.form + ":" + e);
    }
    return f;
}

template <class Labels>
size_t choose(const Labels & labels, const vector<int64_t> & scores, const vector<size_t> * allowed = nullptr) {
    int64_t best = numeric_limits<int64_t>::min();
    size_t winner = 0;
    for (size_t j = 0; j < (allowed ? allowed->size() : labels.size()); ++j) {
        auto id = allowed ? (*allowed)[j] : j;
        int64_t value = 0;
        for (auto part : labels[id].parts) value += scores[part];
        if (value > best) {
            best = value;
            winner = id;
        }
    }
    return winner;
}
// These are first-pass predictions computed before any updates on the
// current sentence. Both directions use the same frozen predictions.
vector<string> neighbors(const ContextSentence & s, size_t i, const vector<string> & guesses) {
    vector<string> x;
    auto suffix = tail(py_str::from_utf8(s[i].form), 2);
    auto add = [&](size_t j, const string & dir) {
        if (guesses[j].empty() || guesses[j] == "_") return;
        auto pair = dir + s[i].pos + ":" + s[j].pos + ":";
        x.push_back(pair + guesses[j]);
        istringstream parts(guesses[j]);
        string part;
        while (getline(parts, part, '|')) {
            x.push_back(pair + part);
            x.push_back(dir + part);
            x.push_back(dir + suffix + ":" + part);
        }
    };
    if (i > 0) add(i - 1, "<");
    if (i + 1 < s.size()) add(i + 1, ">");
    if (i > 1) add(i - 2, "<<");
    if (i + 2 < s.size()) add(i + 2, ">>");
    return x;
}

struct Weight {
    size_t id;
    int64_t value = 0, last = 0, total = 0;
    void change(int64_t step, int delta) {
        total += (step - last) * value;
        value += delta;
        last = step;
    }
};
struct Item {
    const vector<size_t> * gold;
    size_t index;
    vector<size_t> inputs;
};
template <class T> T integer(const string & s) {
    T n{};
    auto end = s.data() + s.size();
    auto r = from_chars(s.data(), end, n);
    if (r.ec != errc{} || r.ptr != end) throw invalid_argument("invalid context model integer");
    return n;
}
} // namespace

void ContextModel::add(const string & pos, const string & name) {
    auto & labels = inventory[pos];
    if (pos.empty() || pos.find(':') != string::npos || name.empty() || name.back() == '|' ||
        (!labels.empty() && labels.back().name >= name))
        throw invalid_argument("expected ordered context labels");
    auto id = [&](const string & key) { return components.emplace(key, components.size()).first->second; };
    Bundle b{ name, { id("=" + name) } };
    if (name != "_") {
        istringstream parts(name);
        string part;
        while (getline(parts, part, '|')) {
            if (part.empty() || b.parts.size() >= 32) throw invalid_argument("invalid feature bundle");
            b.parts.push_back(id("+" + part));
        }
    }
    labels.push_back(move(b));
}

void ContextModel::fit(const string & lang, const vector<ContextSentence> & data, ostream & out, ContextMode mode) {
    const bool refine = mode != ContextMode::Surface;
    wide = mode == ContextMode::Wide || mode == ContextMode::Compact;
    map<string, set<string>> seen;
    for (auto & s : data)
        for (auto & w : s)
            if (!w.target.empty()) seen[w.pos].insert(w.target);
    out << (wide ? "CrispNLP-wide-1\t" : refine ? "CrispNLP-agreement-1\t" : "CrispNLP-context-1\t") << lang << '\n';
    for (auto & [pos, tags] : seen)
        for (auto & tag : tags) {
            add(pos, tag);
            out << "B\t" << pos << '\t' << tag << '\n';
        }
    // Intern feature rows once. Updates share evidence between all bundles
    // carrying the same attribute while retaining a whole-bundle score.
    unordered_map<string, size_t> ids;
    vector<vector<Weight>> rows;
    auto intern = [&](const string & x) {
        auto [it, inserted] = ids.emplace(x, ids.size());
        if (inserted) rows.emplace_back();
        return it->second;
    };
    vector<vector<Item>> training;
    map<pair<string, string>, map<size_t, size_t>> counts;
    for (auto & s : data) {
        auto & items = training.emplace_back();
        for (size_t i = 0; i < s.size(); ++i) {
            auto & w = s[i];
            if (w.target.empty()) continue;
            auto & labels = inventory.at(w.pos);
            auto gold =
                lower_bound(labels.begin(), labels.end(), w.target, [](auto & b, auto & t) { return b.name < t; });
            ++counts[{ w.pos, w.form }][gold - labels.begin()];
            Item item{ &gold->parts, i, {} };
            if (labels.size() > 1)
                for (auto & x : attributes(s, i, lang, wide)) item.inputs.push_back(intern(x));
            items.push_back(move(item));
        }
    }
    if (mode == ContextMode::Compact) {
        // Remove one-off surface features before fitting. The agreement
        // features depend on predictions and are generated during training.
        vector<size_t> frequency(rows.size());
        for (auto & sentence : training)
            for (auto & item : sentence)
                for (auto index : item.inputs) ++frequency[index];
        for (auto & sentence : training)
            for (auto & item : sentence) {
                auto & x = item.inputs;
                x.erase(remove_if(x.begin(), x.end(), [&](size_t index) { return frequency[index] < 2; }), x.end());
            }
    }
    // Restrict frequent spellings to analyses observed for this POS.
    // Always use the entire inventory during fitting to learn backoffs.
    for (auto & [key, allowed] : counts) {
        size_t n = 0;
        for (auto & it : allowed) n += it.second;
        if (n < 3 || allowed.size() == inventory.at(key.first).size()) continue;
        out << "L\t" << key.first << '\t' << key.second;
        for (auto & it : allowed) out << '\t' << it.first;
        out << '\n';
    }
    vector<int64_t> scores(components.size());
    int64_t step = 0;
    auto predict = [&](const Item & item, const vector<Bundle> & labels) -> const Bundle & {
        fill(scores.begin(), scores.end(), 0);
        for (auto index : item.inputs)
            for (auto & w : rows[index]) scores[w.id] += w.value;
        return labels[choose(labels, scores)];
    };
    for (int pass = 0; pass < 6; ++pass)
        for (size_t k = 0; k < data.size(); ++k) {
            auto & s = data[k];
            vector<string> guesses;
            if (refine) {
                guesses.resize(s.size());
                for (auto & item : training[k])
                    guesses[item.index] = predict(item, inventory.at(s[item.index].pos)).name;
            }
            for (auto & item : training[k]) {
                auto & labels = inventory.at(s[item.index].pos);
                if (labels.size() == 1) continue;
                size_t original = item.inputs.size();
                if (refine)
                    for (auto & x : neighbors(s, item.index, guesses)) item.inputs.push_back(intern(x));
                auto & pred = predict(item, labels).parts;
                if (&pred != item.gold) {
                    auto change = [&](auto & parts, auto & other, int delta) {
                        for (auto id : parts) {
                            if (find(other.begin(), other.end(), id) != other.end()) continue;
                            for (auto index : item.inputs) {
                                auto & row = rows[index];
                                auto it = find_if(row.begin(), row.end(), [&](auto & w) { return w.id == id; });
                                if (it == row.end()) {
                                    row.push_back({ id });
                                    it = row.end() - 1;
                                }
                                it->change(step, delta);
                            }
                        }
                    };
                    change(*item.gold, pred, 1);
                    change(pred, *item.gold, -1);
                }
                ++step;
                item.inputs.resize(original);
            }
        }
    vector<const string *> names(rows.size());
    for (auto & [name, index] : ids) names[index] = &name;
    for (size_t j = 0; j < rows.size(); ++j) {
        bool start = true;
        for (auto & w : rows[j]) {
            w.change(step, 0);
            if (!w.total) continue;
            if (start) out << "F\t" << *names[j];
            start = false;
            out << '\t' << w.id << '\t' << w.total;
        }
        if (!start) out << '\n';
    }
    out << "END\n";
    if (!out || inventory.empty()) throw runtime_error("cannot write context model");
}

void ContextModel::load(const string & lang, istream & in) {
    string line;
    if (!getline(in, line)) throw invalid_argument("missing context model header");
    wide = line == "CrispNLP-wide-1\t" + lang;
    agreement = wide || line == "CrispNLP-agreement-1\t" + lang;
    if (!agreement && line != "CrispNLP-context-1\t" + lang) throw invalid_argument("wrong context model header");
    bool labels = true;
    while (getline(in, line)) {
        if (line == "END" && !inventory.empty() && in.peek() == EOF && in.eof()) return;
        auto f = fields(line);
        if (f.size() < 3 || f[1].empty()) throw invalid_argument("bad context model row");
        if (f[0] == "B" && labels && f.size() == 3) {
            add(f[1], f[2]);
            continue;
        }
        labels = false;
        if (f[0] == "L" && f.size() >= 4 && inventory.count(f[1]) && !f[2].empty()) {
            auto & row = lexical[f[1] + ":" + f[2]];
            if (!row.empty()) throw invalid_argument("duplicate context form");
            for (size_t j = 3; j < f.size(); ++j) {
                auto id = integer<size_t>(f[j]);
                if (id >= inventory.at(f[1]).size() || (!row.empty() && row.back() >= id))
                    throw invalid_argument("invalid context analysis");
                row.push_back(id);
            }
        } else if (f[0] == "F" && f.size() >= 4 && f.size() % 2 == 0) {
            auto & row = weights[f[1]];
            if (!row.empty()) throw invalid_argument("duplicate context feature");
            set<size_t> seen;
            for (size_t j = 2; j < f.size(); j += 2) {
                auto id = integer<size_t>(f[j]);
                auto value = integer<int64_t>(f[j + 1]);
                if (id >= components.size() || !seen.insert(id).second || value < -(1LL << 44) || value > (1LL << 44))
                    throw invalid_argument("invalid context weight");
                row.emplace_back(id, value);
            }
        } else
            throw invalid_argument("bad context model row");
    }
    throw invalid_argument("incomplete context model");
}

void ContextModel::apply(const string & lang, Document & doc, size_t begin, size_t end) const {
    ContextSentence s;
    for (size_t i = begin; i < end; ++i) s.push_back({ doc.native.tokens[i].text, doc.upos(i), {} });
    vector<int64_t> scores(components.size());
    vector<string> guesses(s.size());
    for (int pass = agreement ? 0 : 1; pass <= 1; ++pass)
        for (size_t j = 0; j < s.size(); ++j) {
            auto & w = s[j];
            auto & reading = doc.readings[begin + j];
            auto labels = inventory.find(w.pos);
            if (labels == inventory.end() || reading.source == "native" || w.pos == "PUNCT" || w.pos == "SYM") continue;
            auto known = lexical.find(lex(w));
            auto allowed = known == lexical.end() ? nullptr : &known->second;
            fill(scores.begin(), scores.end(), 0);
            if (labels->second.size() > 1 && (!pass || !allowed || allowed->size() > 1)) {
                auto accumulate = [&](const vector<string> & features) {
                    for (auto & x : features) {
                        auto row = weights.find(x);
                        if (row != weights.end())
                            for (auto & [id, value] : row->second) scores[id] += value;
                    }
                };
                accumulate(attributes(s, j, lang, wide));
                if (agreement && pass) accumulate(neighbors(s, j, guesses));
            }
            if (!pass)
                guesses[j] = labels->second[choose(labels->second, scores)].name;
            else
                reading.feats = labels->second[choose(labels->second, scores, allowed)].name;
        }
}
} // namespace crispnlp
