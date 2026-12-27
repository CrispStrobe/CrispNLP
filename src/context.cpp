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
vector<string> attributes(const ContextSentence & s, size_t i, const string & lang) {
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
    const string * pos;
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
    if (pos.empty() || name.empty() || (!labels.empty() && labels.back().name >= name))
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

void ContextModel::fit(const string & lang, const vector<ContextSentence> & data, ostream & out) {
    map<string, set<string>> seen;
    for (auto & s : data)
        for (auto & w : s)
            if (!w.target.empty()) seen[w.pos].insert(w.target);
    out << "CrispNLP-context-1\t" << lang << '\n';
    for (auto & [pos, tags] : seen)
        for (auto & tag : tags) {
            add(pos, tag);
            out << "B\t" << pos << '\t' << tag << '\n';
        }
    // Intern feature rows once. Updates share evidence between all bundles
    // carrying the same attribute while retaining a whole-bundle score.
    unordered_map<string, size_t> ids;
    vector<vector<Weight>> rows;
    vector<Item> items;
    map<pair<string, string>, map<size_t, size_t>> counts;
    for (auto & s : data)
        for (size_t i = 0; i < s.size(); ++i) {
            auto & w = s[i];
            if (w.target.empty()) continue;
            auto & labels = inventory.at(w.pos);
            auto gold =
                lower_bound(labels.begin(), labels.end(), w.target, [](auto & b, auto & t) { return b.name < t; });
            ++counts[{ w.pos, w.form }][gold - labels.begin()];
            if (labels.size() == 1) continue;
            Item item{ &gold->parts, &w.pos, {} };
            for (auto & x : attributes(s, i, lang)) {
                auto [it, inserted] = ids.emplace(x, ids.size());
                if (inserted) rows.emplace_back();
                item.inputs.push_back(it->second);
            }
            items.push_back(move(item));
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
    for (int pass = 0; pass < 6; ++pass)
        for (auto & item : items) {
            fill(scores.begin(), scores.end(), 0);
            for (auto index : item.inputs)
                for (auto & w : rows[index]) scores[w.id] += w.value;
            auto & labels = inventory.at(*item.pos);
            auto & pred = labels[choose(labels, scores)].parts;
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
    if (!getline(in, line) || line != "CrispNLP-context-1\t" + lang)
        throw invalid_argument("wrong context model header");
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
                if (id >= components.size() || !seen.insert(id).second || value < -(1LL << 48) || value > (1LL << 48))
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
    for (size_t j = 0; j < s.size(); ++j) {
        auto & w = s[j];
        auto & reading = doc.readings[begin + j];
        auto labels = inventory.find(w.pos);
        if (labels == inventory.end() || reading.source == "native" || w.pos == "PUNCT" || w.pos == "SYM") continue;
        auto known = lexical.find(lex(w));
        auto allowed = known == lexical.end() ? nullptr : &known->second;
        fill(scores.begin(), scores.end(), 0);
        if (labels->second.size() > 1 && (!allowed || allowed->size() > 1))
            for (auto & x : attributes(s, j, lang)) {
                auto row = weights.find(x);
                if (row != weights.end())
                    for (auto & [id, value] : row->second) scores[id] += value;
            }
        reading.feats = labels->second[choose(labels->second, scores, allowed)].name;
    }
}
} // namespace crispnlp
