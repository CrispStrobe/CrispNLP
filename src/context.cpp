#include "context.h"
#include "internal.h"
#include "arabic.h"
#include "core/py_str.h"
#include "core/nfc.h"
#include <algorithm>
#include <charconv>
#include <limits>
#include <set>
#include <sstream>

namespace crispnlp {
using namespace std;
namespace {
string attribute(const string & feats, const string & name) {
    auto s = "|" + feats;
    auto i = s.find("|" + name + "=");
    if (i == string::npos) return {};
    i += name.size() + 2;
    auto end = s.find('|', i);
    return s.substr(i, end == string::npos ? end : end - i);
}
} // namespace
string case_value(const string & feats) {
    return attribute(feats, "Case");
}
void case_cues(ContextWord & w, const string & feats) {
    w.definite = attribute(feats, "Definite");
    w.agreement = attribute(feats, "Gender") + ":" + attribute(feats, "Number");
}

namespace {
// Capture adjacent construct chains, coordination and the nearest
// nominal head. Inputs are frozen before either prediction pass.
vector<string> case_attributes(const ContextSentence & s, size_t i) {
    vector<string> f;
    auto & w = s[i];
    auto p = "C" + w.pos + ":";
    auto slot = [&](size_t j) { return s[j].pos + ":" + s[j].definite; };
    f.push_back(p + w.definite);
    f.push_back(p + w.agreement);
    f.push_back(p + w.lemma);
    for (int dir : { -1, 1 }) {
        auto side = dir < 0 ? "<" : ">";
        string path = p + side;
        bool nominal = false, verb = false, prep = false;
        for (size_t d = 1; d <= 7; ++d) {
            if (dir < 0 ? d > i : i + d >= s.size()) break;
            size_t j = dir < 0 ? i - d : i + d;
            auto & x = s[j];
            if (x.pos == "PUNCT" || x.pos == "SYM") break;
            auto k = p + side + to_string(d) + ":";
            path += x.pos + "/";
            if (d <= 4) {
                f.push_back(path);
                f.push_back(path + w.definite);
                f.push_back(k + slot(j));
                f.push_back(k + slot(j) + ":" + w.definite);
                f.push_back(k + x.lemma);
                f.push_back(k + x.form);
                f.push_back(k + x.pos + ":" + w.form);
                if (d > 1) f.push_back(k + slot(j) + "/" + slot(dir < 0 ? j + 1 : j - 1));
            }
            if (!nominal && (x.pos == "NOUN" || x.pos == "PROPN" || x.pos == "ADJ")) {
                nominal = true;
                auto a = p + side + slot(j) + ":" + (w.agreement == x.agreement ? "same" : "other");
                f.push_back(a);
                f.push_back(a + ":" + w.definite);
                f.push_back(k + a);
                if (j) f.push_back(a + ":" + slot(j - 1));
            }
            if ((!verb && (x.pos == "VERB" || x.pos == "AUX")) || (!prep && x.pos == "ADP")) {
                auto a = p + side + x.pos + ":";
                f.push_back(a + x.lemma);
                f.push_back(a + w.definite);
                f.push_back(a + to_string(d));
                f.push_back(a + (nominal ? "nominal" : "direct"));
                if (x.pos == "ADP")
                    prep = true;
                else
                    verb = true;
            }
        }
    }
    return f;
}

string lex(const ContextWord & w) {
    return w.pos + ":" + w.form;
}
string tail(const u32string & w, size_t n) {
    return py_str::to_utf8(w.substr(w.size() > n ? w.size() - n : 0));
}

// Keep the accented surface cues in the base model. The extra edit
// features also compare stems without Greek accents and breathing marks.
u32string stem_key(const string & text, const string & lang) {
    auto chars = py_str::from_utf8(key(text, lang));
    if (lang != "grc") return chars;
    vector<uint32_t> parts;
    for (auto c : chars) core_nfc::decompose(c, parts);
    u32string result;
    for (auto c : parts)
        if (!core_nfc::combining_class(c)) result.push_back(c);
    return result;
}

void add_paradigm(vector<string> & f, const ContextWord & w, const string & lang) {
    if (w.lemma.empty() || w.lemma == "_") return;
    auto word = stem_key(w.form, lang), base = stem_key(w.lemma, lang);
    if (word.empty() || base.empty()) return;
    auto add = [&](const string & name) { f.push_back("@" + w.pos + ":" + name); };
    if (lang == "ar") {
        // Preserve the difference between vowels on an inflection and
        // vowels on the predicted dictionary form, even for the same stem.
        vector<string> cues;
        arabic_vocalization(cues, py_str::from_utf8(w.form));
        for (auto & cue : cues) add("form-" + cue);
        cues.clear();
        arabic_vocalization(cues, py_str::from_utf8(w.lemma));
        for (auto & cue : cues) add("head-" + cue);
    }
    auto ending = tail(word, 2);
    add("lemma=" + w.lemma);
    add("base=" + py_str::to_utf8(base));
    add("surface=" + py_str::to_utf8(word));
    add("pair=" + w.lemma + ":" + ending);
    add(word == base ? "identity" : "changed");
    for (size_t n = 1; n <= 4 && n <= base.size(); ++n) {
        auto lemma_tail = tail(base, n);
        add("l=" + lemma_tail);
        add("e=" + lemma_tail + ":" + tail(word, n));
        add("x=" + lemma_tail + ":" + ending);
    }
    // Longest shared contiguous stem. Bounded work even for long inputs.
    if (word.size() > 48 || base.size() > 48) return;
    size_t best = 0, iword = 0, ibase = 0;
    for (size_t i = 0; i < word.size(); ++i)
        for (size_t j = 0; j < base.size(); ++j) {
            if (i && j && word[i - 1] == base[j - 1]) continue;
            size_t n = 0;
            while (i + n < word.size() && j + n < base.size() && word[i + n] == base[j + n]) ++n;
            if (n > best) {
                best = n;
                iword = i;
                ibase = j;
            }
        }
    if (!best) return;
    auto pre = py_str::to_utf8(base.substr(0, ibase)) + ">" + py_str::to_utf8(word.substr(0, iword));
    auto post = py_str::to_utf8(base.substr(ibase + best)) + ">" + py_str::to_utf8(word.substr(iword + best));
    add("prefix=" + pre);
    add("suffix=" + post);
    add("edit=" + pre + ":" + post);
    add("start=" + pre + ":" + ending);
    add("end=" + post + ":" + ending);
    add("class=" + tail(base, 2) + ":" + post);
}

// Only the optional paradigm mode reads the current lemma. No reference
// dependencies or reference feature bundles are used as predictors.
vector<string> attributes(const ContextSentence & s, size_t i, const string & lang, bool wide, bool paradigm) {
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
    if (w.role != WordRole::None) {
        auto role = [](const ContextWord & x) { return to_string(static_cast<int>(x.role)); };
        auto slot = "~" + p + role(w) + ":";
        f.push_back(slot);
        f.push_back(slot + "w" + w.form);
        f.push_back(slot + "e" + e);
        f.push_back(slot + "l" + l.form);
        f.push_back(slot + "r" + r.form);
        f.push_back(slot + "p" + l.pos + ":" + r.pos);
        f.push_back(slot + "b" + role(l) + ":" + role(r));
        f.push_back(slot + "a" + ll.pos + ":" + l.pos);
        f.push_back(slot + "z" + r.pos + ":" + rr.pos);
        // Accumulate short-range evidence for case and agreement.
        for (size_t d = 1; d <= 4 && d <= i; ++d) {
            auto & x = s[i - d];
            if (x.pos == "PUNCT") break;
            if (x.pos == "VERB" || x.pos == "ADP" || x.pos == "AUX") {
                auto k = slot + to_string(d) + x.pos;
                f.push_back(k);
                f.push_back(k + ":" + x.form);
                f.push_back(k + ":" + l.pos);
                break;
            }
        }
    }
    if (paradigm) add_paradigm(f, w, lang);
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
    paradigm = mode == ContextMode::Paradigm;
    const bool refine = mode != ContextMode::Surface;
    wide = mode == ContextMode::Wide || mode == ContextMode::Compact;
    map<string, set<string>> seen;
    for (auto & s : data)
        for (auto & w : s)
            if (!w.target.empty()) seen[w.pos].insert(w.target);
    out << (case_only  ? "CrispNLP-case-1\t"
            : paradigm ? "CrispNLP-paradigm-1\t"
            : wide     ? "CrispNLP-wide-1\t"
            : refine   ? "CrispNLP-agreement-1\t"
                       : "CrispNLP-context-1\t")
        << lang << '\n';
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
            if (labels.size() > 1) {
                for (auto & x : attributes(s, i, lang, wide, paradigm)) item.inputs.push_back(intern(x));
                if (case_only)
                    for (auto & x : case_attributes(s, i)) item.inputs.push_back(intern(x));
            }
            items.push_back(move(item));
        }
    }
    if (case_only || mode == ContextMode::Compact) {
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
    if (paradigm) {
        set<string> forms;
        for (auto & entry : counts) forms.insert(entry.first.second);
        for (auto & form : forms) out << "K\t" << form << '\n';
    }
    // Restrict frequent spellings to analyses observed for this POS.
    // Always use the entire inventory during fitting to learn backoffs.
    for (auto & [key, allowed] : counts) {
        size_t n = 0;
        for (auto & it : allowed) n += it.second;
        if (case_only || n < 3 || allowed.size() == inventory.at(key.first).size()) continue;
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

void ContextModel::load(const string & lang, istream & in, bool expect_paradigm) {
    string line;
    if (!getline(in, line)) throw invalid_argument("missing context model header");
    if (case_only && (lang != "ar" || line != "CrispNLP-case-1\t" + lang))
        throw invalid_argument("wrong case model header");
    wide = line == "CrispNLP-wide-1\t" + lang;
    paradigm = line == "CrispNLP-paradigm-1\t" + lang;
    if (paradigm != expect_paradigm) throw invalid_argument("wrong paradigm model header");
    agreement = case_only || paradigm || wide || line == "CrispNLP-agreement-1\t" + lang;
    if (!agreement && line != "CrispNLP-context-1\t" + lang) throw invalid_argument("wrong context model header");
    bool labels = true;
    while (getline(in, line)) {
        if (line == "END" && (!paradigm || !seen_forms.empty()) && !inventory.empty() && in.peek() == EOF && in.eof())
            return;
        auto f = fields(line);
        if (f.size() < 2 || f[1].empty()) throw invalid_argument("bad context model row");
        if (f[0] == "B" && labels && f.size() == 3) {
            if (case_only && (f[2].rfind("Case=", 0) != 0 || f[2].size() == 5 || f[2].find('|') != string::npos))
                throw invalid_argument("invalid case label");
            add(f[1], f[2]);
            continue;
        }
        labels = false;
        if (paradigm && f[0] == "K" && f.size() == 2) {
            if (!seen_forms.insert(f[1]).second) throw invalid_argument("duplicate paradigm form");
        } else if (!case_only && f[0] == "L" && f.size() >= 4 && inventory.count(f[1]) && !f[2].empty()) {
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

void ContextModel::apply(const string & lang, Document & doc, size_t begin, size_t end, bool all_forms,
                         const vector<WordRole> & roles) const {
    ContextSentence s;
    for (size_t i = begin; i < end; ++i)
        s.push_back({ doc.native.tokens[i].text,
                      doc.upos(i),
                      {},
                      (paradigm || case_only) ? doc.readings[i].lemma : string{},
                      roles.empty() ? WordRole::None : roles.at(i - begin) });
    if (case_only)
        for (size_t j = 0; j < s.size(); ++j) case_cues(s[j], doc.readings[begin + j].feats);
    vector<int64_t> scores(components.size());
    vector<string> guesses(s.size());
    for (int pass = agreement ? 0 : 1; pass <= 1; ++pass)
        for (size_t j = 0; j < s.size(); ++j) {
            auto & w = s[j];
            auto & reading = doc.readings[begin + j];
            auto labels = inventory.find(w.pos);
            if (labels == inventory.end() || reading.source == "native" || w.pos == "PUNCT" || w.pos == "SYM") continue;
            if (case_only && case_value(reading.feats).empty()) continue;
            bool seen = paradigm && seen_forms.count(w.form);
            if (paradigm && (w.lemma.empty() || w.lemma == "_" || (pass && seen && !all_forms))) continue;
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
                accumulate(attributes(s, j, lang, wide, paradigm));
                if (case_only) accumulate(case_attributes(s, j));
                if (agreement && pass) accumulate(neighbors(s, j, guesses));
            }
            if (!pass)
                guesses[j] = labels->second[choose(labels->second, scores)].name;
            else {
                auto & label = labels->second[choose(labels->second, scores, allowed)].name;
                if (case_only) {
                    // Preserve numeral inflections from the full bundle model.
                    if (w.pos == "NUM") continue;
                    auto i = reading.feats.rfind("Case=", 0) == 0 ? 0 : reading.feats.find("|Case=") + 1;
                    reading.feats.replace(i, 5 + case_value(reading.feats).size(), label);
                } else
                    reading.feats = label;
                if (paradigm) reading.feature_source = seen ? "paradigm-seen" : "paradigm-unseen";
            }
        }
}
} // namespace crispnlp
