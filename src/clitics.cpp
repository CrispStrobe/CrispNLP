#include "clitics.h"
#include "words.h"
#include "internal.h"
#include "core/py_str.h"
#include <algorithm>
#include <charconv>
#include <limits>
#include <sstream>

namespace crispnlp {
using namespace std;
namespace {
constexpr size_t limit = 48;
template <class T> T integer(const string & s) {
    T n{};
    auto end = s.data() + s.size();
    auto r = from_chars(s.data(), end, n);
    if (r.ec != errc{} || r.ptr != end) throw invalid_argument("invalid clitic model integer");
    return n;
}
string bucket(size_t n) {
    return n < 4 ? to_string(n) : n < 10 ? "4+" : n < 50 ? "10+" : "50+";
}

void check_language(const string & lang) {
    if (lang != "ar" && lang != "he") throw invalid_argument("clitics require ar or he");
}
} // namespace

Clitics::Rule Clitics::derive(const Printed & word) {
    Rule r;
    auto u = py_str::from_utf8(word.form);
    size_t best = 0, start = 0, offset = 0;
    for (auto & part : word.parts) {
        auto v = py_str::from_utf8(part.form);
        if (u.size() <= limit && v.size() <= limit)
            for (size_t i = 0; i < u.size(); ++i)
                for (size_t j = 0; j < v.size(); ++j) {
                    if (i && j && u[i - 1] == v[j - 1]) continue;
                    size_t n = 0;
                    while (i + n < u.size() && j + n < v.size() && u[i + n] == v[j + n]) ++n;
                    if (n > best) {
                        best = n;
                        start = i;
                        offset = j;
                        r.slot = r.parts.size();
                    }
                }
        r.parts.push_back(part.form);
    }
    if (best < 2 || start > 4 || u.size() - start - best > 4) {
        r.left = u;
        r.slot = r.parts.size();
    } else {
        r.left = u.substr(0, start);
        r.right = u.substr(start + best);
        auto v = py_str::from_utf8(r.parts[r.slot]);
        r.prefix = py_str::to_utf8(v.substr(0, offset));
        r.suffix = py_str::to_utf8(v.substr(offset + best));
        r.parts[r.slot].clear();
    }
    return r;
}

vector<string> Clitics::Rule::expand(const u32string & u) const {
    if (slot == parts.size()) {
        if (u != left) throw invalid_argument("wrong clitic exception");
        return parts;
    }
    if (u.size() < left.size() + right.size() + 2 || u.compare(0, left.size(), left) ||
        u.compare(u.size() - right.size(), right.size(), right))
        throw invalid_argument("inapplicable clitic rewrite");
    auto result = parts;
    result[slot] = prefix + py_str::to_utf8(u.substr(left.size(), u.size() - left.size() - right.size())) + suffix;
    return result;
}

bool Clitics::offers(const string & form, const JointSentence & target) const {
    auto u = py_str::from_utf8(form);
    for (auto id : candidates(form, u, false)) {
        if (!id || rules[id].parts.size() != target.size()) continue;
        auto expansion = rules[id].expand(u);
        if (equal(expansion.begin(), expansion.end(), target.begin(), [](auto & a, auto & b) { return a == b.form; }))
            return true;
    }
    return false;
}
void Clitics::index() {
    for (size_t i = 1; i < rules.size(); ++i) {
        auto & r = rules[i];
        if (frequency[i] >= 2 && r.slot < r.parts.size()) affixes[{ r.left, r.right }].push_back(i);
    }
}
vector<size_t> Clitics::candidates(const string & form, const u32string & u, bool mask) const {
    vector<size_t> ids;
    auto it = lexicon.find(form);
    if (!mask && it != lexicon.end()) {
        for (auto & item : it->second) ids.push_back(item.first);
        return ids;
    }
    ids.push_back(0);
    if (u.size() > limit) return ids;
    for (size_t a = 0; a <= 4 && a + 2 <= u.size(); ++a)
        for (size_t b = 0; b <= 4 && a + b + 2 <= u.size(); ++b) {
            auto f = affixes.find({ u.substr(0, a), u.substr(u.size() - b) });
            if (f != affixes.end()) ids.insert(ids.end(), f->second.begin(), f->second.end());
        }
    return ids;
}

vector<string> Clitics::features(const string & form, const u32string & u, const string & l, const string & r,
                                 size_t id, bool mask) const {
    auto code = to_string(id) + ":";
    auto & rule = rules[id];
    auto p = id ? rule.expand(u) : vector<string>{ form };
    auto stem = p[min(rule.slot, p.size() - 1)];
    // Exclude every occurrence of the masked printed spelling. An
    // unrelated candidate must keep all its actual training evidence.
    auto support = [&](const string & candidate) {
        auto it = stems.find(candidate);
        if (it == stems.end()) return size_t(0);
        auto n = it->second;
        if (mask) {
            for (auto & [k, count] : lexicon.at(form)) {
                if (!k) {
                    if (candidate == form) n -= count;
                } else {
                    for (auto & part : rules[k].expand(u))
                        if (part == candidate) n -= count;
                }
            }
        }
        return n;
    };
    auto freq = bucket(support(stem));
    auto letters = py_str::from_utf8(stem);
    auto len = to_string(min<size_t>(8, letters.size()));
    const auto kind = string(id ? "split:" : "keep:");
    vector<string> f{ code,           code + "f" + freq, code + "n" + len,
                      code + "l" + l, code + "r" + r,    code + "t" + len + ":" + freq };
    auto article = string(language == "ar" ? "ال" : "ה");
    bool definite = stem.size() > article.size() && stem.compare(0, article.size(), article) == 0;
    auto alternate = definite ? stem.substr(article.size()) : article + stem;
    auto other = bucket(support(alternate));
    f.push_back(code + "article" + other);
    f.push_back(kind + "article" + other + ":" + freq);
    if (definite) f.push_back(code + "definite");
    for (size_t n = 1; n <= 3 && n <= letters.size(); ++n) {
        auto a = py_str::to_utf8(letters.substr(0, n)), b = py_str::to_utf8(letters.substr(letters.size() - n));
        f.push_back(kind + "begin" + a);
        f.push_back(kind + "end" + b);
        f.push_back(code + "begin" + a);
        f.push_back(code + "end" + b);
    }
    auto left = py_str::from_utf8(l), right = py_str::from_utf8(r);
    for (size_t n = 1; n <= 2; ++n) {
        if (left.size() >= n) f.push_back(code + "left" + py_str::to_utf8(left.substr(left.size() - n)));
        if (right.size() >= n) f.push_back(code + "right" + py_str::to_utf8(right.substr(0, n)));
    }
    if (!mask) {
        f.push_back(code + "w" + form);
        f.push_back(code + "L" + l + ":" + form);
        f.push_back(code + "R" + r + ":" + form);
        f.push_back(code + "s" + stem);
        auto lex = lexicon.find(form);
        if (lex != lexicon.end()) {
            auto count = lex->second.at(id);
            f.push_back("count" + bucket(count));
            if (none_of(lex->second.begin(), lex->second.end(), [&](auto & e) { return e.second > count; }))
                f.push_back("majority");
        }
    }

    f.push_back(kind + freq);
    f.push_back(kind + len + ":" + freq);
    if (id) {
        f.push_back("strength" + bucket(frequency[id]));
        f.push_back("prefix" + p.front() + ":" + l);
        f.push_back("suffix" + p.back() + ":" + r);
    }
    for (size_t k = 1; k <= 3 && k <= u.size(); ++k) {
        auto a = py_str::to_utf8(u.substr(0, k)), b = py_str::to_utf8(u.substr(u.size() - k));
        f.push_back(code + "a" + a);
        f.push_back(code + "b" + b);
        f.push_back(code + "x" + a + ":" + freq);
        f.push_back(code + "y" + b + ":" + freq);
    }
    return f;
}

void Clitics::fit(const string & lang, const vector<Passage> & data, ostream & out) {
    check_language(lang);
    language = lang;
    out << "CrispNLP-clitics-3\t" << lang << '\n';
    map<string, size_t> ids;
    vector<vector<size_t>> targets;
    vector<JointSentence> expanded;
    for (auto & s : data) {
        auto & gold = targets.emplace_back();
        auto & words = expanded.emplace_back();
        for (auto & w : s) {
            if (w.parts.empty() || w.parts.size() > 16) throw invalid_argument("invalid expansion length");
            size_t id = 0;
            if (w.parts.size() > 1) {
                auto r = derive(w);
                ostringstream key;
                key << "R\t" << py_str::to_utf8(r.left) << '\t' << py_str::to_utf8(r.right) << '\t' << r.slot << '\t'
                    << r.prefix << '\t' << r.suffix;
                for (auto & part : r.parts) key << '\t' << part;
                auto [it, added] = ids.emplace(key.str(), rules.size());
                if (added) {
                    out << it->first << '\n';
                    rules.push_back(move(r));
                    frequency.push_back(0);
                }
                id = it->second;
            }
            gold.push_back(id);
            ++frequency[id];
            ++lexicon[w.form][id];
            for (size_t j = 0; j < w.parts.size(); ++j) {
                ++stems[w.parts[j].form];
                words.push_back(w.parts[j]);
                words.back().role = word_role(j, w.parts.size());
            }
        }
    }
    if (rules.size() == 1) throw invalid_argument("no multiword tokens in training data");
    for (auto & [form, options] : lexicon)
        for (auto & [id, count] : options) out << "K\t" << form << '\t' << id << '\t' << count << '\n';
    for (auto & [form, n] : stems) out << "T\t" << form << '\t' << n << '\n';
    index();
    {
        // Hide infrequent unambiguous entries to learn productive affix decisions.
        // Train only on candidates the decoder can actually construct.
        struct Sample {
            size_t gold;
            vector<vector<size_t>> options;
        };
        struct Weight {
            int64_t value = 0, last = 0, sum = 0;
            void update(int64_t step, int delta) {
                sum += (step - last) * value;
                last = step;
                value += delta;
            }
        };
        vector<Sample> samples;
        vector<Weight> params;
        unordered_map<string, size_t> names;
        for (size_t j = 0; j < data.size(); ++j) {
            auto & s = data[j];
            for (size_t i = 0; i < s.size(); ++i) {
                auto & form = s[i].form;
                auto & counts = lexicon.at(form);
                bool hide = counts.size() == 1 && counts.begin()->second <= 3;
                if (counts.size() == 1 && !hide) continue;
                auto u = py_str::from_utf8(form);
                auto options = candidates(form, u, hide);
                auto best = find(options.begin(), options.end(), targets[j][i]);
                if (options.size() <= 1 || best == options.end()) continue;
                Sample sample{ size_t(best - options.begin()), {} };
                for (auto id : options) {
                    auto & x = sample.options.emplace_back();
                    for (auto & name :
                         features(form, u, i ? s[i - 1].form : "", i + 1 < s.size() ? s[i + 1].form : "", id, hide)) {
                        auto [it, added] = names.emplace(name, params.size());
                        if (added) params.emplace_back();
                        x.push_back(it->second);
                    }
                }
                samples.push_back(move(sample));
            }
        }
        int64_t step = 0;
        for (int epoch = 0; epoch < 7; ++epoch)
            for (auto & sample : samples) {
                size_t winner = 0;
                int64_t best = numeric_limits<int64_t>::min();
                for (size_t i = 0; i < sample.options.size(); ++i) {
                    int64_t score = 0;
                    for (auto k : sample.options[i]) score += params[k].value;
                    if (score > best) {
                        best = score;
                        winner = i;
                    }
                }
                if (winner != sample.gold) {
                    for (auto k : sample.options[winner]) params[k].update(step, -1);
                    for (auto k : sample.options[sample.gold]) params[k].update(step, 1);
                }
                ++step;
            }
        map<string, int64_t> sorted;
        for (auto & [name, k] : names) {
            auto & p = params[k];
            p.update(step, 0);
            if (p.sum) sorted.emplace(name, p.sum);
        }
        for (auto & [name, value] : sorted) out << "W\t" << name << '\t' << value << '\n';
    }
    out << "WORDS\n";
    joint.fit(lang, expanded, out, true);
}

void Clitics::load(const string & lang, istream & in) {
    check_language(lang);
    language = lang;
    string line;
    if (!getline(in, line) || line != "CrispNLP-clitics-3\t" + lang)
        throw invalid_argument("wrong clitic model header");
    while (getline(in, line)) {
        if (line == "WORDS" && rules.size() > 1 && !lexicon.empty() && !stems.empty()) {
            if (find(frequency.begin() + 1, frequency.end(), 0) != frequency.end())
                throw invalid_argument("missing clitic support");
            index();
            joint.load(lang, in);
            return;
        }
        auto f = fields(line);
        if (f.size() >= 8 && f.size() <= 22 && f[0] == "R" && lexicon.empty()) {
            Rule r{ py_str::from_utf8(f[1]),   py_str::from_utf8(f[2]), integer<size_t>(f[3]), f[4], f[5],
                    { f.begin() + 6, f.end() } };
            if (r.slot > r.parts.size() || (r.slot == r.parts.size() && (r.left.empty() || !r.right.empty() ||
                                                                         !r.prefix.empty() || !r.suffix.empty())))
                throw invalid_argument("invalid clitic rule");
            for (size_t i = 0; i < r.parts.size(); ++i)
                if (r.parts[i].empty() != (i == r.slot)) throw invalid_argument("invalid clitic component");
            rules.push_back(move(r));
            frequency.push_back(0);
            continue;
        }
        if (f.size() == 4 && f[0] == "K" && !f[1].empty()) {
            auto id = integer<size_t>(f[2]), count = integer<size_t>(f[3]);
            if (id >= rules.size() || !count || count > numeric_limits<size_t>::max() - frequency[id] ||
                !lexicon[f[1]].emplace(id, count).second)
                throw invalid_argument("invalid clitic count");
            if (id) rules[id].expand(py_str::from_utf8(f[1]));
            frequency[id] += count;
            continue;
        }
        if (f.size() == 3 && !f[1].empty()) {
            if (f[0] == "T") {
                auto n = integer<size_t>(f[2]);
                if (n && stems.emplace(f[1], n).second) continue;
            } else if (f[0] == "W") {
                auto v = integer<int64_t>(f[2]);
                if (v >= -(1LL << 42) && v <= (1LL << 42) && weights.emplace(f[1], v).second) continue;
            }
        }
        throw invalid_argument("invalid clitic model row");
    }
    throw invalid_argument("incomplete clitic model");
}

void Clitics::apply(Document & doc, Mode mode, const WordModel * words, bool backoff_only) const {
    auto & tokens = doc.native.tokens;
    doc.words.assign(tokens.size(), {});
    for (auto sentence : doc.native.sentences) {
        Document flat;
        vector<WordRole> roles;
        for (size_t i = sentence.begin; i < sentence.end; ++i) {
            auto & t = tokens[i];
            auto & form = t.text;
            auto u = py_str::from_utf8(form);
            size_t winner = 0;
            if (mode != Mode::Intact && t.pos != "PUNCT" && t.pos != "SYM") {
                auto known = lexicon.find(form);
                if (mode == Mode::Lookup) {
                    size_t best = 0;
                    if (known != lexicon.end())
                        for (auto & [id, count] : known->second)
                            if (count > best) {
                                winner = id;
                                best = count;
                            }
                } else {
                    auto options = candidates(form, u, false);
                    winner = options.front();
                    int64_t best = numeric_limits<int64_t>::min();
                    if (options.size() > 1)
                        for (auto id : options) {
                            int64_t score = 0;
                            for (auto & name : features(form, u, i > sentence.begin ? tokens[i - 1].text : "",
                                                        i + 1 < sentence.end ? tokens[i + 1].text : "", id, false)) {
                                auto it = weights.find(name);
                                if (it != weights.end()) score += it->second;
                            }
                            if (score > best) {
                                best = score;
                                winner = id;
                            }
                        }
                }
            }
            auto parts = winner ? rules[winner].expand(u) : vector<string>{ form };
            for (auto & part : parts) {
                roles.push_back(word_role(doc.words[i].size(), parts.size()));
                auto & w = flat.native.tokens.emplace_back();
                w.text = part;
                if (!winner) w.pos = t.pos;
                flat.readings.emplace_back();
                doc.words[i].push_back({ part, {}, {}, {} });
            }
        }
        joint.apply(flat, 0, flat.readings.size(), false, {}, roles);
        if (words) words->apply(flat, roles, backoff_only);
        size_t k = 0;
        for (size_t i = sentence.begin; i < sentence.end; ++i)
            for (auto & word : doc.words[i]) {
                auto & r = flat.readings.at(k);
                word.upos = flat.upos(k++);
                word.dictionary_tag = r.source == "joint-form" || r.source == "joint-sequence";
                word.lemma = r.lemma;
                word.feats = r.feats;
            }
    }
}
} // namespace crispnlp
