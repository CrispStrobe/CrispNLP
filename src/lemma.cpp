#include "lemma.h"
#include "internal.h"
#include "core/nfc.h"
#include "core/py_str.h"
#include <algorithm>
#include <charconv>
#include <limits>
#include <set>

namespace crispnlp {
using namespace std;
namespace {
// Koine grave accents in running text often correspond to acute citation
// forms. Remove editorial vowel lengths in dictionary headwords only.
string greek(const string & s, bool plain) {
    vector<uint32_t> parts;
    for (auto c : py_str::from_utf8(s)) core_nfc::decompose(c, parts);
    string result;
    for (auto c : parts) {
        if (c == 0x304 || c == 0x306) continue;
        if (plain && core_nfc::combining_class(c)) continue;
        py_str::append_utf8(result, c == 0x300 ? 0x301 : c);
    }
    return core_nfc::normalize(result);
}
string spelling(const string & s, const string & lang) {
    return key(lang == "grc" ? greek(s, true) : s, lang);
}
size_t fold(const string & form) {
    uint32_t hash = 2166136261u;
    for (unsigned char c : form) hash = (hash ^ c) * 16777619u;
    return hash % 5;
}
string bucket(size_t n) {
    size_t b = 0;
    while (n) {
        ++b;
        n >>= 1;
    }
    return to_string(b);
}
template <class Map> string best(const Map & choices, const map<string, int64_t> & weights) {
    int64_t highest = numeric_limits<int64_t>::min();
    string answer;
    for (auto & [lemma, features] : choices) {
        int64_t score = 0;
        for (auto & f : features) {
            auto it = weights.find(f);
            if (it != weights.end()) score += it->second;
        }
        if (score > highest) {
            answer = lemma;
            highest = score;
        }
    }
    return answer;
}
} // namespace
string greek_lookup(const string & s) {
    return greek(s, false);
}

void LemmaModel::observe(const string & form, const string & pos, const string & lemma) {
    ++dictionary[spelling(form, lang)][lemma];
    if (mode == LemmaMode::Unpointed) return patterns.observe(form, pos, lemma);
    if (mode == LemmaMode::Vocalized) patterns.observe(form, pos, lemma);
    ++heads[spelling(lemma, lang)][lemma];
    auto w = py_str::from_utf8(form), l = py_str::from_utf8(lemma);
    if (w.size() > 48 || l.size() > 48) return;
    // Keep a shared stem and learn the two affix substitutions together.
    size_t keep = 0, start = 0, target = 0;
    for (size_t a = 0; a <= 3 && a < w.size(); ++a)
        for (size_t b = 0; b <= 3 && b < l.size(); ++b) {
            size_t k = 0;
            while (a + k < w.size() && b + k < l.size() && w[a + k] == l[b + k]) ++k;
            if (k > keep) {
                keep = k;
                start = a;
                target = b;
            }
        }
    if (keep < 2 || w.size() - start - keep > 7 || l.size() - target - keep > 7) return;
    auto & changes = rules[{ pos, w.substr(0, start), w.substr(start + keep) }];
    auto left = l.substr(0, target), right = l.substr(target + keep);
    for (auto & c : changes)
        if (c.prefix == left && c.suffix == right) {
            ++c.count;
            return;
        }
    changes.push_back({ left, right, 1 });
}

LemmaModel::Options LemmaModel::alternatives(const string & form, const string & pos) const {
    Options out;
    auto word = py_str::from_utf8(form);
    out[form].push_back("copy");
    if (lang == "grc") out[greek_lookup(form)].push_back("acute");
    for (size_t a = 0; a <= 3 && a + 2 <= word.size(); ++a)
        for (size_t b = 0; b <= 7 && a + b + 2 <= word.size(); ++b) {
            auto left = word.substr(0, a), right = word.substr(word.size() - b);
            auto it = rules.find({ pos, left, right });
            if (it == rules.end()) continue;
            auto middle = word.substr(a, word.size() - a - b);
            for (auto & edit : it->second) {
                if (edit.count < 2 && a + b == 0) continue;
                auto candidate = py_str::to_utf8(edit.prefix + middle + edit.suffix);
                string operation = py_str::to_utf8(left) + ":" + py_str::to_utf8(right) + "=" +
                                   py_str::to_utf8(edit.prefix) + ":" + py_str::to_utf8(edit.suffix);
                auto & x = out[candidate];
                x.push_back("edit" + operation);
                x.push_back("support" + bucket(edit.count));
                x.push_back("cut" + to_string(a) + ":" + to_string(b));
                x.push_back("stem" + operation + ":" + py_str::to_utf8(middle.substr(middle.size() - 1)));
                x.push_back("initial" + operation + ":" + py_str::to_utf8(middle.substr(0, 1)));
            }
        }
    if (mode == LemmaMode::Vocalized) {
        // Learn where to copy consonants and insert vowels in the citation
        // form. The ranker can reject this proposal in favor of copying,
        // an ordinary edit or an attested spelling of the same headword.
        out[patterns.predict(form, pos)].push_back("vocalized");
        if (word.size() > 3 && word[0] == U'ا' && word[1] == U'ل')
            out[py_str::to_utf8(word.substr(2))].push_back("article");
    }
    // Restore the exact accented citation spelling of previously seen heads.
    vector<string> known;
    for (auto & entry : out) {
        auto it = heads.find(spelling(entry.first, lang));
        if (it != heads.end())
            for (auto & h : it->second) known.push_back(h.first);
    }
    for (auto & s : known) out.try_emplace(s);
    for (auto & [lemma, x] : out) {
        auto it = heads.find(spelling(lemma, lang));
        if (it != heads.end()) {
            auto h = it->second.find(lemma);
            if (h != it->second.end()) {
                x.push_back("attested");
                x.push_back("freq" + bucket(h->second));
            }
        }
        auto l = py_str::from_utf8(lemma);
        for (size_t n = 1; n <= 4 && n <= word.size(); ++n) {
            auto suffix = py_str::to_utf8(word.substr(word.size() - n));
            auto prefix = py_str::to_utf8(word.substr(0, n));
            string kind = lemma == form ? "I" : "E";
            x.push_back(kind + "s" + suffix);
            x.push_back(kind + "p" + prefix);
            if (n <= l.size()) {
                x.push_back("pair" + suffix + "=" + py_str::to_utf8(l.substr(l.size() - n)));
                x.push_back("pre" + prefix + "=" + py_str::to_utf8(l.substr(0, n)));
            }
        }
        size_t count = x.size();
        for (size_t k = 0; k < count; ++k) x.push_back(pos + "|" + x[k]);
    }
    return out;
}

void LemmaModel::fit(const vector<Example> & samples, ostream & output) {
    set<tuple<string, string, string>> types;
    for (auto & s : samples) types.emplace(s.form, s.pos, s.lemma);
    if (types.empty()) throw invalid_argument("empty lemma corpus");
    if (mode == LemmaMode::Vocalized && lang != "ar") throw invalid_argument("vocalized lemmas require Arabic");
    if (mode == LemmaMode::Unpointed) {
        if (lang != "ar") throw invalid_argument("unpointed lemmas require Arabic");
        for (auto & sample : samples)
            if (arabic_unpointed(sample.lemma) != sample.lemma)
                throw invalid_argument("expected unpointed Arabic lemmas");
    }
    output << (mode == LemmaMode::Unpointed   ? "CrispNLP-lemma-pattern-1\t"
               : mode == LemmaMode::Vocalized ? "CrispNLP-lemma-vocalized-1\t"
                                              : "CrispNLP-lemma-1\t")
           << lang << '\n';
    for (auto & [word, pos, lemma] : types) output << "T\t" << word << '\t' << pos << '\t' << lemma << '\n';
    if (mode == LemmaMode::Unpointed) {
        output << "END\n";
        if (!output) throw runtime_error("cannot write Arabic pattern model");
        return;
    }
    // Fit on predictions from held-out spellings only, then serialize all
    // training types for use at inference. Average after each scored type.
    map<string, int64_t> last, totals;
    int64_t step = 0;
    auto update = [&](const vector<string> & x, int delta) {
        for (auto & name : x) {
            totals[name] += (step - last[name]) * weights[name];
            weights[name] += delta;
            last[name] = step;
        }
    };
    for (size_t group = 0; group < 5; ++group) {
        LemmaModel partial(lang, mode);
        for (auto & [w, p, l] : types)
            if (fold(spelling(w, lang)) != group) partial.observe(w, p, l);
        for (auto & [w, p, l] : types) {
            if (fold(spelling(w, lang)) != group || py_str::from_utf8(w).size() > 48) continue;
            auto options = partial.alternatives(w, p);
            if (options.size() < 2 || !options.count(l)) continue;
            auto guess = best(options, weights);
            if (guess != l) {
                update(options.at(l), 1);
                update(options.at(guess), -1);
            }
            ++step;
        }
    }
    for (auto & [name, w] : weights) {
        auto value = totals[name] + (step - last[name]) * w;
        if (value) output << "W\t" << name << '\t' << value << '\n';
    }
    output << "END\n";
    if (!output) throw runtime_error("cannot write lemma model");
}
void LemmaModel::load(istream & input) {
    string line;
    if (!getline(input, line)) throw invalid_argument("missing lemma model header");
    if (lang == "ar" && line == "CrispNLP-lemma-pattern-1\tar")
        mode = LemmaMode::Unpointed;
    else if (lang == "ar" && line == "CrispNLP-lemma-vocalized-1\tar")
        mode = LemmaMode::Vocalized;
    else if (line == "CrispNLP-lemma-1\t" + lang)
        mode = LemmaMode::Standard;
    else
        throw invalid_argument("wrong lemma model header");
    while (getline(input, line)) {
        if (line == "END" && !dictionary.empty() && input.peek() == EOF && input.eof()) return;
        auto f = fields(line);
        if (f.size() == 4 && f[0] == "T" && !f[1].empty() && !f[2].empty() && !f[3].empty()) {
            if (mode == LemmaMode::Unpointed && arabic_unpointed(f[3]) != f[3])
                throw invalid_argument("expected unpointed Arabic lemmas");
            observe(f[1], f[2], f[3]);
            continue;
        }
        if (mode != LemmaMode::Unpointed && f.size() == 3 && f[0] == "W" && !f[1].empty()) {
            int64_t w = 0;
            auto end = f[2].data() + f[2].size();
            auto r = from_chars(f[2].data(), end, w);
            if (r.ec == errc{} && r.ptr == end && w >= -(1LL << 40) && w <= (1LL << 40) &&
                weights.emplace(f[1], w).second)
                continue;
        }
        throw invalid_argument("invalid lemma model row");
    }
    throw invalid_argument("incomplete lemma model");
}
void LemmaModel::apply(const string & form, const string & pos, Reading & r) const {
    if (dictionary.empty() || pos.empty() || pos == "_" || pos == "PUNCT" || pos == "SYM" || r.source == "native" ||
        r.source == "split-form" || r.source == "form" || r.source == "context" || form.empty() ||
        py_str::from_utf8(form).size() > 48)
        return;
    auto found = dictionary.find(spelling(form, lang));
    if (found != dictionary.end() && found->second.size() == 1) {
        r.lemma = found->second.begin()->first;
        r.source = "lemma-lexicon";
        return;
    }
    auto guess = mode == LemmaMode::Unpointed ? patterns.predict(form, pos) : best(alternatives(form, pos), weights);
    if (r.candidates.size() == 1) {
        guess = lang == "grc" ? greek_lookup(r.candidates.front()) : r.candidates.front();
        r.source = "lemma-inflection";
    } else
        r.source = guess == form ? "lemma-copy" : "lemma-edit";
    r.lemma = guess;
}
} // namespace crispnlp
