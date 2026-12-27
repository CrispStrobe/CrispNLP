#pragma once
#include "internal.h"
#include "core/py_str.h"
#include "core/unicode_categ.h"
#include <charconv>
#include <iostream>
#include <set>
#include <sstream>

namespace crispnlp {
namespace arabic_data {
using namespace std;

inline void word(ostream & out, size_t i, const string & form, const string & lemma, const string & pos,
                 const string & feats) {
    out << i << '\t' << form << '\t' << lemma << '\t' << pos << "\t_\t" << (feats.empty() ? "_" : feats)
        << "\t_\t_\t_\t_\n";
}

inline void unimorph(istream & in, ostream & train, ostream & dev) {
    const map<string, string> tags = { { "N", "NOUN" }, { "V", "VERB" }, { "ADJ", "ADJ" } };
    const map<string, string> features = {
        { "SG", "Number=Sing" },    { "DU", "Number=Dual" },       { "PL", "Number=Plur" },
        { "MASC", "Gender=Masc" },  { "FEM", "Gender=Fem" },       { "ACC", "Case=Acc" },
        { "GEN", "Case=Gen" },      { "NOM", "Case=Nom" },         { "DEF", "Definite=Def" },
        { "NDEF", "Definite=Ind" }, { "PSSD", "Definite=Cons" },   { "ACT", "Voice=Act" },
        { "PASS", "Voice=Pass" },   { "PST", "Tense=Past" },       { "IPFV", "Aspect=Imp" },
        { "PRF", "Aspect=Perf" },   { "IND", "Mood=Ind" },         { "SBJV", "Mood=Sub" },
        { "IMP", "Mood=Imp" },      { "1", "Person=1" },           { "2", "Person=2" },
        { "3", "Person=3" },        { "V.PTCP", "VerbForm=Part" }, { "V.MSDR", "VerbForm=Vnoun" }
    };
    string line;
    size_t kept = 0, skipped = 0;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto f = fields(line);
        if (f.size() != 3 || f[0].empty() || f[1].empty()) throw invalid_argument("invalid UniMorph row");
        if (f[0].find(' ') != string::npos || f[1].find(' ') != string::npos) {
            ++skipped;
            continue;
        }
        istringstream parts(f[2]);
        string part;
        getline(parts, part, ';');
        auto pos = tags.at(part);
        set<string> labels;
        while (getline(parts, part, ';')) {
            if (part == "LGSPEC1" || part == "INFM") continue;
            labels.insert(features.at(part));
        }
        string feats;
        for (auto & label : labels) feats += (feats.empty() ? "" : "|") + label;
        // Hold out entire normalized headwords, including all their vocalizations.
        auto family = key(f[0], "ar");
        if (family.empty()) throw invalid_argument("empty UniMorph headword");
        uint32_t hash = 2166136261u;
        for (unsigned char c : family) hash = (hash ^ c) * 16777619u;
        auto & out = hash % 10 == 0 ? dev : train;
        word(out, 1, f[1], f[0], pos, feats);
        out << '\n';
        ++kept;
    }
    if (!in.eof() || !kept) throw invalid_argument("empty or incomplete UniMorph input");
    cerr << "UniMorph single words=" << kept << " skipped=" << skipped << '\n';
}

// QuranMorph uses quoted single-line fields and doubled quotes.
inline vector<string> csv(const string & s) {
    vector<string> row;
    for (size_t i = 0;;) {
        string field;
        if (i < s.size() && s[i] == '"') {
            ++i;
            for (;;) {
                if (i == s.size()) throw invalid_argument("unterminated CSV field");
                char c = s[i++];
                if (c == '"') {
                    if (i == s.size() || s[i] != '"') break;
                    ++i;
                }
                field += c;
            }
        } else {
            while (i < s.size() && s[i] != ',') {
                if (s[i] == '"') throw invalid_argument("stray quote in CSV field");
                field += s[i++];
            }
        }
        row.push_back(field);
        if (i == s.size()) return row;
        if (s[i++] != ',') throw invalid_argument("expected comma");
    }
}
inline string unpointed(const string & s) {
    string result;
    for (auto c : py_str::from_utf8(s)) {
        if (core_unicode::category(c) == core_unicode::CAT_M || c == 0x640) continue;
        py_str::append_utf8(result, c == 0x671 ? 0x627 : c);
    }
    return result;
}
inline string citation(const string & field) {
    istringstream alternatives(field);
    string part, lemma;
    while (getline(alternatives, part, '|')) {
        istringstream words(part);
        string form;
        words >> form;
        while (!form.empty() && form.back() >= '0' && form.back() <= '9') form.pop_back();
        auto candidate = unpointed(form);
        if (candidate.empty() || (!lemma.empty() && candidate != lemma)) return "_";
        lemma = candidate;
    }
    return lemma.empty() ? "_" : lemma;
}
inline unsigned index_field(const string & s) {
    unsigned n = 0;
    auto end = s.data() + s.size();
    auto r = from_chars(s.data(), end, n);
    if (r.ec != errc{} || r.ptr != end || !n) throw invalid_argument("invalid QuranMorph position");
    return n;
}
inline void quranmorph(istream & in, ostream & train, ostream & dev) {
    const map<string, string> tags = { { "اسم", "NOUN" },          { "اسم علم", "PROPN" },   { "صفة", "ADJ" },
                                       { "فعل ماضي", "VERB" },     { "فعل مضارع", "VERB" },  { "فعل أمر", "VERB" },
                                       { "ضمير", "PRON" },         { "ضمير اشارة", "PRON" }, { "اسم موصول", "PRON" },
                                       { "ظرف", "ADV" },           { "حرف جر", "ADP" },      { "عطف", "CCONJ" },
                                       { "أداة ربط", "SCONJ" },    { "أداة نفي", "PART" },   { "أداة استقبال", "PART" },
                                       { "أداة استفهام", "PART" }, { "أداة", "PART" } };
    const map<string, string> features = { { "فعل ماضي", "Aspect=Perf" },
                                           { "فعل مضارع", "Aspect=Imp" },
                                           { "فعل أمر", "Mood=Imp" } };
    struct Entry {
        string form, lemma, pos, feats;
    };
    map<pair<unsigned, unsigned>, map<unsigned, Entry>> verses;
    string line;
    if (!getline(in, line) ||
        line.substr(0, line.find('\r')) !=
            "sina_id,surah_number,verse_number,verse,word_position,word,POS,qabas_lemma_id,qabas_lemma")
        throw invalid_argument("expected QuranMorph header");
    size_t targets = 0, masked = 0;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find('\t') != string::npos) throw invalid_argument("tab in QuranMorph input");
        auto f = csv(line);
        if (f.size() != 9) throw invalid_argument("expected nine QuranMorph fields");
        auto & verse = verses[{ index_field(f[1]), index_field(f[2]) }];
        Entry v{ unpointed(f[5]), citation(f[8]), "_", "_" };
        if (v.form.empty()) throw invalid_argument("empty QuranMorph word");
        if (tags.count(f[6]) && v.lemma != "_" && v.form.find(' ') == string::npos) {
            v.pos = tags.at(f[6]);
            if (features.count(f[6])) v.feats = features.at(f[6]);
            ++targets;
        } else {
            v.lemma = "_";
            ++masked;
        }
        if (!verse.emplace(index_field(f[4]), v).second) throw invalid_argument("duplicate QuranMorph position");
    }
    if (!in.eof() || !targets) throw invalid_argument("empty or incomplete QuranMorph input");
    for (auto & [ref, verse] : verses) {
        auto & out = ref.first % 10 == 0 ? dev : train;
        unsigned next = 1;
        for (auto & [i, v] : verse) {
            if (i != next++) throw invalid_argument("missing QuranMorph position");
            word(out, i, v.form, v.lemma, v.pos, v.feats);
        }
        out << '\n';
    }
    cerr << "QuranMorph verses=" << verses.size() << " targets=" << targets << " masked=" << masked << '\n';
}
} // namespace arabic_data
} // namespace crispnlp
