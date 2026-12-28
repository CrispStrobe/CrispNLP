// Source adapters. Only the released runtime is linked by the analysis CLI.
#include "internal.h"
#include "exclude.h"
#include "folds.h"
#include "arabic_data.h"
#include <iostream>
#include <set>

using namespace std;
using namespace crispnlp;

namespace {
using arabic_data::word;

// Preserve the book split in CrispEmbed tools/nlp/greek_source.py.
// Project a subset of MACULA features. Never read gloss or domain labels.
void greek(istream & in, ostream & training, ostream & dev) {
    const set<string> train_books = { "MAT", "MRK", "ACT", "ROM", "1CO", "2CO", "GAL", "COL", "1TH", "2TH", "1TI",
                                      "2TI", "TIT", "PHM", "HEB", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD", "REV" };
    const set<string> dev_books = { "LUK", "EPH", "PHP" };
    const map<string, string> tags = { { "noun", "NOUN" }, { "verb", "VERB" }, { "adj", "ADJ" },   { "adv", "ADV" },
                                       { "det", "DET" },   { "art", "DET" },   { "pron", "PRON" }, { "prep", "ADP" },
                                       { "part", "PART" }, { "intj", "INTJ" }, { "num", "NUM" } };
    const map<string, map<string, string>> features = {
        { "case",
          { { "nominative", "Case=Nom" },
            { "accusative", "Case=Acc" },
            { "genitive", "Case=Gen" },
            { "dative", "Case=Dat" },
            { "vocative", "Case=Voc" } } },
        { "degree", { { "comparative", "Degree=Cmp" }, { "superlative", "Degree=Sup" } } },
        { "gender", { { "masculine", "Gender=Masc" }, { "feminine", "Gender=Fem" }, { "neuter", "Gender=Neut" } } },
        { "mood",
          { { "indicative", "Mood=Ind" },
            { "subjunctive", "Mood=Sub" },
            { "imperative", "Mood=Imp" },
            { "optative", "Mood=Opt" },
            { "participle", "VerbForm=Part" },
            { "infinitive", "VerbForm=Inf" } } },
        { "number", { { "singular", "Number=Sing" }, { "plural", "Number=Plur" } } },
        { "person", { { "first", "Person=1" }, { "second", "Person=2" }, { "third", "Person=3" } } },
        { "tense",
          { { "present", "Tense=Pres" },
            { "future", "Tense=Fut" },
            { "imperfect", "Tense=Imp" },
            { "aorist", "Tense=Past" },
            { "perfect", "Tense=Perf" },
            { "pluperfect", "Tense=Pqp" } } },
        { "voice", { { "active", "Voice=Act" }, { "middle", "Voice=Mid" }, { "passive", "Voice=Pass" } } }
    };
    string line, last;
    getline(in, line);
    map<string, size_t> col;
    auto header = fields(line);
    for (size_t i = 0; i < header.size(); ++i) col.emplace(header[i], i);
    set<string> seen, books;
    size_t n = 0;
    while (getline(in, line)) {
        auto row = fields(line);
        auto get = [&](const string & name) -> const string & { return row.at(col.at(name)); };
        auto ref = get("ref");
        auto book = ref.substr(0, ref.find(' '));
        if (book == "JHN" || book == "JAS") continue;
        if (!dev_books.count(book) && !train_books.count(book)) throw invalid_argument("unknown book " + book);
        books.insert(book);
        if (!seen.insert(get("xml:id")).second) continue;
        auto & out = dev_books.count(book) ? dev : training;
        auto verse = ref.substr(0, ref.find('!'));
        if (verse != last) {
            out << "\n";
            n = 0;
            last = verse;
        }
        auto tag = tags.find(get("class"));
        auto & form = get("text");
        auto & lemma = get("lemma");
        if (form.empty() || lemma.empty() || form.find(' ') != string::npos) continue;
        string pos = tag == tags.end() ? "_" : tag->second;
        if (pos == "NOUN" && get("type") == "proper") pos = "PROPN";
        set<string> labels;
        for (auto & [name, values] : features) {
            auto f = values.find(get(name));
            if (f != values.end()) labels.insert(f->second);
        }
        string feats;
        for (auto & label : labels) feats += (feats.empty() ? "" : "|") + label;
        word(out, ++n, form, lemma, pos, feats);
    }
    if (!in.eof() || books.size() != train_books.size() + dev_books.size())
        throw invalid_argument("incomplete MACULA input");
}

// Each row defines one transparent inflectional pattern and a small set
// of original examples. A dash denotes an empty prefix or suffix.
void examples(istream & in, const string & lang, ostream & out) {
    string line;
    size_t count = 0;
    while (getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        auto row = fields(line);
        if (row.size() < 7) throw invalid_argument("invalid paradigm");
        if (row[0] != lang) continue;
        auto affix = [&](int i) { return row[i] == "-" ? string{} : row[i]; };
        for (size_t i = 6; i < row.size(); ++i) {
            auto sep = row[i].find('/');
            auto stem = row[i].substr(0, sep);
            auto lemma = sep == string::npos ? stem + affix(4) : row[i].substr(sep + 1);
            word(out, 1, affix(2) + stem + affix(3), lemma, row[1], row[5]);
            out << '\n';
            ++count;
        }
    }
    if (!in.eof() || !count) throw invalid_argument("no examples");
}
} // namespace
int main(int argc, char ** argv) {
    try {
        if (argc > 1 && string(argv[1]) == "folds") {
            if (argc != 5) throw invalid_argument("prepare folds LANG FIT.conllu PREFIX");
            folds(argv[2], argv[3], argv[4]);
            return 0;
        }
        if (argc == 6 && string(argv[1]) == "exclude") {
            auto train = open_file(argv[4]), dev = open_file(argv[5]);
            exclude(argv[2], argv[3], train, dev, cout);
            return 0;
        }
        if (argc != 4) throw invalid_argument("prepare LANG SOURCE OUTPUT_DIRECTORY");
        string lang = argv[1], base = string(argv[3]) + "/" + lang;
        auto in = open_file(argv[2]);
        if (lang == "unimorph") base = string(argv[3]) + "/ar_ara-ud";
        if (lang == "quranmorph") base = string(argv[3]) + "/ar_qm-ud";
        ofstream train(base + "-train.conllu");
        train.exceptions(ios::badbit | ios::failbit);
        if (lang == "grc" || lang == "unimorph" || lang == "quranmorph") {
            ofstream dev(base + "-dev.conllu");
            dev.exceptions(ios::badbit | ios::failbit);
            if (lang == "grc")
                greek(in, train, dev);
            else if (lang == "unimorph")
                arabic_data::unimorph(in, train, dev);
            else
                arabic_data::quranmorph(in, train, dev);
            dev.close();
        } else
            examples(in, lang, train);
        train.close();
    } catch (const exception & e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
