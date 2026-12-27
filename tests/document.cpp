#include "crispnlp/document.h"
#include "core/json_value.h"
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace crispnlp;
using namespace std;
void check(bool b) {
    if (!b) throw runtime_error("document contract failed");
}
template <class F> void rejects(F f) {
    try {
        f();
    } catch (const invalid_argument &) {
        return;
    }
    throw runtime_error("expected rejection");
}
int main(int argc, char ** argv) {
    check(argc == 2);
    for (auto & row : map<string, string>{ { "la", "Marcus Tullius Cicero" },
                                           { "he", "תל אביב" },
                                           { "ar", "ابن سينا" },
                                           { "fa", "دانشگاه تهران" },
                                           { "grc", "Σωκράτης" } }) {
        Config cfg;
        cfg.runtime.language = row.first;
        cfg.entities = argv[1];
        Analyzer a(cfg);
        auto d = a.process(row.second + ". " + row.second + "!");
        check(d.entities.size() == 2 && d.native.sentences.size() == 2);
        for (auto span : d.entities) {
            auto begin = d.native.tokens[span.begin].start, end = d.native.tokens[span.end - 1].end;
            check(d.native.text.substr(begin, end - begin) == row.second);
        }
        check(d.readings.size() == d.native.tokens.size());
        core_json_value::parse(d.json());
        check(a.process("").conllu().empty());
        check(d.conllu().find("# sent_id = 2\n1\t") != string::npos);
    }
    Config latin;
    latin.runtime.language = "la";
    latin.entities = argv[1];
    Analyzer names(latin);
    check(names.process("MARCUS TULLIUS CICERO").entities.size() == 1);
    check(names.process("roma").entities.size() == 1);
    istringstream corpus("1\tpuellas\tpuella\tNOUN\t_\tCase=Acc|Number=Plur\t0\troot\t_\t_\n");
    ostringstream model;
    train("la", corpus, model);
    istringstream m(model.str()), gold("1\tPuellas\tpuella\tNOUN\t_\tCase=Acc|Number=Plur\t0\troot\t_\t_\n");
    ostringstream score;
    evaluate("la", m, gold, score);
    check(score.str().find("la\t1\t1\t0\t1\t1\t1\t1\n") != string::npos);
    istringstream bad("1\tbad\n");
    rejects([&] { train("ar", bad, model); });
    istringstream wrong(model.str());
    rejects([&] { evaluate("he", wrong, gold, score); });
    Config empty;
    empty.runtime.language = "la";
    istringstream ranges("1-2\tmecum\t_\t_\t_\t_\t_\t_\t_\t_\n"
                         "1\tme\tego\tPRON\t_\tCase=Abl\t0\troot\t_\t_\n"
                         "2\tcum\tcum\tADP\t_\t_\t1\tcase\t_\t_\n"
                         "3\tRoma\tRoma\tPROPN\t_\tCase=Nom\t1\tdep\t_\t_\n");
    ostringstream raw;
    evaluate_pipeline(empty, ranges, raw);
    check(raw.str().find("la\t1\t1\t0\t0\t1\t1\t1\t0\t0\n") != string::npos);
    cerr << "Document contracts passed\n";
}
