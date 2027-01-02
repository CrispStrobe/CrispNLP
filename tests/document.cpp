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
    {
        Config cfg;
        cfg.runtime.language = "fa";
        cfg.resolve_names = true;
        rejects([&] { Analyzer wrong_language(cfg); });
    }
    {
        Document doc;
        doc.native.text = "📜 وكتب";
        auto & token = doc.native.tokens.emplace_back();
        token.start = 5;
        token.end = doc.native.text.size();
        token.text = "وكتب";
        token.pos = "VERB";
        token.segments = {"و", "كتب"};
        token.segment_pos = {"CCONJ", "VERB"};
        auto parts = doc.components();
        check(parts.size() == 2 && parts[0].start_byte == 5 && parts[0].end_byte == 7);
        check(parts[1].start_byte == 7 && parts[1].end_byte == token.end && parts[1].token == 0);
        check(parts[0].upos == "CCONJ" && parts[1].text == "كتب");
        core_json_value::parse(doc.components_json());
        constexpr auto learned = ComponentMode::LearnedSplits;
        rejects([&] { doc.components(learned); });
        doc.words = {{{"وكتب", "NOUN", {}, {}}}};
        check(doc.components(learned).size() == 1 && doc.components(learned)[0].upos == "VERB");
        check(doc.components().size() == 2);
        doc.words[0] = {{"و", "ADP", {}, {}}, {"كتب", "NOUN", {}, {}}};
        check(doc.components(learned)[0].upos == "CCONJ"); // equal spans keep native tags
        doc.words[0][1].form = "الكتب";
        check(doc.components(learned)[1].text == "كتب"); // restored letters have no byte span
        token.segment_pos.pop_back();
        check(doc.components(learned).size() == 1);
        doc.words[0][1].form = "كتب";
        auto split = doc.components(learned);
        check(split.size() == 2 && split[0].upos == "ADP" && split[1].upos == "NOUN");
        check(split[0].start_byte == 5 && split[1].start_byte == 7 && split[1].end_byte == token.end);
        doc.words[0][0].upos = "_";
        check(doc.components(learned).size() == 1);
        doc.words[0] = {{token.text.substr(0, 1), "ADP", {}, {}}, {token.text.substr(1), "NOUN", {}, {}}};
        check(doc.components(learned).size() == 1);
        check(doc.components().size() == 1 && doc.components().front().text == token.text);
        token.segment_pos.push_back("VERB");
        token.segments[1] = "الكتب";
        check(doc.components().size() == 1 && doc.components().front().upos == "VERB");
        token.segments = {token.text.substr(0, 1), token.text.substr(1)};
        check(doc.components().size() == 1);
        token.end--;
        rejects([&] { doc.components(); });
    }
    {
        Document doc;
        auto & token = doc.native.tokens.emplace_back();
        doc.native.text = token.text = "وَمُحَمَّد";
        token.end = token.text.size();
        token.pos = "X";
        token.segments = {"وَ", "مُحَمَّد"};
        token.segment_pos = {"CCONJ", "X"};
        auto tag = [&] { return doc.components(ComponentMode::ArabicNames).back().upos; };
        doc.entities.push_back({0, 1, "PER"});
        check(tag() == "X");
        doc.native.entities.push_back({0, token.end, "PER"});
        check(tag() == "PROPN" && doc.components().back().upos == "X");
        auto parts = doc.components(ComponentMode::ArabicArticlesAndNames);
        check(parts.size() == 2 && parts[0].upos == "CCONJ" && parts[1].upos == "PROPN");
        check(parts[1].start_byte == parts[0].end_byte && parts[1].text == token.segments[1]);
        doc.words = {{{"وَ", "CCONJ", {}, {}}, {"مُحَمَّد", "X", {}, {}}}};
        token.segments.clear();
        token.segment_pos.clear();
        parts = doc.components(ComponentMode::LearnedSplits | ComponentMode::ArabicNames);
        check(parts.size() == 2 && parts[1].upos == "PROPN" && parts[1].start_byte == string("وَ").size());
        token.segments = {"وَ", "مُحَمَّد"};
        token.segment_pos = {"CCONJ", "X"};
        auto & entity = doc.native.entities.front();
        entity.label = "ORG";
        check(tag() == "X");
        entity.label = "LOC";
        check(tag() == "PROPN");
        token.segment_pos[0] = "X";
        check(tag() == "X");
        token.segments.clear();
        token.segment_pos.clear();
        for (auto form : {"زيد", "ز", "زيد3", "XYZ"}) {
            doc.native.text = token.text = form;
            entity.end = token.end = token.text.size();
            check(tag() == (token.text == "زيد" ? "PROPN" : "X"));
            entity.end++;
            check(tag() == "X");
        }
        token.pos = "ADP";
        doc.native.text = token.text = "على";
        entity.end = token.end = token.text.size();
        check(tag() == "ADP");
    }
    {
        Document doc;
        auto & token = doc.native.tokens.emplace_back();
        token.pos = "NOUN";
        auto project = [&](const string & text) {
            doc.native.text = token.text = text;
            token.end = text.size();
            return doc.components(ComponentMode::ArabicArticles);
        };
        auto parts = project("ٱلْكِتَابُ");
        check(doc.components().size() == 1 && parts.size() == 2);
        check(parts[0].text == "ٱلْ" && parts[0].upos == "DET" && parts[1].upos == "NOUN");
        check(parts[0].end_byte == parts[1].start_byte && parts[1].text == "كِتَابُ");
        check(project("الـشَّمْس").at(0).text == "الـ");
        for (auto form : {"ال", "الْب", "الله", "الَّذِي", "الabc", "ألف", "ال٢٣"})
            check(project(form).size() == 1);
        token.pos = "VERB";
        check(project("التحق").size() == 1);
        token.segments = {"لِ", "لْبَيْتِ"};
        token.segment_pos = {"ADP", "NOUN"};
        parts = project("لِلْبَيْتِ");
        check(parts.size() == 3 && parts[1].text == "لْ" && parts[1].upos == "DET");
        check(parts[2].text == "بَيْتِ" && parts[2].end_byte == token.end);
        check(doc.components().size() == 2);
        token.segments = {"لِ", "الْبَيْتِ"};
        check(project("لِلْبَيْتِ").size() == 1);
    }
    {
        Document doc;
        auto & t = doc.native.tokens.emplace_back();
        t.pos = "ADP";
        const auto mode = ComponentMode::ArabicNominalAdverbs;
        auto project = [&](const string & text) {
            doc.native.text = t.text = text;
            t.end = text.size();
            return doc.components(mode).at(0).upos;
        };
        for (auto word : {"بعد", "قَـبْلَ", "بَيْنَ", "أثناء", "خِلَالَ"})
            check(project(word) == "NOUN" && doc.components().at(0).upos == "ADP");
        for (auto word : {"في", "عن", "ب", "على", "إلى", "بعدها", "وبعد", "بجانب", "بعد2"})
            check(project(word) == "ADP");
        t.pos = "VERB";
        check(project("بعد") == "VERB");
        t.pos = "ADP";
        t.segments = {"وَ", "بَعْدَ", "هُ"};
        t.segment_pos = {"CCONJ", "ADP", "PRON"};
        check(project("وَبَعْدَهُ") == "CCONJ");
        auto parts = doc.components(mode | ComponentMode::ArabicNames | ComponentMode::ArabicArticles);
        check(parts.size() == 3 && parts[1].upos == "NOUN" && parts[2].upos == "PRON");
        check(parts[1].text == "بَعْدَ" && parts[1].start_byte == parts[0].end_byte &&
              parts[1].end_byte == parts[2].start_byte && t.segment_pos[1] == "ADP");
    }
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
    // Two distinct grammatical readings must not cancel the shared lemma.
    string ambiguous = "1\trosae\trosa\tNOUN\t_\tCase=Gen\t0\troot\t_\t_\n\n"
                       "1\trosae\trosa\tNOUN\t_\tCase=Dat\t0\troot\t_\t_\n";
    istringstream split_train(ambiguous), split_gold(ambiguous), repeat_train(ambiguous);
    ostringstream split_out, repeat_out, split_score;
    train_split("la", split_train, split_out);
    train_split("la", repeat_train, repeat_out);
    check(split_out.str() == repeat_out.str());
    istringstream split_in(split_out.str());
    evaluate("la", split_in, split_gold, split_score);
    check(split_score.str().find("la\t2\t2\t0\t2\t2\t1\t1\n") != string::npos);
    istringstream broken("CrispNLP-split-1\tla\nF\tx\tbad\t9999999999999999999\n");
    rejects([&] { evaluate("la", broken, split_gold, split_score); });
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
    // Surface offsets need not agree across files when whitespace differs.
    string example = "1-2\tmecum\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No\n"
                     "1\tme\tego\tPRON\t_\tCase=Abl\t0\troot\t_\t_\n"
                     "2\tcum\tcum\tADP\t_\t_\t1\tcase\t_\t_\n"
                     "3\tRoma\tRoma\tPROPN\t_\tCase=Nom\t1\tdep\t_\t_\n";
    string peer_text = "1\tmecum\t_\t_\t_\t_\t_\t_\t_\t_\n2\tRoma\tRoma\tPROPN\t_\tCase=Nom\t_\t_\t_\t_\n";
    istringstream surfaces(example), reference(example), peer(peer_text);
    ostringstream exported, paired;
    export_surfaces(surfaces, exported);
    check(exported.str() == "[\"mecum\",\"Roma\"]\n");
    audit(empty, reference, &peer, paired);
    check(paired.str().find("joint\t1\t0\t1\t1\t0\t0\t1\t0\n") != string::npos);
    for (auto invalid : { peer_text + "\n" + peer_text, peer_text.substr(0, peer_text.find("2\tRoma")),
                          string("1\twrong\t_\t_\t_\t_\t_\t_\t_\t_\n2\tRoma\t_\t_\t_\t_\t_\t_\t_\t_\n") }) {
        istringstream input(example), system(invalid);
        rejects([&] { audit(empty, input, &system, paired); });
    }
    // Exactly 19/20 is insufficient for a strictly greater than 95% target.
    string twenty;
    for (int i = 0; i < 20; ++i) twenty += example + "\n";
    istringstream twenty_rows(twenty);
    ostringstream threshold;
    audit(empty, twenty_rows, nullptr, threshold);
    check(threshold.str().find("joint\t20\t0\t20\n") != string::npos);
    cerr << "Document contracts passed\n";
}
