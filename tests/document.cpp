#include "crispnlp/document.h"
#include "component_pos.h"
#include "name_net.h"
#include "news_pos.h"
#include "news_calibration.h"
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
        using namespace news_calibration;
        rejects([] { assign({2, 1, 0, 3}); });
        auto group = assign({9, 4, 3, 2, 1});
        check(group == vector<size_t>({0, 1, 2, 3, 3}));
        vector<Vote> votes{{9,1,0},{9,1,1},{7,1,1},{7,1,1}};
        check(extend(0, votes) == 7 && extend(10, votes) == 7);
        check(extend(9, votes) == 9); // Don't count changes already enabled.
        votes.push_back({7,-1,folds});
        check(extend(0, votes) == 0); // A tied development loss vetoes the rule.
        votes.push_back({7,1,folds});
        check(extend(0, votes) == 7);
        votes = {{8,1,0},{7,1,0},{6,1,0},{5,1,0}};
        check(extend(0, votes) == 0); // A single fold cannot introduce a rule.
        votes.insert(votes.end(), {{5,1,1},{5,-1,2},{5,-1,2},{5,-1,3}});
        check(extend(0, votes) == 0);
    }
    {
        Document doc;
        auto & t = doc.native.tokens.emplace_back();
        doc.native.text = t.text = "تونس";
        t.end = t.text.size();
        t.pos = "X";
        doc.native.sentences.push_back({0,1});
        auto model = make_shared<NewsPos>();
        const string header = "CrispNLP-news-pos-1 ar\n";
        // Only the bias feature has a nonzero score.
        const string scores = "W " + to_string(((2166136261u ^ 'b') * 16777619u) % 65536) +
                              " 0 0 0 0 0 0 0 0 0 0 0 5 0 0 0 0 0\n";
        const string rule = "M X PROPN 5\n";
        istringstream valid(header+rule+scores+"END\n");
        model->load(valid);
        doc.news_pos = model;
        auto mode = ComponentMode::ArabicNewsPos;
        check(doc.components(mode)[0].upos == "PROPN" && doc.components()[0].upos == "X");
        doc.words = {{{"تو","X",{},{}},{"نس","X",{},{}}}};
        auto parts = doc.components(mode | ComponentMode::LearnedSplits);
        check(parts.size() == 2 && parts[0].upos == "X" && parts[1].upos == "X");
        for (auto body : {rule, rule+scores, scores+scores+"END\n", rule+rule+scores+"END\n",
                          "M X BAD 2\n"+scores+"END\n", scores+"END\n!", string("W 1 4\nEND\n")}) {
            istringstream invalid(header+body);
            rejects([&] { model->load(invalid); });
        }
        check(doc.components(mode)[0].upos == "PROPN");
        istringstream high(header+"M X PROPN 6\n"+scores+"END\n");
        model->load(high);
        check(doc.components(mode)[0].upos == "X");
        auto segment = ComponentMode::ArabicNewsSplits;
        rejects([&] { doc.components(segment); });
        auto feature = [](const string & text) {
            uint32_t h = 2166136261u;
            for (unsigned char c : text) h = (h ^ c) * 16777619u;
            return to_string(h % 16384);
        };
        const string version = "CrispNLP-news-pos-2 ar\n"+scores;
        const string tag = "T "+feature("bias")+" 0 0 0 0 0 0 0 5 0 0 0 0 0 0 0 0 0\n";
        const string cut = "C "+feature("preت")+" 7\n";
        istringstream split(version+"B 7 0\n"+cut+tag+"END\n");
        model->load(split);
        auto changed = doc.components(segment);
        check(changed.size() == 2 && changed[0].text == "ت" && changed[1].text == "ونس" &&
              changed[0].end_byte == 2 && changed[1].start_byte == 2 && changed[1].upos == "NOUN");
        check(doc.components(mode).size() == 1 && doc.components().size() == 1);
        rejects([&] { doc.components(segment | ComponentMode::ArabicArticles); });
        rejects([&] { doc.components(segment | ComponentMode::LearnedSplits); });
        t.segments = {"ت","ونس"};
        t.segment_pos = {"CCONJ","X"};
        changed = doc.components(segment);
        check(changed[0].upos == "CCONJ" && changed[1].upos == "X");
        istringstream merged(version+"B 0 1\nC "+feature("bias")+" -10\n"+tag+"END\n");
        model->load(merged);
        changed = doc.components(segment);
        check(changed.size() == 1 && changed.front().upos == "NOUN" && changed.front().text == t.text);
        for (const string body : {cut+tag, "B 0 0\n"+cut, "B 1 1\n"+tag,
                                  "B 1 0\n"+tag+cut+cut, "B -1 0\n"+cut+tag}) {
            istringstream invalid(version+body+"END\n");
            rejects([&] { model->load(invalid); });
        }
        t.text = doc.native.text = "تُونس";
        t.end = t.text.size();
        t.segments[0] = "تُ";
        check(doc.components(segment).size() == 2);
    }
    {
        Document doc;
        auto add = [&](string text, string tag) {
            auto & t = doc.native.tokens.emplace_back();
            if (!doc.native.text.empty()) doc.native.text += " ";
            t.start = doc.native.text.size();
            t.text = text;
            t.pos = tag;
            doc.native.text += text;
            t.end = doc.native.text.size();
        };
        add("هَـٰذَا", "DET");
        add("الذي", "DET");
        add("ما", "DET");
        add("قد", "AUX");
        add("كان", "VERB");
        add("كل", "NOUN");
        add("طالب", "NOUN");
        add("بعض", "NOUN");
        add("كتاب", "NOUN");
        add("كلهم", "NOUN");
        doc.native.tokens.back().segments = {"كل", "هم"};
        doc.native.tokens.back().segment_pos = {"NOUN", "PRON"};
        add("كان", "PROPN");
        add("ال", "DET");
        doc.native.sentences = {{0, 8}, {8, 12}};
        auto mode = ComponentMode::ArabicPudTags;
        auto plain = doc.components();
        auto projected = doc.components(mode);
        vector<string> expected{"PRON", "PRON", "DET", "PART", "AUX", "DET", "NOUN", "NOUN",
                                "NOUN", "DET", "PRON", "PROPN", "DET"};
        check(projected.size() == expected.size() && plain.size() == projected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            const auto & a = plain[i];
            const auto & b = projected[i];
            check(b.upos == expected[i] && a.text == b.text && a.token == b.token &&
                  a.start_byte == b.start_byte && a.end_byte == b.end_byte);
        }
        check(doc.components()[0].upos == "DET");
        doc = Document{};
        add("كان", "VERB");
        add("من", "ADP");
        add("المسافرين", "ADJ");
        add("عام", "NOUN");
        add("٢٠٢١", "NUM");
        add("إلى", "ADP");
        add("عام", "NOUN");
        add("2020", "NUM");
        add("من", "ADP");
        add("أَكْبَر", "ADJ");
        add("في", "ADP");
        add("مختلف", "ADJ");
        add("أحدهم", "ADJ");
        doc.native.tokens.back().segments = {"أحد", "هم"};
        doc.native.tokens.back().segment_pos = {"ADJ", "PRON"};
        add("يوم", "NOUN");
        add("الجمعة", "NOUN");
        add("عام", "NOUN");
        add("12", "NUM");
        add("كان", "VERB");
        add("يقرأ", "VERB");
        add("المسؤول", "ADJ");
        doc.native.tokens.back().dep = "nsubj";
        doc.native.sentences = {{0, 11}, {11, 20}};
        auto context = doc.components(ComponentMode::ArabicPudContext);
        expected = {"VERB", "ADP", "NOUN", "ADV", "NUM", "ADP", "NOUN", "NUM", "ADP", "ADJ", "ADP",
                    "ADJ", "NOUN", "PRON", "ADV", "NOUN", "NOUN", "NUM", "AUX", "VERB", "NOUN"};
        check(context.size() == expected.size());
        for (size_t i = 0; i < expected.size(); ++i) check(context[i].upos == expected[i]);
        check(doc.components(mode)[0].upos == "AUX" && doc.components(mode)[2].upos == "ADJ");
        check(doc.components()[3].upos == "NOUN");
        auto independent = doc.components(ComponentMode::ArabicNominalContext);
        check(independent[2].upos == "NOUN" && independent[3].upos == "ADV" && independent[18].upos == "VERB");
    }
    {
        Document doc;
        auto & t = doc.native.tokens.emplace_back();
        doc.native.text = t.text = "ومصر";
        t.end = t.text.size();
        t.pos = "NOUN";
        t.segments = {"و", "مصر"};
        t.segment_pos = {"CCONJ", "NOUN"};
        doc.name_candidates = {true};
        check(projectable_name(t));
        auto parts = doc.components(ComponentMode::ArabicNames);
        check(parts[0].upos == "CCONJ" && parts[1].upos == "PROPN" && parts[1].start_byte == 2);
        check(doc.components()[1].upos == "NOUN" && t.pos == "NOUN");
        t.segment_pos[1] = "ADJ";
        check(!projectable_name(t));
        check(doc.components(ComponentMode::ArabicNames)[1].upos == "ADJ");
        t.segment_pos[1] = "NOUN";
        t.pos = "ADJ";
        check(!projectable_name(t));
        check(doc.components(ComponentMode::ArabicNames)[1].upos == "NOUN");
        t.pos = "X";
        check(doc.components(ComponentMode::ArabicNames)[1].upos == "NOUN");
        t.segment_pos[1] = "X";
        check(doc.components(ComponentMode::ArabicNames)[1].upos == "PROPN");
        t.segment_pos[1] = "NOUN";
        t.pos = "NOUN";
        t.segment_pos[0] = "X";
        check(!projectable_name(t));
        check(doc.components(ComponentMode::ArabicNames)[1].upos == "NOUN");
        t.segments.clear();
        check(doc.components(ComponentMode::ArabicNames)[0].upos == "PROPN");
        t.pos = "VERB";
        check(doc.components(ComponentMode::ArabicNames)[0].upos == "VERB");
        for (string body : {"wrong", "CrispNLP-name-net-1 ar\n0.5 0.6", "CrispNLP-name-net-1 ar\n-1 0.5"}) {
            istringstream invalid(body);
            rejects([&] { NameNet().load(invalid); });
        }
    }
    {
        Document doc;
        auto & t = doc.native.tokens.emplace_back();
        doc.native.text = t.text = "كتب";
        t.end = t.text.size();
        t.pos = "NOUN";
        t.dep = "root";
        doc.words = {{{t.text, "VERB", {}, {}, true}}};
        const auto mode = ComponentMode::LearnedSplits;
        ComponentPos::Labels labels{{{0, t.end}, "VERB"}};
        vector<ComponentPos::Example> examples;
        for (size_t i = 0; i < 16; ++i) ComponentPos::collect(doc, labels, i % 2, examples);
        check(examples.size() == 16);
        ostringstream fit;
        ComponentPos::fit("ar", examples, fit);
        auto selector = make_shared<ComponentPos>();
        istringstream input(fit.str());
        selector->load("ar", input);
        doc.component_pos = selector;
        check(doc.components(mode).at(0).upos == "VERB" && doc.components().at(0).upos == "NOUN");
        check(doc.native.tokens[0].pos == "NOUN" && doc.words[0][0].upos == "VERB");
        doc.words[0][0].dictionary_tag = false;
        check(doc.components(mode)[0].upos == "NOUN");
        doc.words[0][0].dictionary_tag = true;
        doc.words[0][0].form = "الكتب";
        check(doc.components(mode)[0].upos == "NOUN");
        doc.words[0][0].form = t.text;
        istringstream veto("CrispNLP-component-pos-1\tar\n+\tNOUN>VERB\n-\tNOUN>VERB/dep/root\nEND\n");
        selector->load("ar", veto);
        check(doc.components(mode)[0].upos == "NOUN");
        t.dep = "obj";
        check(doc.components(mode)[0].upos == "VERB");
        for (string body : {"+\tNOUN>VERB\n", "bad\nEND\n", "END\nmore", "+\tNOUN>VERB\n+\tNOUN>VERB\nEND\n"}) {
            istringstream invalid("CrispNLP-component-pos-1\tar\n" + body);
            rejects([&] { selector->load("ar", invalid); });
        }
        // User-selected tag conventions take priority over model votes.
        istringstream override_tags("CrispNLP-component-pos-1\tar\n+\tADP>VERB\n+\tX>VERB\n+\tPROPN>VERB\nEND\n");
        selector->load("ar", override_tags);
        t.pos = "ADP";
        doc.native.text = t.text = doc.words[0][0].form = "قبل";
        t.end = t.text.size();
        check(doc.components(mode)[0].upos == "VERB");
        check(doc.components(mode | ComponentMode::ArabicNominalAdverbs)[0].upos == "NOUN");
        t.pos = "X";
        doc.native.entities.push_back({0, t.end, "LOC"});
        check(doc.components(mode)[0].upos == "VERB");
        check(doc.components(mode | ComponentMode::ArabicNames)[0].upos == "PROPN");
        istringstream wrong(fit.str());
        rejects([&] { selector->load("he", wrong); });
        for (auto & ex : examples) if (ex.fold) ex.change = -1;
        ostringstream abstain;
        ComponentPos::fit("ar", examples, abstain);
        check(abstain.str() == "CrispNLP-component-pos-1\tar\nEND\n");
    }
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
        auto org = ComponentMode::ArabicNamesWithOrganizations;
        check(doc.components(org).back().upos == "PROPN");
        entity.end--;
        check(doc.components(org).back().upos == "X");
        entity.end++;
        token.pos = "NOUN";
        check(doc.components(org).back().upos == "X");
        token.pos = "X";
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
