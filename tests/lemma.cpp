#include "lemma.h"
#include <sstream>
#include <stdexcept>
using namespace std;
using namespace crispnlp;
static void check(bool valid) {
    if (!valid) throw runtime_error("lemma fallback contract failed");
}
int main() {
    string train_rows = "1\tγράφει\tγράφω\tVERB\t_\t_\t_\t_\t_\t_\n\n"
                        "1\tλύει\tλύω\tVERB\t_\t_\t_\t_\t_\t_\n\n"
                        "1\tἔλυσα\tλύω\tVERB\t_\t_\t_\t_\t_\t_\n";
    istringstream a(train_rows), b(train_rows);
    ostringstream model, repeat;
    train_lemma("grc", a, model);
    train_lemma("grc", b, repeat);
    check(model.str() == repeat.str());
    istringstream source(model.str());
    LemmaModel predictor("grc");
    predictor.load(source);
    Reading word{ "old", "Mood=Ind", "split-suffix", {} };
    predictor.apply("γραφει", "VERB", word);
    check(word.lemma == "γράφω" && word.feats == "Mood=Ind" && word.source == "lemma-lexicon");
    for (auto label : { "split-form", "native", "form", "context" }) {
        Reading protected_word{ "keep", "Case=Gen", label, { "other" } };
        predictor.apply("γράφει", "VERB", protected_word);
        check(protected_word.lemma == "keep" && protected_word.source == label && protected_word.feats == "Case=Gen");
    }
    Reading dictionary{ "old", "Case=Acc", "suffix", { "ἀγᾰθός" } };
    predictor.apply("ἀγαθὸν", "ADJ", dictionary);
    check(dictionary.lemma == "ἀγαθός" && dictionary.source == "lemma-inflection");
    check(greek_lookup("καὶ") == "καί");
    // A held-out consonant sequence inherits vowel positions from a
    // different verb. Only the pattern hypothesis has positive weight.
    istringstream ar("CrispNLP-lemma-vocalized-1\tar\nT\tكتبوا\tVERB\tكَتَبَ\nW\tvocalized\t10\nEND\n");
    LemmaModel arabic("ar");
    arabic.load(ar);
    Reading pattern;
    arabic.apply("درسوا", "VERB", pattern);
    check(pattern.lemma == "دَرَسَ" && pattern.source == "lemma-edit");
    Reading blank;
    predictor.apply("γράφει", "", blank);
    check(blank.lemma.empty());
    // A held-out stem must use a learned affix rule. Pin the weight to
    // isolate decoding from the tiny training example's fold assignment.
    istringstream edit("CrispNLP-lemma-1\tla\nT\trosas\tNOUN\trosa\nW\tcopy\t-10\nEND\n");
    LemmaModel latin("la");
    latin.load(edit);
    latin.apply(".", "PUNCT", blank);
    check(blank.lemma.empty());
    latin.apply("vitas", "NOUN", blank);
    check(blank.lemma == "vita" && blank.source == "lemma-edit");
    for (const string & bad :
         vector<string>{ "", model.str().substr(0, model.str().size() - 4), model.str() + "oops\n",
                         "CrispNLP-lemma-1\the\nT\ta\tb\tc\nEND\n", "CrispNLP-lemma-1\tgrc\nW\tx\t9!\nEND\n" }) {
        istringstream broken(bad);
        try {
            LemmaModel("grc").load(broken);
            throw runtime_error("bad model accepted");
        } catch (const invalid_argument &) {
        }
    }
}
