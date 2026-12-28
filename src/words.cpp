#include "words.h"
#include <sstream>
#include <stdexcept>

namespace crispnlp {
using namespace std;
namespace {
// The enclosed model readers validate their own complete streams.
istringstream section(istream & input, const string & marker) {
    string line, text;
    while (getline(input, line)) {
        if (line == marker) return istringstream(move(text));
        text += line;
        text += '\n';
    }
    throw invalid_argument("missing word model section");
}
} // namespace
void WordModel::load(istream & input) {
    string line;
    if ((lang != "ar" && lang != "he") || !getline(input, line) || line != "CrispNLP-words-1\t" + lang ||
        !getline(input, line) || line != "CrispNLP-pos-1\t" + lang)
        throw invalid_argument("wrong word model header");
    {
        auto pos = section(input, "LEMMAS");
        tagger.load(pos);
        if (!tagger.lemmas.empty()) throw invalid_argument("unexpected lemma rules in word tagger");
    }
    {
        auto lemma = section(input, "FEATURES");
        lemmas.load(lemma);
    }
    features.load(lang, input, true);
}

void WordModel::load_case(istream & input) {
    cases = make_unique<ContextModel>(true);
    cases->load(lang, input);
}
void WordModel::apply(Document & flat, const vector<WordRole> & roles, bool backoff_only) const {
    // All boundaries and role flags come from the already decoded split.
    auto & tokens = flat.native.tokens;
    vector<pair<size_t, string>> keep;
    for (size_t i = 0; i < tokens.size(); ++i) {
        auto & r = flat.readings[i];
        if (r.source == "joint-form" || r.source == "joint-sequence") {
            if (backoff_only || (lang == "he" && r.upos == "PROPN")) keep.emplace_back(i, r.feats);
            continue;
        }
        auto & t = tokens[i];
        if (t.pos == "PUNCT" || t.pos == "SYM") continue;
        auto tag =
            tagger.tag(lang, t.text, i ? tokens[i - 1].text : "", i + 1 < tokens.size() ? tokens[i + 1].text : "");
        // A suffix-based X may already have the required lemma and
        // features. Keep it when another tagger supports that reading.
        if (lang == "ar" && r.upos == "X" && (tag == "X" || t.pos == "X")) {
            keep.emplace_back(i, r.feats);
            continue;
        }
        // Use the native Arabic tag only for an intact printed token.
        if (lang == "ar" && roles[i] == WordRole::Single && !t.pos.empty() && t.pos != "_") tag = t.pos;
        // On Hebrew suffix hits, favor the sequence decoder. Allow
        // verb edits and newly recognized names from the word tagger.
        if (lang == "he" && !r.upos.empty() && tag != "VERB" && !(tag == "PROPN" && r.upos != "PROPN")) {
            keep.emplace_back(i, r.feats);
            continue;
        }
        Reading candidate;
        lemmas.apply(t.text, tag, candidate);
        if (candidate.lemma.empty()) continue;
        candidate.upos = tag;
        r = move(candidate);
    }
    features.apply(lang, flat, 0, tokens.size(), true, roles);
    for (auto & [i, feats] : keep) flat.readings[i].feats = move(feats);
    if (cases) cases->apply(lang, flat, 0, tokens.size(), true, roles);
}
} // namespace crispnlp
