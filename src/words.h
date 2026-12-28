#pragma once
#include "context.h"
#include "lemma.h"

namespace crispnlp {
class WordModel {
    std::string lang;
    SplitModel tagger;
    LemmaModel lemmas;
    ContextModel features;
    std::unique_ptr<ContextModel> cases;

public:
    explicit WordModel(const std::string & language) : lang(language), lemmas(language) {}
    void load(std::istream & input);
    void load_case(std::istream & input);
    void apply(Document & flat, const std::vector<WordRole> & roles, bool backoff_only) const;
};
} // namespace crispnlp
