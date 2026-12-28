#pragma once
#include "split.h"
#include "arabic.h"
#include <tuple>

namespace crispnlp {
// All evidence is derived from distinct supervised types. At fit time a
// spelling and all its POS alternatives belong to the same fold.
class LemmaModel {
    struct Change {
        std::u32string prefix, suffix;
        size_t count = 0;
    };
    using Pattern = std::tuple<std::string, std::u32string, std::u32string>;
    using Counts = std::map<std::string, size_t>;
    std::map<Pattern, std::vector<Change>> rules;
    std::map<std::string, Counts> dictionary, heads;
    std::map<std::string, int64_t> weights;
    std::string lang;
    LemmaMode mode;
    ArabicPatterns patterns;
    using Options = std::map<std::string, std::vector<std::string>>;
    Options alternatives(const std::string & form, const std::string & pos) const;
    void observe(const std::string & form, const std::string & pos, const std::string & lemma);

public:
    explicit LemmaModel(std::string language, LemmaMode type = LemmaMode::Standard)
        : lang(std::move(language)), mode(type) {}
    void fit(const std::vector<Example> & samples, std::ostream & output);
    void load(std::istream & input);
    void apply(const std::string & form, const std::string & pos, Reading & reading) const;
};
std::string greek_lookup(const std::string & form);
} // namespace crispnlp
