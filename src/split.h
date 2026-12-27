#pragma once
#include "crispnlp/document.h"
#include <cstdint>
#include <map>
#include <unordered_map>

namespace crispnlp {
struct Example {
    std::string form, lemma, pos, feats, prev, left, right;
};
struct SplitModel {
    struct Edit {
        size_t remove;
        std::string append;
    };
    using Row = std::map<size_t, int64_t>;
    std::vector<std::string> labels;
    std::unordered_map<std::string, Edit> lemmas;
    std::unordered_map<std::string, Row> features;

    void load(std::istream & in);
    std::string tag(const std::string & lang, const std::string & form, const std::string & left,
                    const std::string & right) const;
    Reading predict(const std::string & lang, const Example & word) const;
};
void fit_pos(const std::string & lang, const std::vector<Example> & samples, std::ostream & output);
void fit_split(const std::string & lang, const std::vector<Example> & samples, std::ostream & output);
} // namespace crispnlp
