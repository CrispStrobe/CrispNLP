#pragma once
#include "crispnlp/document.h"
#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>

namespace crispnlp {
// Group information is supplied only by the optional clitic decoder.
enum class WordRole { None, Single, First, Middle, Last };
struct JointWord {
    std::string form, pos, lemma, feats;
    WordRole role = WordRole::None;
};
using JointSentence = std::vector<JointWord>;

struct Analysis {
    std::string pos, lemma, feats;
    size_t count;
};

class JointModel {
    std::map<std::string, std::vector<Analysis>> dictionary, endings;
    std::unordered_map<uint64_t, int64_t> weights;

public:
    void fit(const std::string & lang, const std::vector<JointSentence> & data, std::ostream & output, bool suffixes);
    void load(const std::string & lang, std::istream & input);
    using Filter = std::function<const Analysis *(size_t, const Analysis &, const std::vector<Analysis> &)>;
    void apply(Document & doc, size_t begin, size_t end, bool retag, const Filter & accept = {},
               const std::vector<WordRole> & roles = {}) const;
};
} // namespace crispnlp
