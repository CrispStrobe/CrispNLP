#pragma once
#include "joint.h"
#include <cstdint>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace crispnlp {
struct ContextWord {
    std::string form, pos;
    // Empty excludes the word from supervision. "_" is a real training outcome.
    std::string target;
    std::string lemma{};
    WordRole role = WordRole::None;
    std::string definite{}, agreement{}; // Non-case cues for the Arabic case pass.
};
using ContextSentence = std::vector<ContextWord>;

std::string case_value(const std::string & feats);
void case_cues(ContextWord & w, const std::string & feats);

class ContextModel {
    bool case_only;
    struct Bundle {
        std::string name;
        std::vector<size_t> parts;
    };
    using Row = std::vector<std::pair<size_t, int64_t>>;
    std::map<std::string, std::vector<Bundle>> inventory;
    std::map<std::string, size_t> components;
    std::unordered_map<std::string, Row> weights;
    std::unordered_map<std::string, std::vector<size_t>> lexical;

    std::unordered_set<std::string> seen_forms;
    bool agreement = false, wide = false, paradigm = false;
    void add(const std::string & pos, const std::string & bundle);

public:
    explicit ContextModel(bool case_only = false) : case_only(case_only) {}
    void fit(const std::string & lang, const std::vector<ContextSentence> & data, std::ostream & out, ContextMode mode);
    void load(const std::string & lang, std::istream & in, bool expect_paradigm = false);
    void apply(const std::string & lang, Document & doc, size_t begin, size_t end, bool all_forms = false,
               const std::vector<WordRole> & roles = {}) const;
};
} // namespace crispnlp
