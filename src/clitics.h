#pragma once
#include "joint.h"

namespace crispnlp {
class WordModel;
inline WordRole word_role(size_t i, size_t count) {
    if (count == 1) return WordRole::Single;
    if (!i) return WordRole::First;
    return i + 1 == count ? WordRole::Last : WordRole::Middle;
}
struct Printed {
    std::string form;
    JointSentence parts;
};
using Passage = std::vector<Printed>;

class Clitics {
    // Replace a contiguous part of one component with the shared stem.
    // slot == parts.size() denotes a whole-token exception.
    struct Rule {
        std::u32string left, right;
        size_t slot = 0;
        std::string prefix, suffix;
        std::vector<std::string> parts;
        std::vector<std::string> expand(const std::u32string &) const;
    };
    static Rule derive(const Printed &);
    std::vector<Rule> rules{ Rule{} };
    using Counts = std::map<size_t, size_t>;
    std::map<std::string, Counts> lexicon;
    std::map<std::string, size_t> stems;
    std::map<std::pair<std::u32string, std::u32string>, std::vector<size_t>> affixes;
    std::vector<size_t> frequency{ 0 };
    std::unordered_map<std::string, int64_t> weights;
    JointModel joint;
    std::string language;
    void index();
    std::vector<size_t> candidates(const std::string &, const std::u32string &, bool) const;
    std::vector<std::string> features(const std::string &, const std::u32string &, const std::string &,
                                      const std::string &, size_t, bool) const;

public:
    void fit(const std::string &, const std::vector<Passage> &, std::ostream &);
    void load(const std::string &, std::istream &);
    enum class Mode { Intact, Lookup, Context };
    bool offers(const std::string & form, const JointSentence & target) const;
    bool seen(const std::string & form) const { return lexicon.count(form); }
    void apply(Document &, Mode mode = Mode::Context, const WordModel * words = nullptr,
               bool backoff_only = false) const;
};
} // namespace crispnlp
