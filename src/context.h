#pragma once
#include "crispnlp/document.h"
#include <cstdint>
#include <map>
#include <unordered_map>

namespace crispnlp {
struct ContextWord {
    std::string form, pos;
    // Empty excludes the word from supervision. "_" is a real training outcome.
    std::string target;
};
using ContextSentence = std::vector<ContextWord>;

class ContextModel {
    struct Bundle {
        std::string name;
        std::vector<size_t> parts;
    };
    using Row = std::vector<std::pair<size_t, int64_t>>;
    std::map<std::string, std::vector<Bundle>> inventory;
    std::map<std::string, size_t> components;
    std::unordered_map<std::string, Row> weights;
    std::unordered_map<std::string, std::vector<size_t>> lexical;

    bool agreement = false, wide = false;
    void add(const std::string & pos, const std::string & bundle);

public:
    void fit(const std::string & lang, const std::vector<ContextSentence> & data, std::ostream & out, ContextMode mode);
    void load(const std::string & lang, std::istream & in);
    void apply(const std::string & lang, Document & doc, size_t begin, size_t end) const;
};
} // namespace crispnlp
