#pragma once
#include "crispnlp/document.h"
#include <map>

namespace crispnlp {
// A calibrated choice between two existing tags on the same source interval.
class ComponentPos {
    std::map<std::string, bool> rules;
public:
    using Labels = std::map<std::pair<size_t, size_t>, std::string>;
    struct Example {
        std::vector<std::string> keys;
        int change;
        size_t fold;
    };
    void load(const std::string & language, std::istream & input);
    void apply(const Document &, std::vector<Component> &) const;
    static void collect(const Document &, const Labels &, size_t fold, std::vector<Example> &);
    static void fit(const std::string &, const std::vector<Example> &, std::ostream &);
};
} // namespace crispnlp
