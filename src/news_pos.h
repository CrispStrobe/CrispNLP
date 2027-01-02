#pragma once
#include "crispnlp/document.h"
#include <array>
#include <map>

namespace crispnlp {
// A correction model over the Arabic GGUF's literal components.
class NewsPos {
    static constexpr int classes = 17;
    using Row = std::array<int, classes>;
    std::map<unsigned, Row> weights, pieces;
    std::map<unsigned, int> cuts;
    int add = 0, remove = 0;
    std::map<std::pair<int, int>, int> margins;

public:
    void load(std::istream &);
    void load_gguf(const std::string & path);
    void segment(const Document &, std::vector<Component> &) const;
    void apply(const Document &, std::vector<Component> &) const;
};
} // namespace crispnlp
