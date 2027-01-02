#pragma once
#include "crispnlp/document.h"
#include <array>
#include <map>

namespace crispnlp {
// A correction model over the Arabic GGUF's literal components.
class NewsPos {
    static constexpr int classes = 17;
    using Row = std::array<int, classes>;
    std::map<unsigned, Row> weights;
    std::map<std::pair<int, int>, int> margins;

public:
    void load(std::istream &);
    void load_gguf(const std::string & path);
    void apply(const Document &, std::vector<Component> &) const;
};
} // namespace crispnlp
