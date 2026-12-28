#pragma once
#include "joint.h"

namespace crispnlp {
class Selector {
    std::unordered_map<uint64_t, int64_t> weights;

public:
    using Features = std::vector<uint64_t>;
    static Features features(const Document & doc, size_t i, size_t begin, size_t end, const Analysis & proposal,
                             size_t choices);
    void load(const std::string & lang, std::istream & in);
    bool accept(const Features & features) const;
};
} // namespace crispnlp
