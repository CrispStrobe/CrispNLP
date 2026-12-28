#pragma once
#include "joint.h"

namespace crispnlp {
class Selector {
    bool rank = false;
    std::unordered_map<uint64_t, int64_t> weights;

public:
    using Features = std::vector<uint64_t>;
    static Features features(const Document & doc, size_t i, size_t begin, size_t end, const Analysis & proposal,
                             size_t choices, const Analysis * winner = nullptr);
    void load(const std::string & lang, std::istream & in);
    static bool same(const Document &, size_t, const Analysis &);
    const Analysis * choose(const Document &, size_t, size_t, size_t, const Analysis &,
                            const std::vector<Analysis> &) const;
};
} // namespace crispnlp
