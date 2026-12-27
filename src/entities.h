#pragma once
#include "crispnlp/document.h"
#include <array>
#include <cstdint>
#include <unordered_map>

namespace crispnlp {
class EntityModel {
public:
    using Scores = std::array<int64_t, 7>;
    using Weights = std::unordered_map<std::string, Scores>;
    void load(std::istream & input, const std::string & language);
    std::vector<Span> predict(const std::vector<std::string> & forms, Sentence sentence) const;

private:
    Weights weights;
};
} // namespace crispnlp
