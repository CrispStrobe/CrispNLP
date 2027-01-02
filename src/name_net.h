#pragma once
#include "crispnlp/document.h"
#include <array>
#include <map>

namespace crispnlp {
bool projectable_name(const Token & token);

// Optional Arabic name evidence. Class 0 covers X and class 1 covers common nominals.
class NameNet {
    static constexpr size_t width = 12, buckets = 8192;
    using Hidden = std::array<float, width>;
    using Counts = std::array<int, 2>;
    using Features = std::vector<size_t>;
    struct Sample {
        Features keys;
        int kind, label;
        bool covered;
    };
    std::vector<Hidden> weights{buckets};
    Hidden head{};
    std::array<float, 2> cutoff{2, 2};
    std::map<std::string, Counts> lexicon;
    std::unique_ptr<NameNet> unknown, additional_unknown;
    const NameNet & for_kind(int kind) const { return kind == 0 && unknown ? *unknown : *this; }
    void read_weights(std::istream &);
    float forward(const Features &, Hidden &) const;
    std::vector<Sample> extract(const Doc &, const Sentence &,
                                const std::map<std::pair<size_t, size_t>, std::string> &,
                                const std::map<std::string, Counts> * = nullptr, bool unknown_only = false) const;

public:
    void load(std::istream &);
    std::vector<bool> predict(const Doc &) const;
    void fit(Pipeline &, std::istream &, std::istream &, std::ostream &, bool projectable = false);
};
} // namespace crispnlp
