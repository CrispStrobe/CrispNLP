#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace crispnlp::news_calibration {
constexpr std::size_t folds = 4;

// Assign whole documents, starting with the largest, to the lightest fold.
inline std::vector<std::size_t> assign(const std::vector<std::size_t> & sizes) {
    std::vector<std::pair<std::size_t, std::size_t>> order;
    for (std::size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i]) order.emplace_back(sizes[i], i);
    if (order.size() < folds)
        throw std::invalid_argument("crossfit requires four training documents with usable POS examples");
    std::sort(order.rbegin(), order.rend());
    std::array<std::size_t, folds> load{};
    std::vector<std::size_t> result(sizes.size());
    for (auto [size, id] : order) {
        auto slot = std::min_element(load.begin(), load.end());
        result[id] = slot - load.begin();
        *slot += size;
    }
    return result;
}

struct Vote {
    int score, gain;
    std::size_t fold; // Index 'folds' denotes the separate development sample.
};

// Consider only the additional changes below an existing cutoff. Group tied
// integer margins before testing support. A zero cutoff means no old rule.
inline int extend(int cutoff, std::vector<Vote> & votes) {
    std::sort(votes.begin(), votes.end(), [](const Vote & a, const Vote & b) { return a.score > b.score; });
    std::array<int, folds> net{};
    int fixes = 0, losses = 0, dev = 0, best = 0, result = cutoff;
    for (std::size_t i = 0; i < votes.size(); ++i) {
        const auto & v = votes[i];
        if (v.score <= 0 || (cutoff && v.score >= cutoff)) continue;
        if (v.fold == folds) dev += v.gain;
        else {
            net.at(v.fold) += v.gain;
            fixes += v.gain > 0;
            losses += v.gain < 0;
        }
        if (i + 1 < votes.size() && votes[i + 1].score == v.score) continue;
        if (fixes < 4 || fixes < 2 * losses || dev < 0 || fixes - losses <= best) continue;
        if (std::count_if(net.begin(), net.end(), [](int n) { return n > 0; }) < 2) continue;
        best = fixes - losses;
        result = v.score;
    }
    return result;
}
} // namespace crispnlp::news_calibration
