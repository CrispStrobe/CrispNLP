#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace context_rank {
constexpr int letters = 40, classes = 15, hidden = 96, radius = 3;
constexpr int stride = letters + classes, width = (radius*2+1)*stride;
using Scores = std::array<float, classes>;
using State = std::array<float, hidden>;

struct Decision {
    size_t label = 0;
    size_t nonempty = 0;
};

inline Decision select(const Scores &scores, const Scores &change, float choice, float placement) {
    std::array<size_t, classes-1> order;
    std::iota(order.begin(), order.end(), 1);
    std::partial_sort(order.begin(), order.begin()+3, order.end(), [&](size_t a, size_t b) {
        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
    });
    auto adjusted = [&](size_t j, float scale) { return scores[j]+scale*change[j]; };
    size_t best = order[0];
    bool marked = false;
    for (int i = 0; i < 3; ++i) {
        const auto j = order[i];
        if (adjusted(j, choice) > adjusted(best, choice)) best = j;
        if (adjusted(j, placement) > adjusted(0, placement)) marked = true;
    }
    return {marked ? best : 0, best};
}

class Model {
    std::vector<State> weights;
    State bias;
    std::array<State, classes> output;
    Scores offset;
    float choice, placement;

public:
    explicit Model(const char *file) : weights(width) {
        std::ifstream in(file);
        std::string version;
        if (!(in >> version >> choice >> placement) || version != "crisp-context-rank-1" ||
            !(choice >= 0 && choice <= 1 && placement >= 0 && placement <= 1))
            throw std::runtime_error("invalid context rank header");
        auto read = [&](float &v) {
            if (!(in >> v) || !std::isfinite(v) || std::abs(v) > 100)
                throw std::runtime_error("invalid context rank parameter");
        };
        for (int i = 0; i < hidden; ++i)
            for (auto &row : weights) read(row[i]);
        for (float &v : bias) read(v);
        for (auto &row : output) for (float &v : row) read(v);
        for (float &v : offset) read(v);
        if (in >> version) throw std::runtime_error("trailing context rank data");
    }

    // Always use the original model's posterior, even after an earlier letter was corrected.
    std::vector<Scores> residuals(const std::vector<int32_t> &ids, const std::vector<Scores> &scores) const {
        if (scores.size() != ids.size()) throw std::runtime_error("context rank alignment");
        std::vector<Scores> posterior(ids.size()), changes(ids.size());
        for (size_t t = 0; t < ids.size(); ++t) {
            if (ids[t] < 1 || ids[t] >= letters) throw std::runtime_error("context rank character");
            if (ids[t] == 1) continue;
            const auto &s = scores[t];
            const float top = *std::max_element(s.begin(), s.end());
            float total = 0;
            for (int j = 0; j < classes; ++j) {
                posterior[t][j] = std::exp(s[j]-top);
                total += posterior[t][j];
            }
            if (!std::isfinite(total)) throw std::runtime_error("invalid context scores");
            for (auto &p : posterior[t]) p /= total;
        }
        for (size_t t = 0; t < ids.size(); ++t) {
            if (ids[t] == 1) continue;
            State h = bias;
            for (int k = 0; k <= 2*radius; ++k) {
                if (t+k < radius || t+k-radius >= ids.size()) continue;
                size_t u = t+k-radius;
                const auto *w = weights.data()+k*stride;
                for (int i = 0; i < hidden; ++i) h[i] += w[ids[u]][i];
                if (ids[u] == 1) continue;
                for (int j = 0; j < classes; ++j) {
                    const float p = posterior[u][j];
                    for (int i = 0; i < hidden; ++i) h[i] += p*w[letters+j][i];
                }
            }
            for (auto &v : h) v = std::max(v, 0.f);
            for (int j = 0; j < classes; ++j)
                changes[t][j] = std::inner_product(h.begin(), h.end(), output[j].begin(), offset[j]);
        }
        return changes;
    }

    std::vector<Decision> apply(const std::vector<int32_t> &ids, const std::vector<Scores> &scores) const {
        auto changes = residuals(ids, scores);
        std::vector<Decision> result(ids.size());
        for (size_t i = 0; i < ids.size(); ++i)
            if (ids[i] != 1) result[i] = select(scores[i], changes[i], choice, placement);
        return result;
    }
};
} // namespace context_rank
