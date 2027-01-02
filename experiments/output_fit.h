#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <vector>

// Adapt only the final affine classifier. All examples carry the original logits
// and the post-normalization input of that layer from the same native Q8 pass.
namespace output_fit {
constexpr size_t hidden = 192, labels = 15, width = hidden+1;
using Row = std::array<float, labels+hidden>;
using Parameters = std::array<double, labels*width>;
struct Example {
    Row row;
    size_t gold;
};

inline double dot(const Parameters &a, const Parameters &b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
}

inline void add(Parameters &x, const Parameters &v, double scale) {
    for (size_t i = 0; i < x.size(); ++i) x[i] += scale*v[i];
}

inline double objective(const std::vector<Example> &sample, const Parameters &w,
                        double penalty, Parameters &gradient) {
    double loss = .5*penalty*dot(w, w);
    for (size_t i = 0; i < w.size(); ++i) gradient[i] = penalty*w[i];
    for (const auto &ex : sample) {
        const auto *x = ex.row.data()+labels;
        std::array<double, labels> scores;
        for (size_t k = 0; k < labels; ++k) {
            const auto *p = w.data()+k*width;
            scores[k] = ex.row[k]+p[hidden]+std::inner_product(x, x+hidden, p, 0.);
        }
        const double peak = *std::max_element(scores.begin(), scores.end());
        loss += peak-scores[ex.gold];
        double sum = 0;
        for (auto &s : scores) sum += (s = std::exp(s-peak));
        loss += std::log(sum);
        for (size_t k = 0; k < labels; ++k) {
            const double error = scores[k]/sum-double(k == ex.gold);
            auto *g = gradient.data()+k*width;
            for (size_t j = 0; j < hidden; ++j) g[j] += error*x[j];
            g[hidden] += error;
        }
    }
    return loss;
}

struct Step {
    Parameters movement, change;
    double curvature, alpha;
};

// Limited-memory BFGS with monotone backtracking on summed cross-entropy.
inline Parameters fit(const std::vector<Example> &sample, double penalty) {
    if (sample.empty() || !std::isfinite(penalty) || penalty < 1 || penalty > 1e6)
        throw std::runtime_error("invalid classifier fit");
    for (const auto &ex : sample)
        if (ex.gold >= labels) throw std::runtime_error("invalid target label");
    Parameters w{}, gradient{};
    double loss = objective(sample, w, penalty, gradient);
    std::deque<Step> history;
    for (int iteration = 0; iteration < 36; ++iteration) {
        if (!std::isfinite(loss)) throw std::runtime_error("nonfinite classifier loss");
        if (dot(gradient, gradient) < 1e-10) break;
        auto direction = gradient;
        for (auto i = history.rbegin(); i != history.rend(); ++i) {
            i->alpha = dot(i->movement, direction)/i->curvature;
            add(direction, i->change, -i->alpha);
        }
        const double scale = history.empty() ? 1./(penalty+sample.size()) :
            history.back().curvature/dot(history.back().change, history.back().change);
        for (auto &v : direction) v *= scale;
        for (const auto &s : history)
            add(direction, s.movement, s.alpha-dot(s.change, direction)/s.curvature);
        const double slope = dot(direction, gradient);
        if (!(slope > 0)) throw std::runtime_error("invalid classifier direction");
        Parameters next{}, g{};
        double rate = 1., trial = 0;
        for (;;) {
            next = w;
            add(next, direction, -rate);
            trial = objective(sample, next, penalty, g);
            if (std::isfinite(trial) && trial <= loss-1e-4*rate*slope) break;
            if ((rate *= .5) < 1e-9) throw std::runtime_error("classifier step failed");
        }
        Step step{next, g, 0, 0};
        add(step.movement, w, -1.);
        add(step.change, gradient, -1.);
        step.curvature = dot(step.movement, step.change);
        if (step.curvature > 1e-14) {
            if (history.size() == 6) history.pop_front();
            history.push_back(step);
        }
        w = next;
        gradient = g;
        if (loss-trial < 1e-10*(1.+loss)) break;
        loss = trial;
    }
    return w;
}

inline void write(std::ostream &out, const Parameters &w) {
    out.write("COH1", 4);
    for (double v : w) {
        float f = float(v);
        if (!std::isfinite(f)) throw std::runtime_error("invalid classifier weight");
        out.write(reinterpret_cast<const char *>(&f), sizeof(f));
    }
    if (!out) throw std::runtime_error("classifier write failed");
}
} // namespace output_fit
