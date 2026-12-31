#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

// The three inputs are the original reader, independent GRU and context model.
// All scores use the same 15-label alphabet by the time they reach this layer.
namespace calibration {
using Scores = std::array<float, 15>;
using Triple = std::array<Scores, 3>;
constexpr size_t letters = 40, slopes = 12, groups = 4+3*letters;
using Weights = std::array<double, slopes+groups*15>;

struct Example {
    Triple relative;
    std::array<size_t, 4> keys;
    size_t start;
    size_t gold;

    Example(const Triple &input, size_t left, size_t current, size_t right, size_t label)
        : keys{(left == 0 ? 1u : 0u)+(right == 0 ? 2u : 0u),
               4+left, 4+letters+current, 4+2*letters+right}, start(right ? 0 : 6), gold(label) {
        if (std::max({left, current, right}) >= letters || label >= 15)
            throw std::runtime_error("invalid calibration input");
        for (size_t j = 0; j < input.size(); ++j) {
            const auto &s = input[j];
            const float top = *std::max_element(s.begin()+1, s.end());
            for (size_t k = 0; k < s.size(); ++k) {
                if (!std::isfinite(s[k])) throw std::runtime_error("invalid calibration score");
                relative[j][k] = std::clamp(s[k]-top, -16.f, 16.f);
            }
        }
    }

    Scores scores(const Weights &w) const {
        Scores result{};
        for (size_t k = 0; k < result.size(); ++k) {
            double value = 0;
            const size_t offset = start+(k ? 3 : 0);
            for (size_t j = 0; j < relative.size(); ++j) value += w[offset+j]*relative[j][k];
            for (size_t key : keys) value += w[slopes+15*key+k];
            result[k] = float(value);
        }
        return result;
    }

    void accumulate(const Weights &w, Weights &gradient) const {
        auto logits = scores(w);
        const float peak = *std::max_element(logits.begin(), logits.end());
        std::array<double, 15> p;
        double total = 0;
        for (size_t k = 0; k < p.size(); ++k) {
            p[k] = std::exp(double(logits[k])-peak);
            total += p[k];
        }
        for (size_t k = 0; k < p.size(); ++k) {
            const double error = p[k]/total - double(k == gold);
            const size_t offset = start+(k ? 3 : 0);
            for (size_t j = 0; j < relative.size(); ++j) gradient[offset+j] += error*relative[j][k];
            for (size_t key : keys) gradient[slopes+15*key+k] += error;
        }
    }
};

struct Model {
    bool raw = false;
    Weights weights{}, placement{};
    bool choice_only = false;

    Scores predict(const Example &row) const {
        auto result = row.scores(weights);
        if (choice_only) {
            // Preserve the bare margin, including ties, before spelling and ranking.
            const auto prior = row.scores(placement);
            result[0] = prior[0]-*std::max_element(prior.begin()+1, prior.end());
            const float top = *std::max_element(result.begin()+1, result.end());
            for (size_t i = 1; i < result.size(); ++i) result[i] -= top;
        }
        return result;
    }

    // Regularized conditional log likelihood, full batches for deterministic small fits.
    // The priors only anchor the reader temperatures. Letter offsets start at zero.
    void fit(const std::vector<Example> &sample, bool adapted, bool offsets) {
        if (sample.empty()) throw std::runtime_error("calibration needs pointed words");
        Weights prior{}, mean{}, square{};
        for (size_t i = 0; i < slopes; i += 3) {
            prior[i] = adapted ? .8 : .5;
            prior[i+1] = adapted ? .1 : .5;
            prior[i+2] = .15;
        }
        weights = prior;
        constexpr int steps = 64;
        for (int step = 1; step <= steps; ++step) {
            Weights gradient{};
            for (const auto &row : sample) row.accumulate(weights, gradient);
            const double rate = (.05+.95*(steps-step)/steps)*std::sqrt(1-std::pow(.999, step))/(1-std::pow(.9, step));
            for (size_t i = 0; i < (offsets ? weights.size() : slopes); ++i) {
                const double g = gradient[i]+(i < slopes ? 24. : 2.)*(weights[i]-prior[i]);
                mean[i] = .9*mean[i]+.1*g;
                square[i] = .999*square[i]+.001*g*g;
                const double delta = (i < slopes ? .04 : .10)*rate*mean[i]/(std::sqrt(square[i])+1e-8);
                weights[i] = std::clamp(weights[i]-delta, i < slopes ? 0. : -8., i < slopes ? 3. : 8.);
            }
        }
    }

    void write(std::ostream &out, bool adapted) const {
        out << (choice_only ? "crisp-stack-choice-1 " : "crisp-stack-1 ") << int(adapted) << ' ' << int(raw) << ' ' << weights.size() << '\n';
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        for (size_t i = 0; i < weights.size(); ++i)
            out << weights[i] << (i+1 == slopes || (i >= slopes && (i+1-slopes)%15 == 0) ? '\n' : ' ');
        if (choice_only)
            for (size_t i = 0; i < slopes; ++i) out << placement[i] << (i+1 == slopes ? '\n' : ' ');
    }

    void read(std::istream &in, bool adapted) {
        int layout, spelling;
        std::string version;
        size_t count;
        if (!(in >> version >> layout >> spelling >> count) ||
            (version != "crisp-stack-1" && version != "crisp-stack-choice-1") ||
            layout != int(adapted) || (spelling != 0 && spelling != 1) || count != weights.size())
            throw std::runtime_error("incompatible calibration profile");
        raw = spelling == 1;
        for (size_t i = 0; i < weights.size(); ++i) {
            double v;
            if (!(in >> v) || !std::isfinite(v) || (i < slopes ? v < 0 || v > 3 : std::abs(v) > 8))
                throw std::runtime_error("invalid calibration coefficient");
            weights[i] = v;
        }
        choice_only = version == "crisp-stack-choice-1";
        if (choice_only) {
            for (size_t i = 0; i < slopes; ++i)
                if (!(in >> placement[i]) || !std::isfinite(placement[i]) || placement[i] < 0 || placement[i] > 3)
                    throw std::runtime_error("invalid placement coefficient");
        }
    }
};
} // namespace calibration
