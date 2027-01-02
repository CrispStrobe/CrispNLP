// Small numeric decision trees for Arabic mark placement. No training runtime needed.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace placement {
using Scores = std::array<float, 15>;
using Input = std::array<float, 16>;

struct Forest {
    struct Node {
        int feature;
        double value;
        size_t right;
    };
    std::vector<Node> nodes;
    std::vector<size_t> roots;

    void read_node(std::istream &in, int limit, int depth) {
        int feature;
        double value;
        if (depth > 6 || !(in >> feature >> value) || feature < -1 || feature >= limit ||
            !std::isfinite(value) || std::abs(value) > 1e6)
            throw std::runtime_error("invalid placement node");
        const size_t pos = nodes.size();
        nodes.push_back({feature, value, 0});
        if (feature == -1) return;
        read_node(in, limit, depth+1);
        nodes[pos].right = nodes.size();
        read_node(in, limit, depth+1);
    }

    void read(std::istream &in, int limit) {
        int count;
        if (!(in >> count) || count < 1 || count > 128)
            throw std::runtime_error("invalid placement tree count");
        for (int i = 0; i < count; ++i) {
            roots.push_back(nodes.size());
            read_node(in, limit, 0);
        }
    }

    double score(const Input &x) const {
        double result = 0;
        for (auto i : roots) {
            while (nodes[i].feature != -1) {
                const auto &n = nodes[i];
                i = x[n.feature] <= n.value ? i+1 : n.right;
            }
            result += nodes[i].value;
        }
        return result;
    }
};

struct Model {
    Forest prior, calibration;
    double threshold = 0;

    explicit Model(const char *file) {
        if (!file) return;
        std::ifstream in(file);
        std::string version;
        if (!(in >> version >> threshold) || version != "crisp-placement-1" ||
            !std::isfinite(threshold) || std::abs(threshold) > 100)
            throw std::runtime_error("invalid placement model");
        prior.read(in, 9);
        calibration.read(in, 16);
        if (in >> version) throw std::runtime_error("trailing placement data");
    }

    static size_t evidence(const Scores &s, float *x) {
        auto best = std::max_element(s.begin()+1, s.end());
        float second = best == s.begin()+1 ? s[2] : s[1];
        for (auto p = s.begin()+1; p != s.end(); ++p)
            if (p != best) second = std::max(second, *p);
        x[0] = *best-s[0];
        x[1] = float(best-s.begin());
        x[2] = *best-second;
        return size_t(best-s.begin());
    }

    void apply(std::vector<size_t> &tags, const int32_t *letters,
               const Scores *pilot, const Scores *reviser, double *scores = nullptr) const {
        const auto initial = tags;
        const int n = int(tags.size());
        for (int i = 0; i < n; ++i) {
            Input x{};
            for (int d = -2; d <= 2; ++d)
                if (i+d >= 0 && i+d < n) x[2+d] = float(letters[i+d]);
            x[5] = float(i);
            x[6] = float(n-i-1);
            x[7] = i ? float(initial[i-1]) : -1;
            x[8] = i+1 < n ? float(initial[i+1]) : -1;
            evidence(pilot[i], x.data()+9);
            size_t mark = evidence(reviser[i], x.data()+12);
            x[15] = float(prior.score(x));
            const double value = calibration.score(x);
            if (scores) scores[i] = value;
            if (value <= threshold) tags[i] = 0;
            else if (!tags[i]) tags[i] = mark;
        }
    }
};
} // namespace placement
