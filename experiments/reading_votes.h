#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <istream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace reading_votes {
using Scores = std::array<float, 15>;
using Rows = std::vector<Scores>;
using Sum = std::array<double, 15>;
using Memory = std::unordered_map<std::string, std::vector<Sum>>;

struct Report {
    std::vector<std::string> words;
    std::vector<Rows> scores;
};

struct Policy {
    std::array<double, 8> strength{};
    Memory labels, document;

    void header(std::istream &input) {
        std::string magic;
        if (!(input >> magic) || magic != "crisp-votes-1") throw std::runtime_error("invalid vote profile");
        for (auto &x : strength)
            if (!(input >> x) || !std::isfinite(x) || x < 0 || x > 4)
                throw std::runtime_error("invalid vote strength");
        if (input >> magic) throw std::runtime_error("trailing vote parameters");
    }

    bool active(size_t channel) const { return strength[channel] || strength[channel+4]; }

    void observe(const std::string &word, const std::vector<size_t> &tags, size_t offset) {
        auto &counts = labels[word];
        counts.resize(word.size()/2);
        for (size_t j = 0; j < counts.size(); ++j) ++counts[j].at(tags.at(offset+j));
    }

    // One posterior per occurrence, computed before any adjustments or edition edits.
    static void collect(Memory &memory, const Report &report) {
        for (size_t i = 0; i < report.words.size(); ++i) {
            const auto &rows = report.scores[i];
            auto &counts = memory[report.words[i]];
            counts.resize(rows.size());
            for (size_t j = 0; j < rows.size(); ++j) {
                const auto &s = rows[j];
                const double peak = *std::max_element(s.begin(), s.end());
                Sum p;
                double total = 0;
                for (size_t k = 0; k < p.size(); ++k) total += (p[k] = std::exp(s[k]-peak));
                for (size_t k = 0; k < p.size(); ++k) counts[j][k] += p[k]/total;
            }
        }
    }

    template<typename Counts>
    static void add(Sum &delta, const Counts &counts, double scale) {
        if (!scale) return;
        double total = 0;
        for (size_t k = 1; k < counts.size(); ++k) total += counts[k];
        if (total < 1e-8) return;
        // Bound the advantage of very frequent spellings. Bare votes do not
        // change the relative scores of labels that actually supply a mark.
        for (size_t k = 1; k < counts.size(); ++k)
            delta[k] += scale*std::log1p(counts[k]/(.5+.02*total));
    }

    void adjust(const std::string &word, Rows &scores, const Memory &own,
                const Rows &lexical, const Rows &neighbor) const {
        auto known = labels.find(word);
        for (size_t j = 0; j < scores.size(); ++j) {
            auto &row = scores[j];
            const auto *s = strength.data()+(j+1 == scores.size() ? 4 : 0);
            Sum delta{};
            if (s[0]) add(delta, lexical.at(j), s[0]);
            if (s[1]) add(delta, neighbor.at(j), s[1]);
            if (s[2]) {
                const auto &all = document.at(word)[j], &excluded = own.at(word)[j];
                Sum other{};
                for (size_t k = 1; k < all.size(); ++k) other[k] = std::max(0., all[k]-excluded[k]);
                add(delta, other, s[2]);
            }
            if (known != labels.end()) add(delta, known->second[j], s[3]);
            if (*std::max_element(delta.begin()+1, delta.end()) == 0) continue;
            const double peak = *std::max_element(row.begin()+1, row.end());
            double top = peak;
            for (size_t k = 1; k < row.size(); ++k) top = std::max(top, row[k]+delta[k]);
            for (size_t k = 1; k < row.size(); ++k)
                row[k] = float(peak+((row[k]+delta[k])-top));
        }
    }
};
} // namespace reading_votes
