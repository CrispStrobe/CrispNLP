#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

// The exported table folds the fitted coefficients into each nonzero count.
namespace reading_rank {
using Logits = std::array<double, 15>;
constexpr char digits[] = "0123456789abcde";

class Model {
    using Entry = std::pair<std::string, double>;
    std::unordered_map<std::string, std::vector<Entry>> table;
    std::array<double, 4> weights{};

public:
    explicit Model(const char *file) {
        if (!file) return;
        std::ifstream in(file);
        std::string version;
        size_t rows;
        if (!(in >> version >> rows) || version != "crisp-readings-1" || !rows)
            throw std::runtime_error("invalid ranking model");
        for (auto &v : weights)
            if (!(in >> v) || !std::isfinite(v)) throw std::runtime_error("invalid ranking weights");
        std::string line;
        std::getline(in, line);
        for (size_t i = 0; i < rows; ++i) {
            if (!std::getline(in, line)) throw std::runtime_error("truncated ranking table");
            std::istringstream input(line);
            std::string key, reading;
            input >> key;
            auto sep = key.find('/');
            if (sep == std::string::npos || !sep || sep%2 || table.count(key))
                throw std::runtime_error("invalid ranking key");
            auto &values = table[key];
            while (input >> reading) {
                double value;
                if (reading.size() != sep/2 || reading.find_first_not_of(digits) != std::string::npos ||
                    !(input >> value) || !std::isfinite(value))
                    throw std::runtime_error("invalid ranking entry");
                values.emplace_back(reading, value);
            }
            if (values.empty()) throw std::runtime_error("missing candidates");
        }
        if (in >> version) throw std::runtime_error("trailing ranking data");
    }

    bool active() const { return !table.empty(); }

    // All neighbors come from the same first pass. Do not feed revisions back into later words.
    std::string choose(const std::vector<std::string> &words, const std::vector<std::string> &first,
                       const std::vector<Logits> &scores, size_t i) const {
        const auto &base = first[i];
        const std::string prefix = words[i]+"/";
        auto all = table.find(prefix+"A");
        if (all == table.end()) return base;
        std::vector<const std::vector<Entry> *> matches{&all->second};
        auto add = [&](const std::string &key) {
            auto pos = table.find(prefix+key);
            if (pos != table.end()) matches.push_back(&pos->second);
        };
        add("D");
        for (int k : {-2, -1, 1, 2}) {
            auto p = std::to_string(k)+":";
            if ((k < 0 && i < size_t(-k)) || i+k >= words.size()) {
                add(p+"#");
                continue;
            }
            const auto &a = words[i+k], &b = first[i+k];
            add(p+a);
            add(p+"."+b.back());
            if (k == -1 || k == 1) {
                add(p+a+":"+b);
                add(p+":"+b);
                add(p+a.substr(0, 2)+"."+b.front()+b.back());
                add(p+a.substr(a.size()-2)+"."+b.back());
                add(p+a.substr(0, 4)+":"+b.substr(0, 2));
            }
        }
        if (i && i+1 < words.size())
            add(std::string("0:")+first[i-1].back()+first[i+1].back());
        auto score = [&](const std::string &tags) {
            double value = weights[2]*(tags.compare(0, tags.size()-1, base, 0, base.size()-1) == 0)
                         + weights[3]*(tags.back() == base.back());
            for (size_t j = 0; j < tags.size(); ++j) {
                const auto &row = scores[j];
                auto id = std::find(digits, digits+15, tags[j])-digits;
                value += weights[j+1 == tags.size()]*(row[id]-*std::max_element(row.begin(), row.end()));
            }
            for (auto row : matches)
                for (auto &item : *row)
                    if (item.first == tags) value += item.second;
            return value;
        };
        std::string best = base;
        double high = score(base);
        for (auto &candidate : all->second) {
            double value = score(candidate.first);
            if (value > high) { high = value; best = candidate.first; }
        }
        return best;
    }
};
} // namespace reading_rank
