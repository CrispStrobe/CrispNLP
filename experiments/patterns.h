#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Auxiliary conditional mark classifier. IDs are the pilot alphabet, including spaces.
// Features use only the unpointed sentence. No previous gold mark is available.
namespace patterns {
constexpr size_t buckets = 1u << 20;
constexpr size_t labels = 15;
using Row = std::array<float, labels>;
using Quantized = std::array<int8_t, labels>;
using Text = std::vector<int32_t>;
constexpr char magic[] = "crisp-tashkeel-patterns-1";

struct Features {
    std::array<uint32_t, 32> keys{};
    size_t n = 0;
    void add(uint32_t seed, uint32_t v) {
        uint32_t h = seed * 0x9e3779b9u + v;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        keys[n++] = h % buckets;
    }
    Features(const Text &text, int i) {
        auto at = [&](int j) -> uint32_t { return j < 0 || j >= int(text.size()) ? 1u : text[j]; };
        // All contiguous substrings of lengths 1..5 that contain the current letter.
        for (int l = 0; l <= 4; ++l) {
            uint32_t h = 0;
            for (int r = -l; r < 5-l; ++r) {
                h = 43*h + at(i+r);
                if (r >= 0) add(1 + 5*l+r, h);
            }
        }
        int start = i, end = i;
        while (at(start-1) != 1) --start;
        while (at(end+1) != 1) ++end;
        int left = i-start, right = end-i;
        uint32_t ch = at(i);
        uint32_t first = at(start)*43 + at(start+1);
        uint32_t last = at(end)*43 + at(end-1);
        uint32_t pos = 9*std::min(left, 8) + std::min(right, 8);
        add(30, pos*43 + ch);
        add(31, (first*81+pos)*43 + ch);
        add(32, (last*81+pos)*43 + ch);
        add(33, (at(i-1)*43+ch)*43+at(i+2));
        add(34, (at(i-2)*43+ch)*43+at(i+1));
        add(35, (at(i-2)*43+ch)*43+at(i+2));
        if (right == 0) {
            uint32_t before = at(start-2)*43 + at(start-3);
            uint32_t after = at(end+2)*43 + at(end+3);
            add(36, before);
            add(37, before*43 + ch);
            add(38, after*43 + ch);
            add(39, after*1849 + first);
            add(40, before*1849 + first);
        }
    }
};

inline void normalize(Row &x) {
    float max = *std::max_element(x.begin(), x.end());
    float sum = 0;
    for (auto &v : x) sum += (v = std::exp(v-max));
    for (auto &v : x) v /= sum;
}

struct Model {
    std::vector<Quantized> table;
    explicit Model(const char *file) {
        if (!file) return;
        std::ifstream in(file, std::ios::binary);
        std::string header;
        if (!std::getline(in, header) || header != magic) throw std::runtime_error("invalid patterns");
        table.resize(buckets);
        if (!in.read(reinterpret_cast<char *>(table.data()), table.size()*sizeof(Quantized)) ||
            in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("incorrect pattern size");
    }
    Row scores(const Text &text, int i) const {
        Row output{};
        Features f(text, i);
        for (size_t j = 0; j < f.n; ++j) {
            const auto &v = table[f.keys[j]];
            for (size_t k = 0; k < labels; ++k) output[k] += v[k]*(1.f/48);
        }
        return output;
    }
};

struct Sample {
    Text text;
    std::vector<int> targets;
    bool related;
};

inline std::vector<Sample> read_samples(const char *path, int (*letter)(const std::string &, size_t)) {
    std::ifstream in(path);
    std::vector<Sample> samples;
    for (std::string line; std::getline(in, line);) {
        std::istringstream input(line);
        std::string role;
        input >> role;
        if (role != "pilot" && role != "hadith" && role != "related") throw std::runtime_error("unexpected split");
        Sample row;
        row.related = role != "hadith";
        for (std::string item; input >> item;) {
            auto split = item.find(':');
            if (!split || split == std::string::npos || split > 512 || split != 2*(item.size()-split-1))
                throw std::runtime_error("invalid training word");
            if (!row.text.empty()) { row.text.push_back(1); row.targets.push_back(-1); }
            std::string tags = item.substr(split+1);
            bool valid = tags.find('f') == std::string::npos && tags.find_first_not_of('0') != std::string::npos;
            for (size_t j = 0; j < tags.size(); ++j) {
                auto k = std::string("0123456789abcdef").find(tags[j]);
                if (k == std::string::npos) throw std::runtime_error("invalid label");
                row.text.push_back(letter(item, j));
                row.targets.push_back(valid ? int(k) : -1);
            }
        }
        samples.push_back(std::move(row));
    }
    if (!in.eof() || samples.empty()) throw std::runtime_error("empty training data");
    return samples;
}

inline void train(const char *path, int (*letter)(const std::string &, size_t), std::ostream &out) {
    auto samples = read_samples(path, letter);
    std::vector<size_t> all, related;
    for (size_t i = 0; i < samples.size(); ++i) {
        if (samples[i].related) related.push_back(i);
        all.push_back(i);
    }
    std::mt19937 rng(291226);
    std::vector<Row> table(buckets);
    for (int epoch = 0; epoch < 5; ++epoch) {
        auto &indices = epoch < 3 ? all : related;
        std::shuffle(indices.begin(), indices.end(), rng);
        float rate = std::array<float,5>{.09f,.055f,.025f,.03f,.012f}[epoch];
        for (auto idx : indices) {
            auto &row = samples[idx];
            for (size_t i = 0; i < row.text.size(); ++i) {
                int target = row.targets[i];
                if (target < 0) continue;
                Features f(row.text, int(i));
                Row score{};
                for (size_t j = 0; j < f.n; ++j) {
                    auto &v = table[f.keys[j]];
                    for (size_t k = 0; k < labels; ++k) score[k] += v[k];
                }
                normalize(score);
                score[target] -= 1;
                for (auto &v : score) v *= rate;
                for (size_t j = 0; j < f.n; ++j) {
                    auto &v = table[f.keys[j]];
                    for (size_t k = 0; k < labels; ++k) v[k] -= score[k];
                }
            }
        }
    }
    out << magic << '\n';
    for (auto &row : table) {
        Quantized q{};
        for (size_t i = 0; i < labels; ++i) q[i] = int8_t(std::clamp(std::lround(48*row[i]), -127L, 127L));
        out.write(reinterpret_cast<const char *>(q.data()), q.size());
    }
}
} // namespace patterns
