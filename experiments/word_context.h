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

// CPU reference for train_word_context.py. The vocabulary and layout are part of version 1.
namespace word_context {
constexpr size_t buckets = 32768, width = 64, limit = 48, slots = 9, classes = 15;
using Hidden = std::array<float, width>;
using Scores = std::array<float, classes>;
using Output = std::array<Scores, slots>;

inline std::vector<uint32_t> keys(const std::string &word) {
    // All supported letters are two-byte UTF-8. Input is validated by the Arabic tokenizer.
    if (word.empty() || word.size()%2) throw std::runtime_error("invalid word length");
    std::vector<uint32_t> chars;
    for (size_t i = 0; i < word.size(); i += 2)
        chars.push_back(((word[i] & 31u) << 6) | (word[i+1] & 63u));
    std::vector<uint32_t> indices;
    auto bucket = [&](uint32_t h) {
        indices.push_back(1 + ((h ^ (h >> 16))*2654435761u) % (buckets-1));
    };
    auto span = [&](size_t first, size_t last) {
        uint32_t h = uint32_t(indices.size()+1);
        for (size_t j = first; j < last; ++j) h = h*257 + chars[j];
        bucket(h);
    };
    span(0, chars.size());
    for (size_t n = 1; n <= 4; ++n) {
        span(0, std::min(n, chars.size()));
        span(chars.size()-std::min(n, chars.size()), chars.size());
    }
    bucket(10*257 + std::min<size_t>(chars.size(), 12));
    return indices;
}

class Encoder {
    std::vector<float> embedding, conv[3], bias[3], gain[3], offset[3], head, intercept;

    static std::vector<float> read(std::istream &in, size_t n) {
        std::vector<float> data(n);
        if (!in.read(reinterpret_cast<char *>(data.data()), sizeof(float)*n))
            throw std::runtime_error("truncated word encoder");
        for (auto v : data)
            if (!std::isfinite(v)) throw std::runtime_error("invalid word encoder weight");
        return data;
    }

public:
    explicit Encoder(const char *file) {
        if (!file) return;
        uint32_t marker = 1;
        if (*reinterpret_cast<unsigned char *>(&marker) != 1 || sizeof(float) != 4)
            throw std::runtime_error("little-endian float32 required");
        std::ifstream in(file, std::ios::binary);
        std::string version;
        if (!std::getline(in, version) || version != "crisp-arabic-words-1")
            throw std::runtime_error("wrong word encoder version");
        embedding = read(in, buckets*width);
        for (size_t l = 0; l < 3; ++l) {
            conv[l] = read(in, width*3*width);
            bias[l] = read(in, width);
        }
        for (size_t l = 0; l < 3; ++l) {
            gain[l] = read(in, width);
            offset[l] = read(in, width);
        }
        head = read(in, slots*classes*width);
        intercept = read(in, slots*classes);
        if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing encoder data");
    }

    std::vector<Output> predict(const std::vector<std::string> &words) const {
        if (embedding.empty()) return {};
        std::vector<Output> out(words.size());
        for (size_t start = 0; start < words.size(); start += limit) {
            size_t n = std::min(limit, words.size()-start);
            std::vector<Hidden> h(n), next(n);
            for (size_t i = 0; i < n; ++i)
                for (auto k : keys(words[start+i]))
                    for (size_t j = 0; j < width; ++j) h[i][j] += embedding[k*width+j];
            for (size_t l = 0; l < 3; ++l) {
                size_t d = l == 1 ? 2 : 1;
                for (size_t i = 0; i < n; ++i) {
                    auto &v = next[i];
                    for (size_t j = 0; j < width; ++j) {
                        auto w = conv[l].data() + j*3*width;
                        float z = bias[l][j];
                        if (i >= d) z = std::inner_product(h[i-d].begin(), h[i-d].end(), w, z);
                        z = std::inner_product(h[i].begin(), h[i].end(), w+width, z);
                        if (i+d < n) z = std::inner_product(h[i+d].begin(), h[i+d].end(), w+2*width, z);
                        v[j] = h[i][j] + .5f*z*(1.f + std::erf(z*.7071067811865475f));
                    }
                    float mean = std::accumulate(v.begin(), v.end(), 0.f)/width, variance = 0;
                    for (float value : v) variance += (value-mean)*(value-mean);
                    float inv = 1.f/std::sqrt(variance/width + 1e-5f);
                    for (size_t j = 0; j < width; ++j)
                        v[j] = (v[j]-mean)*inv*gain[l][j] + offset[l][j];
                }
                h.swap(next);
            }
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < slots*classes; ++j)
                    out[start+i][j/classes][j%classes] = std::inner_product(
                        h[i].begin(), h[i].end(), head.data()+j*width, intercept[j]);
        }
        return out;
    }
};
} // namespace word_context
