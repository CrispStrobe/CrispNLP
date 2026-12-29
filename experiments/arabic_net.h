#pragma once

#include "patterns.h"

// Shallow conditional network. Every embedding is learned from Arabic supervision.
// The model sums the active embedding rows, applies a clipped linear activation,
// and predicts a separate 15-way distribution for each letter.
namespace arabic_net {
using patterns::Text;
using patterns::Row;
constexpr size_t width = 64;
constexpr size_t buckets = 1u << 18;
using Hidden = std::array<float, width>;
using Projection = std::array<Hidden, patterns::labels>;
constexpr char magic[] = "crisp-tashkeel-net-1";

struct Context {
    std::array<uint32_t, 64> keys{};
    size_t n = 0;
    void add(uint32_t type, uint32_t v) {
        uint32_t h = 0x9e3779b9u * (type+7) + v;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        keys[n++] = h % buckets;
    }
    Context(const Text &x, int i) {
        auto id = [&](int j) -> uint32_t { return j < 0 || j >= int(x.size()) ? 1 : x[j]; };
        int start = i, end = i;
        while (id(start-1) != 1) --start;
        while (id(end+1) != 1) ++end;
        for (int j = -6; j <= 6; ++j) add(6+j, id(i+j));
        for (int j = -4; j <= 3; ++j) add(18+j, id(i+j)*43 + id(i+j+1));
        for (int j = -3; j <= 1; ++j) add(26+j, (id(i+j)*43+id(i+j+1))*43+id(i+j+2));
        uint32_t word = 0;
        for (int j = start; j <= end; ++j) word = word*43 + id(j);
        uint32_t left = std::min(i-start, 9), right = std::min(end-i, 9);
        add(30, left);
        add(31, right);
        add(32, left*10+right);
        add(33, word);
        add(34, word*11+left);
        add(35, id(start)*43+id(start+1));
        add(36, id(end)*43+id(end-1));
        for (int j = 0; j < 4; ++j) {
            add(37+j, id(start-2-j));
            add(41+j, id(end+2+j));
        }
        uint32_t prev = 0, next = 0;
        for (int j = start-2; id(j) != 1; --j) prev = prev*43+id(j);
        for (int j = end+2; id(j) != 1; ++j) next = next*43+id(j);
        add(45, prev);
        add(46, next);
        if (!right) {
            add(47, prev);
            add(48, next);
            add(49, id(start-2)*43+id(start-3));
            add(50, id(end+2)*43+id(end+3));
        }
    }
};

struct Network {
    std::vector<Hidden> embeddings;
    Projection output{};
    Network() = default;
    explicit Network(const char *file) {
        if (!file) return;
        std::ifstream in(file, std::ios::binary);
        std::string header;
        if (!std::getline(in, header) || header != magic) throw std::runtime_error("invalid network");
        embeddings.resize(buckets);
        for (auto &row : embeddings) {
            std::array<int8_t, width> q{};
            if (!in.read(reinterpret_cast<char *>(q.data()), width)) throw std::runtime_error("truncated weights");
            for (size_t j = 0; j < width; ++j) row[j] = q[j]/256.f;
        }
        for (auto &row : output)
            for (auto &value : row)
                if (!(in >> value) || !std::isfinite(value)) throw std::runtime_error("invalid projection");
        if (in >> header) throw std::runtime_error("trailing data");
    }
    void save(std::ostream &out) const {
        out << magic << '\n';
        for (const auto &row : embeddings) {
            std::array<int8_t, width> q{};
            for (size_t j = 0; j < width; ++j) q[j] = int8_t(std::clamp(std::lround(256*row[j]), -127L, 127L));
            out.write(reinterpret_cast<const char *>(q.data()), width);
        }
        out.precision(9);
        for (const auto &row : output)
            for (auto value : row) out << value << '\n';
    }
    Row forward(const Context &context, Hidden &h) const {
        for (size_t n = 0; n < context.n; ++n) {
            const auto &v = embeddings[context.keys[n]];
            for (size_t j = 0; j < width; ++j) h[j] += v[j];
        }
        for (auto &v : h) v = std::clamp(v, 0.f, 2.f);
        Row scores{};
        for (size_t k = 0; k < scores.size(); ++k)
            scores[k] = std::inner_product(h.begin(), h.end(), output[k].begin(), 0.f);
        return scores;
    }
    Row predict(const Text &text, int i) const {
        Hidden h{};
        return forward(Context(text, i), h);
    }
    void update(const Text &text, int i, int target, float rate) {
        Context context(text, i);
        Hidden h{}, delta{};
        Row d = forward(context, h);
        patterns::normalize(d);
        d[target] -= 1;
        for (size_t k = 0; k < d.size(); ++k) {
            auto &v = output[k];
            for (size_t j = 0; j < width; ++j) {
                delta[j] += d[k]*v[j];
                v[j] -= rate*d[k]*h[j];
            }
        }
        for (size_t j = 0; j < width; ++j)
            delta[j] = h[j] > 0 && h[j] < 2 ? std::clamp(delta[j], -1.f, 1.f)*rate*.24f : 0;
        for (size_t n = 0; n < context.n; ++n) {
            auto &v = embeddings[context.keys[n]];
            for (size_t j = 0; j < width; ++j) v[j] -= delta[j];
        }
    }
};

inline void train(const std::vector<patterns::Sample> &samples, std::ostream &out) {
    Network model;
    model.embeddings.resize(buckets);
    std::mt19937 rng(291226);
    std::uniform_real_distribution<float> initial(-.02f,.02f);
    for (auto &row : model.embeddings) for (auto &v : row) v = initial(rng);
    for (auto &row : model.output) for (auto &v : row) v = 5*initial(rng);
    std::vector<size_t> all, related;
    for (size_t i = 0; i < samples.size(); ++i) {
        all.push_back(i);
        if (samples[i].related) related.push_back(i);
    }
    const float rates[] = {.015f, .009f, .005f, .003f, .005f, .002f, .001f};
    for (size_t e = 0; e < 7; ++e) {
        auto &order = e < 4 ? all : related;
        std::shuffle(order.begin(), order.end(), rng);
        for (auto idx : order) {
            const auto &s = samples[idx];
            for (size_t j = 0; j < s.text.size(); ++j)
                if (s.targets[j] >= 0) model.update(s.text, int(j), s.targets[j], rates[e]);
        }
    }
    model.save(out);
}
} // namespace arabic_net
