#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace word_beam {
using std::string;
using std::vector;
using Tags = vector<size_t>;
using Scores = std::array<float, 15>;
constexpr size_t width = 12, channels = 22, dimensions = 5+2*channels;
using Features = std::array<double, dimensions>;
constexpr char digits[] = "0123456789abcde";

inline void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

inline string encode(const Tags &tags) {
    string s;
    for (auto tag : tags) s.push_back(digits[tag]);
    return s;
}

// Keys only contain normalized Arabic, ASCII tag numbers and field separators.
// The channel is part of the fingerprint. No reference strings are serialized.
inline uint64_t fingerprint(size_t channel, const string &key) {
    uint64_t h = (14695981039346656037ULL ^ channel)*1099511628211ULL;
    for (unsigned char c : key) h = (h ^ c)*1099511628211ULL;
    return h;
}

using Keys = std::array<uint64_t, channels>;
inline Keys keys(const vector<string> &words, size_t i, const string &tags) {
    const auto &w = words[i];
    const string left = i ? words[i-1] : "^", right = i+1 < words.size() ? words[i+1] : "$";
    const auto stem = tags.substr(0, tags.size()-1);
    const auto ending = tags.substr(tags.size()-1);
    const auto tail = w.substr(w.size()>4 ? w.size()-4 : 0);
    Keys output{};
    size_t n = 0;
    auto put = [&](const string &key) {
        output.at(n) = fingerprint(n, key);
        ++n;
    };
    for (const auto &reading : {tags, stem}) {
        auto form = w+":"+reading;
        put(form);
        put(form); // pilot and related sources only
        put(left+"|"+form);
        put(form+"|"+right);
        put(left+"|"+form+"|"+right);
        put((i > 1 ? words[i-2] : "^")+"|"+form);
        put(form+"|"+(i+2 < words.size() ? words[i+2] : "$"));
        put(w.substr(0, 2)+"|"+tail+":"+reading);
    }
    // Back off across spellings for endings and mark patterns.
    put(left+"|"+ending);
    put(right+"|"+ending);
    put(left+"|"+tail+":"+ending);
    put(tail+":"+ending+"|"+right);
    put(left+"|"+tags);
    put(tags+"|"+right);
    return output;
}

struct Candidate {
    Tags tags;
    double internal = 0, ending = 0;
    size_t changes = 0;
    double cost() const { return internal+ending; }
};

// Keep the rendered mask, including spelling decisions. A mark introduced by
// the guarded tanwin rule has no neural winner to replace, so leave it intact.
inline vector<Candidate> propose(const Tags &base, const Scores *scores) {
    vector<Candidate> beam(1);
    for (size_t j = 0; j < base.size(); ++j) {
        const auto &s = scores[j];
        const auto winner = size_t(std::max_element(s.begin(), s.end())-s.begin());
        if (!base[j] || !winner || base[j] != winner) {
            for (auto &item : beam) item.tags.push_back(base[j]);
            continue;
        }
        std::array<size_t, 14> order;
        std::iota(order.begin(), order.end(), 1);
        std::partial_sort(order.begin(), order.begin()+3, order.end(), [&](size_t a, size_t b) {
            return s[a] == s[b] ? a < b : s[a] > s[b];
        });
        vector<Candidate> next;
        next.reserve(3*beam.size());
        for (const auto &prefix : beam) {
            for (size_t k = 0; k < 3; ++k) {
                auto item = prefix;
                item.tags.push_back(order[k]);
                auto &gap = j+1 == base.size() ? item.ending : item.internal;
                gap += double(s[winner])-s[order[k]];
                item.changes += k != 0;
                next.push_back(std::move(item));
            }
        }
        std::stable_sort(next.begin(), next.end(), [](const Candidate &a, const Candidate &b) {
            return a.cost() < b.cost();
        });
        if (next.size() > width) next.resize(width);
        beam.swap(next);
    }
    return beam;
}

// Predict deviations from lexical log frequencies using two words on each
// side. The current word enters only through the proposed reading.
class Context {
    static constexpr size_t dim = 24, inputs = 16384, outputs = 8192;
    static constexpr size_t matrix = inputs*dim, bias = matrix+4*dim*dim;
    static constexpr size_t labels = bias+dim, parameters = labels+outputs*dim;
    vector<float> data;

    static size_t index(size_t channel, const string &key, size_t buckets) {
        const auto h = fingerprint(channel, key);
        return (h ^ (h >> 32)) % buckets;
    }

public:
    using Vector = std::array<float, dim>;

private:
    Vector sum(const std::array<string, 4> &keys, size_t offset, size_t buckets) const {
        Vector v{};
        for (size_t j = 0; j < keys.size(); ++j) {
            const size_t start = offset+dim*index(j, keys[j], buckets);
            for (size_t k = 0; k < dim; ++k) v[k] += data[start+k];
        }
        return v;
    }

public:
    double strength = 0;
    explicit operator bool() const { return !data.empty(); }

    void load(std::istream &in) {
        static_assert(sizeof(float) == 4, "expected 32-bit float");
        char magic[4];
        check(bool(in.read(magic, 4)) && string(magic, 4) == "BCX1", "invalid context model");
        data.resize(parameters);
        for (float &v : data) {
            unsigned char b[4];
            check(bool(in.read(reinterpret_cast<char *>(b), 4)), "truncated context model");
            uint32_t bits = b[0] | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
            std::memcpy(&v, &bits, sizeof(v));
            check(std::isfinite(v) && std::abs(v) <= 100, "invalid context parameter");
        }
    }

    Vector hidden(const vector<string> &words, size_t i) const {
        std::array<Vector, 4> x;
        for (size_t j = 0; j < 4; ++j) {
            const size_t p = i+j+(j >= 2);
            const string w = p < 2 ? "^" : p-2 < words.size() ? words[p-2] : "$";
            x[j] = sum({w, w.substr(0, 4), w.substr(w.size()>4 ? w.size()-4 : 0),
                        w.substr(w.size()>2 ? w.size()-2 : 0)}, 0, inputs);
        }
        Vector h;
        for (size_t j = 0; j < dim; ++j) {
            float v = data[bias+j];
            size_t pos = matrix+j*4*dim;
            for (const auto &word : x)
                for (float a : word) v += a*data[pos++];
            h[j] = std::tanh(v);
        }
        return h;
    }

    double score(const Vector &h, const string &word, const Tags &tags) const {
        const string t = encode(tags), form = word+":"+t;
        auto v = sum({form, form.substr(0, form.size()-1), t, t.substr(t.size()-1)}, labels, outputs);
        return std::inner_product(h.begin(), h.end(), v.begin(), 0.f);
    }
};

class Model {
    // Share the high 16 fingerprint bits across each bucket. Keep the low
    // 48 bits and a count together for binary search. Large counts are exact.
    static constexpr size_t buckets = 1u << 16;
    static constexpr uint32_t overflow = 65535;
    vector<uint32_t> offsets;
    vector<uint64_t> rows;
    std::unordered_map<uint64_t, uint32_t> counts;
    Features weights{};
    Context context;

    uint32_t lookup(uint64_t id) const {
        const size_t bucket = id >> 48;
        const uint64_t key = id << 16;
        auto end = rows.begin()+offsets[bucket+1];
        auto hit = std::lower_bound(rows.begin()+offsets[bucket], end, key);
        if (hit == end || (*hit >> 16) != (key >> 16)) return 0;
        const auto n = uint32_t(*hit & overflow);
        return n == overflow ? counts.at(id) : n;
    }

    static void put(std::ostream &out, uint64_t x, size_t bytes) {
        for (size_t j = 0; j < bytes; ++j) out.put(char((x >> (j*8)) & 255));
    }

    static uint64_t get(std::istream &in, size_t bytes) {
        uint64_t x = 0;
        for (size_t j = 0; j < bytes; ++j) {
            int c = in.get();
            check(c >= 0, "truncated word beam");
            x |= uint64_t(c) << (j*8);
        }
        return x;
    }

public:
    size_t window = 0;
    vector<int32_t> inputs;
    std::array<size_t, 14> labels{};

    void observe(const vector<string> &words, size_t i, const string &tags, bool domain) {
        auto ids = keys(words, i, tags);
        for (size_t j = 0; j < ids.size(); ++j)
            if (domain || (j != 1 && j != 9)) ++counts[ids[j]];
    }

    void save(std::ostream &out) const {
        vector<uint64_t> ids;
        for (const auto &entry : counts)
            if (entry.second >= 3) ids.push_back(entry.first);
        std::sort(ids.begin(), ids.end());
        check(!ids.empty() && ids.size() <= 20000000, "invalid word count inventory");
        out << "CWB1";
        put(out, ids.size(), 4);
        for (size_t j = 0; j < dimensions; ++j) put(out, 0, 8); // filled after fitting
        size_t pos = 0;
        for (size_t b = 0; b < buckets; ++b) {
            const size_t begin = pos;
            while (pos < ids.size() && ids[pos] >> 48 == b) ++pos;
            put(out, pos-begin, 4);
            for (size_t j = begin; j < pos; ++j) {
                uint32_t count = counts.at(ids[j]);
                put(out, ids[j], 6);
                put(out, std::min(count, 255u), 1);
                if (count >= 255) put(out, count, 4);
            }
        }
        check(bool(out), "cannot write word beam");
    }

    void load(const char *file) {
        std::ifstream in(file, std::ios::binary);
        char magic[4];
        check(bool(in.read(magic, 4)), "missing beam header");
        if (string(magic, 4) == "CWR1") {
            window = get(in, 2);
            check(window && window <= 4096, "invalid reader window");
            inputs.resize(get(in, 1));
            for (auto &id : inputs) {
                id = int32_t(get(in, 1));
                check(id < 175, "invalid reader input");
            }
            std::array<bool, 16> seen{};
            for (auto &id : labels) {
                id = get(in, 1);
                check(id >= 2 && id < 16 && !seen[id], "invalid reader label");
                seen[id] = true;
            }
            check(bool(in.read(magic, 4)), "missing reader counts");
        }
        const bool contextual = string(magic, 4) == "CWB2";
        check(contextual || string(magic, 4) == "CWB1", "invalid beam header");
        const size_t total = get(in, 4);
        check(total && total <= 20000000, "invalid beam size");
        for (double &v : weights) {
            const auto bits = get(in, 8);
            static_assert(sizeof(v) == sizeof(bits), "expected 64-bit double");
            std::memcpy(&v, &bits, sizeof(v));
            check(std::isfinite(v) && std::abs(v) <= 100, "invalid beam parameter");
        }
        offsets.resize(buckets+1);
        rows.reserve(total);
        for (size_t b = 0; b < buckets; ++b) {
            offsets[b] = uint32_t(rows.size());
            const size_t n = get(in, 4);
            check(n <= total-rows.size(), "invalid beam bucket");
            for (size_t j = 0; j < n; ++j) {
                const auto suffix = get(in, 6);
                check(!j || suffix > (rows.back() >> 16), "unsorted beam keys");
                uint32_t count = uint32_t(get(in, 1));
                if (count == 255) {
                    count = uint32_t(get(in, 4));
                    check(count >= 255, "noncanonical beam count");
                }
                check(count >= 3 && count <= 1000000000, "invalid beam count");
                if (count >= overflow) counts[(uint64_t(b) << 48) | suffix] = count;
                rows.push_back((suffix << 16) | std::min(count, overflow));
            }
        }
        offsets.back() = uint32_t(rows.size());
        if (contextual) {
            const auto bits = get(in, 8);
            std::memcpy(&context.strength, &bits, sizeof(bits));
            check(context.strength >= 0 && context.strength <= 4, "invalid context strength");
            context.load(in);
        }
        check(rows.size() == total && in.peek() == std::istream::traits_type::eof(), "invalid beam length");
    }

    Features features(const vector<string> &words, size_t i, const Candidate &c, const Tags &base) const {
        Features row{-c.internal, -c.ending, double(c.changes),
                     double(c.tags.back() != base.back()), double(c.changes > 1)};
        auto ids = keys(words, i, encode(c.tags));
        for (size_t j = 0; j < ids.size(); ++j) {
            auto count = lookup(ids[j]);
            if (!count) continue;
            row[5+2*j] = std::log1p(count);
            row[6+2*j] = 1;
        }
        return row;
    }

    Tags choose(const vector<string> &words, size_t i, const Tags &base, const Scores *scores,
                std::ostream *probe = nullptr) const {
        double best = 0;
        Tags result = base;
        Features anchor{};
        const auto h = context ? context.hidden(words, i) : Context::Vector{};
        double reference = 0;
        for (const auto &item : propose(base, scores)) {
            auto row = features(words, i, item, base);
            if (!item.changes) anchor = row;
            double value = 0;
            if (probe) *probe << encode(item.tags);
            for (size_t j = 0; j < row.size(); ++j) {
                double x = row[j]-anchor[j];
                if (probe) *probe << ' ' << std::setprecision(17) << x;
                value += weights[j]*x;
            }
            if (context) {
                // Both readings must occur in the full-word count inventory.
                double delta = 0;
                if (anchor[6] && row[6]) {
                    const double score = context.score(h, words[i], item.tags);
                    if (!item.changes) reference = score;
                    delta = score-reference;
                }
                if (probe) *probe << ' ' << delta;
                value += context.strength*delta;
            }
            if (probe) *probe << '\n';
            if (value > best) {
                best = value;
                result = item.tags;
            }
        }
        if (probe) *probe << '\n';
        return result;
    }
};
} // namespace word_beam
