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

inline void read_parameters(std::istream &in, vector<float> &data) {
    static_assert(sizeof(float) == 4, "expected 32-bit float");
    for (float &v : data) {
        unsigned char b[4];
        check(bool(in.read(reinterpret_cast<char *>(b), 4)), "truncated network");
        uint32_t bits = b[0] | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
        std::memcpy(&v, &bits, sizeof(v));
        check(std::isfinite(v) && std::abs(v) <= 100, "invalid network parameter");
    }
}

// The original scorer conditions on the rendered mask. The joint scorer
// sees only spelling, a source convention and four unpointed neighbors.
template<bool Joint>
class LetterNetwork {
    static constexpr size_t buckets = 32768, dim = Joint ? 32 : 24, hidden = Joint ? 96 : 64;
    static constexpr size_t groups = Joint ? 7 : 5, outputs = Joint ? 15 : 14;
    static constexpr size_t matrix = buckets*dim, bias = matrix+groups*dim*hidden;
    static constexpr size_t head = bias+hidden, intercept = head+outputs*hidden;
    vector<float> data;
    using Input = std::array<float, groups*dim>;

    void add(Input &x, size_t group, size_t channel, const string &key) const {
        const auto h = fingerprint(channel, key);
        const size_t start = ((h ^ (h >> 32)) % buckets)*dim;
        for (size_t j = 0; j < dim; ++j) x[group*dim+j] += data[start+j];
    }

    void neighbor(Input &x, size_t group, const string &word) const {
        add(x, group, 12, word);
        add(x, group, 13, word.substr(0, 4));
        add(x, group, 14, word.substr(word.size()>4 ? word.size()-4 : 0));
        add(x, group, 15, word.substr(word.size()>2 ? word.size()-2 : 0));
    }

    Scores predict(const Input &x) const {
        std::array<float, hidden> h;
        for (size_t j = 0; j < hidden; ++j) {
            float v = data[bias+j];
            size_t pos = matrix+j*x.size();
            for (float a : x) v += a*data[pos++];
            h[j] = std::max(0.f, v);
        }
        Scores out{};
        for (size_t j = 0; j < outputs; ++j) {
            out[15-outputs+j] = std::inner_product(h.begin(), h.end(), data.begin()+head+j*hidden, data[intercept+j]);
        }
        return out;
    }

public:
    string convention = "p";
    bool standalone = false;
    // Without a table use separate costs for internal and final letters.
    // With a table distinguish absent and present Q8 readings instead.
    std::array<double, 2> strength{};
    explicit operator bool() const { return !data.empty(); }

    void load(std::istream &in) {
        char magic[4];
        check(bool(in.read(magic, 4)) && string(magic, 4) == (Joint ? "JLT1" : "BPT1"), "invalid pattern network");
        data.resize(intercept+outputs);
        read_parameters(in, data);
    }

    vector<Scores> evaluate(const vector<string> &words, size_t i, const Tags &base) const {
        const string &w = words[i];
        const string padded = "^^"+w+"$$";
        string mask;
        if constexpr (!Joint) for (auto tag : base) mask.push_back(tag ? '1' : '0');
        Input shared{};
        if constexpr (Joint) {
            const string left = i >= 2 ? words[i-2] : "^";
            const string right = i+2 < words.size() ? words[i+2] : "$";
            add(shared, 6, 20, left);
            add(shared, 6, 21, left.substr(left.size()>4 ? left.size()-4 : 0));
            add(shared, 6, 22, right);
            add(shared, 6, 23, right.substr(0, 4));
        }
        neighbor(shared, Joint ? 4 : 3, i ? words[i-1] : "^");
        neighbor(shared, Joint ? 5 : 4, i+1 < words.size() ? words[i+1] : "$");
        vector<Scores> output(base.size());
        for (size_t j = 0; j < base.size(); ++j) {
            if (!Joint && !base[j]) continue;
            const auto pos = std::to_string(j), end = std::to_string(base.size()-1-j);
            Input x = shared;
            add(x, 0, 0, w+":"+pos);
            add(x, 0, 1, w.substr(0, 4)+":"+pos);
            add(x, 0, 2, w.substr(w.size()>4 ? w.size()-4 : 0)+":"+end);
            if constexpr (Joint) {
                // The exported model fixes a convention across the entire input.
                const string ch = w.substr(2*j, 2);
                add(x, 0, 3, w+":"+end);
                add(x, 3, 16, convention);
                add(x, 3, 17, convention+ch);
                add(x, 3, 18, convention+ch+end);
                add(x, 3, 19, convention+w.substr(0, 4)+pos);
            } else add(x, 0, 3, mask+":"+pos);
            const size_t p = 2+2*j;
            // Each Arabic letter occupies two UTF-8 bytes, each boundary marker one.
            const size_t left = p-(j ? 2 : 1);
            const size_t right = p+2+(j+1 < base.size() ? 2 : 1);
            const size_t start = j < 2 ? j : p-4;
            const size_t stop = right+(j+2 < base.size() ? 2 : 1);
            add(x, 1, 4, w.substr(2*j, 2));
            add(x, 1, 5, padded.substr(left, p+2-left));
            add(x, 1, 6, padded.substr(p, right-p));
            add(x, 1, 7, padded.substr(left, right-left));
            add(x, 2, 8, padded.substr(start, p+2-start));
            add(x, 2, 9, padded.substr(p, stop-p));
            add(x, 2, 10, pos);
            add(x, 2, 11, end);
            output[j] = predict(x);
        }
        return output;
    }
};

using MarkPatterns = LetterNetwork<false>;

// Two stacked bidirectional LSTMs over unpointed words. Padding is part of
// the trained backward context, including the end of the last short block.
class WordSequence {
    static constexpr size_t buckets = 32768, hidden = 80, state = 2*hidden, block = 64;
    using Vec = vector<float>;

    static Vec read(std::istream &in, size_t n) {
        Vec v(n);
        read_parameters(in, v);
        return v;
    }

    struct Layer {
        Vec wx, wh, bx, bh;

        void load(std::istream &in, size_t dim) {
            wx = read(in, 4*hidden*dim);
            wh = read(in, 4*hidden*hidden);
            bx = read(in, 4*hidden);
            bh = read(in, 4*hidden);
        }

        void run(const Vec &input, Vec &output, size_t dim, bool reverse) const {
            std::array<float, hidden> h{}, c{};
            std::array<float, 4*hidden> gates{};
            const auto sigmoid = [](float x) { return 1.f/(1.f+std::exp(-x)); };
            const size_t width = input.size()/dim;
            for (size_t t = 0; t < width; ++t) {
                const size_t i = reverse ? width-1-t : t;
                const auto x = input.begin()+i*dim;
                for (size_t g = 0; g < gates.size(); ++g)
                    gates[g] = std::inner_product(x, x+dim, wx.begin()+g*dim, bx[g]) +
                               std::inner_product(h.begin(), h.end(), wh.begin()+g*hidden, bh[g]);
                for (size_t j = 0; j < hidden; ++j) {
                    c[j] = sigmoid(gates[hidden+j])*c[j]+sigmoid(gates[j])*std::tanh(gates[2*hidden+j]);
                    h[j] = sigmoid(gates[3*hidden+j])*std::tanh(c[j]);
                }
                std::copy(h.begin(), h.end(), output.begin()+i*state+(reverse ? hidden : 0));
            }
        }
    };
    Vec lex, chars, context, bias, local, head, intercept;
    std::array<Layer, 4> layers;

    template<size_t D, size_t N>
    static void embed(float *x, const Vec &table, size_t start, size_t group,
                      const std::array<string, N> &keys) {
        for (size_t k = 0; k < N; ++k) {
            const auto h = fingerprint(start+k, keys[k]);
            const size_t offset = ((h ^ (h >> 32)) % buckets)*D;
            for (size_t j = 0; j < D; ++j) x[k/group*D+j] += table[offset+j];
        }
    }

    static void encode(float *x, const Vec &table, const string &word) {
        const auto suffix = [&](size_t n) { return word.substr(word.size()>n ? word.size()-n : 0); };
        const auto prefix = word.substr(0, 2);
        const auto stem = prefix == "و" || prefix == "ف" ? word.substr(2) : word;
        embed<32, 12>(x, table, 24, 3, {word, stem, word.substr(0, 8),
                      prefix, word.substr(0, 4), word.substr(0, 6), suffix(2), suffix(4), suffix(6),
                      std::to_string(word.size()/2), "t", "t"+word.substr(0, 4)});
    }

    vector<Scores> predict(const string &word, const float *h) const {
        std::array<float, 128> shared{}, activations{};
        for (size_t k = 0; k < shared.size(); ++k)
            shared[k] = std::inner_product(h, h+state, context.begin()+k*state, bias[k]);
        vector<Scores> output(word.size()/2);
        const auto padded = "^^"+word+"$$";
        for (size_t j = 0; j < output.size(); ++j) {
            const auto pos = std::to_string(j), end = std::to_string(output.size()-1-j);
            const size_t p = 2+2*j, left = p-(j ? 2 : 1), start = j < 2 ? j : p-4;
            const size_t right = p+2+(j+1 < output.size() ? 2 : 1);
            const size_t stop = right+(j+2 < output.size() ? 2 : 1);
            std::array<float, 72> x{};
            embed<24, 12>(x.data(), chars, 0, 4, {
                word+":"+pos, word.substr(0, 4)+":"+pos, word.substr(word.size()>4 ? word.size()-4 : 0)+":"+end,
                word+":"+end, word.substr(j*2, 2), padded.substr(left, p+2-left), padded.substr(p, right-p),
                padded.substr(left, right-left), padded.substr(start, p+2-start), padded.substr(p, stop-p), pos, end});
            for (size_t k = 0; k < activations.size(); ++k)
                activations[k] = std::max(0.f, shared[k]+std::inner_product(
                    x.begin(), x.end(), local.begin()+k*x.size(), 0.f));
            for (size_t k = 0; k < output[j].size(); ++k)
                output[j][k] = std::inner_product(activations.begin(), activations.end(),
                                                  head.begin()+k*activations.size(), intercept[k]);
        }
        return output;
    }

public:
    explicit operator bool() const { return !lex.empty(); }

    void load(std::istream &in) {
        lex = read(in, buckets*32);
        chars = read(in, buckets*24);
        for (size_t i = 0; i < layers.size(); ++i) layers[i].load(in, i < 2 ? 128 : state);
        context = read(in, 128*state);
        bias = read(in, 128);
        local = read(in, 128*72);
        head = read(in, 15*128);
        intercept = read(in, 15);
    }

    vector<vector<Scores>> evaluate(const vector<string> &words) const {
        vector<vector<Scores>> result(words.size());
        for (size_t begin = 0; begin < words.size(); begin += block) {
            const size_t n = std::min(block, words.size()-begin), width = (n+7)/8*8;
            Vec x(width*128), first(width*state), second(width*state);
            for (size_t i = 0; i < n; ++i) encode(x.data()+128*i, lex, words[begin+i]);
            for (size_t d = 0; d < 2; ++d) layers[d].run(x, first, 128, d);
            for (size_t d = 0; d < 2; ++d) layers[d+2].run(first, second, state, d);
            for (size_t i = 0; i < n; ++i)
                result[begin+i] = predict(words[begin+i], second.data()+i*state);
        }
        return result;
    }
};

struct JointLetters {
    WordSequence sequence;
    LetterNetwork<true> net, second;
    float placement = 0, choice = 0;

    void load(const char *file) {
        std::ifstream in(file, std::ios::binary);
        char magic[4];
        check(bool(in.read(magic, 4)), "missing joint header");
        const string kind(magic, 4);
        check(kind == "CJT1" || kind == "CJT2" || kind == "CJL1" ||
              kind == "CJS1" || kind == "CJS2", "invalid joint header");
        *this = JointLetters{};
        net.convention = kind == "CJL1" ? "p" : "t";
        vector<float> weights(2);
        read_parameters(in, weights);
        for (auto w : weights) check(w >= 0 && w <= 2, "invalid joint weight");
        placement = weights[0];
        choice = weights[1];
        if (kind == "CJS1" || kind == "CJS2") sequence.load(in);
        if (kind != "CJS1") net.load(in);
        if (kind == "CJT2" || kind == "CJS2") {
            second.convention = net.convention;
            second.load(in);
        }
        check(in.peek() == EOF, "trailing joint bytes");
    }

    static void average(vector<Scores> &scores, const vector<Scores> &other) {
        for (size_t j = 0; j < scores.size(); ++j)
            for (size_t k = 0; k < scores[j].size(); ++k)
                scores[j][k] = .5f*scores[j][k] + .5f*other[j][k];
    }

    vector<vector<Scores>> evaluate(const vector<string> &words) const {
        auto result = sequence ? sequence.evaluate(words) : vector<vector<Scores>>(words.size());
        if (net) {
            for (size_t i = 0; i < words.size(); ++i) {
                const Tags blank(words[i].size()/2);
                auto scores = net.evaluate(words, i, blank);
                if (second) average(scores, second.evaluate(words, i, blank));
                if (sequence) average(result[i], scores);
                else result[i] = std::move(scores);
            }
        }
        return result;
    }

    // Fuse the bare margin separately from relative scores among marks.
    // Retain the winning nonempty logit so choice alone cannot change placement.
    static void apply(Scores &s, const Scores &other, float placement, float choice) {
        const float peak = *std::max_element(s.begin()+1, s.end());
        const float aux = *std::max_element(other.begin()+1, other.end());
        if (placement) s[0] += placement*(other[0]-aux);
        if (choice) {
            for (size_t j = 1; j < s.size(); ++j) s[j] += choice*(other[j]-aux);
            const float top = *std::max_element(s.begin()+1, s.end());
            for (size_t j = 1; j < s.size(); ++j) s[j] = peak+(s[j]-top);
        }
        for (float v : s) check(std::isfinite(v), "invalid joint score");
    }
};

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
        char magic[4];
        check(bool(in.read(magic, 4)) && string(magic, 4) == "BCX1", "invalid context model");
        data.resize(parameters);
        read_parameters(in, data);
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

// Compare the strongest reading before and after the shared mark network.
// The fallback is the exact previous winner, including its lexical context.
struct EditGate {
    using Inputs = std::array<double, 12>;
    bool enabled = false;
    Inputs weights{};

    struct Option {
        double parent = 0, trial = 0;
        double frequency = 0, stem = 0;
    };

    size_t select(const vector<Candidate> &beam, const std::array<Option, width> &scores,
                  bool supported, std::ostream *trace) const {
        size_t parent = 0, trial = 0;
        for (size_t j = 1; j < beam.size(); ++j) {
            if (scores[j].parent > scores[parent].parent) parent = j;
            if (scores[j].trial > scores[trial].trial) trial = j;
        }
        Inputs x{};
        if (parent != trial) {
            double runner = scores[parent].trial;
            for (size_t j = 0; j < beam.size(); ++j)
                if (j != trial) runner = std::max(runner, scores[j].trial);
            const auto &a = beam[parent], &b = beam[trial];
            const auto &s = scores[parent], &t = scores[trial];
            x = {1., std::log1p(t.trial-runner), std::log1p(t.trial-s.trial),
                 std::log1p(s.parent-t.parent), std::tanh(a.internal-b.internal),
                 std::tanh(a.ending-b.ending), double(a.tags.back() != b.tags.back()),
                 double(!trial)-double(!parent), std::tanh((t.frequency-s.frequency)/4),
                 std::tanh((t.stem-s.stem)/4), double(supported), double(b.changes > 1)};
        }
        const double score = std::inner_product(weights.begin(), weights.end(), x.begin(), 0.);
        const auto chosen = score >= 0 ? trial : parent;
        if (trace) {
            *trace << parent << ' ' << trial << ' ' << chosen << ' ' << std::setprecision(17) << score;
            for (double v : x) *trace << ' ' << v;
            *trace << '\n';
        }
        return chosen;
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
    MarkPatterns patterns;
    EditGate gate;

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
        gate.enabled = string(magic, 4) == "CWG1";
        if (gate.enabled) {
            for (double &v : gate.weights) {
                const auto bits = get(in, 8);
                static_assert(sizeof(v) == sizeof(bits), "expected 64-bit double");
                std::memcpy(&v, &bits, sizeof(v));
                check(std::isfinite(v) && std::abs(v) <= 100, "invalid confidence parameter");
            }
            check(bool(in.read(magic, 4)) &&
                  (string(magic, 4) == "CWM1" || string(magic, 4) == "CWP1"), "missing mark scorer");
        }
        patterns.standalone = string(magic, 4) == "CWM1";
        if (patterns.standalone || string(magic, 4) == "CWP1") {
            for (double &v : patterns.strength) {
                const auto bits = get(in, 8);
                static_assert(sizeof(v) == sizeof(bits), "expected 64-bit double");
                std::memcpy(&v, &bits, sizeof(v));
                check(v >= 0 && v <= 4, "invalid pattern strength");
            }
            patterns.load(in);
            if (patterns.standalone) {
                check(!window && in.peek() == std::istream::traits_type::eof(), "invalid standalone pattern file");
                weights[0] = weights[1] = 1;
                return;
            }
            check(bool(in.read(magic, 4)), "missing pattern counts");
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
        if (patterns.standalone) return row;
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
                std::ostream *probe = nullptr, std::ostream *trace = nullptr) const {
        double best = 0;
        size_t winner = 0;
        std::array<EditGate::Option, width> options;
        const auto beam = propose(base, scores);
        Features anchor{};
        const auto h = context ? context.hidden(words, i) : Context::Vector{};
        const auto marks = patterns ? patterns.evaluate(words, i, base) : vector<Scores>{};
        double reference = 0;
        for (size_t k = 0; k < beam.size(); ++k) {
            const auto &item = beam[k];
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
            const double parent = value;
            if (patterns) {
                std::array<double, 2> delta{};
                for (size_t j = 0; j < base.size(); ++j) {
                    const bool second = patterns.standalone ? j+1 == base.size() : anchor[6] != 0;
                    delta[second] += double(marks[j][item.tags[j]])-marks[j][base[j]];
                }
                if (probe) *probe << ' ' << delta[0] << ' ' << delta[1];
                value += patterns.strength[0]*delta[0]+patterns.strength[1]*delta[1];
            }
            if (probe) *probe << '\n';
            if (gate.enabled || trace) options[k] = {parent, value, row[5], row[21]};
            if (value > best) {
                best = value;
                winner = k;
            }
        }
        if (probe) *probe << '\n';
        if (gate.enabled || trace) winner = gate.select(beam, options, anchor[6] != 0, trace);
        return beam[winner].tags;
    }
};
} // namespace word_beam
