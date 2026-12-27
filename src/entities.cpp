#include "entities.h"
#include "internal.h"
#include "core/json_value.h"
#include "core/env_gate.h"
#include "core/py_str.h"
#include <algorithm>
#include <charconv>
#include <iostream>
#include <limits>
#include <set>
#include <tuple>

namespace crispnlp {
using namespace std;
namespace {
using Scores = EntityModel::Scores;
using Weights = EntityModel::Weights;
using Features = vector<vector<string>>;
using Path = vector<int>;
using Mention = tuple<size_t, size_t, string>; // UTF-8 bytes
const string types[] = { "PER", "LOC", "ORG" };
constexpr int tags = 7; // O, B-PER, I-PER, B-LOC, I-LOC, B-ORG, I-ORG
const string transitions[] = { "@0", "@1", "@2", "@3", "@4", "@5", "@6", "@start" };
string header(const string & lang) {
    return "CrispNLP-ner-1\t" + lang;
}

Features features(const vector<string> & forms, Sentence s) {
    Features result;
    for (size_t i = s.begin; i < s.end; ++i) {
        const auto & w = forms[i];
        vector<string> f = { "bias", "w=" + w, i == s.begin ? "begin" : "p=" + forms[i - 1],
                             i + 1 == s.end ? "end" : "n=" + forms[i + 1] };
        auto u = py_str::from_utf8(w);
        for (size_t n = 1; n <= 4 && n < u.size(); ++n) {
            f.push_back("a=" + py_str::to_utf8(u.substr(0, n)));
            f.push_back("z=" + py_str::to_utf8(u.substr(u.size() - n)));
        }
        result.push_back(std::move(f));
    }
    return result;
}

Path decode(const Weights & weights, const Features & x) {
    if (x.empty()) return {};
    auto row = [&](const string & name) -> const Scores & {
        static const Scores zeros{};
        auto p = weights.find(name);
        return p == weights.end() ? zeros : p->second;
    };
    array<Scores, tags + 1> trans;
    for (int t = 0; t <= tags; ++t) trans[t] = row(transitions[t]);
    vector<array<int, tags>> back(x.size());
    Scores previous{};
    constexpr int64_t unreachable = numeric_limits<int64_t>::min();
    for (size_t i = 0; i < x.size(); ++i) {
        Scores emission{}, next;
        next.fill(unreachable);
        for (auto & name : x[i]) {
            auto & w = row(name);
            for (int t = 0; t < tags; ++t) emission[t] += w[t];
        }
        for (int p = i ? 0 : tags; p < (i ? tags : tags + 1); ++p) {
            if (i && previous[p] == unreachable) continue;
            for (int t = 0; t < tags; ++t) {
                // An inside tag must continue a preceding entity of its type.
                if (t && t % 2 == 0 && p != t - 1 && p != t) continue;
                auto score = (i ? previous[p] : 0) + trans[p][t] + emission[t];
                if (score > next[t]) {
                    next[t] = score;
                    back[i][t] = p;
                }
            }
        }
        previous = next;
    }
    int t = int(max_element(previous.begin(), previous.end()) - previous.begin());
    Path path(x.size());
    for (size_t i = x.size(); i > 0; --i) {
        path[i - 1] = t;
        t = back[i - 1][t];
    }
    return path;
}

struct Example {
    string text;
    vector<Mention> gold;
};

Example parse_row(const string & line) {
    using core_json_value::value;
    auto row = core_json_value::parse(line);
    auto text = row.get("text"), labels = row.get("label");
    if (!text || text->kind != value::string_t || !labels || labels->kind != value::array_t)
        throw invalid_argument("expected text and label array");
    Example ex{ text->s, {} };
    // Source annotations count Unicode scalar values. The native document
    // uses bytes. Validate UTF-8 before building the offset table.
    py_str::from_utf8(ex.text);
    vector<size_t> offsets;
    for (size_t i = 0; i < ex.text.size(); ++i)
        if ((static_cast<unsigned char>(ex.text[i]) & 0xc0) != 0x80) offsets.push_back(i);
    offsets.push_back(ex.text.size());
    for (auto & v : labels->a) {
        const auto & a = v.a;
        if (a.size() != 3 || a[0].kind != value::int_t || a[1].kind != value::int_t || a[2].kind != value::string_t ||
            a[0].i < 0 || a[1].i <= a[0].i || size_t(a[1].i) >= offsets.size())
            throw invalid_argument("bad entity offsets or type");
        string type = a[2].s == "GPE" ? "LOC" : a[2].s;
        if (find(begin(types), end(types), type) != end(types))
            ex.gold.emplace_back(size_t(a[0].i), size_t(a[1].i), type);
    }
    // Project nested spans to a single layer. Prefer longest, then leftmost.
    sort(ex.gold.begin(), ex.gold.end(), [](auto & a, auto & b) {
        auto n = get<1>(a) - get<0>(a), m = get<1>(b) - get<0>(b);
        return n == m ? a < b : n > m;
    });
    map<size_t, Mention> flat;
    for (auto & [a, b, t] : ex.gold) {
        auto after = flat.lower_bound(offsets[a]);
        if (after != flat.end() && after->first < offsets[b]) continue;
        if (after != flat.begin() && get<1>(prev(after)->second) > offsets[a]) continue;
        flat.emplace(offsets[a], Mention{ offsets[a], offsets[b], t });
    }
    ex.gold.clear();
    for (auto & p : flat) ex.gold.push_back(p.second);
    return ex;
}

struct Sample {
    Features x;
    Path y;
};
bool project(const Example & ex, const string & lang, vector<Sample> & samples) {
    auto doc = tokenize(ex.text, lang);
    vector<string> forms;
    for (auto & t : doc.tokens) forms.push_back(key(t.text, lang));
    Path labels(forms.size());
    size_t i = 0;
    for (auto & [a, b, t] : ex.gold) {
        while (i < forms.size() && doc.tokens[i].start < a) ++i;
        if (i == forms.size() || doc.tokens[i].start != a) return false;
        int first = 1 + 2 * int(find(begin(types), end(types), t) - begin(types));
        labels[i] = first;
        while (doc.tokens[i].end < b) {
            if (++i == forms.size()) return false;
            labels[i] = first + 1;
        }
        if (doc.tokens[i].end != b) return false;
    }
    for (auto s : doc.sentences)
        if (labels[s.begin] && labels[s.begin] % 2 == 0) return false;
    for (auto s : doc.sentences)
        samples.push_back({ features(forms, s), Path(labels.begin() + s.begin, labels.begin() + s.end) });
    return !doc.tokens.empty();
}

// Accumulate each feature's weight over all training steps without visiting
// unchanged rows at every sentence. The common divisor cancels in Viterbi.
struct Trainer {
    Weights weights, total;
    unordered_map<string, int64_t> last;
    int64_t step = 0;
    void flush(const string & name) {
        auto &w = weights[name], &sum = total[name];
        auto & timestamp = last[name];
        for (int i = 0; i < tags; ++i) sum[i] += (step - timestamp) * w[i];
        timestamp = step;
    }
    void update(const Sample & sample) {
        auto guess = decode(weights, sample.x);
        int p = tags, q = tags;
        for (size_t i = 0; i < guess.size(); ++i) {
            int g = sample.y[i], t = guess[i];
            if (t != g) {
                for (auto & name : sample.x[i]) {
                    flush(name);
                    ++weights[name][g];
                    --weights[name][t];
                }
            }
            if (t != g || p != q) {
                flush(transitions[p]);
                flush(transitions[q]);
                ++weights[transitions[p]][g];
                --weights[transitions[q]][t];
            }
            p = g;
            q = t;
        }
        ++step;
    }
};

struct Score {
    size_t predicted = 0, correct = 0;
    void add(const Example & ex, const set<Mention> & mentions) {
        predicted += mentions.size();
        for (auto & m : ex.gold) correct += mentions.count(m);
    }
    void write(ostream & out, const string & name, size_t n, size_t gold) const {
        out << name << '\t' << n << '\t' << gold << '\t' << predicted << '\t' << correct << '\t'
            << (predicted ? double(correct) / predicted : 0) << '\t' << double(correct) / gold << '\t'
            << 2.0 * correct / (predicted + gold) << '\n';
    }
};
} // namespace
void EntityModel::load(istream & in, const string & lang) {
    string line;
    if (!getline(in, line) || line != header(lang)) throw invalid_argument("wrong entity language or format");
    Weights parsed;
    while (getline(in, line)) {
        auto f = fields(line);
        if (f.size() != tags + 1 || f.front().empty()) throw invalid_argument("bad entity model row");
        Scores row{};
        for (int i = 0; i < tags; ++i) {
            const auto & s = f[i + 1];
            auto r = from_chars(s.data(), s.data() + s.size(), row[i]);
            if (r.ec != errc{} || r.ptr != s.data() + s.size() || row[i] < -1000000000000LL || row[i] > 1000000000000LL)
                throw invalid_argument("invalid entity score");
        }
        if (!parsed.emplace(f[0], row).second) throw invalid_argument("duplicate feature");
    }
    if (!in.eof() || parsed.empty()) throw invalid_argument("empty or incomplete entity model");
    weights.swap(parsed);
}

vector<Span> EntityModel::predict(const vector<string> & forms, Sentence s) const {
    vector<Span> spans;
    auto y = decode(weights, features(forms, s));
    for (size_t i = 0; i < y.size(); ++i) {
        if (y[i] % 2)
            spans.push_back({ s.begin + i, s.begin + i + 1, types[y[i] / 2] });
        else if (y[i])
            ++spans.back().end;
    }
    return spans;
}

void train_entities(const string & lang, istream & input, ostream & model) {
    vector<Sample> samples;
    size_t rows = 0, excluded = 0;
    string line;
    while (getline(input, line)) {
        if (line.empty()) continue;
        ++rows;
        if (!project(parse_row(line), lang, samples)) ++excluded;
    }
    if (!input.eof() || samples.empty()) throw invalid_argument("no aligned entity training data");
    Trainer trainer;
    for (int epoch = 0; epoch < 5; ++epoch)
        for (auto & s : samples) trainer.update(s);
    if (trainer.weights.empty()) throw invalid_argument("no supported entity spans for training");
    vector<string> names;
    for (auto & w : trainer.weights) names.push_back(w.first);
    sort(names.begin(), names.end());
    model << header(lang) << '\n';
    for (auto & name : names) {
        trainer.flush(name);
        model << name;
        for (auto score : trainer.total.at(name)) model << '\t' << score;
        model << '\n';
    }
    if (!model) throw runtime_error("entity model write failed");
    cerr << lang << " entity documents=" << rows << " excluded=" << excluded << " sentences=" << samples.size() << '\n';
}

void evaluate_entities(const Config & cfg, istream & input, ostream & report) {
    if (core_env::explicitly_off("CRISPNLP_EXTENSIONS") || cfg.entity_model.empty() || !cfg.entities.empty())
        throw invalid_argument("supply an entity model without phrase overrides");
    Analyzer analyzer(cfg);
    Score base, learned;
    string line;
    size_t count = 0, gold = 0;
    while (getline(input, line)) {
        if (line.empty()) continue;
        auto ex = parse_row(line);
        auto d = analyzer.process(ex.text);
        set<Mention> native, predicted;
        for (auto & e : d.native.entities) native.emplace(e.start, e.end, e.label);
        for (auto & e : d.entities)
            predicted.emplace(d.native.tokens[e.begin].start, d.native.tokens[e.end - 1].end, e.label);
        base.add(ex, native);
        learned.add(ex, predicted);
        gold += ex.gold.size();
        ++count;
    }
    if (!input.eof() || !gold) throw invalid_argument("no supported entity validation spans");
    report << "model\tdocuments\tgold\tpredicted\tcorrect\tprecision\trecall\tf1\n";
    base.write(report, "native", count, gold);
    learned.write(report, "sequence", count, gold);
}
} // namespace crispnlp
