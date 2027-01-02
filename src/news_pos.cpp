#include "news_pos.h"
#include "arabic.h"
#include "internal.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <sstream>

namespace crispnlp {
using namespace std;
namespace {
constexpr const char * header = "CrispNLP-news-pos-1 ar";
constexpr const char * tags[] = {"ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
                                 "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"};
constexpr int count_tags = 17;
static_assert(size(tags) == count_tags);
constexpr unsigned buckets = 65536;
constexpr int scale = 10000;
int index_of(const string & s) {
    return int(find(begin(tags), end(tags), s) - begin(tags));
}
bool eligible(int tag) {
    return tag < count_tags && tag >= 0 && tag != index_of("PUNCT") && tag != index_of("SYM") &&
           tag != index_of("PROPN");
}
struct Sample {
    vector<unsigned> keys;
    int original, gold;
};
using SpanKey = pair<size_t, size_t>;
using Gold = map<SpanKey, int>;

template<class Visit>
void features(const Doc & doc, const vector<Component> & parts, Visit visit) {
    map<SpanKey, string> mentions;
    for (const auto & e : doc.entities) mentions[{e.start, e.end}] = e.label;
    vector<string> forms, entities;
    for (const auto & p : parts) {
        const auto & t = doc.tokens.at(p.token);
        forms.push_back(arabic_unpointed(p.text));
        auto it = mentions.find({t.start, t.end});
        entities.push_back(it == mentions.end() ? "-" : it->second);
    }
    size_t sentence = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        const auto & p = parts[i];
        const int base = index_of(p.upos);
        if (!eligible(base)) continue;
        while (sentence < doc.sentences.size() && doc.sentences[sentence].end <= p.token) ++sentence;
        if (sentence == doc.sentences.size() || p.token < doc.sentences[sentence].begin) continue;
        const auto & s = doc.sentences[sentence];
        const auto & t = doc.tokens[p.token];
        const bool left = i && parts[i-1].token >= s.begin;
        const bool right = i+1 < parts.size() && parts[i+1].token < s.end;
        const string l = left ? parts[i-1].upos : "^", r = right ? parts[i+1].upos : "$";
        const string & word = forms[i];
        const string & pos = p.upos;
        Sample sample{{}, base, -1};
        auto add = [&](const string & key) {
            uint32_t h = 2166136261u;
            for (unsigned char c : key) h = (h ^ c) * 16777619u;
            sample.keys.push_back(h % buckets);
        };
        add("b");
        add("p"+pos);
        add("w"+word);
        add("pw"+pos+":"+word);
        add("d"+t.dep);
        add("pd"+pos+":"+t.dep);
        add("e"+entities[i]);
        add("pe"+pos+":"+entities[i]);
        add("l"+l+":"+pos);
        add("r"+pos+":"+r);
        add("lr"+l+":"+pos+":"+r);
        add("lp"+l+":"+word);
        add("rp"+word+":"+r);
        add("parent"+pos+":"+t.pos);
        add("part"+pos+":"+to_string(p.start_byte != t.start)+to_string(p.end_byte != t.end));
        if (left) {
            add("lw"+forms[i-1]+":"+pos);
            add("le"+entities[i-1]+":"+pos);
        }
        if (right) {
            add("rw"+pos+":"+forms[i+1]);
            add("re"+pos+":"+entities[i+1]);
        }
        const auto u = py_str::from_utf8(word);
        add("length"+pos+":"+to_string(min<size_t>(9, u.size())));
        for (size_t n = 1; n <= 3 && n < u.size(); ++n) {
            add("prefix"+pos+":"+py_str::to_utf8(u.substr(0,n)));
            add("suffix"+pos+":"+py_str::to_utf8(u.substr(u.size()-n)));
        }
        visit(i, sample);
    }
}

// One row per sentence. The final field lists disjoint labeled UTF-8 intervals.
vector<Sample> collect(Analyzer & analyzer, istream & input, set<string> & docs, const set<string> & excluded) {
    vector<Sample> samples;
    string line;
    while (getline(input, line)) {
        auto row = fields(line);
        if (row.size() != 3 || row[0].empty() || row[1].empty() || excluded.count(row[0]))
            throw invalid_argument("invalid or overlapping news POS document");
        docs.insert(row[0]);
        istringstream labels(row[2]);
        Gold gold;
        size_t last = 0;
        while (labels >> ws && labels.peek() != istream::traits_type::eof()) {
            size_t a, b;
            string tag;
            if (!(labels >> a >> b >> tag) || a < last || a >= b || b > row[1].size() || index_of(tag) == count_tags ||
                (row[1][a] & 0xc0) == 0x80 || (b < row[1].size() && (row[1][b] & 0xc0) == 0x80))
                throw invalid_argument("invalid news POS interval");
            gold[{a,b}] = index_of(tag);
            last = b;
        }
        if (gold.empty()) throw invalid_argument("empty news POS labels");
        auto doc = analyzer.process(row[1]);
        auto parts = doc.components();
        features(doc.native, parts, [&](size_t i, Sample & sample) {
            auto it = gold.find({parts[i].start_byte, parts[i].end_byte});
            if (it == gold.end()) return;
            sample.gold = it->second;
            samples.push_back(move(sample));
        });
    }
    if (!input.eof() || samples.empty()) throw invalid_argument("no usable news POS examples");
    return samples;
}

template<class Weights>
pair<int,int> predict(const Weights & weights, const Sample & sample) {
    array<int,count_tags> scores{};
    for (auto k : sample.keys) {
        auto it = weights.find(k);
        if (it != weights.end())
            for (int j = 0; j < count_tags; ++j) scores[j] += it->second[j];
    }
    int best = int(max_element(scores.begin(), scores.end()) - scores.begin());
    return {best, scores[best] - scores[sample.original]};
}
} // namespace

void train_news_pos(const Options & opts, istream & training, istream & validation, ostream & model) {
    if (opts.language != "ar") throw invalid_argument("news POS requires Arabic");
    Config cfg;
    cfg.runtime = opts;
    Analyzer analyzer(cfg);
    set<string> docs, reserved;
    auto fit = collect(analyzer, training, docs, {});
    auto dev = collect(analyzer, validation, reserved, docs);
    cerr << "news-samples " << fit.size() << ' ' << dev.size() << ' ' << docs.size() << ' ' << reserved.size() << '\n';
    vector<array<double,count_tags>> weights(buckets);
    mt19937 gen(1701);
    for (int epoch = 0; epoch < 8; ++epoch) {
        for (size_t i = fit.size(); i > 1; --i) swap(fit[i-1], fit[gen()%i]);
        const double rate = 0.045/(1+0.35*epoch);
        for (const auto & e : fit) {
            array<double,count_tags> scores{};
            for (auto k : e.keys)
                for (int j = 0; j < count_tags; ++j) scores[j] += weights[k][j];
            const double peak = *max_element(scores.begin(), scores.end());
            double total = 0;
            for (auto & v : scores) total += (v = exp(v-peak));
            for (int j = 0; j < count_tags; ++j) {
                double step = rate*((e.gold == j)-scores[j]/total);
                for (auto k : e.keys) weights[k][j] += step;
            }
        }
    }
    map<unsigned, array<int,count_tags>> quantized;
    for (unsigned k = 0; k < buckets; ++k)
        for (int j = 0; j < count_tags; ++j) {
            int v = int(lround(weights[k][j]*scale));
            if (v) quantized[k][j] = v;
        }
    // Calibrate the actual integer scores and keep equal margins together.
    map<pair<int,int>, vector<pair<int,int>>> changes;
    for (auto & e : dev) {
        auto [tag, gap] = predict(quantized, e);
        if (gap > 0) changes[{e.original, tag}].push_back({gap, int(tag == e.gold)-int(e.original == e.gold)});
    }
    model << header << '\n';
    for (auto & [key, rows] : changes) {
        sort(rows.rbegin(), rows.rend());
        int fixes = 0, losses = 0, best = 0, threshold = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            fixes += rows[i].second > 0;
            losses += rows[i].second < 0;
            if (i+1 < rows.size() && rows[i+1].first == rows[i].first) continue;
            if (fixes >= 3 && fixes >= 2*losses && fixes-losses > best) {
                best = fixes-losses;
                threshold = rows[i].first;
            }
        }
        if (best) model << "M " << tags[key.first] << ' ' << tags[key.second] << ' ' << threshold << '\n';
    }
    for (const auto & [k, row] : quantized) {
        model << "W " << k;
        for (int v : row) model << ' ' << v;
        model << '\n';
    }
    model << "END\n";
}

void NewsPos::load(istream & input) {
    string line;
    if (!getline(input, line) || line != header) throw invalid_argument("wrong news POS header");
    NewsPos next;
    while (getline(input, line)) {
        if (line == "END") {
            if (input.peek() != istream::traits_type::eof() || input.bad() || next.weights.empty()) break;
            *this = move(next);
            return;
        }
        istringstream row(line);
        char type;
        if (!(row >> type)) break;
        if (type == 'M') {
            string from, to;
            int gap;
            if (!(row >> from >> to >> gap) || gap <= 0 || !eligible(index_of(from)) ||
                index_of(to) == count_tags || from == to ||
                !next.margins.emplace(make_pair(index_of(from), index_of(to)), gap).second) break;
        } else if (type == 'W') {
            unsigned k;
            Row scores;
            if (!(row >> k) || k >= buckets) break;
            for (auto & v : scores)
                if (!(row >> v) || v < -1000000 || v > 1000000) throw invalid_argument("invalid news POS score");
            if (!next.weights.emplace(k, scores).second) break;
        } else break;
        if (row >> line) break;
    }
    throw invalid_argument("invalid or incomplete news POS model");
}

void NewsPos::apply(const Document & doc, vector<Component> & parts) const {
    // Match back to the native intervals. Never undo another mode's decision.
    auto native = doc.components();
    size_t j = 0;
    features(doc.native, native, [&](size_t i, const Sample & sample) {
        const auto & p = native[i];
        while (j < parts.size() && parts[j].start_byte < p.start_byte) ++j;
        if (j == parts.size() || parts[j].start_byte != p.start_byte ||
            parts[j].end_byte != p.end_byte || parts[j].upos != p.upos) return;
        auto [tag, gap] = predict(weights, sample);
        auto it = margins.find({sample.original,tag});
        if (it != margins.end() && gap >= it->second) parts[j].upos = tags[tag];
    });
}
} // namespace crispnlp
