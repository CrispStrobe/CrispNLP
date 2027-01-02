#include "news_pos.h"
#include "news_calibration.h"
#include "arabic.h"
#include "internal.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <sstream>

namespace crispnlp {
using namespace std;
namespace {
constexpr const char * header = "CrispNLP-news-pos-1 ar";
constexpr const char * split_header = "CrispNLP-news-pos-2 ar";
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
unsigned bucket(const string & key, unsigned limit = buckets) {
    uint32_t h = 2166136261u;
    for (unsigned char c : key) h = (h ^ c) * 16777619u;
    return h % limit;
}

struct Sample {
    vector<unsigned> keys;
    int original, gold;
    size_t article = 0;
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
        auto add = [&](const string & key) { sample.keys.push_back(bucket(key)); };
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

// Only process unpointed words consisting of two-byte Arabic letters. We
// never cut a combining sequence or invent an unwritten article.
constexpr unsigned split_buckets = 16384;
struct SplitWord {
    string text, pos, relation, left, right, entity;
    vector<int> native, gold; // POS at a component start, -1 inside a component
};

template <class Visit> void words(const Doc & doc, const vector<Component> & parts, const Gold * labels, Visit visit) {
    map<SpanKey, string> entities;
    for (const auto & e : doc.entities) entities[{ e.start, e.end }] = e.label;
    size_t cursor = 0, sentence = 0;
    for (size_t i = 0; i < doc.tokens.size(); ++i) {
        size_t first = cursor;
        while (cursor < parts.size() && parts[cursor].token == i) ++cursor;
        while (sentence < doc.sentences.size() && doc.sentences[sentence].end <= i) ++sentence;
        if (sentence >= doc.sentences.size() || first == cursor) continue;
        const auto & s = doc.sentences[sentence];
        const auto & t = doc.tokens[i];
        if (t.text.size() < 4 || t.text.size() > 64 || t.text.size() % 2) continue;
        const auto u = py_str::from_utf8(t.text);
        if (2 * u.size() != t.text.size() || !all_of(u.begin(), u.end(), [](char32_t c) {
                return (c >= 0x621 && c <= 0x63a) || (c >= 0x641 && c <= 0x64a);
            }))
            continue;
        SplitWord w;
        w.text = t.text;
        w.pos = t.pos;
        if (index_of(w.pos) == count_tags) continue;
        w.relation = t.dep;
        w.left = i > s.begin ? doc.tokens[i - 1].pos : "^";
        w.right = i + 1 < s.end ? doc.tokens[i + 1].pos : "$";
        auto e = entities.find({ t.start, t.end });
        w.entity = e == entities.end() ? "-" : e->second;
        w.native.assign(u.size(), -1);
        for (size_t j = first; j < cursor; ++j)
            w.native.at((parts[j].start_byte - t.start) / 2) = index_of(parts[j].upos);
        if (find(w.native.begin(), w.native.end(), count_tags) != w.native.end()) continue;
        if (labels) {
            w.gold.assign(u.size(), -1);
            size_t start = t.start;
            for (auto it = labels->lower_bound({ start, 0 }); it != labels->end() && start < t.end; ++it) {
                auto [a, b] = it->first;
                if (a != start || b > t.end) break;
                w.gold.at((a - t.start) / 2) = it->second;
                start = b;
            }
            if (start != t.end) continue;
        }
        visit(i, w, first, cursor);
    }
}

Sample gap_features(const SplitWord & w, size_t i) {
    const bool cut = w.native[i] >= 0;
    Sample sample{ {}, int(cut), w.gold.empty() ? -1 : int(w.gold[i] >= 0) };
    auto add = [&](const string & key) { sample.keys.push_back(bucket(key, split_buckets)); };
    string left = w.text.substr(0, 2 * i), right = w.text.substr(2 * i);
    string a = to_string(min<size_t>(i, 4)), b = to_string(min<size_t>(w.native.size() - i, 4));
    string base = cut ? "+" : "-";
    add("bias");
    add(base);
    add("at" + a + b);
    add("pos" + w.pos + a + b);
    add(base + ":" + w.pos);
    add("dep" + w.relation + a + b);
    add("ner" + w.entity + a + b);
    add("prev" + w.left + a);
    add("next" + w.right + b);
    add("lr" + left.substr(left.size() - 2) + right.substr(0, 2));
    if (left.size() <= 6) {
        add("pre" + left);
        add("pl" + left + w.pos);
        add("pld" + left + w.relation);
        add("plr" + left + right.substr(0, 4));
        add("plen" + left + b);
        add("pln" + left + base);
    }
    if (right.size() <= 6) {
        add("suf" + right);
        add("sr" + right + w.pos);
        add("srd" + right + w.relation);
        add("srl" + left.substr(left.size() - 2) + right);
        add("slen" + right + a);
        add("srn" + right + base);
    }
    return sample;
}

Sample piece_features(const SplitWord & w, size_t a, size_t b) {
    Sample sample{ {}, index_of(w.pos), w.gold.empty() ? -1 : w.gold[a] };
    auto add = [&](const string & key) { sample.keys.push_back(bucket(key, split_buckets)); };
    const string text = w.text.substr(2 * a, 2 * (b - a));
    string role = string(a ? "i" : "f") + (b == w.native.size() ? "l" : "m");
    add("bias");
    add("base" + w.pos);
    add("word" + text);
    add("role" + role);
    add("rw" + role + text);
    add("rp" + role + w.pos);
    add("rd" + role + w.relation);
    add("re" + role + w.entity);
    add("rpe" + role + w.pos + w.entity);
    add("size" + role + to_string(min<size_t>(b - a, 6)));
    add("before" + w.left + role);
    add("after" + w.right + role);
    add("p" + text.substr(0, 4));
    add("s" + text.substr(text.size() - min<size_t>(text.size(), 4)));
    return sample;
}

struct SplitData {
    vector<Sample> gaps, pieces;
    void append(const SplitWord & word) {
        size_t a = 0;
        for (size_t i = 1; i <= word.gold.size(); ++i) {
            if (i < word.gold.size()) {
                gaps.push_back(gap_features(word, i));
                if (word.gold[i] < 0) continue;
            }
            pieces.push_back(piece_features(word, a, i));
            a = i;
        }
    }
};

// One row per sentence. The final field lists disjoint labeled UTF-8 intervals.
vector<Sample> collect(Analyzer & analyzer, istream & input, map<string, size_t> & docs, const map<string, size_t> & excluded,
                       SplitData * split) {
    vector<Sample> samples;
    string line;
    while (getline(input, line)) {
        auto row = fields(line);
        if (row.size() != 3 || row[0].empty() || row[1].empty() || excluded.count(row[0]))
            throw invalid_argument("invalid or overlapping news POS document");
        const auto article = docs.emplace(row[0], docs.size()).first->second;
        istringstream labels(row[2]);
        Gold gold;
        size_t last = 0;
        while (labels >> ws && labels.peek() != istream::traits_type::eof()) {
            size_t a, b;
            string tag;
            if (!(labels >> a >> b >> tag) || a < last || a >= b || b > row[1].size() || index_of(tag) == count_tags ||
                (row[1][a] & 0xc0) == 0x80 || (b < row[1].size() && (row[1][b] & 0xc0) == 0x80))
                throw invalid_argument("invalid news POS interval");
            gold[{ a, b }] = index_of(tag);
            last = b;
        }
        if (gold.empty()) throw invalid_argument("empty news POS labels");
        auto doc = analyzer.process(row[1]);
        auto parts = doc.components();
        if (split)
            words(doc.native, parts, &gold,
                  [&](size_t, const SplitWord & word, size_t, size_t) { split->append(word); });
        features(doc.native, parts, [&](size_t i, Sample & sample) {
            auto it = gold.find({ parts[i].start_byte, parts[i].end_byte });
            if (it == gold.end()) return;
            sample.gold = it->second;
            sample.article = article;
            samples.push_back(move(sample));
        });
    }
    if (!input.eof() || samples.empty()) throw invalid_argument("no usable news POS examples");
    return samples;
}

template <int N, unsigned B> map<unsigned, array<int, N>> fit_scores(vector<Sample> & fit) {
    vector<array<double, N>> weights(B);
    mt19937 gen(1701);
    for (int epoch = 0; epoch < 8; ++epoch) {
        for (size_t i = fit.size(); i > 1; --i) swap(fit[i - 1], fit[gen() % i]);
        const double rate = 0.045 / (1 + 0.35 * epoch);
        for (const auto & e : fit) {
            array<double, N> scores{};
            for (auto k : e.keys)
                for (int j = 0; j < N; ++j) scores[j] += weights[k][j];
            const double peak = *max_element(scores.begin(), scores.end());
            double total = 0;
            for (auto & v : scores) total += (v = exp(v - peak));
            for (int j = 0; j < N; ++j) {
                double step = rate * ((e.gold == j) - scores[j] / total);
                for (auto k : e.keys) weights[k][j] += step;
            }
        }
    }
    map<unsigned, array<int, N>> quantized;
    for (unsigned k = 0; k < B; ++k)
        for (int j = 0; j < N; ++j) {
            int v = int(lround(weights[k][j] * scale));
            if (v) quantized[k][j] = v;
        }
    return quantized;
}

template <class Weights> pair<int, int> predict(const Weights & weights, const Sample & sample) {
    array<int, count_tags> scores{};
    for (auto k : sample.keys) {
        auto it = weights.find(k);
        if (it != weights.end())
            for (int j = 0; j < count_tags; ++j) scores[j] += it->second[j];
    }
    int best = int(max_element(scores.begin(), scores.end()) - scores.begin());
    return { best, scores[best] - scores[sample.original] };
}

using CutWeights = map<unsigned, int>;
int logit(const CutWeights & weights, const Sample & gap) {
    int score = 0;
    for (auto k : gap.keys) {
        auto it = weights.find(k);
        if (it != weights.end()) score += it->second;
    }
    return score;
}

int threshold(vector<pair<int, int>> & rows) {
    sort(rows.rbegin(), rows.rend());
    int fixes = 0, losses = 0, best = 0, selected = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        fixes += rows[i].second > 0;
        losses += rows[i].second < 0;
        if (i + 1 < rows.size() && rows[i + 1].first == rows[i].first) continue;
        if (fixes >= 3 && fixes >= 2 * losses && fixes - losses > best) {
            best = fixes - losses;
            selected = rows[i].first;
        }
    }
    return selected;
}

using Transition = pair<int, int>;
using Votes = map<Transition, vector<news_calibration::Vote>>;

Votes heldout_predictions(const vector<Sample> & samples, size_t documents) {
    vector<size_t> counts(documents);
    for (const auto & sample : samples) ++counts.at(sample.article);
    auto group = news_calibration::assign(counts);
    Votes votes;
    for (size_t fold = 0; fold < news_calibration::folds; ++fold) {
        vector<Sample> training;
        for (const auto & sample : samples)
            if (group[sample.article] != fold) training.push_back(sample);
        cerr << "news-fold " << fold << ' ' << training.size() << ' ' << samples.size() - training.size() << '\n';
        auto weights = fit_scores<count_tags, buckets>(training);
        for (const auto & sample : samples) {
            if (group[sample.article] != fold) continue;
            auto [tag, gap] = predict(weights, sample);
            if (gap > 0)
                votes[{sample.original, tag}].push_back(
                    {gap, int(tag == sample.gold) - int(sample.original == sample.gold), fold});
        }
    }
    return votes;
}

void fit_boundaries(SplitData & fit, const SplitData & dev, ostream & model) {
    if (fit.gaps.empty() || dev.gaps.empty()) throw invalid_argument("missing news boundary examples");
    CutWeights cuts;
    for (const auto & [k, v] : fit_scores<2, split_buckets>(fit.gaps))
        if (v[1] != v[0]) cuts[k] = v[1] - v[0];
    auto pieces = fit_scores<count_tags, split_buckets>(fit.pieces);
    if (cuts.empty() || pieces.empty()) throw invalid_argument("empty news boundary model");
    // Score adding a missing boundary and removing an extra one separately.
    // Zero disables this direction when there is insufficient evidence.
    array<vector<pair<int, int>>, 2> rows;
    for (const auto & gap : dev.gaps) {
        int score = logit(cuts, gap) * (gap.original ? -1 : 1);
        if (score > 0) rows[gap.original].push_back({ score, gap.gold != gap.original ? 1 : -1 });
    }
    int add = threshold(rows[0]), remove = threshold(rows[1]);
    cerr << "news-boundaries " << fit.gaps.size() << ' ' << fit.pieces.size() << ' ' << dev.gaps.size() << ' '
         << dev.pieces.size() << ' ' << add << ' ' << remove << '\n';
    model << "B " << add << ' ' << remove << '\n';
    for (auto [k, v] : cuts) model << "C " << k << ' ' << v << '\n';
    for (const auto & [k, row] : pieces) {
        model << "T " << k;
        for (int v : row) model << ' ' << v;
        model << '\n';
    }
}
} // namespace

void train_news_pos(const Options & opts, istream & training, istream & validation, ostream & model) {
    train_news_pos(opts, training, validation, model, false);
}

void train_news_pos(const Options & opts, istream & training, istream & validation, ostream & model, bool boundaries) {
    train_news_pos(opts, training, validation, model, boundaries, false);
}

void train_news_pos(const Options & opts, istream & training, istream & validation, ostream & model,
                    bool boundaries, bool crossfit) {
    if (opts.language != "ar") throw invalid_argument("news POS requires Arabic");
    Config cfg;
    cfg.runtime = opts;
    Analyzer analyzer(cfg);
    map<string, size_t> docs, reserved;
    SplitData train_split, dev_split;
    auto fit = collect(analyzer, training, docs, {}, boundaries ? &train_split : nullptr);
    auto dev = collect(analyzer, validation, reserved, docs, boundaries ? &dev_split : nullptr);
    cerr << "news-samples " << fit.size() << ' ' << dev.size() << ' ' << docs.size() << ' ' << reserved.size() << '\n';
    Votes votes;
    if (crossfit) votes = heldout_predictions(fit, docs.size());
    auto quantized = fit_scores<count_tags, buckets>(fit);
    // Calibrate the actual integer scores and keep equal margins together.
    map<Transition, vector<pair<int, int>>> changes;
    for (const auto & item : votes) changes.try_emplace(item.first);
    for (auto & e : dev) {
        auto [tag, gap] = predict(quantized, e);
        if (gap > 0) changes[{ e.original, tag }].push_back({ gap, int(tag == e.gold) - int(e.original == e.gold) });
    }
    model << (boundaries ? split_header : header) << '\n';
    for (auto & [key, rows] : changes) {
        int cutoff = threshold(rows);
        if (crossfit) {
            auto & evidence = votes[key];
            for (auto [gap, gain] : rows) evidence.push_back({gap, gain, news_calibration::folds});
            cutoff = news_calibration::extend(cutoff, evidence);
        }
        if (cutoff) model << "M " << tags[key.first] << ' ' << tags[key.second] << ' ' << cutoff << '\n';
    }
    for (const auto & [k, row] : quantized) {
        model << "W " << k;
        for (int v : row) model << ' ' << v;
        model << '\n';
    }
    if (boundaries) fit_boundaries(train_split, dev_split, model);
    model << "END\n";
}

void NewsPos::load(istream & input) {
    string line;
    if (!getline(input, line) || (line != header && line != split_header))
        throw invalid_argument("wrong news POS header");
    bool split = line == split_header, configured = false;
    NewsPos next;
    while (getline(input, line)) {
        if (line == "END") {
            if (input.peek() != istream::traits_type::eof() || input.bad() || next.weights.empty()) break;
            if (split && (!configured || next.cuts.empty() || next.pieces.empty())) break;
            *this = move(next);
            return;
        }
        istringstream row(line);
        char type;
        if (!(row >> type)) break;
        if (type == 'M') {
            string from, to;
            int gap;
            if (!(row >> from >> to >> gap) || gap <= 0 || !eligible(index_of(from)) || index_of(to) == count_tags ||
                from == to || !next.margins.emplace(make_pair(index_of(from), index_of(to)), gap).second)
                break;
        } else if (split && type == 'B') {
            if (configured || !(row >> next.add >> next.remove) || next.add < 0 || next.remove < 0) break;
            configured = true;
        } else if (split && type == 'C') {
            unsigned k;
            int value;
            if (!(row >> k >> value) || k >= split_buckets || value < -1000000 || value > 1000000 ||
                !next.cuts.emplace(k, value).second)
                break;
        } else if (type == 'W' || (split && type == 'T')) {
            unsigned k;
            Row scores;
            if (!(row >> k) || k >= (type == 'W' ? buckets : split_buckets)) break;
            for (auto & v : scores)
                if (!(row >> v) || v < -1000000 || v > 1000000) throw invalid_argument("invalid news POS score");
            auto & target = type == 'W' ? next.weights : next.pieces;
            if (!target.emplace(k, scores).second) break;
        } else
            break;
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

void NewsPos::segment(const Document & doc, vector<Component> & parts) const {
    if (cuts.empty()) throw invalid_argument("news model lacks boundary weights");
    if (!add && !remove) return;
    // Keep every unchanged interval's final tag. Only newly exposed intervals
    // use the piece classifier, whose inputs never contain reference labels.
    vector<Component> result;
    result.reserve(parts.size());
    size_t cursor = 0;
    words(doc.native, parts, nullptr, [&](size_t i, const SplitWord & w, size_t first, size_t stop) {
        vector<size_t> ends;
        bool changed = false;
        for (size_t j = 1; j < w.native.size(); ++j) {
            auto gap = gap_features(w, j);
            int score = logit(cuts, gap);
            bool cut = gap.original ? !(remove && -score >= remove) : add && score >= add;
            if (cut) ends.push_back(j);
            changed |= cut != bool(gap.original);
        }
        if (!changed) return;
        result.insert(result.end(), parts.begin() + cursor, parts.begin() + first);
        cursor = stop;
        ends.push_back(w.native.size());
        const auto start = doc.native.tokens[i].start;
        size_t a = 0;
        for (size_t b : ends) {
            size_t x = start + 2 * a, y = start + 2 * b;
            while (first < stop && parts[first].start_byte < x) ++first;
            if (first < stop && parts[first].start_byte == x && parts[first].end_byte == y)
                result.push_back(parts[first]);
            else {
                int tag = predict(pieces, piece_features(w, a, b)).first;
                result.push_back({ i, x, y, w.text.substr(2 * a, y - x), tags[tag] });
            }
            a = b;
        }
    });
    if (cursor) {
        result.insert(result.end(), parts.begin() + cursor, parts.end());
        parts.swap(result);
    }
}
} // namespace crispnlp
