#include "name_net.h"
#include "internal.h"
#include "arabic.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>

namespace crispnlp {
using namespace std;
namespace {
const string header = "CrispNLP-name-net-1 ar";
using Support = map<string, array<int, 2>>;
struct Row {
    string doc, text;
    map<pair<size_t, size_t>, int> gold;
};

string spelling(const string & s) {
    auto u = py_str::from_utf8(arabic_unpointed(s));
    if (u.size() < 2 || u.size() > 32) return {};
    for (auto & c : u) {
        if (c == 0x671) c = 0x627;
        if (!((c >= 0x621 && c <= 0x63a) || (c >= 0x641 && c <= 0x64a))) return {};
    }
    return py_str::to_utf8(u);
}

vector<Row> read_rows(istream & in, map<string, Support> & docs) {
    vector<Row> rows;
    string line;
    while (getline(in, line)) {
        auto f = fields(line);
        if (f.size() != 4 || f[0].empty() || (f[1] != "0" && f[1] != "1") || f[2].empty())
            throw invalid_argument("expected document, sample flag, labels and Arabic text");
        Row row{f[0], f[3], {}};
        auto & support = docs[row.doc];
        size_t start = 0;
        for (char tag : f[2]) {
            auto stop = row.text.find(' ', start);
            if (stop == string::npos) stop = row.text.size();
            if (stop <= start || (tag != '?' && tag != '0' && tag != '1'))
                throw invalid_argument("invalid name label alignment");
            if (tag != '?') {
                auto word = spelling(row.text.substr(start, stop-start));
                if (!word.empty()) support[word][tag-'0'] = 1;
                row.gold[{start, stop}] = tag-'0';
            }
            start = stop+1;
        }
        if (start != row.text.size()+1) throw invalid_argument("name labels do not cover text");
        if (f[1] == "1") rows.push_back(move(row));
    }
    if (!in.eof() || rows.empty()) throw invalid_argument("missing name training samples");
    return rows;
}

using Entities = map<pair<size_t, size_t>, string>;
Entities entity_index(const Doc & doc) {
    Entities result;
    for (const auto & e : doc.entities) result[{e.start, e.end}] = e.label;
    return result;
}
} // namespace

vector<NameNet::Sample> NameNet::extract(const Doc & doc, const Sentence & s, const Entities & mentions,
                                          const Support * own, bool unknown_only) const {
    vector<Sample> result(s.end-s.begin);
    auto entity = [&](const Token & token) {
        auto it = mentions.find({token.start, token.end});
        return it == mentions.end() ? string() : it->second;
    };
    for (size_t i = s.begin; i < s.end; ++i) {
        const auto & t = doc.tokens[i];
        if (t.pos != "X" && (unknown_only || (t.pos != "NOUN" && t.pos != "ADJ"))) continue;
        auto form = spelling(t.text);
        if (form.empty()) continue;
        auto & row = result[i-s.begin];
        auto label = entity(t);
        row.kind = t.pos != "X";
        row.covered = !row.kind && (label == "PER" || label == "LOC");
        auto add = [&](const string & key) {
            uint64_t hash = 14695981039346656037ull;
            for (unsigned char c : key) hash = (hash ^ c) * 1099511628211ull;
            row.keys.push_back(hash % buckets);
        };
        Counts n{};
        const auto & index = for_kind(row.kind).lexicon;
        auto it = index.find(form);
        if (it != index.end()) n = it->second;
        if (own) {
            auto here = own->find(form);
            if (here != own->end())
                for (int k = 0; k < 2; ++k) n[k] -= here->second[k];
        }
        auto bucket = [](int v) { return to_string(v < 3 ? v : v < 6 ? 3 : v < 15 ? 6 : 15); };
        auto u = py_str::from_utf8(form);
        add("bias");
        add("p"+t.pos);
        add("d"+t.dep);
        add("e"+label);
        add("pe"+t.pos+":"+label);
        add("freq+"+bucket(n[1]));
        add("freq-"+bucket(n[0]));
        add("freq"+bucket(n[1])+":"+bucket(n[0]));
        add("len"+bucket(int(u.size())));
        add("prefix"+py_str::to_utf8(u.substr(0,2)));
        add("end"+py_str::to_utf8(u.substr(u.size()-2)));
        add("article"+to_string(form.rfind("ال",0)==0));
        add("split"+to_string(t.segments.size()));
        if (t.head >= int(s.begin) && t.head < int(s.end)) add("head"+doc.tokens[t.head].pos);
        auto neighbor = [&](const string & side, const Token & x) {
            add(side+"tag"+x.pos);
            add(side+"word"+spelling(x.text));
            add(side+"entity"+entity(x));
        };
        if (i > s.begin) neighbor("l", doc.tokens[i-1]);
        if (i+1 < s.end) neighbor("r", doc.tokens[i+1]);
    }
    return result;
}

float NameNet::forward(const Features & keys, Hidden & h) const {
    h.fill(0);
    for (auto k : keys)
        for (size_t j = 0; j < width; ++j) h[j] += weights[k][j];
    float logit = 0;
    for (size_t j = 0; j < width; ++j) {
        h[j] = tanh(h[j]);
        logit += h[j] * head[j];
    }
    return 1.f/(1.f+exp(-logit));
}

vector<bool> NameNet::predict(const Doc & doc) const {
    vector<bool> names(doc.tokens.size());
    Hidden hidden;
    const auto mentions = entity_index(doc);
    for (auto sentence : doc.sentences) {
        size_t i = sentence.begin;
        for (auto & sample : extract(doc, sentence, mentions)) {
            if (!sample.keys.empty() && !sample.covered) {
                const auto & net = for_kind(sample.kind);
                names[i] = net.forward(sample.keys, hidden) >= net.cutoff[sample.kind];
            }
            ++i;
        }
    }
    if (additional_unknown) {
        // Extract the second model's own lexical counts. It may add only X
        // decisions, even if its noun threshold would admit other readings.
        for (auto sentence : doc.sentences) {
            auto samples = additional_unknown->extract(doc, sentence, mentions, nullptr, true);
            for (size_t i = sentence.begin; i < sentence.end; ++i) {
                const auto & sample = samples[i-sentence.begin];
                if (names[i] || sample.keys.empty() || sample.kind != 0 || sample.covered) continue;
                names[i] = additional_unknown->forward(sample.keys, hidden) >= additional_unknown->cutoff[0];
            }
        }
    }
    return names;
}

void NameNet::fit(Pipeline & pipeline, istream & training, istream & validation, ostream & out, bool projectable) {
    unknown.reset();
    additional_unknown.reset();
    map<string, Support> docs, reserved;
    auto train = read_rows(training, docs);
    auto dev = read_rows(validation, reserved);
    for (const auto & [id, words] : docs) {
        if (reserved.count(id)) throw invalid_argument("name training and validation share a document");
        for (const auto & [word, labels] : words)
            for (int k = 0; k < 2; ++k) lexicon[word][k] += labels[k];
    }
    auto examples = [&](const vector<Row> & rows, bool fit) {
        vector<Sample> data;
        for (const auto & row : rows) {
            auto doc = pipeline.process(row.text);
            const auto mentions = entity_index(doc);
            for (auto sentence : doc.sentences) {
                size_t i = sentence.begin;
                for (auto & sample : extract(doc, sentence, mentions, fit ? &docs.at(row.doc) : nullptr)) {
                    const auto & token = doc.tokens[i++];
                    auto found = row.gold.find({token.start,token.end});
                    if (sample.keys.empty() || found == row.gold.end()) continue;
                    // Keep the full fitting sample. Calibrate only proposals that
                    // survive the same written-token gate as the decoder.
                    if (!fit && projectable && !projectable_name(token)) continue;
                    sample.label = found->second;
                    data.push_back(move(sample));
                }
            }
        }
        if (data.empty()) throw invalid_argument("no aligned name examples");
        return data;
    };
    auto data = examples(train, true);
    auto held = examples(dev, false);
    cerr << "name-samples " << data.size() << ' ' << held.size() << ' ' << lexicon.size() << '\n';
    mt19937 gen(781);
    auto init = [&]() { return (float(gen()%20001)-10000.f)*0.000002f; };
    for (auto & w : weights) generate(w.begin(), w.end(), init);
    generate(head.begin(), head.end(), init);
    Hidden hidden;
    for (int epoch = 0; epoch < 6; ++epoch) {
        for (size_t i = data.size(); i > 1; --i) swap(data[i-1], data[gen()%i]);
        const float rate = 0.024f/(1.f+epoch);
        for (const auto & sample : data) {
            float step = rate*(sample.label-forward(sample.keys, hidden));
            for (size_t j = 0; j < width; ++j) {
                float gradient = step*head[j]*(1.f-hidden[j]*hidden[j]);
                head[j] += step*hidden[j];
                for (auto k : sample.keys) weights[k][j] += gradient;
            }
        }
    }
    // Pick thresholds on additional promotions only. Never count the
    // baseline's existing PER/LOC overrides as new correct decisions.
    for (int kind = 0; kind < 2; ++kind) {
        vector<pair<float,int>> scores;
        for (const auto & sample : held)
            if (sample.kind == kind && !sample.covered)
                scores.emplace_back(forward(sample.keys, hidden), sample.label);
        sort(scores.rbegin(), scores.rend());
        size_t hits = 0, best = 0, used = 0;
        for (size_t i = 0; i < scores.size(); ++i) {
            hits += scores[i].second;
            if (i+1 < scores.size() && scores[i].first == scores[i+1].first) continue;
            if (i+1 >= 20 && hits > best && 100*hits >= 85*(i+1)) {
                best = hits;
                used = i+1;
                cutoff[kind] = scores[i].first;
            }
        }
        cerr << "name-validation " << kind << ' ' << scores.size() << ' ' << used << ' ' << best << '\n';
    }
    out << setprecision(9) << header << '\n' << cutoff[0] << ' ' << cutoff[1] << '\n';
    for (float v : head) out << v << ' ';
    out << '\n';
    for (const auto & w : weights) {
        for (float v : w) out << v << ' ';
        out << '\n';
    }
    out << lexicon.size() << '\n';
    for (const auto & [word,n] : lexicon) out << word << ' ' << n[0] << ' ' << n[1] << '\n';
    out << "END\n";
}

void NameNet::load(istream & in) {
    string line;
    if (!getline(in, line)) throw invalid_argument("missing Arabic name model header");
    const bool combined = line == "CrispNLP-name-union-1 ar";
    const bool paired = combined || line == "CrispNLP-name-pair-1 ar";
    unknown.reset();
    additional_unknown.reset();
    if (paired && !getline(in, line)) throw invalid_argument("missing nominal model");
    if (line != header) throw invalid_argument("wrong Arabic name model header");
    read_weights(in);
    if (paired) {
        auto read_unknown = [&] {
            if (!getline(in >> ws, line) || line != header) throw invalid_argument("missing unknown model");
            auto net = make_unique<NameNet>();
            net->read_weights(in);
            return net;
        };
        unknown = read_unknown();
        if (combined) additional_unknown = read_unknown();
    }
    if ((in >> line) || in.bad()) throw invalid_argument("trailing name model data");
}

void NameNet::read_weights(istream & in) {
    string line;
    for (auto & c : cutoff)
        if (!(in >> c) || !isfinite(c) || !((c >= 0 && c <= 1) || c == 2))
            throw invalid_argument("invalid name threshold");
    auto read = [&](Hidden & row) {
        for (float & v : row)
            if (!(in >> v) || !isfinite(v) || abs(v)>1000) throw invalid_argument("invalid name weight");
    };
    read(head);
    for (auto & row : weights) read(row);
    size_t count = 0;
    if (!(in >> count) || count > 2000000) throw invalid_argument("invalid name vocabulary");
    lexicon.clear();
    for (size_t i = 0; i < count; ++i) {
        string word;
        Counts n{};
        if (!(in >> word >> n[0] >> n[1]) || n[0]<0 || n[1]<0 || spelling(word) != word ||
            !lexicon.emplace(word,n).second) throw invalid_argument("invalid name entry");
    }
    if (!(in >> line) || line != "END" || in.bad()) throw invalid_argument("incomplete name model");
}
void train_name_net(const Options & options, istream & training, istream & validation, ostream & model) {
    train_name_net(options, training, validation, model, false);
}

void train_name_net(const Options & options, istream & training, istream & validation, ostream & model,
                    bool projectable) {
    if (options.language != "ar") throw invalid_argument("name training requires Arabic");
    Pipeline pipeline(options);
    NameNet().fit(pipeline, training, validation, model, projectable);
}
} // namespace crispnlp
