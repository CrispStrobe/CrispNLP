// Train and apply a context model for the CrispTashkeel Arabic Q8 pilot.
// Input at inference is normalized unpointed Arabic, one report per line.
#include "diacritizer.h"
#include "arabic_net.h"
#include "word_context.h"
#include "reading_rank.h"
#include "placement.h"
#include "edition.h"
#include "context_rank.h"
#include "word_beam.h"
#include "score_calibration.h"
#include "output_fit.h"
#include "reading_support.h"
#include "reading_votes.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {
using namespace std;
constexpr size_t classes = 15, channels = 5, base = 6 + 3*channels, dimensions = base+9;
const string alphabet = "ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة";
const array<string, classes> marks = {"", "َ", "ُ", "ِ", "ْ", "ً", "ٌ", "ٍ", "ّ", "َّ", "ُّ", "ِّ", "ًّ", "ٌّ", "ٍّ"};
using Counts = array<uint32_t, classes>;
using Lexicon = unordered_map<string, vector<Counts>>;
using Features = array<float, dimensions>;
using Scores = array<float, classes>;
using Weights = array<array<double, dimensions>, 2>;

void require(bool ok, const char *why) {
    if (!ok) throw runtime_error(why);
}

int letter(const string &word, size_t i) {
    size_t pos = alphabet.find(word.substr(2*i, 2));
    require(pos != string::npos && pos%2 == 0, "unsupported Arabic letter");
    return int(2+pos/2);
}

array<string, channels> contexts(const vector<string> &words, size_t i) {
    const auto &w = words[i];
    string l = i ? words[i-1] : "^", r = i+1 == words.size() ? "$" : words[i+1];
    return {"W"+w, "L"+l+"."+w, "R"+w+"."+r, "T"+l+"."+w+"."+r, "D"+w};
}

void train(const char *file, word_beam::Model *beam = nullptr) {
    ifstream input(file);
    Lexicon lex;
    for (string line; getline(input, line);) {
        istringstream row(line);
        string source;
        row >> source;
        require(source == "pilot" || source == "related" || source == "hadith", "invalid training role");
        vector<string> words, tags;
        for (string item; row >> item;) {
            auto pos = item.find(':');
            require(pos && pos != string::npos && pos <= 512 && pos == 2*(item.size()-pos-1), "alignment");
            words.push_back(item.substr(0, pos));
            tags.push_back(item.substr(pos+1));
        }
        for (size_t i = 0; i < words.size(); ++i) {
            auto &t = tags[i];
            if (t.find('f') != string::npos || t.find_first_not_of('0') == string::npos) continue;
            if (beam) {
                require(t.find_first_not_of(word_beam::digits) == string::npos, "invalid training label");
                beam->observe(words, i, t, source != "hadith");
                continue;
            }
            for (const string &key : contexts(words, i)) {
                if (key[0] == 'D' && source == "hadith") continue;
                auto &counts = lex[key];
                if (counts.empty()) counts.resize(t.size());
                require(counts.size() == t.size(), "inconsistent length");
                for (size_t j = 0; j < t.size(); ++j) {
                    size_t m = string("0123456789abcde").find(t[j]);
                    require(m < classes, "invalid training label");
                    ++counts[j][m];
                }
            }
        }
    }
    if (beam) {
        require(input.eof(), "missing training data");
        beam->save(cout);
        return;
    }
    require(input.eof() && !lex.empty(), "missing readings");
    vector<string> keys;
    for (auto &p : lex) {
        auto &c = p.second.front();
        if (p.first[0] == 'W' || p.first[0] == 'D' || accumulate(c.begin(), c.end(), 0u) >= 2)
            keys.push_back(p.first);
    }
    sort(keys.begin(), keys.end());
    cout << "crisp-tashkeel-context-1 " << keys.size() << '\n';
    for (const auto &k : keys) {
        auto &counts = lex.at(k);
        cout << k << ' ' << counts.size();
        for (auto &c : counts) {
            for (size_t j = 0; j < classes; ++j)
                if (c[j]) cout << ' ' << j << ' ' << c[j];
            cout << " -1";
        }
        cout << '\n';
    }
}

Lexicon load(const char *path) {
    ifstream stream(path);
    string version;
    size_t size;
    require(bool(stream >> version >> size) && version == "crisp-tashkeel-context-1" && size, "bad lexicon");
    Lexicon lex;
    for (size_t i = 0; i < size; ++i) {
        string key;
        size_t n;
        require(bool(stream >> key >> n) && n && n <= 256, "invalid entry");
        auto &rows = lex[key];
        require(rows.empty(), "duplicate entry");
        rows.resize(n);
        for (auto &row : rows) {
            for (;;) {
                int id;
                require(bool(stream >> id), "truncated counts");
                if (id == -1) break;
                require(id >= 0 && id < int(classes) && !row[id] && bool(stream >> row[id]) && row[id],
                        "invalid count");
            }
        }
    }
    require(!(stream >> version), "trailing entries");
    return lex;
}

// Match the pilot's 128-token windows, stride 64 and midpoint ownership.
template<size_t labels = classes>
vector<array<float, labels>> predict(crispembed_diacritizer *model, const vector<int32_t> &ids) {
    require(crispembed_diacritizer_label_count(model) == labels, "unexpected classifier size");
    vector<array<float, labels>> output(ids.size());
    size_t begin = 0, done = 0;
    while (done < ids.size()) {
        size_t n = min(size_t(128), ids.size()-begin);
        vector<float> raw(n*labels);
        require(!crispembed_diacritizer_scores(model, ids.data()+begin, n, raw.data(), raw.size()), "pilot failed");
        bool last = begin+n == ids.size();
        size_t next = last ? ids.size() : min(begin+64, ids.size()-128);
        size_t end = last ? next : (next+begin+n)/2;
        for (; done < end; ++done)
            copy_n(raw.data()+(done-begin)*labels, labels, output[done].begin());
        begin = next;
    }
    return output;
}

vector<string> tokenize(const string &line, vector<int32_t> &ids) {
    vector<string> words;
    istringstream input(line);
    for (string w; input >> w;) {
        require(w.size()%2 == 0 && w.size() <= 512, "expected normalized Arabic");
        if (!words.empty()) ids.push_back(1);
        words.push_back(w);
        for (size_t i = 0; i < w.size()/2; ++i) ids.push_back(letter(w, i));
    }
    return words;
}

auto open_model(const char *file) {
    char error[512] = {};
    unique_ptr<crispembed_diacritizer, decltype(&crispembed_diacritizer_close)> engine(
        crispembed_diacritizer_open(file, 1, error, sizeof(error)), crispembed_diacritizer_close);
    require(bool(engine), error);
    return engine;
}

// A second pass may revise a mark only where both models supply one.
// Parse only canonical mark combinations emitted by this decoder.
string unpoint(const string &line, vector<size_t> &previous) {
    istringstream input(line);
    string text;
    for (string w; input >> w;) {
        if (!text.empty()) text += ' ';
        for (size_t j = 0; j < w.size();) {
            require(j+2 <= w.size(), "incomplete UTF-8 letter");
            text += w.substr(j, 2);
            j += 2;
            size_t tag = 0;
            // Match compound marks before a lone shadda.
            for (size_t k = marks.size()-1; k > 0; --k) {
                if (w.compare(j, marks[k].size(), marks[k]) == 0) {
                    tag = k;
                    j += marks[k].size();
                    break;
                }
            }
            previous.push_back(tag);
        }
    }
    return text;
}

string render(const string &word, vector<size_t> &chosen, bool explicit_la) {
    string text;
    // Some editions place the fatha on the alif or omit it in a lam-alif ligature.
    if (explicit_la) {
        for (size_t j = 1; j < chosen.size(); ++j) {
            if (word.compare(2*j-2, 4, "لا") != 0 || chosen[j] > 1) continue;
            auto &lam = chosen[j-1];
            if (lam == 0 || lam == 1 || lam == 8 || lam == 9) {
                lam = lam >= 8 ? 9 : 1;
                chosen[j] = 0;
            }
        }
    }
    for (size_t j = 0; j < chosen.size(); ++j)
        text += word.substr(2*j, 2) + marks[chosen[j]];
    return text;
}

size_t best_mark(const Scores &scores) {
    return max_element(scores.begin(), scores.end())-scores.begin();
}

// This convention leaves long i and u unmarked and may put fathatan on final alif.
void vowel_spelling(const string &word, vector<size_t> &chosen, size_t final_vote) {
    for (size_t j = 1; j < chosen.size(); ++j) {
        size_t prev = chosen[j-1];
        if (chosen[j] != 4) continue;
        if (((prev == 3 || prev == 11) && word.compare(2*j, 2, "ي") == 0) ||
            ((prev == 2 || prev == 10) && word.compare(2*j, 2, "و") == 0))
            chosen[j] = 0;
    }
    if (chosen.size() < 2 || chosen.back() || final_vote != 5 ||
        word.compare(word.size()-2, 2, "ا") != 0) return;
    size_t before = chosen[chosen.size()-2];
    if (!before || before == 8) chosen.back() = 5;
}

void style_reader_word(const string &word, vector<size_t> &chosen) {
    const auto n = chosen.size();
    // Move only an existing fathatan. A shadda stays on its consonant.
    if (n >= 2 && !chosen.back() && word.compare(word.size()-2, 2, "ا") == 0 &&
        (chosen[n-2] == 5 || chosen[n-2] == 12)) {
        chosen[n-2] = chosen[n-2] == 12 ? 8 : 0;
        chosen.back() = 5;
    }
    vowel_spelling(word, chosen, chosen.back());
}

// The 16-label model stores two bare classes and has a separate character
// inventory. Its non-overlapping windows end after the last available space
// when the input contains only normalized words.
vector<Scores> reader_scores(crispembed_diacritizer *model, const vector<int32_t> &ids,
                             const word_beam::Model &beam) {
    require(beam.inputs.size() == alphabet.size()/2+2, "wrong reader alphabet");
    vector<int32_t> input;
    for (auto id : ids) input.push_back(beam.inputs.at(id));
    vector<Scores> output(ids.size());
    for (size_t start = 0; start < ids.size();) {
        size_t end = min(start+beam.window, ids.size());
        if (end < ids.size()) {
            for (size_t j = end; j > start; --j)
                if (ids[j-1] == 1) { end = j; break; }
        }
        vector<float> raw((end-start)*16);
        // Reject a smaller output head even on inputs whose IDs fit both vocabularies.
        raw.back() = numeric_limits<float>::quiet_NaN();
        require(!crispembed_diacritizer_scores(model, input.data()+start, end-start, raw.data(), raw.size()),
                "reader scoring failed");
        require(isfinite(raw.back()), "expected 16 reader labels");
        for (size_t t = start; t < end; ++t) {
            const auto *s = raw.data()+16*(t-start);
            output[t][0] = max(s[0], s[1]);
            for (size_t k = 1; k < classes; ++k) output[t][k] = s[beam.labels[k-1]];
        }
        start = end;
    }
    return output;
}

void joint_scores(const char *file) {
    word_beam::JointLetters joint;
    joint.load(file);
    for (string line; getline(cin, line);) {
        vector<int32_t> ids;
        auto words = tokenize(line, ids);
        for (const auto &rows : joint.evaluate(words))
            for (const auto &row : rows)
                cout.write(reinterpret_cast<const char *>(row.data()), sizeof(float)*classes);
    }
}

vector<size_t> beam_word(const word_beam::Model *beam, const vector<string> &words,
                         size_t i, const Scores *scores, ostream *probe = nullptr, ostream *trace = nullptr,
                         bool raw = false) {
    const auto &word = words[i];
    vector<size_t> tags;
    for (size_t j = 0; j < word.size()/2; ++j) tags.push_back(best_mark(scores[j]));
    if (!raw) {
        if (beam && beam->window) {
            style_reader_word(word, tags);
        } else {
            size_t vote = tags.back();
            if (!vote && tags.size() > 1 && word.compare(word.size()-2, 2, "ا") == 0 &&
                word.compare(word.size()-4, 2, "و") != 0) {
                const auto &last = scores[tags.size()-1];
                vote = max_element(last.begin()+1, last.end())-last.begin();
            }
            vowel_spelling(word, tags, vote);
        }
    }
    return beam ? beam->choose(words, i, tags, scores, probe, trace) : tags;
}

// Independent readers share the same alphabet, mark classes and window ownership.
vector<Scores> base_scores(crispembed_diacritizer *model, crispembed_diacritizer *second,
                           const vector<int32_t> &ids) {
    auto first = predict(model, ids);
    if (second) {
        const auto other = predict(second, ids);
        for (size_t i = 0; i < first.size(); ++i)
            for (size_t j = 0; j < classes; ++j)
                first[i][j] = (first[i][j] + other[i][j]) * .5f;
    }
    return first;
}

int joint_layout(const word_beam::Model *beam) {
    return !beam ? 0 : (beam->window ? 2 : 1);
}

struct JointPolicy {
    using Weights = array<float, 2>;
    Weights inner{}, final{};
    bool raw = false;

    void apply(Scores &s, const Scores &other, bool ending) const {
        const auto &weights = ending ? final : inner;
        word_beam::JointLetters::apply(s, other, weights[0], weights[1]);
    }

    void load(const char *file, int expected_layout, const word_beam::JointLetters &joint,
              edition::Profile &profile) {
        ifstream in(file);
        string magic, convention;
        int layout;
        require(bool(in >> magic >> convention >> layout >> inner[0] >> inner[1]) &&
                convention == joint.net.convention && layout == expected_layout &&
                inner[0] >= 0 && inner[0] <= 2 && inner[1] >= 0 && inner[1] <= 2,
                "incompatible joint profile");
        if (magic == "crisp-joint-split-1" || magic == "crisp-joint-split-raw-1") {
            require(bool(in >> final[0] >> final[1]) && final[0] >= 0 && final[0] <= 4 &&
                    final[1] >= 0 && final[1] <= 4, "invalid ending weights");
            raw = magic == "crisp-joint-split-raw-1";
        } else {
            require(magic == "crisp-joint-1" || magic == "crisp-joint-raw-1", "unknown joint profile");
            final = inner;
            raw = magic == "crisp-joint-raw-1";
        }
        profile.read(in);
        require(!profile.placed, "unexpected placement model");
    }
};

void beam_restore(const char *table, bool native, const char *source, bool dump = false,
                  bool decisions = false, const char *joint_file = nullptr, bool replay = false,
                  const char *profile_file = nullptr, bool raw = false, const char *second = nullptr) {
    word_beam::Model beam;
    if (table) beam.load(table);
    word_beam::JointLetters joint;
    if (joint_file) joint.load(joint_file);
    edition::Profile profile;
    JointPolicy policy;
    policy.inner = policy.final = {joint.placement, joint.choice};
    if (profile_file) {
        policy.load(profile_file, second ? 3 : joint_layout(table ? &beam : nullptr), joint, profile);
        raw = policy.raw;
    }
    const bool render_output = native || replay;
    ifstream cache;
    if (!native) {
        cache.open(source, ios::binary);
        require(bool(cache), "missing cached scores");
    }
    auto extra = second ? open_model(second) : decltype(open_model(second))(nullptr, crispembed_diacritizer_close);
    auto engine = native ? open_model(source) : decltype(open_model(source))(nullptr, crispembed_diacritizer_close);
    for (string line; getline(cin, line);) {
        vector<int32_t> ids;
        auto words = tokenize(line, ids);
        vector<Scores> scores;
        if (!native) scores.resize(ids.size());
        else if (beam.window) scores = reader_scores(engine.get(), ids, beam);
        else scores = base_scores(engine.get(), extra.get(), ids);
        if (dump) {
            for (size_t j = 0; j < ids.size(); ++j)
                if (ids[j] != 1) cout.write(reinterpret_cast<const char *>(scores[j].data()), sizeof(float)*classes);
            continue;
        }
        const auto auxiliary = joint_file ? joint.evaluate(words) : vector<vector<Scores>>{};
        size_t t = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            if (i) ++t;
            const auto &word = words[i];
            const size_t start = t;
            for (size_t j = 0; j < word.size()/2; ++j, ++t) {
                auto &row = scores[t];
                if (!native)
                    require(bool(cache.read(reinterpret_cast<char *>(row.data()), sizeof(float)*classes)),
                            "short score stream");
                for (float v : row) require(isfinite(v), "invalid mark score");
                if (joint_file) policy.apply(row, auxiliary[i][j], j+1 == word.size()/2);
            }
            auto chosen = beam_word(table ? &beam : nullptr, words, i, scores.data()+start,
                                    render_output || decisions ? nullptr : &cout, decisions ? &cout : nullptr, raw);
            if (profile_file) profile.apply(word, chosen);
            if (render_output) {
                if (i) cout << ' ';
                cout << render(word, chosen, false);
            }
        }
        if (render_output) cout << '\n';
    }
    if (!native) require(cache.peek() == EOF, "trailing scores");
}

// The normalized corpus can put shadda either before or after a short vowel.
void canonical_order(string &line) {
    for (size_t j = 0; j+4 <= line.size(); ++j) {
        if (line.compare(j+2, 2, marks[8])) continue;
        for (size_t k = 1; k <= 7; ++k)
            if (k != 4 && !line.compare(j, 2, marks[k])) {
                line.replace(j, 4, marks[8]+marks[k]);
                j += 3;
                break;
            }
    }
}

// Decode full words after mixing logits. Stem and ending decisions can
// interact through spelling and the word ranker, even on one-letter words.
void fit_joint(const char *network, const char *table, const char *model, bool styled_only, bool split,
               const char *second = nullptr) {
    word_beam::Model ranker;
    if (table) ranker.load(table);
    const auto *beam = table ? &ranker : nullptr;
    word_beam::JointLetters joint;
    joint.load(network);
    auto engine = open_model(model);
    auto extra = second ? open_model(second) : decltype(open_model(second))(nullptr, crispembed_diacritizer_close);
    struct Sample {
        vector<string> words;
        vector<vector<Scores>> auxiliary;
        vector<Scores> logits;
        vector<size_t> labels;
        vector<pair<size_t, size_t>> targets; // word index and offset into the unspaced labels
    };
    vector<Sample> samples;
    for (string line; getline(cin, line);) {
        canonical_order(line);
        Sample sample;
        vector<int32_t> ids;
        sample.words = tokenize(unpoint(line, sample.labels), ids);
        size_t pos = 0;
        for (size_t i = 0; i < sample.words.size(); ++i) {
            const size_t n = sample.words[i].size()/2;
            auto begin = sample.labels.begin()+pos;
            if (any_of(begin, begin+n, [](size_t tag) { return tag != 0; }))
                sample.targets.emplace_back(i, pos);
            pos += n;
        }
        if (sample.targets.empty()) continue;
        sample.auxiliary = joint.evaluate(sample.words);
        sample.logits = ranker.window ? reader_scores(engine.get(), ids, ranker) : base_scores(engine.get(), extra.get(), ids);
        samples.push_back(std::move(sample));
    }
    require(!samples.empty(), "joint calibration needs pointed words");

    auto evaluate = [&](const JointPolicy &policy, edition::Trainer *trainer) {
        size_t correct = 0;
        vector<Scores> scores;
        for (const auto &sample : samples) {
            for (auto [i, offset] : sample.targets) {
                const auto &word = sample.words[i];
                const size_t n = word.size()/2;
                const auto begin = sample.logits.begin()+offset+i;
                scores.assign(begin, begin+n);
                for (size_t j = 0; j < n; ++j)
                    policy.apply(scores[j], sample.auxiliary[i][j], j+1 == n);
                const auto tags = beam_word(beam, sample.words, i, scores.data(), nullptr, nullptr, policy.raw);
                auto gold = sample.labels.begin()+offset;
                correct += equal(tags.begin(), tags.end(), gold, gold+n);
                if (trainer) trainer->add(word, tags, tags, vector<size_t>(gold, gold+n));
            }
        }
        return correct;
    };

    // Start with the original 72-way search. Each subsequent pass retains
    // the incumbent on ties, so a split must improve exact calibration words.
    constexpr array<float, 6> grid{0, .125f, .25f, .5f, 1, 2};
    constexpr array<float, 8> endings{0, .125f, .25f, .5f, 1, 2, 3, 4};
    JointPolicy best{};
    size_t hits = 0;
    auto consider = [&](const JointPolicy &policy) {
        const auto score = evaluate(policy, nullptr);
        if (score > hits) {
            best = policy;
            hits = score;
        }
    };
    for (bool raw : {false, true}) {
        if (raw && styled_only) continue;
        for (float p : grid) for (float c : grid) consider({{p,c}, {p,c}, raw});
    }
    if (split) {
        for (float p : endings) for (float c : endings) consider({best.inner, {p,c}, best.raw});
        for (float p : grid) for (float c : grid) consider({{p,c}, best.final, best.raw});
    }
    edition::Trainer trainer;
    evaluate(best, &trainer);
    cout << (split ? (best.raw ? "crisp-joint-split-raw-1 " : "crisp-joint-split-1 ")
                   : (best.raw ? "crisp-joint-raw-1 " : "crisp-joint-1 "))
         << joint.net.convention << ' ' << (second ? 3 : joint_layout(beam)) << ' ' << best.inner[0] << ' ' << best.inner[1];
    if (split) cout << ' ' << best.final[0] << ' ' << best.final[1];
    cout << '\n';
    trainer.finish().write(cout);
}

void support_scores(const char *file) {
    reading_support::Table table;
    table.load(file);
    for (string line; getline(cin, line);) {
        vector<int32_t> ids;
        auto words = tokenize(line, ids);
        for (size_t i = 0; i < words.size(); ++i) {
            vector<Scores> lexical, neighbor;
            table.evidence(words, i, lexical, neighbor);
            for (size_t j = 0; j < lexical.size(); ++j) {
                cout.write(reinterpret_cast<const char *>(lexical[j].data()), sizeof(float)*classes);
                cout.write(reinterpret_cast<const char *>(neighbor[j].data()), sizeof(float)*classes);
            }
        }
    }
}

struct VoteInput {
    const char *profile, *support;
    bool dump;
};

struct VoteDecoder {
    reading_votes::Policy policy;
    reading_support::Table table;
    ifstream cache;
    bool dump, cached, evidence;
    vector<reading_votes::Report> reports;

    VoteDecoder(const VoteInput &input, bool replay)
        : dump(input.dump), cached(replay), evidence(string(input.support) != "-") {
        ifstream file(input.profile);
        string line;
        require(bool(getline(file, line)), "missing vote profile");
        istringstream header(line);
        policy.header(header);
        while (getline(file, line)) {
            canonical_order(line);
            vector<size_t> tags;
            vector<int32_t> ids;
            auto words = tokenize(unpoint(line, tags), ids);
            size_t pos = 0;
            for (const auto &w : words) {
                policy.observe(w, tags, pos);
                pos += w.size()/2;
            }
        }
        require(file.eof(), "unreadable vote profile");
        require(evidence || !(policy.active(0) || policy.active(1)), "missing training support");
        if (evidence) {
            if (cached) {
                cache.open(input.support, ios::binary);
                require(bool(cache), "missing support cache");
            } else table.load(input.support);
        }
    }

    void output(reading_votes::Report &report, const word_beam::Model *beam,
                const edition::Profile &edits, bool raw) {
        reading_votes::Memory own;
        if (policy.active(2)) policy.collect(own, report);
        for (size_t i = 0; i < report.words.size(); ++i) {
            const string &word = report.words[i];
            auto &scores = report.scores[i];
            vector<Scores> lexical, neighbor;
            if (evidence && cached) {
                lexical.resize(scores.size());
                neighbor.resize(scores.size());
                for (size_t j = 0; j < scores.size(); ++j) {
                    for (auto *row : {&lexical[j], &neighbor[j]}) {
                        require(bool(cache.read(reinterpret_cast<char *>(row->data()), sizeof(float)*classes)),
                                "short support cache");
                        for (float v : *row) require(isfinite(v) && v >= 0, "invalid support count");
                    }
                }
            } else if (evidence) table.evidence(report.words, i, lexical, neighbor);
            policy.adjust(word, scores, own, lexical, neighbor);
            if (dump) {
                for (const auto &s : scores)
                    cout.write(reinterpret_cast<const char *>(s.data()), sizeof(float)*classes);
            } else {
                auto tags = beam_word(beam, report.words, i, scores.data(), nullptr, nullptr, raw);
                edits.apply(word, tags);
                if (i) cout << ' ';
                cout << render(word, tags, false);
            }
        }
        if (!dump) cout << '\n';
    }

    void accept(reading_votes::Report &&report, const word_beam::Model *beam,
                const edition::Profile &edits, bool raw) {
        if (policy.active(2)) {
            policy.collect(policy.document, report);
            reports.push_back(std::move(report));
        } else {
            output(report, beam, edits, raw);
        }
    }

    void finish(const word_beam::Model *beam, const edition::Profile &edits, bool raw) {
        for (auto &report : reports) output(report, beam, edits, raw);
        if (evidence && cached) require(cache.peek() == EOF, "trailing support data");
    }
};

void fit_output(const char *arg, const char *path, bool cached) {
    istringstream parameter(arg);
    double penalty;
    require(bool(parameter >> penalty) && parameter.eof(), "expected one numeric penalty");
    ifstream cache;
    if (cached) {
        cache.open(path, ios::binary);
        require(bool(cache), "missing output cache");
    }
    auto engine = cached ? decltype(open_model(path))(nullptr, crispembed_diacritizer_close) : open_model(path);
    vector<output_fit::Example> train;
    for (string line; getline(cin, line);) {
        canonical_order(line);
        vector<size_t> tags;
        vector<int32_t> ids;
        auto words = tokenize(unpoint(line, tags), ids);
        vector<output_fit::Row> rows;
        if (!cached) rows = predict<classes+output_fit::hidden>(engine.get(), ids);
        size_t pos = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            const size_t end = pos+words[i].size()/2;
            require(end <= tags.size(), "invalid output labels");
            const bool scored = any_of(tags.begin()+pos, tags.begin()+end, [](size_t v) { return v != 0; });
            for (; pos < end; ++pos) {
                output_fit::Row row;
                if (cached)
                    require(bool(cache.read(reinterpret_cast<char *>(row.data()), row.size()*sizeof(float))),
                            "short output cache");
                else row = rows.at(pos+i);
                for (float v : row) require(isfinite(v) && abs(v) < 1e5f, "invalid projection value");
                if (scored) train.push_back({row, tags[pos]});
            }
        }
    }
    if (cached) require(cache.peek() == EOF, "trailing output cache");
    output_fit::write(cout, output_fit::fit(train, penalty));
}

// Fit from a pointed sample or restore an unpointed stream. The cached mode
// consumes the same three arrays, interleaved by letter with spaces omitted.
void stack_reader(bool fit, bool offsets, bool choice_only, const char *profile, const char *network, const char *table,
                  const char *base_file, const char *gru_file, const char *cached,
                  const VoteInput *votes = nullptr, bool solo = false) {
    word_beam::Model ranker;
    if (table) {
        ranker.load(table);
        require(ranker.window, "expected adapted reader ranker");
    }
    const auto *beam = table ? &ranker : nullptr;
    word_beam::JointLetters joint;
    if (network) joint.load(network);
    calibration::Model model;
    edition::Profile edits;
    if (!fit) {
        ifstream file(profile);
        if (solo) {
            string header;
            require(bool(getline(file, header)) && header == "crisp-solo-1", "expected single-reader profile");
        }
        model.read(file, beam != nullptr);
        require(!solo || !model.choice_only, "unexpected placement profile");
        edits.read(file);
        require(!edits.placed, "unexpected placement model");
    }
    ifstream cache;
    if (cached) {
        cache.open(cached, ios::binary);
        require(bool(cache), "missing calibration cache");
    }
    auto engine = base_file ? open_model(base_file) : decltype(open_model(base_file))(nullptr, crispembed_diacritizer_close);
    auto gru = gru_file ? open_model(gru_file) : decltype(open_model(gru_file))(nullptr, crispembed_diacritizer_close);
    struct Sample {
        vector<string> words;
        vector<pair<size_t, size_t>> targets;
    };
    vector<Sample> samples;
    vector<calibration::Example> train;
    unique_ptr<VoteDecoder> decoder;
    if (votes) decoder = make_unique<VoteDecoder>(*votes, cached != nullptr);
    for (string line; getline(cin, line);) {
        vector<size_t> labels;
        if (fit) {
            canonical_order(line);
            line = unpoint(line, labels);
        }
        vector<int32_t> ids;
        Sample sample;
        reading_votes::Report report;
        auto &words = sample.words;
        words = tokenize(line, ids);
        vector<Scores> first, second;
        vector<vector<Scores>> context;
        if (!cached) {
            first = beam ? reader_scores(engine.get(), ids, ranker) : predict(engine.get(), ids);
            if (!solo) {
                second = predict(gru.get(), ids);
                context = joint.evaluate(words);
            }
        }
        size_t pos = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            const string &word = words[i];
            const size_t n = word.size()/2;
            const bool scored = fit && any_of(labels.begin()+pos, labels.begin()+pos+n, [](size_t v) { return v != 0; });
            if (scored) sample.targets.emplace_back(i, train.size());
            vector<Scores> scores;
            for (size_t j = 0; j < n; ++j, ++pos) {
                calibration::Triple input;
                const size_t t = pos+i;
                if (solo) {
                    // Duplicate the scores, not the inference. The two half-weight priors
                    // now give unit weight to the only reader. Context stays zero.
                    if (cached)
                        require(bool(cache.read(reinterpret_cast<char *>(input[0].data()), sizeof(float)*classes)),
                                "short single-reader cache");
                    else input[0] = first[t];
                    input[1] = input[0];
                    input[2].fill(0.f);
                } else if (cached) {
                    for (auto &row : input)
                        require(bool(cache.read(reinterpret_cast<char *>(row.data()), sizeof(float)*classes)),
                                "short calibration cache");
                } else {
                    input = {first[t], second[t], context[i][j]};
                }
                calibration::Example row(input, j ? ids[t-1] : 0, ids[t], j+1 < n ? ids[t+1] : 0,
                                         fit ? labels.at(pos) : 0);
                if (scored) train.push_back(row);
                if (!fit) scores.push_back(model.predict(row));
            }
            if (votes) report.scores.push_back(std::move(scores));
            else if (!fit) {
                auto tags = beam_word(beam, words, i, scores.data(), nullptr, nullptr, model.raw);
                edits.apply(word, tags);
                if (i) cout << ' ';
                cout << render(word, tags, false);
            }
        }
        if (fit && !sample.targets.empty()) samples.push_back(std::move(sample));
        if (votes) {
            report.words = std::move(words);
            decoder->accept(std::move(report), beam, edits, model.raw);
        } else if (!fit) cout << '\n';
    }
    if (cached) require(cache.peek() == EOF, "trailing calibration cache");
    if (decoder) decoder->finish(beam, edits, model.raw);
    if (!fit) return;
    if (choice_only) {
        model.fit(train, beam != nullptr, false);
        model.placement = model.weights;
        model.choice_only = true;
    }
    model.fit(train, beam != nullptr, offsets);
    auto evaluate = [&](bool raw, edition::Trainer *trainer) {
        size_t correct = 0;
        for (const auto &sample : samples) {
            for (auto [i, offset] : sample.targets) {
                const auto &word = sample.words[i];
                vector<Scores> scores(word.size()/2);
                vector<size_t> ref(scores.size());
                for (size_t j = 0; j < scores.size(); ++j) {
                    scores[j] = model.predict(train[offset+j]);
                    ref[j] = train[offset+j].gold;
                }
                auto tags = beam_word(beam, sample.words, i, scores.data(), nullptr, nullptr, raw);
                correct += tags == ref;
                if (trainer) trainer->add(word, tags, tags, ref);
            }
        }
        return correct;
    };
    model.raw = evaluate(true, nullptr) > evaluate(false, nullptr);
    edition::Trainer trainer;
    evaluate(model.raw, &trainer);
    if (solo) cout << "crisp-solo-1\n";
    model.write(cout, beam != nullptr);
    trainer.finish().write(cout);
}

// Use the runtime's own inventory and windowing, including for adapted 16-label GRU models.
string reader_spelling(string line) {
    canonical_order(line);
    vector<size_t> tags;
    vector<int32_t> ids;
    const auto words = tokenize(unpoint(line, tags), ids);
    string result;
    size_t pos = 0;
    for (const auto &word : words) {
        const size_t n = word.size()/2;
        vector<size_t> chosen(tags.begin()+pos, tags.begin()+pos+n);
        pos += n;
        style_reader_word(word, chosen);
        if (!result.empty()) result += ' ';
        result += render(word, chosen, false);
    }
    return result;
}

void native_reader(const char *file, bool paired) {
    auto engine = open_model(file);
    for (string line; getline(cin, line);) {
        vector<int32_t> ids;
        tokenize(line, ids);
        string raw;
        if (!ids.empty()) {
            crispembed_diacritizer_result result{};
            unique_ptr<crispembed_diacritizer_result, decltype(&crispembed_diacritizer_result_free)>
                guard(&result, crispembed_diacritizer_result_free);
            require(crispembed_diacritizer_restore(engine.get(), line.data(), line.size(), 0, &result) == 0,
                    "Arabic restoration failed");
            raw.assign(result.text, result.text_length);
        }
        if (paired) cout << raw << '\t';
        cout << reader_spelling(raw) << '\n';
    }
}

// Rerank only labels 1..14. The compact decoder owns the mask and spelling.
struct VowelScorer {
    static constexpr size_t neural = 12, size = neural+3*channels;
    array<array<double, size>, 2> weights{};
    Lexicon lex;

    VowelScorer(const char *file, const char *table) {
        ifstream stream(file);
        string version;
        require(bool(stream >> version) && version == "crisp-vowels-1", "invalid vowel scorer");
        for (auto &row : weights)
            for (auto &value : row)
                require(bool(stream >> value) && isfinite(value) && abs(value) <= 100, "bad vowel parameter");
        require(!(stream >> version), "trailing vowel parameters");
        for (const auto &row : weights)
            if (any_of(row.begin()+neural, row.end(), [](double v) { return v != 0; })) {
                lex = load(table);
                break;
            }
    }

    void apply(const vector<string> &words, size_t i, vector<size_t> &tags,
               const Scores *pilot, const Scores *reviser) const {
        array<const vector<Counts> *, channels> evidence{};
        if (!lex.empty()) {
            auto keys = contexts(words, i);
            for (size_t k = 0; k < channels; ++k) {
                auto it = lex.find(keys[k]);
                if (it != lex.end()) {
                    require(it->second.size() == tags.size(), "wrong vowel table alignment");
                    evidence[k] = &it->second;
                }
            }
        }
        for (size_t j = 0; j < tags.size(); ++j) {
            if (!tags[j]) continue;
            const auto &w = weights[j+1 == tags.size()];
            if (all_of(w.begin(), w.end(), [](double v) { return v == 0; })) continue;
            array<double, classes> scores{};
            auto add = [&](const Scores &row, size_t offset) {
                const size_t top = max_element(row.begin()+1, row.end())-row.begin();
                for (size_t t = 1; t < classes; ++t) {
                    const double gap = max(-12., double(row[t])-row[top]);
                    scores[t] += w[offset]*gap + w[offset+1]*exp(gap)
                               + w[offset+2]*(t == top) + w[offset+3]*gap*(row[top] <= row[0]);
                }
            };
            add(pilot[j], 0);
            add(reviser[j], 4);
            for (size_t t = 1; t < classes; ++t)
                scores[t] += w[8]*(t == tags[j]) + w[9]*(t >= 8) + w[10]*(t == 4)
                           + w[11]*((t >= 5 && t <= 7) || t >= 12);
            for (size_t k = 0; k < channels; ++k) {
                if (!evidence[k]) continue;
                auto &counts = (*evidence[k])[j];
                const double total = accumulate(counts.begin()+1, counts.end(), 0.);
                if (!total) continue;
                const size_t p = neural+3*k;
                for (size_t t = 1; t < classes; ++t) {
                    const double n = counts[t];
                    if (n) scores[t] += w[p]*log1p(n) + w[p+1]*n/total + w[p+2];
                }
            }
            tags[j] = max_element(scores.begin()+1, scores.end())-scores.begin();
        }
    }
};

enum class Spelling { off, standard, final_tanwin };

void restore_base(const char *file, bool revise, const char *second, bool explicit_la, Spelling spelling,
                  const char *placement_file = nullptr, const char *profile = nullptr, bool fit = false,
                  const VowelScorer *scorer = nullptr, bool stable = false,
                  const context_rank::Model *ranker = nullptr) {
    edition::Profile style;
    edition::Trainer trainer;
    if (profile) style.load(profile);
    placement::Model locator(placement_file);
    auto engine = open_model(file);
    auto reviser = second ? open_model(second) : decltype(engine)(nullptr, crispembed_diacritizer_close);
    for (string line; getline(cin, line);) {
        vector<int32_t> ids;
        vector<size_t> previous;
        if (fit) canonical_order(line);
        auto words = tokenize(revise || fit ? unpoint(line, previous) : line, ids);
        auto logits = predict(engine.get(), ids);
        auto ranked = ranker ? ranker->apply(ids, logits) : vector<context_rank::Decision>();
        auto alternate = second ? predict(reviser.get(), ids) : vector<Scores>();
        size_t t = 0, pos = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            const auto &word = words[i];
            if (t) { if (!fit) cout << ' '; ++t; }
            vector<size_t> chosen;
            for (size_t j = 0; j < word.size()/2; ++j, ++pos, ++t) {
                size_t tag = ranker ? ranked[t].label : best_mark(logits[t]);
                size_t original = revise ? previous[pos] : tag;
                if (second) tag = best_mark(alternate[t]);
                chosen.push_back(original && tag ? tag : original);
            }
            const size_t start = t-chosen.size();
            auto compact = fit ? chosen : vector<size_t>();
            if (placement_file && (!profile || style.placed))
                locator.apply(chosen, ids.data()+start, logits.data()+start, alternate.data()+start);
            if (spelling != Spelling::off) {
                const auto &last = second ? alternate[t-1] : logits[t-1];
                auto vote = ranker ? ranked[t-1].label : best_mark(last);
                // Only reconsider bare alif. Leave possible plural waw + silent alif alone.
                if (spelling == Spelling::final_tanwin && !vote && chosen.size() >= 2 &&
                    word.compare(word.size()-2, 2, "ا") == 0 && word.compare(word.size()-4, 2, "و") != 0)
                    vote = ranker ? ranked[t-1].nonempty : max_element(last.begin()+1, last.end())-last.begin();
                vowel_spelling(word, chosen, vote);
                if (fit) vowel_spelling(word, compact, vote);
            }
            if (fit) {
                trainer.add(word, compact, chosen,
                            edition::Tags(previous.begin()+pos-chosen.size(), previous.begin()+pos));
            } else {
                if (profile) style.apply(word, chosen);
                if (scorer) scorer->apply(words, i, chosen, logits.data()+start, alternate.data()+start);
                cout << render(word, chosen, explicit_la);
            }
        }
        if (fit) trainer.end_report();
        else cout << '\n';
    }
    if (fit) trainer.finish(stable).write(cout);
}

void process(crispembed_diacritizer *model, const Lexicon &lex, const Weights &weights, bool dump, const patterns::Model &model2,
             const arabic_net::Network &network, const word_context::Encoder &encoder, size_t features,
             const reading_rank::Model &ranker, bool explicit_la) {
    for (string line; getline(cin, line);) {
        vector<int32_t> ids;
        auto words = tokenize(line, ids);
        auto contextual = encoder.predict(words);
        auto logits = predict(model, ids);
        string raw, corrected;
        vector<string> first(words.size());
        vector<vector<reading_rank::Logits>> decisions(ranker.active() ? words.size() : 0);
        size_t t = 0;
        for (size_t i = 0; i < words.size(); ++i) {
            if (i) { ++t; raw += ' '; }
            auto keys = contexts(words, i);
            auto &word = words[i];
            for (size_t j = 0; j < word.size()/2; ++j, ++t) {
                auto &scores = logits[t];
                int best = int(max_element(scores.begin(), scores.end()) - scores.begin());
                array<Features, classes> x{};
                for (int c = 0; c < int(classes); ++c) {
                    auto &v = x[c];
                    v[0] = max(-20.f, scores[c]-scores[best]);
                    v[1] = float(c == best);
                    v[2] = float(c == 0);
                    v[3] = float(c >= 8);
                    v[4] = float(c == 4);
                    v[5] = float(c >= 5 && c < 8);
                }
                for (size_t k = 0; k < channels; ++k) {
                    auto it = lex.find(keys[k]);
                    if (it == lex.end()) continue;
                    require(it->second.size() == word.size()/2, "wrong reading length");
                    auto &row = it->second[j];
                    double sum = accumulate(row.begin(), row.end(), 0.);
                    for (int c = 0; c < int(classes); ++c) {
                        x[c][6+3*k] = log1p(row[c]);
                        x[c][7+3*k] = row[c]/(sum+1);
                        x[c][8+3*k] = float(row[c] > 0);
                    }
                }
                auto additional = [&](Scores z, size_t offset) {
                    auto top = max_element(z.begin(), z.end()) - z.begin();
                    for (int c = 0; c < int(classes); ++c) {
                        x[c][offset] = z[c]-z[top];
                        x[c][offset+1] = float(c == top);
                    }
                    patterns::normalize(z);
                    for (size_t c = 0; c < classes; ++c) x[c][offset+2] = z[c];
                };
                if (!model2.table.empty()) additional(model2.scores(ids, int(t)), base);
                if (!network.embeddings.empty()) additional(network.predict(ids, int(t)), base+3);
                bool final_letter = j+1 == word.size()/2;
                if (!contextual.empty() && (final_letter || j < word_context::slots-1))
                    additional(contextual[i][final_letter ? word_context::slots-1 : j], base+6);
                if (dump) {
                    for (auto &v : x) cout.write(reinterpret_cast<char *>(v.data()), sizeof(float)*features);
                    continue;
                }
                auto &a = weights[final_letter];
                array<double, classes> out{};
                for (size_t c = 0; c < classes; ++c) out[c] = inner_product(a.begin(), a.end(), x[c].begin(), 0.);
                auto ch = word.substr(2*j, 2);
                raw += ch + marks[best];
                first[i] += reading_rank::digits[max_element(out.begin(), out.end()) - out.begin()];
                if (ranker.active()) decisions[i].push_back(out);
            }
        }
        if (dump) continue;
        for (size_t i = 0; i < words.size(); ++i) {
            if (i) corrected += ' ';
            auto &word = words[i];
            string tags = ranker.active() ? ranker.choose(words, first, decisions[i], i) : first[i];
            vector<size_t> chosen;
            for (char tag : tags)
                chosen.push_back(find(reading_rank::digits, reading_rank::digits+classes, tag)-reading_rank::digits);
            corrected += render(word, chosen, explicit_la);
        }
        cout << raw << '\t' << corrected << '\n';
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc > 1) {
            const string command = argv[1];
            if (command == "fit-output" || command == "fit-output-cache") {
                require(argc == 4, "fit-output PENALTY TRAINING_MODEL");
                fit_output(argv[2], argv[3], command == "fit-output-cache");
                return 0;
            }
            if (command == "probe-output") {
                require(argc == 3, "probe-output TRAINING_MODEL");
                auto engine = open_model(argv[2]);
                for (string line; getline(cin, line);) {
                    vector<int32_t> ids;
                    tokenize(line, ids);
                    auto rows = predict<classes+192>(engine.get(), ids);
                    for (size_t t = 0; t < ids.size(); ++t)
                        if (ids[t] != 1)
                            cout.write(reinterpret_cast<const char *>(rows[t].data()), sizeof(float)*rows[t].size());
                }
                return 0;
            }
            if (command == "fit-solo" || command == "--solo" ||
                command == "fit-solo-cache" || command == "solo-replay") {
                const bool fit = command == "fit-solo" || command == "fit-solo-cache";
                const bool cached = command == "fit-solo-cache" || command == "solo-replay";
                require(argc == (fit ? 3 : 4), "[fit-solo | --solo PROFILE] MODEL");
                stack_reader(fit, true, false, fit ? nullptr : argv[2], nullptr, nullptr,
                             cached ? nullptr : argv[argc-1], nullptr, cached ? argv[argc-1] : nullptr,
                             nullptr, true);
                return 0;
            }
            if (command == "train-support") {
                require(argc >= 3, "train-support TRAIN [...]");
                reading_support::Table table;
                table.train(vector<string>(argv+2, argv+argc), cout);
                return 0;
            }
            if (command == "support-scores") {
                require(argc == 3, "support-scores TABLE");
                support_scores(argv[2]);
                return 0;
            }
            if (command == "--votes" || command == "vote-replay" || command == "vote-scores") {
                const bool live = command == "--votes";
                const int minimum = live ? 8 : 6;
                require(argc == minimum || argc == minimum+1, "--votes VOTES SUPPORT PROFILE JOINT [RANKER] BASE GRU");
                const VoteInput votes{argv[2], argv[3], command == "vote-scores"};
                const char *table = argc == minimum ? nullptr : argv[live ? 6 : 5];
                stack_reader(false, false, false, argv[4], live ? argv[5] : nullptr, table,
                             live ? argv[argc-2] : nullptr, live ? argv[argc-1] : nullptr,
                             live ? nullptr : argv[argc-1], &votes);
                return 0;
            }
            const bool fit = command == "fit-stack" || command == "fit-stack-scales" ||
                             command == "fit-stack-choice";
            if (fit || command == "--stack") {
                const int start = fit ? 2 : 3;
                require(argc == start+3 || argc == start+4, "[fit-stack | --stack PROFILE] JOINT [RANKER] BASE GRU");
                stack_reader(fit, command != "fit-stack-scales", command == "fit-stack-choice",
                             fit ? nullptr : argv[2], argv[start],
                             argc == start+4 ? argv[start+1] : nullptr, argv[argc-2], argv[argc-1], nullptr);
                return 0;
            }
            const bool cached_fit = command == "fit-stack-cache" || command == "fit-stack-scales-cache" ||
                             command == "fit-stack-choice-cache";
            if (cached_fit || command == "stack-replay") {
                const int start = cached_fit ? 2 : 3;
                require(argc == start+1 || argc == start+2, "[fit-stack-cache | stack-replay PROFILE] [RANKER] SCORES");
                stack_reader(cached_fit, command != "fit-stack-scales-cache", command == "fit-stack-choice-cache",
                             cached_fit ? nullptr : argv[2],
                             nullptr, argc == start+2 ? argv[start] : nullptr, nullptr, nullptr, argv[argc-1]);
                return 0;
            }
        }
        if (argc > 1 && (string(argv[1]) == "--reader-spelling" || string(argv[1]) == "compare-spelling")) {
            require(argc == 3, "--reader-spelling MODEL");
            native_reader(argv[2], string(argv[1]) == "compare-spelling");
            return 0;
        }
        if (argc == 2 && string(argv[1]) == "normalize-spelling") {
            for (string line; getline(cin, line);) cout << reader_spelling(line) << '\n';
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "fit-joint-pair") {
            require(argc == 5, "fit-joint-pair JOINT MODEL SECOND");
            fit_joint(argv[2], nullptr, argv[3], false, false, argv[4]);
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "--joint-pair") {
            require(argc == 6, "--joint-pair PROFILE JOINT MODEL SECOND");
            beam_restore(nullptr, true, argv[4], false, false, argv[3], false, argv[2], false, argv[5]);
            return 0;
        }
        if (argc > 1 && (string(argv[1]) == "fit-joint" || string(argv[1]) == "fit-joint-styled" ||
                         string(argv[1]) == "fit-joint-split")) {
            require(argc == 4 || argc == 5, "fit-joint JOINT [RANKER] MODEL");
            fit_joint(argv[2], argc == 5 ? argv[3] : nullptr, argv[argc-1],
                      string(argv[1]) == "fit-joint-styled", string(argv[1]) == "fit-joint-split");
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "--joint-profile") {
            require(argc == 5 || argc == 6, "--joint-profile PROFILE JOINT [RANKER] MODEL");
            beam_restore(argc == 6 ? argv[4] : nullptr, true, argv[argc-1], false, false, argv[3], false, argv[2]);
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "--joint-letters") {
            require(argc == 4 || argc == 5, "--joint-letters JOINT [RANKER] MODEL");
            beam_restore(argc == 5 ? argv[3] : nullptr, true, argv[argc-1], false, false, argv[2]);
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "joint-scores") {
            require(argc == 3, "joint-scores JOINT");
            joint_scores(argv[2]);
            return 0;
        }
        if (argc > 1 && (string(argv[1]) == "beam-replay" || string(argv[1]) == "beam-replay-raw")) {
            require(argc == 3 || argc == 4, "beam-replay [RANKER] SCORES");
            beam_restore(argc == 4 ? argv[2] : nullptr, false, argv[argc-1], false, false, nullptr, true,
                         nullptr, string(argv[1]) == "beam-replay-raw");
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "--word-beam") {
            require(argc == 4, "--word-beam RANKER MODEL");
            beam_restore(argv[2], true, argv[3]);
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "beam-scores") {
            require(argc == 4, "beam-scores RANKER MODEL");
            beam_restore(argv[2], true, argv[3], true);
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "beam-counts") {
            require(argc == 3, "beam-counts TRAIN");
            word_beam::Model beam;
            train(argv[2], &beam);
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "beam-decisions") {
            require(argc == 4, "beam-decisions RANKER SCORES");
            beam_restore(argv[2], false, argv[3], false, true);
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "beam-features") {
            require(argc == 4, "beam-features COUNTS SCORES");
            beam_restore(argv[2], false, argv[3]);
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "--context-rank") {
            require(argc == 4, "--context-rank WEIGHTS MODEL");
            context_rank::Model ranker(argv[2]);
            restore_base(argv[3], false, nullptr, false, Spelling::final_tanwin,
                         nullptr, nullptr, false, nullptr, false, &ranker);
            return 0;
        }
        if (argc == 3 && string(argv[1]) == "probe-marks") {
            auto engine = open_model(argv[2]);
            for (string line; getline(cin, line);) {
                vector<int32_t> ids;
                tokenize(line, ids);
                auto logits = predict(engine.get(), ids);
                for (size_t t = 0; t < ids.size(); ++t)
                    if (ids[t] != 1)
                        cout.write(reinterpret_cast<const char *>(logits[t].data()), sizeof(float)*classes);
            }
            return 0;
        }
        if (argc == 3 && string(argv[1]) == "train") { train(argv[2]); return 0; }
        if (argc == 3 && string(argv[1]) == "patterns") { patterns::train(argv[2], letter, cout); return 0; }
        if (argc == 3 && string(argv[1]) == "network") {
            arabic_net::train(patterns::read_samples(argv[2], letter), cout);
            return 0;
        }
        if (argc == 3 && string(argv[1]) == "probe-words") {
            word_context::Encoder encoder(argv[2]);
            for (string line; getline(cin, line);) {
                vector<int32_t> ids;
                for (auto &row : encoder.predict(tokenize(line, ids)))
                    for (auto &slot : row)
                        cout.write(reinterpret_cast<const char *>(slot.data()), sizeof(float)*slot.size());
            }
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "--rescore") {
            require(argc == 6, "--rescore WEIGHTS TABLE PILOT REVISER");
            VowelScorer scorer(argv[2], argv[3]);
            restore_base(argv[4], false, argv[5], false, Spelling::standard, nullptr, nullptr, false, &scorer);
            return 0;
        }
        if (argc > 1 && (string(argv[1]) == "fit-edition" || string(argv[1]) == "fit-stable")) {
            require(argc == 5, "fit-edition|fit-stable PLACEMENT PILOT REVISER");
            restore_base(argv[3], false, argv[4], false, Spelling::standard, argv[2], nullptr, true, nullptr,
                         string(argv[1]) == "fit-stable");
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "--edition") {
            require(argc == 6, "--edition PROFILE PLACEMENT PILOT REVISER");
            restore_base(argv[4], false, argv[5], false, Spelling::standard, argv[3], argv[2]);
            return 0;
        }
        bool explicit_la = argc > 1 && string(argv[1]) == "--explicit-la";
        if (explicit_la) { ++argv; --argc; }
        Spelling spelling = Spelling::off;
        if (argc > 1 && string(argv[1]) == "--vowel-spelling") {
            spelling = Spelling::standard;
            ++argv; --argc;
        }
        if (argc > 1 && string(argv[1]) == "--final-tanwin") {
            require(spelling == Spelling::standard && argc == 4 && string(argv[2]) == "--base",
                    "use --vowel-spelling --final-tanwin --base MODEL");
            spelling = Spelling::final_tanwin;
            ++argv; --argc;
        }
        if (argc == 3 && (string(argv[1]) == "--base" || string(argv[1]) == "--revise")) {
            restore_base(argv[2], string(argv[1]) == "--revise", nullptr, explicit_la, spelling);
            return 0;
        }
        if (argc > 1 && string(argv[1]) == "--placement") {
            require(argc == 6 && string(argv[3]) == "--compact", "--placement FILE requires --compact PILOT REVISER");
            restore_base(argv[4], false, argv[5], explicit_la, spelling, argv[2]);
            return 0;
        }
        if (argc == 4 && string(argv[1]) == "--compact") {
            restore_base(argv[2], false, argv[3], explicit_la, spelling);
            return 0;
        }
        require(spelling == Spelling::off, "--vowel-spelling requires --compact, --base or --revise");
        const char *rank_file = nullptr;
        if (argc > 2 && string(argv[1]) == "--rank") {
            rank_file = argv[2];
            argv += 2;
            argc -= 2;
        }
        require(argc >= 4 && argc <= 7, "usage: crispnlp-tashkeel [--explicit-la] [--vowel-spelling [--final-tanwin]] --base MODEL or "
                "[--explicit-la] [--vowel-spelling] [--placement FILE] --compact PILOT REVISER or --revise MODEL or "
                "train|patterns|network FIT or [--explicit-la] [--rank FILE] MODEL LEXICON "
                "WEIGHTS|--features [PATTERNS [NETWORK [WORDS]]]");
        const size_t features = base + 3*(argc-4);
        word_context::Encoder encoder(argc == 7 ? argv[6] : nullptr);
        arabic_net::Network network(argc >= 6 ? argv[5] : nullptr);
        patterns::Model model2(argc >= 5 ? argv[4] : nullptr);
        bool dump = string(argv[3]) == "--features";
        require(!dump || (!explicit_la && !rank_file), "output options only apply to decoded text");
        reading_rank::Model ranker(rank_file);
        Weights weights{};
        if (!dump) {
            ifstream input(argv[3]);
            for (auto &a : weights)
                for (size_t i = 0; i < features; ++i)
                    require(bool(input >> a[i]) && isfinite(a[i]), "invalid parameters");
            string extra;
            require(!(input >> extra), "parameter count");
        }
        auto engine = open_model(argv[1]);
        process(engine.get(), load(argv[2]), weights, dump, model2, network, encoder, features, ranker, explicit_la);
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 2;
    }
}
