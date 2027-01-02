#include "internal.h"
#include "context.h"
#include "joint.h"
#include "clitics.h"
#include "component_pos.h"
#include "selector.h"
#include <array>
#include "lemma.h"
#include "core/json.h"
#include "core/env_gate.h"
#include "core/py_str.h"
#include "core/spm_norm.h"
#include <algorithm>
#include <charconv>
#include <tuple>
#include <iostream>

namespace crispnlp {
using namespace std;
string key(const string & text, const string & language) {
    string normalized;
    for (auto ch : py_str::from_utf8(normalize(text, language))) core_spm::lower_cp(ch == U'ς' ? U'σ' : ch, normalized);
    return normalized;
}

vector<string> fields(const string & line) {
    vector<string> out;
    size_t i = 0;
    for (;;) {
        auto j = line.find('\t', i);
        out.push_back(line.substr(i, j - i));
        if (j == string::npos) return out;
        i = j + 1;
    }
}

namespace {
size_t number(const string & s) {
    size_t n = 0;
    auto r = from_chars(s.data(), s.data() + s.size(), n);
    if (r.ec != errc{} || r.ptr != s.data() + s.size()) throw invalid_argument("invalid integer: " + s);
    return n;
}

struct Word {
    size_t start;
    string form, lemma, pos, feats;
    JointSentence parts{};
};
struct Surface {
    vector<Word> words;
    string text;
    map<size_t, Example> targets;
    bool space = false;
    // Points into the stable map until the next surface or a sentence reset.
    Example * pending = nullptr;
    size_t append(const vector<string> & f) {
        const auto &word = f[1], &misc = f[9];
        if (pending) pending->right = word;
        pending = nullptr;

        if (space) text += ' ';
        size_t offset = text.size();
        text += word;
        words.push_back({ offset, word, f[2], f[3], f[5] });
        space = misc.find("SpaceAfter=No") == string::npos;
        return offset;
    }
};
template <class F, class G> size_t read_rows(istream & in, F visit, G finish, bool unlabeled = false) {
    Surface sentence;
    string line, prev = "^";
    size_t next = 1, through = 0, count = 0;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            if (through >= next) throw invalid_argument("unfinished multiword token");
            if (!sentence.text.empty()) {
                for (auto & item : sentence.targets) visit(item.second);
                finish(sentence);
            }
            sentence = {};
            next = 1;
            through = 0;
            prev = "^";
            continue;
        }
        if (line.front() == '#') continue;
        auto f = fields(line);
        if (f.size() != 10 || f[1].empty() || f[2].empty() || f[3].empty() || f[5].empty())
            throw invalid_argument("expected ten CoNLL-U columns");
        auto dash = f[0].find('-');
        if (dash != string::npos) {
            if (number(f[0].substr(0, dash)) != next || through >= next ||
                (through = number(f[0].substr(dash + 1))) <= next)
                throw invalid_argument("bad multiword range");
            sentence.append(f);
            prev = "?";
            continue;
        }
        auto dot = f[0].find('.');
        if (dot != string::npos) {
            if (number(f[0].substr(0, dot)) != next - 1 || !number(f[0].substr(dot + 1)))
                throw invalid_argument("invalid empty node");
            continue;
        }
        size_t id = number(f[0]);
        if (id != next++) throw invalid_argument("nonconsecutive CoNLL-U IDs");
        if (id <= through) {
            sentence.words.back().parts.push_back({ f[1], f[3], f[2], f[5] });
            continue;
        }
        auto left = sentence.words.empty() ? string() : sentence.words.back().form;
        size_t start = sentence.append(f);
        if (f[2] != "_" && f[3] != "_" && f[3] != "PUNCT" && f[3] != "SYM") {
            Example example{ f[1], f[2], f[3], f[5], prev, left, {} };
            sentence.pending = &sentence.targets.emplace(start, std::move(example)).first->second;
            ++count;
        }
        prev = f[3];
    }
    if (!in.eof() || through >= next || (!unlabeled && !count)) throw invalid_argument("incomplete or empty corpus");
    if (!sentence.text.empty()) {
        for (auto & item : sentence.targets) visit(item.second);
        finish(sentence);
    }
    return count;
}
template <class F> size_t read_rows(istream & in, F visit) {
    return read_rows(in, visit, [](const Surface &) {});
}
// Order the backoffs from most specific to least specific. The prefix
// distinguishes a suffix from a whole word of the same length.
vector<string> keys(const u32string & word, const string & pos, const string & prev) {
    const string form = py_str::to_utf8(word);
    vector<string> k{ "C:" + prev + ":" + pos + ":" + form, "W:" + pos + ":" + form };
    for (size_t n = min<size_t>(6, word.size()); n >= 2; --n)
        if (n < word.size()) k.push_back("S:" + pos + ":" + py_str::to_utf8(word.substr(word.size() - n)));
    return k;
}
string header(const string & lang) {
    return "CrispNLP-morph-1\t" + lang;
}
} // namespace

void train(const string & lang, istream & input, ostream & model) {
    using Edit = tuple<size_t, string, string>;
    map<string, map<Edit, size_t>> counts;
    auto total = read_rows(input, [&](const Example & e) {
        auto w = py_str::from_utf8(key(e.form, lang)), lemma = py_str::from_utf8(e.lemma);
        size_t common = 0;
        while (common < w.size() && common < lemma.size() && w[common] == lemma[common]) ++common;
        Edit edit{ w.size() - common, py_str::to_utf8(lemma.substr(common)), e.feats };
        for (auto & k : keys(w, e.pos, e.prev)) {
            if (k[0] == 'S' && (common < 2 || w.size() - common > py_str::from_utf8(k.substr(k.rfind(':') + 1)).size()))
                continue;
            ++counts[k][edit];
        }
    });
    model << header(lang) << '\n';
    size_t written = 0;
    for (const auto & [k, v] : counts) {
        auto best = v.begin();
        size_t n = 0;
        for (auto i = v.begin(); i != v.end(); ++i) {
            n += i->second;
            if (i->second > best->second) best = i;
        }
        if (k[0] == 'S' && (best->second < 4 || best->second * 4 < 3 * n)) continue;
        if (k[0] == 'C' && best->second < 2) continue;
        if (best->second * 2 <= n) continue;
        const auto & [remove, append, feats] = best->first;
        model << k << '\t' << remove << '\t' << append << '\t' << feats << '\n';
        ++written;
    }
    if (!written || !total || !model) throw runtime_error("no usable model written");
}
void train_lemma(const string & lang, istream & input, ostream & model, bool unpointed) {
    train_lemma(lang, input, model, unpointed ? LemmaMode::Unpointed : LemmaMode::Standard);
}
void train_lemma(const string & lang, istream & input, ostream & model, LemmaMode mode) {
    vector<Example> samples;
    read_rows(input, [&](const Example & e) { samples.push_back(e); });
    LemmaModel(lang, mode).fit(samples, model);
}
void train_pos(const string & lang, istream & input, ostream & model) {
    vector<Example> samples;
    read_rows(input, [&](const Example & e) { samples.push_back(e); });
    fit_pos(lang, samples, model);
}
void train_joint(const string & lang, istream & input, ostream & model, bool suffixes) {
    vector<JointSentence> data;
    read_rows(
        input, [](const Example &) {},
        [&](const Surface & s) {
            auto & sentence = data.emplace_back();
            for (auto & w : s.words)
                sentence.push_back({ w.form, s.targets.count(w.start) ? w.pos : "", w.lemma, w.feats });
        });
    JointModel().fit(lang, data, model, suffixes);
}
void train_context(const string & lang, istream & input, ostream & model, ContextMode mode) {
    vector<ContextSentence> sentences;
    read_rows(
        input, [](const Example &) {},
        [&](const Surface & s) {
            auto & sentence = sentences.emplace_back();
            for (auto & word : s.words)
                sentence.push_back({ word.form, word.pos, s.targets.count(word.start) ? word.feats : "",
                                     mode == ContextMode::Paradigm && s.targets.count(word.start) ? word.lemma : "" });
        });
    ContextModel().fit(lang, sentences, model, mode);
}
void train_split(const string & lang, istream & input, ostream & model) {
    vector<Example> samples;
    read_rows(input, [&](const Example & e) { samples.push_back(e); });
    fit_split(lang, samples, model);
}
void Morphology::load(istream & in) {
    string line;
    if (!getline(in, line)) throw invalid_argument("missing morphology header");
    if (line == "CrispNLP-split-1\t" + lang) return split.load(in);
    if (line != header(lang)) throw invalid_argument("wrong morphology language or format");
    while (getline(in, line)) {
        auto f = fields(line);
        if (f.size() != 4 || f[0].size() < 3 || string("CWS").find(f[0][0]) == string::npos || f[0][1] != ':' ||
            !rules.emplace(f[0], Rule{ number(f[1]), f[2], f[3] }).second)
            throw invalid_argument("invalid morphology row");
    }
    if (!in.eof() || rules.empty()) throw invalid_argument("empty or incomplete morphology");
}
Reading Morphology::predict(const string & text, const string & pos, const string & prev, const string & left,
                            const string & right) const {
    if (!split.features.empty()) return split.predict(lang, { text, {}, pos, {}, prev, left, right });
    if (rules.empty()) return {};
    auto w = py_str::from_utf8(key(text, lang));
    for (auto & k : keys(w, pos, prev)) {
        auto it = rules.find(k);
        if (it == rules.end()) continue;
        auto & r = it->second;
        if (r.remove > w.size()) throw invalid_argument("invalid edit");
        return { py_str::to_utf8(w.substr(0, w.size() - r.remove)) + r.append,
                 r.feats,
                 k[0] == 'S'   ? "suffix"
                 : k[0] == 'C' ? "context"
                               : "form",
                 {} };
    }
    return {};
}
void evaluate(const string & lang, istream & model, istream & gold, ostream & report) {
    Morphology m(lang);
    m.load(model);
    size_t covered = 0, correct = 0, identity = 0, feats = 0, labeled = 0, joint = 0;
    size_t n = read_rows(gold, [&](const Example & e) {
        Reading r = m.predict(e.form, e.pos, e.prev, e.left, e.right);
        covered += !r.lemma.empty();
        identity += e.form == e.lemma;
        correct += (r.lemma.empty() ? e.form : r.lemma) == e.lemma;
        if (e.feats != "_") {
            ++labeled;
            feats += r.feats == e.feats;
            joint += r.feats == e.feats && r.lemma == e.lemma;
        }
    });
    report << "language\twords\tcovered\tidentity_correct\tlemma_correct_with_identity\tfeature_targets\tfeatures_"
              "correct\tjoint_correct\n"
           << lang << '\t' << n << '\t' << covered << '\t' << identity << '\t' << correct << '\t' << labeled << '\t'
           << feats << '\t' << joint << '\n';
}

void evaluate_pipeline(const Config & cfg, istream & gold, ostream & report) {
    Analyzer analyzer(cfg);
    size_t aligned = 0, pos = 0, covered = 0, correct = 0, identity = 0, labeled = 0, feats = 0, joint = 0;
    auto n = read_rows(
        gold,
        [&](const Example & e) {
            labeled += e.feats != "_";
            identity += e.form == e.lemma;
        },
        [&](const Surface & sentence) {
            auto doc = analyzer.process(sentence.text);
            for (size_t i = 0; i < doc.native.tokens.size(); ++i) {
                const auto & t = doc.native.tokens[i];
                auto target = sentence.targets.find(t.start);
                if (target == sentence.targets.end()) continue;
                const auto & e = target->second;
                if (t.end != t.start + e.form.size() || t.text != e.form) continue;
                ++aligned;
                pos += doc.upos(i) == e.pos;
                auto & r = doc.readings.at(i);
                covered += !r.lemma.empty();
                correct += (r.lemma.empty() ? t.text : r.lemma) == e.lemma;
                if (e.feats != "_") {
                    feats += r.feats == e.feats;
                    joint += doc.upos(i) == e.pos && r.feats == e.feats && r.lemma == e.lemma;
                }
            }
        });
    report << "language\twords\taligned\tpos_correct\tcovered\tidentity_correct\tlemma_correct_with_identity\tfeature_"
              "targets\tfeatures_correct\tpos_lemma_features_correct\n"
           << cfg.runtime.language << '\t' << n << '\t' << aligned << '\t' << pos << '\t' << covered << '\t' << identity
           << '\t' << correct << '\t' << labeled << '\t' << feats << '\t' << joint << '\n';
}
// Expose only surface text. In particular a multiword token carries
// neither the number of components nor their annotated forms.
void export_surfaces(istream & corpus, ostream & out) {
    read_rows(
        corpus, [](const Example &) {},
        [&](const Surface & s) {
            out << '[';
            for (size_t i = 0; i < s.words.size(); ++i)
                out << (i ? "," : "") << '"' << core_json::json_escape_strict(s.words[i].form) << '"';
            out << "]\n";
        },
        true);
    if (!out) throw runtime_error("surface export failed");
}

namespace {
struct Comparison {
    size_t n = 0, matched = 0, other = 0, both = 0;
    void add(bool a, bool b) {
        ++n;
        matched += a;
        other += b;
        both += a && b;
    }
    void write(ostream & out, const string & name, bool paired) const {
        out << name << '\t' << n << '\t' << matched << '\t';
        // floor(0.95 * n) + 1 without floating point or multiplication overflow.
        if (n)
            out << (n - (n - 1) / 20);
        else
            out << "_";
        if (paired)
            out << '\t' << other << '\t' << both << '\t' << matched - both << '\t' << other - both << '\t'
                << n - matched - (other - both);
        out << '\n';
    }
};
} // namespace
void select_examples(const Config & cfg, istream & held_out, ostream & out, bool inventory) {
    auto base = cfg;
    base.joint_model.clear();
    Analyzer analyzer(base);
    JointModel joint;
    auto model = open_file(cfg.joint_model);
    auto & lang = cfg.runtime.language;
    joint.load(lang, model);
    enum Result { Both, Earlier, Proposed, Alternative, Missing, Fallback, Unaligned, Count };
    map<string, array<size_t, Count>> totals;
    if (!inventory) out << "CrispNLP-choices-2\t" << lang << '\n';
    read_rows(
        held_out, [](const Example &) {},
        [&](const Surface & s) {
            auto doc = analyzer.process(s.text);
            map<size_t, Result> results;
            for (auto span : doc.native.sentences) {
                joint.apply(
                    doc, span.begin, span.end, false,
                    [&](size_t i, const Analysis & candidate, const vector<Analysis> & choices) -> const Analysis * {
                        auto & token = doc.native.tokens[i];
                        auto it = s.targets.find(token.start);
                        if (it == s.targets.end() || token.text != it->second.form ||
                            token.end != token.start + token.text.size())
                            return nullptr;
                        auto & target = it->second;
                        auto & old = doc.readings[i];
                        bool before = doc.upos(i) == target.pos && old.lemma == target.lemma &&
                                      (old.feats == target.feats || (old.feats.empty() && target.feats == "_"));
                        bool after = candidate.pos == target.pos && candidate.lemma == target.lemma &&
                                     candidate.feats == target.feats;
                        if (inventory) {
                            if (target.feats == "_") return nullptr;
                            auto matches = [&](const Analysis & a) {
                                return a.pos == target.pos && a.lemma == target.lemma && a.feats == target.feats;
                            };
                            results[token.start] = before  ? (after ? Both : Earlier)
                                                   : after ? Proposed
                                                   : any_of(choices.begin(), choices.end(), matches) ? Alternative
                                                                                                     : Missing;
                        } else if (before != after) {
                            out << (after ? 1 : -1);
                            for (auto key : Selector::features(doc, i, span.begin, span.end, candidate, choices.size()))
                                out << '\t' << key;
                            out << '\n';
                        }
                        if (!inventory) {
                            vector<const Analysis *> options;
                            size_t label = 0;
                            for (auto & choice : choices) {
                                if (Selector::same(doc, i, choice)) continue;
                                options.push_back(&choice);
                                if (choice.pos == target.pos && choice.lemma == target.lemma &&
                                    choice.feats == target.feats)
                                    label = options.size();
                            }
                            if (!options.empty() && (before || label)) {
                                out << "R\t" << label;
                                for (auto choice : options) {
                                    char sep = '\t';
                                    for (auto key : Selector::features(doc, i, span.begin, span.end, *choice,
                                                                       choices.size(), &candidate)) {
                                        out << sep << key;
                                        sep = ',';
                                    }
                                }
                                out << '\n';
                            }
                        }
                        // Compare without mutating earlier readings.
                        return nullptr;
                    });
            }
            if (!inventory) return;
            // Positions without a proposal retain the earlier analysis.
            size_t i = 0;
            auto & tokens = doc.native.tokens;
            for (auto & [offset, target] : s.targets) {
                if (target.feats == "_") continue;
                while (i < tokens.size() && tokens[i].start < offset) ++i;
                auto it = results.find(offset);
                Result result = Unaligned;
                if (it != results.end())
                    result = it->second;
                else if (i < tokens.size() && tokens[i].start == offset && tokens[i].text == target.form &&
                         tokens[i].end == offset + target.form.size()) {
                    auto & r = doc.readings[i];
                    result = doc.upos(i) == target.pos && r.lemma == target.lemma && r.feats == target.feats ? Both
                                                                                                             : Fallback;
                }
                ++totals["all"][result];
                ++totals[target.pos][result];
            }
        });
    if (inventory) {
        out << "upos\tboth\tearlier_only\tjoint_only\tother_candidate\tmissing_reading\tfallback_error\tunaligned\n";
        for (auto & [tag, counts] : totals) {
            out << tag;
            for (auto n : counts) out << '\t' << n;
            out << '\n';
        }
    } else
        out << "END\n";
    if (!out) throw runtime_error("cannot write selector examples");
}

void audit(const Config & cfg, istream & gold, istream * peer, ostream & out, bool prior_retag) {
    Analyzer analyzer(cfg);
    unique_ptr<Analyzer> baseline;
    Comparison edited, lookup, copied, inflection, unmarked, complete, ceiling, posOnly;
    map<string, Comparison> by_tag, by_feature, by_source;
    bool joint_layer = !cfg.joint_model.empty() && !peer;
    bool paradigm = !cfg.paradigm_model.empty() && !peer;
    bool contextual = (!cfg.context_model.empty() || paradigm) && !peer;
    if (!peer && (joint_layer || contextual || !cfg.lemma_model.empty() || !cfg.pos_model.empty())) {
        Config original = cfg;
        if (paradigm) {
            original.paradigm_model.clear();
            original.paradigm_all = false;
        } else if (!cfg.selector_model.empty()) {
            original.selector_model.clear();
            original.joint_retag = prior_retag;
        } else if (joint_layer)
            original.joint_model.clear();
        else if (contextual)
            original.context_model.clear();
        else if (!cfg.pos_model.empty())
            original.pos_model.clear();
        else {
            original.lemma_model.clear();
            original.inflections.clear();
            original.fallback_inflections.clear();
        }
        baseline = make_unique<Analyzer>(original);
    }
    const bool paired = peer || baseline;
    vector<vector<Word>> predictions;
    if (peer)
        read_rows(*peer, [](const Example &) {}, [&](const Surface & s) { predictions.push_back(s.words); }, true);
    Comparison alignment, pos, lemma, covered, backoff, feats, joint, lexical, unresolved, unaligned;
    size_t sentence = 0;
    read_rows(
        gold, [](const Example &) {},
        [&](const Surface & s) {
            if (peer && (sentence >= predictions.size() || predictions[sentence].size() != s.words.size()))
                throw invalid_argument("peer length mismatch at sentence " + to_string(sentence + 1));
            auto doc = analyzer.process(s.text);
            Document old;
            if (baseline) old = baseline->process(s.text);
            size_t i = 0;
            for (size_t j = 0; j < s.words.size(); ++j) {
                const auto & word = s.words[j];
                Word prior{};
                const auto & other = peer ? predictions[sentence][j] : prior;
                if (peer && other.form != word.form)
                    throw invalid_argument("peer form mismatch at sentence " + to_string(sentence + 1));
                auto target = s.targets.find(word.start);
                if (target == s.targets.end()) continue;
                const auto & e = target->second;
                auto & tokens = doc.native.tokens;
                while (i < tokens.size() && tokens[i].start < word.start) ++i;
                bool aligned = i < tokens.size() && tokens[i].start == word.start && tokens[i].text == e.form &&
                               tokens[i].end == word.start + e.form.size();
                if (baseline && aligned) {
                    const auto & original = old.native.tokens.at(i);
                    if (original.start != word.start || original.text != word.form || original.pos != tokens[i].pos)
                        throw runtime_error("changed native tokens in lemma audit");
                    prior.pos = old.upos(i);
                    prior.lemma = old.readings.at(i).lemma;
                    prior.feats = old.readings.at(i).feats;
                }
                Reading missing;
                auto & r = aligned ? doc.readings.at(i) : missing;
                bool correct_pos = aligned && doc.upos(i) == e.pos, peer_pos = other.pos == e.pos;
                bool correct_lemma = aligned && r.lemma == e.lemma, peer_lemma = other.lemma == e.lemma;
                bool has_lemma = aligned && !r.lemma.empty(),
                     peer_has_lemma = !other.lemma.empty() && other.lemma != "_";
                if (contextual || joint_layer) {
                    if ((!joint_layer || paradigm) && aligned && (doc.upos(i) != prior.pos || r.lemma != prior.lemma))
                        throw runtime_error("changed POS or lemma in context comparison");
                    auto matches = [&](const string & value) {
                        return value == e.feats || (value.empty() && e.feats == "_");
                    };
                    if (e.feats != "_") {
                        if (paradigm) {
                            string group = !aligned                              ? "unaligned"
                                           : r.feature_source.empty()            ? "retained"
                                           : r.feature_source == "paradigm-seen" ? "seen"
                                                                                 : "unseen";
                            by_source[group].add(correct_pos && correct_lemma && matches(r.feats),
                                                 peer_pos && peer_lemma && matches(prior.feats));
                        } else if (joint_layer) {
                            string group = !aligned                                           ? "unaligned"
                                           : r.source == "joint-ranked"                       ? "ranked"
                                           : r.source == "joint-suffix"                       ? "suffix"
                                           : r.source == "joint-form"                         ? "single"
                                           : r.source == "joint-sequence"                     ? "ambiguous"
                                           : (cfg.joint_retag || !cfg.selector_model.empty()) ? "unchanged"
                                                                                              : "fallback";
                            by_source[group].add(correct_pos && correct_lemma && matches(r.feats),
                                                 peer_pos && peer_lemma && matches(prior.feats));
                        }
                        posOnly.add(correct_pos, peer_pos);
                        by_tag[e.pos].add(correct_pos && correct_lemma && matches(r.feats),
                                          peer_pos && peer_lemma && matches(prior.feats));
                        // Attribute recall is diagnostic. The joint metric still
                        // requires the complete bundle including no extra fields.
                        auto has = [&](const string & bundle, const string & part) {
                            return aligned && ("|" + bundle + "|").find("|" + part + "|") != string::npos;
                        };
                        size_t start = 0;
                        while (start < e.feats.size()) {
                            auto end = e.feats.find('|', start);
                            auto part = e.feats.substr(start, end - start);
                            by_feature[part.substr(0, part.find('='))].add(has(r.feats, part), has(prior.feats, part));
                            if (end == string::npos) break;
                            start = end + 1;
                        }
                        ceiling.add(correct_pos && correct_lemma, peer_pos && peer_lemma);
                    }
                    if (e.feats == "_") unmarked.add(aligned && matches(r.feats), aligned && matches(prior.feats));
                    complete.add(correct_pos && correct_lemma && matches(r.feats),
                                 peer_pos && peer_lemma && matches(prior.feats));
                }
                alignment.add(aligned, peer || (baseline && aligned));
                pos.add(correct_pos, peer_pos);
                covered.add(has_lemma, peer_has_lemma);
                lemma.add(correct_lemma, peer_lemma);
                if (baseline) {
                    if (r.source == "lemma-edit") edited.add(correct_lemma, peer_lemma);
                    if (r.source == "lemma-copy") copied.add(correct_lemma, peer_lemma);
                    if (r.source == "lemma-lexicon") lookup.add(correct_lemma, peer_lemma);
                    if (r.source == "lemma-inflection") inflection.add(correct_lemma, peer_lemma);
                }
                // Partition by native evidence alone. This also permits an
                // offline simulation of requesting help for uncertain words.
                if (!aligned)
                    unaligned.add(false, peer_lemma);
                else if (r.source == "joint-ranked" || r.source == "joint-form" || r.source == "joint-sequence" ||
                         r.source == "split-form" || r.source == "form" || r.source == "context" ||
                         r.source == "native")
                    lexical.add(correct_lemma, peer_lemma);
                else
                    unresolved.add(correct_lemma, peer_lemma);
                backoff.add(correct_lemma || (aligned && !has_lemma && word.form == e.lemma),
                            peer_lemma || ((peer || (baseline && aligned)) && !peer_has_lemma && word.form == e.lemma));
                if (e.feats != "_") {
                    bool correct_features = aligned && r.feats == e.feats, peer_features = other.feats == e.feats;
                    feats.add(correct_features, peer_features);
                    joint.add(correct_pos && correct_lemma && correct_features,
                              peer_pos && peer_lemma && peer_features);
                }
            }
            ++sentence;
        });
    if (peer && predictions.size() != sentence) throw invalid_argument("extra peer sentences");
    out << "metric\ttargets\tcrisp\tneeded_above_95";
    if (baseline) out << "\tprior\tboth\tcorrected\tlost\tneither";
    if (peer) out << "\tpeer\tboth\tcrisp_only\tpeer_only\tneither";
    out << '\n';
    alignment.write(out, "aligned", paired);
    pos.write(out, "upos", paired);
    covered.write(out, "coverage", paired);
    lemma.write(out, "lemma", paired);
    backoff.write(out, "lemma_with_identity", paired);
    feats.write(out, "features", paired);
    joint.write(out, "joint", paired);
    if (contextual || joint_layer) {
        for (auto & [source, row] : by_source) row.write(out, "path_" + source, true);
        posOnly.write(out, "upos_on_marked", true);
        ceiling.write(out, "upos_lemma_on_marked", true);
        unmarked.write(out, "unmarked", true);
        complete.write(out, "joint_including_unmarked", true);
        for (auto & [pos, row] : by_tag) row.write(out, "joint_" + pos, true);
        for (auto & [feat, row] : by_feature) row.write(out, "recall_" + feat, true);
    }
    lexical.write(out, "lemma_lexical", paired);
    unresolved.write(out, "lemma_other_aligned", paired);
    unaligned.write(out, "lemma_unaligned", paired);
    if (baseline) {
        inflection.write(out, "inflection", true);
        lookup.write(out, "lookup", true);
        edited.write(out, "edit", true);
        copied.write(out, "copy", true);
    }
}
namespace {
bool tagged(const JointWord & w) {
    return w.pos != "_" && w.pos != "PUNCT" && w.pos != "SYM" && w.lemma != "_";
}
JointSentence components(const Word & w) {
    if (!w.parts.empty()) return w.parts;
    return { { w.form, w.pos, w.lemma, w.feats } };
}
} // namespace
void train_component_pos(const Config & cfg, istream & input, ostream & model) {
    if (cfg.clitic_model.empty() || !cfg.component_pos_model.empty())
        throw invalid_argument("calibration requires a clitic model without component POS overrides");
    Analyzer analyzer(cfg);
    vector<ComponentPos::Example> data;
    size_t sentences = 0;
    read_rows(
        input, [](const Example &) {},
        [&](const Surface & s) {
            // Derive the reference independently. Restored spellings have
            // no literal offsets and must not contribute partial matches.
            ComponentPos::Labels labels;
            for (const auto & w : s.words) {
                auto group = components(w);
                string spelling;
                for (const auto & part : group) spelling += part.form;
                if (spelling != w.form) continue;
                size_t start = w.start;
                for (const auto & part : group) {
                    const size_t end = start + part.form.size();
                    if (part.pos != "_") labels.emplace(make_pair(start, end), part.pos);
                    start = end;
                }
            }
            // Keep duplicate reconstructed sentences on the same side.
            uint64_t hash = 14695981039346656037ull;
            for (unsigned char c : s.text) hash = (hash ^ c) * 1099511628211ull;
            ComponentPos::collect(analyzer.process(s.text), labels, hash >> 63, data);
            ++sentences;
        },
        true);
    if (!sentences) throw invalid_argument("empty component POS calibration set");
    cerr << "component-pos-examples " << sentences << ' ' << data.size() << '\n';
    ComponentPos::fit(cfg.runtime.language, data, model);
}
void train_clitics(const string & lang, istream & input, ostream & model) {
    vector<Passage> data;
    read_rows(
        input, [](const Example &) {},
        [&](const Surface & s) {
            auto & passage = data.emplace_back();
            for (auto & w : s.words) {
                auto parts = components(w);
                for (auto & part : parts)
                    if (!tagged(part)) part.pos.clear();
                passage.push_back({ w.form, move(parts) });
            }
        },
        true);
    Clitics().fit(lang, data, model);
}
void audit_clitics(const Config & cfg, istream & gold, ostream & report) {
    auto base = cfg;
    base.clitic_model.clear();
    Analyzer analyzer(base);
    Clitics model;
    auto input = open_file(cfg.clitic_model);
    model.load(cfg.runtime.language, input);
    using Counts = array<size_t, 3>;
    map<string, Counts> metrics;
    const Clitics::Mode modes[] = { Clitics::Mode::Intact, Clitics::Mode::Lookup, Clitics::Mode::Context };
    size_t passages = 0;
    read_rows(
        gold, [](const Example &) {},
        [&](const Surface & s) {
            ++passages;
            auto doc = analyzer.process(s.text);
            auto & tokens = doc.native.tokens;
            for (size_t m = 0; m < 3; ++m) {
                model.apply(doc, modes[m]);
                auto add = [&](const string & name, size_t count = 1) { metrics[name][m] += count; };
                for (auto & words : doc.words) add("predicted_ranges", words.size() > 1);
                size_t i = 0;
                for (auto & w : s.words) {
                    while (i < tokens.size() && tokens[i].start < w.start) ++i;
                    bool aligned = i < tokens.size() && tokens[i].start == w.start && tokens[i].text == w.form &&
                                   tokens[i].end == w.start + w.form.size();
                    auto ref = components(w);
                    bool split = ref.size() > 1;
                    bool match = aligned && doc.words[i].size() == ref.size();
                    for (size_t j = 0; match && j < ref.size(); ++j) match = ref[j].form == doc.words[i][j].form;
                    add("printed");
                    add("aligned", aligned);
                    add("exact_expansions", match);
                    add("gold_ranges", split);
                    add("exact_ranges", split && match);
                    add("detected_ranges", split && aligned && doc.words[i].size() > 1);
                    add("components", split ? ref.size() : 0);
                    if (split) {
                        const string group = model.seen(w.form) ? "seen" : "unseen";
                        add(group + "_aligned", aligned);
                        if (m == 2) {
                            bool reachable = aligned && tokens[i].pos != "PUNCT" && tokens[i].pos != "SYM" &&
                                             model.offers(w.form, ref);
                            add(group + "_available", reachable);
                            if (match && !reachable) throw logic_error("inconsistent clitic candidates");
                        } else
                            add(group + "_available", match);
                        add(group + "_ranges");
                        add(group + "_exact", match);
                    }
                    for (size_t j = 0; j < ref.size(); ++j) {
                        auto & e = ref[j];
                        if (!tagged(e)) continue;
                        bool pos = match && doc.words[i][j].upos == e.pos;
                        bool lemma = match && doc.words[i][j].lemma == e.lemma;
                        bool feats = match && doc.words[i][j].feats == e.feats;
                        for (auto group : { string("all_"), string(split ? "component_" : "single_") }) {
                            add(group + "targets");
                            add(group + "forms", match);
                            add(group + "pos", pos);
                            add(group + "lemma", lemma);
                            add(group + "pos_lemma", pos && lemma);
                            add(group + "joint", pos && lemma && feats);
                            if (e.feats != "_") {
                                add(group + "marked");
                                add(group + "marked_joint", pos && lemma && feats);
                            }
                        }
                    }
                }
            }
        },
        true);
    if (!passages) throw invalid_argument("empty clitic evaluation");
    report << "metric\tintact\tlookup\tcontext\n";
    for (auto & [k, n] : metrics) report << k << '\t' << n[0] << '\t' << n[1] << '\t' << n[2] << '\n';
    if (!report) throw runtime_error("cannot write clitic audit");
}
namespace {
vector<ContextSentence> read_word_sentences(const string & lang, istream & input) {
    if (lang != "ar" && lang != "he") throw invalid_argument("word models require ar or he");
    vector<ContextSentence> data;
    bool ranges = false;
    read_rows(
        input, [](const Example &) {},
        [&](const Surface & s) {
            auto & sentence = data.emplace_back();
            for (auto & w : s.words) {
                auto parts = components(w);
                ranges |= parts.size() > 1;
                for (size_t j = 0; j < parts.size(); ++j) {
                    auto & e = parts[j];
                    sentence.push_back({ e.form, e.pos, tagged(e) ? e.feats : "", tagged(e) ? e.lemma : "",
                                         word_role(j, parts.size()) });
                }
            }
        },
        true);
    if (!ranges) throw invalid_argument("need multiword ranges");
    return data;
}
} // namespace
void train_case(const string & lang, istream & input, ostream & model) {
    if (lang != "ar") throw invalid_argument("case correction requires Arabic");
    auto data = read_word_sentences(lang, input);
    for (auto & s : data)
        for (auto & w : s) {
            case_cues(w, w.target);
            auto c = case_value(w.target);
            w.target = c.empty() ? "" : "Case=" + c;
        }
    ContextModel(true).fit(lang, data, model, ContextMode::Agreement);
}
void train_words(const string & lang, istream & input, ostream & model) {
    auto data = read_word_sentences(lang, input);
    vector<Example> samples;
    for (auto & sentence : data)
        for (size_t i = 0; i < sentence.size(); ++i) {
            auto & w = sentence[i];
            if (w.target.empty()) continue;
            samples.push_back({ w.form, w.lemma, w.pos, w.target, "", i ? sentence[i - 1].form : "",
                                i + 1 < sentence.size() ? sentence[i + 1].form : "" });
        }
    if (samples.empty()) throw invalid_argument("need annotated words and multiword ranges");
    model << "CrispNLP-words-1\t" << lang << "\n";
    fit_pos(lang, samples, model);
    model << "LEMMAS\n";
    LemmaModel(lang, lang == "ar" ? LemmaMode::Vocalized : LemmaMode::Standard).fit(samples, model);
    model << "FEATURES\n";
    ContextModel().fit(lang, data, model, ContextMode::Paradigm);
}

namespace {
void require_same_forms(const Document & a, const Document & b) {
    if (a.words.size() != a.native.tokens.size() || b.words.size() != b.native.tokens.size() ||
        a.words.size() != b.words.size())
        throw logic_error("missing or changed printed tokens");
    for (size_t i = 0; i < a.words.size(); ++i) {
        auto & x = a.native.tokens[i];
        auto & y = b.native.tokens[i];
        if (x.start != y.start || x.end != y.end || x.text != y.text || a.words[i].size() != b.words[i].size())
            throw logic_error("word model changed segmentation");
        for (size_t j = 0; j < a.words[i].size(); ++j)
            if (a.words[i][j].form != b.words[i][j].form) throw logic_error("word model changed forms");
    }
}
using WordGroups = vector<vector<AnalyzedWord>>;
using Comparisons = map<string, Comparison>;
void score_words(const Surface & s, const Document & doc, const WordGroups & other, Comparisons & metrics, bool peer) {
    auto & tokens = doc.native.tokens;
    size_t i = 0;
    for (auto & w : s.words) {
        while (i < tokens.size() && tokens[i].start < w.start) ++i;
        auto ref = components(w);
        bool match = i < tokens.size() && tokens[i].start == w.start && tokens[i].text == w.form &&
                     tokens[i].end == w.start + w.form.size() && doc.words[i].size() == ref.size();
        for (size_t j = 0; match && j < ref.size(); ++j) match = ref[j].form == doc.words[i][j].form;
        for (size_t j = 0; j < ref.size(); ++j) {
            auto & e = ref[j];
            if (!tagged(e)) continue;
            auto test = [&](const string & name, auto predicate) {
                bool after = match && predicate(doc.words[i][j]);
                bool before = match && predicate(other[i][j]);
                metrics["all_" + name].add(after, before);
                metrics[(ref.size() > 1 ? "component_" : "single_") + name].add(after, before);
                if (name == "joint") metrics["joint_" + e.pos].add(after, before);
            };
            auto poslemma = [&](auto & r) { return r.upos == e.pos && r.lemma == e.lemma; };
            auto joint = [&](auto & r) { return poslemma(r) && r.feats == e.feats; };
            test("forms", [](auto &) { return true; });
            test("pos", [&](auto & r) { return r.upos == e.pos; });
            test("lemma", [&](auto & r) { return r.lemma == e.lemma; });
            test("features", [&](auto & r) { return r.feats == e.feats; });
            test("pos_lemma", poslemma);
            test("joint", joint);
            if (e.feats != "_") test("marked_joint", joint);
            if (peer) {
                auto & a = metrics["joint_peer_features"];
                auto & b = metrics["joint_peer_lemma"];
                if (!match) {
                    a.add(false, false);
                    b.add(false, false);
                } else {
                    auto & x = doc.words[i][j];
                    auto & y = other[i][j];
                    bool native = joint(x);
                    // Change a single field only where the other two agree.
                    a.add(native, x.upos == y.upos && x.lemma == y.lemma ? joint(y) : native);
                    b.add(native, x.upos == y.upos && x.feats == y.feats ? joint(y) : native);
                }
            }
            auto c = case_value(e.feats);
            if (!c.empty()) test("case", [&](auto & r) { return case_value(r.feats) == c; });
        }
    }
}
void check_word_config(const Config & cfg, bool need_readings) {
    if ((!cfg.case_model.empty() && core_env::explicitly_off("CRISPNLP_CASE")) || cfg.clitic_model.empty() ||
        core_env::explicitly_off("CRISPNLP_CLITICS") || core_env::explicitly_off("CRISPNLP_EXTENSIONS") ||
        (need_readings && (cfg.word_model.empty() || core_env::explicitly_off("CRISPNLP_WORDS"))))
        throw invalid_argument("required word analysis models missing or disabled");
}
void require_groups(const Document & doc) {
    if (doc.words.empty() || doc.words.size() != doc.native.tokens.size())
        throw invalid_argument("missing predicted word sequence");
    for (auto & group : doc.words)
        if (group.empty()) throw invalid_argument("empty predicted word group");
}
// Consume exactly one flat peer sentence. Reject ranges and empty nodes
// rather than silently accepting a peer that changed segmentation.
WordGroups read_peer(istream & peer, const WordGroups & groups) {
    WordGroups out(groups.size());
    size_t i = 0, id = 1;
    string line;
    while (getline(peer, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            if (id == 1) continue;
            break;
        }
        if (line.front() == '#') continue;
        auto f = fields(line);
        if (f.size() != 10 || f[0] != to_string(id++) || i == groups.size() || f[1] != groups[i][out[i].size()].form ||
            f[2].empty() || f[3].empty() || f[5].empty())
            throw invalid_argument("peer must preserve predicted IDs, word count and spelling");
        out[i].push_back({ f[1], f[3], f[2], f[5] });
        if (out[i].size() == groups[i].size()) ++i;
    }
    if (i != groups.size() || (!peer && !peer.eof())) throw invalid_argument("incomplete peer sentence");
    return out;
}
bool complete(const AnalyzedWord & w) {
    return !w.upos.empty() && w.upos != "_" && w.upos != "PUNCT" && w.upos != "SYM" && !w.lemma.empty() &&
           w.lemma != "_" && !w.feats.empty();
}
} // namespace
void audit_words(const Config & cfg, istream & gold, ostream & report) {
    check_word_config(cfg, true);
    auto base = cfg;
    if (cfg.case_model.empty())
        base.word_model.clear();
    else
        base.case_model.clear();
    base.word_backoff = false;
    Analyzer prior(base), current(cfg);
    Comparisons metrics;
    read_rows(
        gold, [](const Example &) {},
        [&](const Surface & s) {
            auto old = prior.process(s.text), doc = current.process(s.text);
            require_same_forms(old, doc);
            score_words(s, doc, old.words, metrics, false);
        },
        true);
    if (metrics.empty()) throw invalid_argument("empty word evaluation");
    report << "metric\ttargets\tcrisp\tneeded_above_95\tprior\tboth\tcorrected\tlost\tneither\n";
    for (auto & [k, c] : metrics) c.write(report, k, true);
    if (!report) throw runtime_error("cannot write word audit");
}
void export_words(const Config & cfg, istream & corpus, ostream & out) {
    check_word_config(cfg, false);
    Analyzer analyzer(cfg);
    size_t n = 0;
    read_rows(
        corpus, [](const Example &) {},
        [&](const Surface & s) {
            auto doc = analyzer.process(s.text);
            require_groups(doc);
            out << '[';
            bool first = true;
            for (auto & group : doc.words)
                for (auto & w : group) {
                    if (!first) out << ',';
                    first = false;
                    out << '"' << core_json::json_escape_strict(w.form) << '"';
                }
            out << "]\n";
            ++n;
        },
        true);
    if (!n || !out) throw runtime_error("empty or failed word export");
}

void compare_words(const Config & cfg, istream & corpus, istream & peer, ostream & out, bool review) {
    check_word_config(cfg, true);
    Analyzer analyzer(cfg);
    Comparisons metrics;
    size_t passages = 0, agreements = 0;
    if (review)
        out << "passage\tstart_byte\tend_byte\tcomponent\tform\tnative_pos\tnative_lemma\tnative_features\tpeer_"
               "pos\tpeer_lemma\tpeer_features\n";
    read_rows(
        corpus, [](const Example &) {},
        [&](const Surface & s) {
            ++passages;
            auto doc = analyzer.process(s.text);
            require_groups(doc);
            auto other = read_peer(peer, doc.words);
            // Select on predictions alone, including incorrect expansions.
            for (size_t i = 0; i < doc.words.size(); ++i) {
                auto & parent = doc.native.tokens[i];
                for (size_t j = 0; j < doc.words[i].size(); ++j) {
                    auto & x = doc.words[i][j];
                    auto & y = other[i][j];
                    if (complete(x) && x.upos == y.upos && x.lemma == y.lemma && x.feats == y.feats) {
                        ++agreements;
                        continue;
                    }
                    if (!review || (x.upos == y.upos && (x.upos == "PUNCT" || x.upos == "SYM"))) continue;
                    out << passages << '\t' << parent.start << '\t' << parent.end << '\t' << j + 1 << '\t' << x.form
                        << '\t' << x.upos << '\t' << x.lemma << '\t' << x.feats << '\t' << y.upos << '\t' << y.lemma
                        << '\t' << y.feats << '\n';
                }
            }
            if (!review) score_words(s, doc, other, metrics, true);
        },
        true);
    string line;
    while (getline(peer, line))
        if (!line.empty() && line != "\r" && line.front() != '#') throw invalid_argument("extra peer sentence");
    if (!passages || !peer.eof()) throw invalid_argument("empty corpus or failed peer input");
    if (!review) {
        if (metrics.empty()) throw invalid_argument("empty peer evaluation");
        auto both = metrics.at("all_joint").both;
        if (both > agreements) throw logic_error("inconsistent word agreement");
        metrics["agreed_joint_predictions"] = { agreements, both, both, both };
        out << "metric\ttargets\tcrisp\tneeded_above_95\tpeer\tboth\tcrisp_only\tpeer_only\tneither\n";
        for (auto & [k, c] : metrics) c.write(out, k, true);
    }
    if (!out) throw runtime_error("word comparison output failed");
}
} // namespace crispnlp
