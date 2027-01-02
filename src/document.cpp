#include "internal.h"
#include "arabic.h"
#include "clitics.h"
#include "component_pos.h"
#include "name_net.h"
#include "news_pos.h"
#include "words.h"
#include "context.h"
#include "joint.h"
#include "selector.h"
#include "lemma.h"
#include "entities.h"
#include "core/json.h"
#include "core/env_gate.h"
#include <algorithm>
#include <sstream>
#include <unordered_set>

namespace crispnlp {
using namespace std;
namespace {
string quote(const string & s) {
    return "\"" + core_json::json_escape_strict(s) + "\"";
}
string present(const string & s) {
    return s.empty() ? "_" : s;
}
bool literal_components(const Token & t) {
    const auto & parts = t.segments;
    bool literal = parts.size() > 1 && parts.size() == t.segment_pos.size();
    size_t used = 0;
    for (size_t j = 0; literal && j < parts.size(); ++j) {
        const auto & part = parts[j];
        literal = !part.empty() && !t.segment_pos[j].empty() &&
                  (static_cast<unsigned char>(part.front()) & 0xc0) != 0x80 &&
                  t.text.compare(used, part.size(), part) == 0;
        used += part.size();
    }
    return literal && used == t.text.size();
}

// The expansion model may restore letters. Use only a different literal
// partition, keeping native tags whenever the two segmentations agree.
const Token & learned_partition(const Token & source, const vector<AnalyzedWord> & group, Token & candidate) {
    if (group.empty()) return source;
    if (group.size() == 1) {
        if (group.front().form != source.text || !literal_components(source)) return source;
    } else if (group.size() == source.segments.size() && literal_components(source) &&
               equal(group.begin(), group.end(), source.segments.begin(),
                     [](const auto & w, const auto & s) { return w.form == s; })) {
        return source;
    }
    candidate.start = source.start;
    candidate.end = source.end;
    candidate.text = source.text;
    candidate.pos = source.pos;
    candidate.segments.clear();
    candidate.segment_pos.clear();
    if (group.size() == 1) return candidate;
    for (const auto & word : group) {
        if (word.upos.empty() || word.upos == "_") return source;
        candidate.segments.push_back(word.form);
        candidate.segment_pos.push_back(word.upos);
    }
    return literal_components(candidate) ? candidate : source;
}

// Only native predictions on the exact written span qualify. External rules
// and multi-token mentions cannot change a POS reading.
using Mentions = map<size_t, size_t>;
Mentions name_spans(const Doc & doc, bool enabled, bool organizations) {
    Mentions result;
    if (enabled)
        for (const auto & e : doc.entities)
            if (e.label == "PER" || e.label == "LOC" || (organizations && e.label == "ORG"))
                result.emplace(e.start, e.end);
    return result;
}

// Return the position of the sole unknown component, or npos to abstain.
// With an unusable segmentation both outputs fall back to the written token.
size_t resolved_name(const Token & t, bool literal, const Mentions & mentions) {
    if (t.pos != "X") return string::npos;
    const auto it = mentions.find(t.start);
    if (it == mentions.end() || it->second != t.end) return string::npos;
    size_t index = 0;
    if (literal) {
        if (count(t.segment_pos.begin(), t.segment_pos.end(), "X") != 1) return string::npos;
        index = find(t.segment_pos.begin(), t.segment_pos.end(), "X") - t.segment_pos.begin();
    }
    const auto letters = py_str::from_utf8(arabic_unpointed(literal ? t.segments[index] : t.text));
    if (letters.size() < 2 || !all_of(letters.begin(), letters.end(), [](char32_t c) {
            return (c >= 0x621 && c <= 0x63a) || (c >= 0x641 && c <= 0x64a);
        }))
        return string::npos;
    return index;
}

// One neural vote belongs to a written token. Project only when exactly
// one component can carry the name, never onto a clitic or a second noun.
size_t neural_name(const Token & t, bool literal) {
    // A modifier inside an entity can still be an adjective. Preserve
    // this reading at both the written and segmented levels.
    auto eligible = [](const string & pos) { return pos == "X" || pos == "NOUN"; };
    if (!eligible(t.pos)) return string::npos;
    if (!literal) return 0;
    size_t chosen = string::npos;
    for (size_t j = 0; j < t.segment_pos.size(); ++j) {
        if (t.segment_pos[j] == "ADJ") return string::npos;
        if (!eligible(t.segment_pos[j])) continue;
        if (t.pos == "X" && t.segment_pos[j] != "X") return string::npos;
        if (chosen != string::npos || py_str::from_utf8(arabic_unpointed(t.segments[j])).size() < 2)
            return string::npos;
        chosen = j;
    }
    return chosen;
}

struct NominalContext {
    string previous, relation;
};

bool numeric_year(const string & text) {
    auto chars = py_str::from_utf8(text);
    return (chars.size() == 3 || chars.size() == 4) &&
           all_of(chars.begin(), chars.end(), [](char32_t c) {
               return (c >= '0' && c <= '9') || (c >= 0x660 && c <= 0x669) || (c >= 0x6f0 && c <= 0x6f9);
           });
}

// An ungoverned date can function as an adverbial. Preserve e.g. إلى عام 2016.
bool adverbial_use(const string & form, const string & right, const string & next, const NominalContext & ctx) {
    if (ctx.previous == "ADP") return false;
    if (form == "عام" || form == "سنة") return numeric_year(right);
    if (form == "نحو") return next == "NUM";
    if (form == "يوم") {
        static const unordered_set<string> weekdays{
            "السبت", "الأحد", "الاثنين", "الإثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة"};
        return weekdays.count(arabic_unpointed(right));
    }
    static const unordered_set<string> adverbs{
        "أيضا", "دائما", "غالبا", "أحيانا", "تقريبا", "خصوصا", "جدا", "أخيرا", "سابقا", "لاحقا",
        "حاليا", "مؤخرا", "فعلا", "تماما", "أبدا", "فقط", "الآن", "حيث", "هنا", "هناك"};
    return adverbs.count(form);
}

// Project only specified tag families. In particular, DET also covers
// the article and ambiguous particles, and a bare noun can stand alone.
string contextual_reading(const string & text, const string & pos, const string & right, const string & next,
                          bool suffix, bool pud_tags, const NominalContext * ctx) {
    if (pos != "DET" && pos != "NOUN" && pos != "VERB" && pos != "AUX" && !(ctx && pos == "ADJ"))
        return {};
    const auto form = arabic_unpointed(text);
    if (ctx && (pos == "ADJ" || pos == "NOUN") && adverbial_use(form, right, next, *ctx))
        return "ADV";
    if (pos == "ADJ") {
        // A preposition or possessive suffix can indicate a substantive.
        // Leave elatives such as أكبر alone even after a preposition.
        const auto letters = py_str::from_utf8(form);
        if (letters.size() < 2 || (letters.front() == 0x623 && letters.size() == 4)) return {};
        const auto & prev = ctx->previous;
        const bool subject = ctx->relation == "nsubj" && form.rfind("ال", 0) == 0 &&
                             prev != "NOUN" && prev != "PROPN" && prev != "X" && prev != "ADJ";
        if (prev == "ADP" || (suffix && next == "PRON") || subject) return "NOUN";
        return {};
    }
    if (!pud_tags) return {};
    if (pos == "DET") {
        static const unordered_set<string> pronouns{
            "هذا", "هذه", "هذان", "هذين", "هاتان", "هاتين", "هؤلاء", "ذلك", "تلك", "أولئك", "ذاك",
            "الذي", "التي", "الذى", "التى", "اللذان", "اللذين", "اللتان", "اللتين", "الذين", "اللاتي",
            "اللائي", "اللواتي", "من", "ماذا"};
        if (pronouns.count(form)) return "PRON";
    } else if (pos == "NOUN") {
        static const unordered_set<string> quantifiers{
            "كل", "جميع", "بعض", "معظم", "أغلب", "سائر", "عدة", "أي", "أحد", "إحدى", "كلا", "كلتا", "كافة"};
        if (!quantifiers.count(form)) return {};
        if (next == "NOUN" || next == "PROPN" || (suffix && next == "PRON") ||
            (next == "ADP" && arabic_unpointed(right) == "من") ||
            (next == "DET" && arabic_unpointed(right) == "ال")) return "DET";
    } else if (pos == "VERB") {
        static const unordered_set<string> copulas{
            "كان", "كانت", "كانا", "كانتا", "كانوا", "كن", "كنت", "كنتم", "كنتما", "كنتن", "كنا",
            "يكون", "تكون", "أكون", "نكون", "يكونان", "تكونان", "تكونين", "يكونوا", "تكونوا",
            "يكونون", "تكونون", "يكن", "تكن", "أكن", "نكن", "ليس", "ليست", "ليسا", "ليستا",
            "ليسوا", "لست", "لسنا", "لستم", "لستما", "لستن", "لسن"};
        if (ctx && (next == "ADP" || arabic_unpointed(right) == "هناك")) return {};
        if (copulas.count(form)) return "AUX";
    } else if (form == "قد" || form == "س" || form == "سوف") {
        return "PART";
    }
    return {};
}

void project_context(const Doc & doc, vector<Component> & parts, bool pud_tags, bool contextual) {
    NominalContext context;
    size_t sentence = 0;
    for (size_t i = 0; i < parts.size(); ++i) {
        auto & p = parts[i];
        while (sentence < doc.sentences.size() && p.token >= doc.sentences[sentence].end) ++sentence;
        const auto * next = i+1 < parts.size() && sentence < doc.sentences.size() &&
                            parts[i+1].token < doc.sentences[sentence].end ? &parts[i+1] : nullptr;
        if (contextual) {
            if (sentence >= doc.sentences.size() || !i || parts[i-1].token < doc.sentences[sentence].begin)
                context.previous.clear();
            context.relation = doc.tokens[p.token].dep;
        }
        auto tag = contextual_reading(p.text, p.upos, next ? next->text : "", next ? next->upos : "",
                                      next && next->token == p.token, pud_tags, contextual ? &context : nullptr);
        if (contextual) context.previous = p.upos; // read neighbors before any PUD rewrite
        if (!tag.empty()) p.upos = move(tag);
    }
}

struct Trie {
    map<string, Trie> next;
    string label;
};
} // namespace

bool projectable_name(const Token & token) {
    return neural_name(token, literal_components(token)) != string::npos;
}

struct Analyzer::Impl {
    string lang;
    Pipeline pipeline;
    Morphology morph;
    unique_ptr<SplitModel> tagger;
    unique_ptr<ContextModel> context, paradigm;
    bool paradigm_all = false;
    unique_ptr<JointModel> joint;
    unique_ptr<Clitics> clitics;
    shared_ptr<const ComponentPos> component_pos;
    shared_ptr<const NewsPos> news_pos;
    unique_ptr<WordModel> words;
    bool word_backoff = false;
    unique_ptr<Selector> selector;
    bool retag = false;
    Inflections inflections, fallback;
    unique_ptr<LemmaModel> lemma;
    Trie ruler;
    unique_ptr<EntityModel> sequence;
    unique_ptr<NameNet> name_net;
    bool resolve_names = false, pud_tags = false, nominal_context = false, organizations = false;
    const bool extensions = !core_env::explicitly_off("CRISPNLP_EXTENSIONS");
    explicit Impl(const Config & cfg) : lang(cfg.runtime.language), pipeline(cfg.runtime), morph(lang) {
        if ((cfg.resolve_names || cfg.include_organizations || !cfg.name_model.empty()) && lang != "ar")
            throw invalid_argument("name resolution requires Arabic");
        if ((cfg.pud_tags || cfg.nominal_context) && lang != "ar") throw invalid_argument("Arabic tag conventions require Arabic");
        if (cfg.embedded_news_pos && !cfg.news_pos_model.empty()) throw invalid_argument("multiple news POS sources");
        if ((cfg.embedded_news_pos || !cfg.news_pos_model.empty()) && lang != "ar")
            throw invalid_argument("news POS requires Arabic");
        if (!extensions) return;
        if (cfg.embedded_news_pos || !cfg.news_pos_model.empty()) {
            auto model = make_shared<NewsPos>();
            if (cfg.embedded_news_pos) model->load_gguf(cfg.runtime.model);
            else {
                auto input = open_file(cfg.news_pos_model);
                model->load(input);
            }
            news_pos = move(model);
        }
        nominal_context = cfg.nominal_context;
        pud_tags = cfg.pud_tags;
        organizations = cfg.include_organizations;
        resolve_names = cfg.resolve_names || organizations;
        if (!cfg.name_model.empty()) {
            auto input = open_file(cfg.name_model);
            name_net = make_unique<NameNet>();
            name_net->load(input);
        }
        if (!cfg.pos_model.empty() && !core_env::explicitly_off("CRISPNLP_POS")) {
            auto input = open_file(cfg.pos_model);
            string header;
            if (!getline(input, header) || header != "CrispNLP-pos-1\t" + lang)
                throw invalid_argument("wrong POS model header");
            tagger = make_unique<SplitModel>();
            tagger->load(input);
            if (!tagger->lemmas.empty()) throw invalid_argument("unexpected lemma rules in POS model");
        }
        if (!cfg.selector_model.empty() && (cfg.joint_model.empty() || cfg.joint_retag))
            throw invalid_argument("a selector requires a joint model without --joint-retag");
        if (!cfg.joint_model.empty() && !core_env::explicitly_off("CRISPNLP_JOINT")) {
            auto input = open_file(cfg.joint_model);
            retag = cfg.joint_retag;
            joint = make_unique<JointModel>();
            joint->load(lang, input);
            if (!cfg.selector_model.empty() && !core_env::explicitly_off("CRISPNLP_SELECTOR")) {
                auto selected = open_file(cfg.selector_model);
                selector = make_unique<Selector>();
                selector->load(lang, selected);
            }
        }
        if (!cfg.case_model.empty() && (lang != "ar" || cfg.word_model.empty() || cfg.word_backoff))
            throw invalid_argument("case correction requires the full Arabic word model");
        if (!cfg.word_model.empty() && cfg.clitic_model.empty())
            throw invalid_argument("word model requires a clitic model");
        if (cfg.word_backoff && cfg.word_model.empty()) throw invalid_argument("--word-backoff requires a word model");
        if (!cfg.clitic_model.empty() && !core_env::explicitly_off("CRISPNLP_CLITICS")) {
            auto input = open_file(cfg.clitic_model);
            clitics = make_unique<Clitics>();
            clitics->load(lang, input);
            if (!cfg.word_model.empty() && !core_env::explicitly_off("CRISPNLP_WORDS")) {
                auto file = open_file(cfg.word_model);
                words = make_unique<WordModel>(lang);
                words->load(file);
                if (!cfg.case_model.empty() && !core_env::explicitly_off("CRISPNLP_CASE")) {
                    auto cases = open_file(cfg.case_model);
                    words->load_case(cases);
                }
                word_backoff = cfg.word_backoff;
            }
        }
        if (!cfg.component_pos_model.empty()) {
            if (!clitics) throw invalid_argument("component POS requires an active clitic model");
            auto input = open_file(cfg.component_pos_model);
            auto model = make_shared<ComponentPos>();
            model->load(lang, input);
            component_pos = move(model);
        }
        if (cfg.paradigm_all && cfg.paradigm_model.empty())
            throw invalid_argument("--paradigm-all needs a paradigm model");
        if (!cfg.paradigm_model.empty() && !core_env::explicitly_off("CRISPNLP_PARADIGM")) {
            auto input = open_file(cfg.paradigm_model);
            paradigm = make_unique<ContextModel>();
            paradigm->load(lang, input, true);
            paradigm_all = cfg.paradigm_all;
        }
        if (!cfg.context_model.empty() && !core_env::explicitly_off("CRISPNLP_CONTEXT")) {
            auto input = open_file(cfg.context_model);
            context = make_unique<ContextModel>();
            context->load(lang, input);
        }
        if (!cfg.morphology.empty()) {
            auto input = open_file(cfg.morphology);
            morph.load(input);
        }
        if (!cfg.lemma_model.empty() && !core_env::explicitly_off("CRISPNLP_LEMMA")) {
            auto input = open_file(cfg.lemma_model);
            lemma = make_unique<LemmaModel>(lang);
            lemma->load(input);
        }
        if (!cfg.inflections.empty()) inflections.load(cfg.inflections, lang);
        if (!cfg.fallback_inflections.empty()) {
            if (cfg.inflections.empty()) throw invalid_argument("fallback inflections require a primary pack");
            fallback.load(cfg.fallback_inflections, lang);
        }
        if (!cfg.entity_model.empty()) {
            auto input = open_file(cfg.entity_model);
            sequence = make_unique<EntityModel>();
            sequence->load(input, lang);
        }
        if (!cfg.entities.empty()) {
            auto input = open_file(cfg.entities);
            string line;
            while (getline(input, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line.empty() || line[0] == '#') continue;
                auto row = fields(line);
                if (row.size() != 3 || !supported_language(row[0]) || row[1].empty())
                    throw invalid_argument("invalid entity rule");
                if (row[0] != lang) continue;
                auto phrase = tokenize(row[2], lang);
                if (phrase.sentences.size() != 1) throw invalid_argument("entity must be one nonempty phrase");
                auto node = &ruler;
                for (auto & t : phrase.tokens) node = &node->next[key(t.text, lang)];
                if (!node->label.empty() && node->label != row[1]) throw invalid_argument("conflicting entity labels");
                node->label = row[1];
            }
            if (!input.eof()) throw runtime_error("cannot read entity rules");
        }
    }
    void enrich(Document & out) const {
        auto & doc = out.native;
        auto & tokens = doc.tokens;
        const auto mentions = name_spans(doc, resolve_names, organizations);
        if (name_net) out.name_candidates = name_net->predict(doc);
        vector<string> forms;
        for (auto & t : tokens) forms.push_back(key(t.text, lang));
        out.children.resize(tokens.size());
        for (auto s : doc.sentences) {
            for (size_t i = s.begin; i < s.end; ++i) {
                auto & t = tokens[i];
                const string left = i == s.begin ? "" : tokens[i - 1].text,
                             right = i + 1 == s.end ? "" : tokens[i + 1].text;
                string predicted;
                if (tagger && t.pos != "PUNCT" && t.pos != "SYM") predicted = tagger->tag(lang, t.text, left, right);
                if (predicted.empty() && t.pos == "X" && !mentions.empty() &&
                    resolved_name(t, literal_components(t), mentions) != string::npos)
                    predicted = "PROPN";
                if (predicted.empty() && resolve_names && name_net && out.name_candidates[i] &&
                    projectable_name(t))
                    predicted = "PROPN";
                if ((pud_tags || nominal_context) && predicted.empty()) {
                    NominalContext ctx;
                    if (nominal_context) ctx = {i == s.begin ? "" : tokens[i-1].pos, t.dep};
                    predicted = contextual_reading(t.text, t.pos, right, i+1 < s.end ? tokens[i+1].pos : "", false,
                                                   pud_tags, nominal_context ? &ctx : nullptr);
                }
                auto & pos = predicted.empty() ? t.pos : predicted;
                auto r = morph.predict(t.text, pos, i == s.begin ? "^" : out.upos(i - 1), left, right);
                if (tagger || !predicted.empty()) r.upos = pos;
                auto lookup = [&](const Inflections & pack) {
                    auto candidates = pack.lookup(forms[i]);
                    if (candidates.empty() && lemma && t.lemma.empty() && lang == "grc")
                        candidates = pack.lookup(key(greek_lookup(t.text), lang));
                    return candidates;
                };
                r.candidates = lookup(inflections);
                if (r.candidates.empty() && !fallback.empty()) r.candidates = lookup(fallback);
                if (lemma && t.lemma.empty()) lemma->apply(t.text, pos, r);
                if (!t.lemma.empty()) {
                    if (t.lemma != r.lemma) r.feats.clear();
                    r.lemma = t.lemma;
                    r.source = "native";
                } else if (r.lemma.empty() && r.candidates.size() == 1) {
                    r.lemma = r.candidates.front();
                    r.source = "inflection";
                }
                out.readings.push_back(std::move(r));
                if (t.head >= 0 && size_t(t.head) != i) out.children.at(t.head).push_back(i);
            }
            if (context) context->apply(lang, out, s.begin, s.end);
            if (selector) {
                joint->apply(out, s.begin, s.end, false,
                             [&](size_t i, const Analysis & proposed, const auto & choices) {
                                 return selector->choose(out, i, s.begin, s.end, proposed, choices);
                             });
            } else if (joint)
                joint->apply(out, s.begin, s.end, retag);
            if (paradigm) paradigm->apply(lang, out, s.begin, s.end, paradigm_all);
            // Longest match at the leftmost start, bounded by the sentence.
            for (size_t i = s.begin; i < s.end;) {
                const Trie * node = &ruler;
                Span match{ i, i, {} };
                for (size_t j = i; j < s.end; ++j) {
                    auto it = node->next.find(forms[j]);
                    if (it == node->next.end()) break;
                    node = &it->second;
                    if (!node->label.empty()) match = { i, j + 1, node->label };
                }
                if (match.end > i) {
                    out.entities.push_back(match);
                    i = match.end;
                } else
                    ++i;
            }
            for (size_t i = s.begin; i < s.end; ++i) {
                auto & t = tokens[i];
                if (!extensions || (out.upos(i) != "NOUN" && out.upos(i) != "PROPN")) continue;
                auto modifier = [&](size_t j) {
                    const auto & p = out.upos(j);
                    return tokens[j].head == int(i) && (p == "ADJ" || p == "DET" || p == "NUM");
                };
                size_t a = i, b = i + 1;
                while (a > s.begin && modifier(a - 1)) --a;
                while (b < s.end && modifier(b)) ++b;
                out.noun_chunks.push_back({ a, b, "NP" });
            }
        }
        // Native predictions stay in the original document, including ones
        // overridden by an explicit phrase rule.
        vector<bool> occupied(tokens.size());
        for (auto & s : out.entities) fill(occupied.begin() + s.begin, occupied.begin() + s.end, true);
        if (sequence) {
            for (auto sentence : doc.sentences) {
                for (auto & span : sequence->predict(forms, sentence)) {
                    if (find(occupied.begin() + span.begin, occupied.begin() + span.end, true) ==
                        occupied.begin() + span.end)
                        out.entities.push_back(std::move(span));
                }
            }
        } else
            for (auto & e : doc.entities) {
                auto a =
                    lower_bound(tokens.begin(), tokens.end(), e.start, [](auto & t, size_t p) { return t.start < p; });
                auto b = lower_bound(tokens.begin(), tokens.end(), e.end, [](auto & t, size_t p) { return t.end < p; });
                if (a == tokens.end() || b == tokens.end() || b < a || a->start != e.start || b->end != e.end) continue;
                size_t i = a - tokens.begin(), j = b - tokens.begin() + 1;
                if (find(occupied.begin() + i, occupied.begin() + j, true) == occupied.begin() + j)
                    out.entities.push_back({ i, j, e.label });
            }
        out.component_pos = component_pos;
        out.news_pos = news_pos;
        if (clitics) clitics->apply(out, Clitics::Mode::Context, words.get(), word_backoff);
        sort(out.entities.begin(), out.entities.end(), [](auto & a, auto & b) { return a.begin < b.begin; });
    }
};
Analyzer::Analyzer(const Config & cfg) : impl(make_unique<Impl>(cfg)) {}
Analyzer::~Analyzer() = default;
Document Analyzer::process(const string & text) {
    Document doc;
    doc.native = impl->pipeline.process(text);
    impl->enrich(doc);
    return doc;
}

const string & Document::upos(size_t i) const {
    const auto & tag = readings.at(i).upos;
    return tag.empty() ? native.tokens.at(i).pos : tag;
}
// This projection never inserts an unwritten alef. Count offsets in the original
// text, including any marks and elongation strokes attached to the article.
static size_t article_bytes(const string & text, const string & tag, bool after_li) {
    if (tag != "NOUN" && tag != "ADJ" && tag != "PROPN" && tag != "NUM") return 0;
    const auto bare = arabic_unpointed(text);
    if (bare == "الله" || bare == "اللهم" || bare == "الذي" || bare == "التي" || bare == "الذين") return 0;
    const auto prefix = bare.rfind("ال", 0) == 0 ? 2u : after_li && bare.rfind("ل", 0) == 0 ? 1u : 0u;
    if (!prefix) return 0;
    const auto chars = py_str::from_utf8(text);
    size_t count = 0, cut = 0;
    for (size_t i = 0; i < chars.size(); ++i) {
        const auto c = chars[i];
        if (core_unicode::category(c) == core_unicode::CAT_M || c == 0x640) continue;
        if (!((c >= 0x621 && c <= 0x63a) || (c >= 0x641 && c <= 0x64a) || c == 0x671)) return 0;
        if (count++ == prefix) cut = i;
    }
    return count >= prefix + 2 ? py_str::to_utf8(chars.substr(0, cut)).size() : 0;
}

// Lexical nominal reading of Arabic time and place expressions. Match the
// complete predicted ADP component, never a substring or an untagged stem.
static bool nominal_adverb(const string & text) {
    static constexpr string_view forms[] = {
        "قبل", "بعد", "حين", "أثناء", "خلال", "طوال", "عند", "لدى", "لدي", "مع",
        "فوق", "تحت", "أمام", "وراء", "خلف", "بين", "وسط", "ضمن", "داخل", "خارج",
        "قرب", "حول", "نحو", "تجاه", "تلقاء", "إزاء", "مقابل", "دون", "يمين", "جانب",
    };
    const auto bare = arabic_unpointed(text);
    return find(begin(forms), end(forms), bare) != end(forms);
}

vector<Component> Document::components(ComponentMode mode) const {
    vector<Component> result;
    result.reserve(native.tokens.size());
    const auto enabled = [mode](ComponentMode flag) { return (mode | flag) == mode; };
    const bool articles = enabled(ComponentMode::ArabicArticles);
    const bool names = enabled(ComponentMode::ArabicNames);
    const bool nominals = enabled(ComponentMode::ArabicNominalAdverbs);
    const bool learned = enabled(ComponentMode::LearnedSplits);
    if (enabled(ComponentMode::ArabicNewsSplits) && (learned || articles))
        throw invalid_argument("news splits require native boundaries");
    if (learned && words.size() != native.tokens.size())
        throw invalid_argument("learned splits require an active clitic model");
    const auto mentions = name_spans(native, names, enabled(ComponentMode::ArabicNamesWithOrganizations));
    Token candidate;
    vector<size_t> force_noun;
    for (size_t i = 0; i < native.tokens.size(); ++i) {
        const auto & source = native.tokens[i];
        const auto & t = learned ? learned_partition(source, words[i], candidate) : source;
        if (t.start > t.end || t.end > native.text.size() || native.text.compare(t.start, t.end - t.start, t.text))
            throw invalid_argument("native token does not match the source");
        const auto & parts = t.segments;
        const bool literal = literal_components(t);
        size_t cursor = t.start;
        const size_t pieces = literal ? parts.size() : 1;
        auto name = names ? resolved_name(t, literal, mentions) : string::npos;
        if (names && name == string::npos && !name_candidates.empty() && name_candidates.at(i))
            name = neural_name(t, literal);
        for (size_t j = 0; j < pieces; ++j) {
            const auto & text = literal ? parts[j] : t.text;
            const auto & tag = literal ? t.segment_pos[j] : t.pos;
            const auto end = cursor + text.size();
            size_t cut = 0;
            if (articles) {
                const bool after_li = j && t.segment_pos[j - 1] == "ADP" && arabic_unpointed(parts[j - 1]) == "ل";
                cut = article_bytes(text, tag, after_li);
            }
            if (cut) result.push_back({i, cursor, cursor + cut, text.substr(0, cut), "DET"});
            if (nominals && tag == "ADP" && nominal_adverb(text)) force_noun.push_back(result.size());
            result.push_back({i, cursor + cut, end, text.substr(cut), j == name ? "PROPN" : tag});
            cursor = end;
        }
    }
    if (learned && component_pos) component_pos->apply(*this, result);
    const bool pud_tags = enabled(ComponentMode::ArabicPudTags);
    const bool contextual = enabled(ComponentMode::ArabicNominalContext);
    if (pud_tags || contextual) project_context(native, result, pud_tags, contextual);
    if (enabled(ComponentMode::ArabicNewsPos) && news_pos) news_pos->apply(*this, result);
    for (auto i : force_noun) result[i].upos = "NOUN";
    if (enabled(ComponentMode::ArabicNewsSplits) && news_pos) news_pos->segment(*this, result);
    return result;
}

vector<Component> Analyzer::components(const string & text, ComponentMode mode) {
    if ((mode | ComponentMode::LearnedSplits) == mode && !impl->clitics)
        throw invalid_argument("learned splits require an active clitic model");
    // Match the native context limit. Retry only a genuine oversized sentence.
    // Normal documents keep a single pass through the tokenizer and model.
    constexpr size_t limit = 512, window = 480;
    try {
        return process(text).components(mode);
    } catch (const length_error &) {
        const auto source = tokenize(text, impl->lang);
        vector<size_t> cuts;
        for (auto sentence : source.sentences) {
            if (sentence.end - sentence.begin <= limit) continue;
            for (size_t i = sentence.begin + window; i < sentence.end; i += window) cuts.push_back(i);
        }
        if (cuts.empty()) throw;
        cuts.push_back(source.tokens.size());
        vector<Component> result;
        size_t first = 0, offset = 0;
        for (const auto last : cuts) {
            const size_t end = last == source.tokens.size() ? text.size() : source.tokens[last].start;
            const auto part = process(text.substr(offset, end - offset));
            if (part.native.tokens.size() != last - first) throw runtime_error("window changed token count");
            for (size_t i = first; i < last; ++i) {
                const auto & token = part.native.tokens[i - first];
                if (offset + token.start != source.tokens[i].start || offset + token.end != source.tokens[i].end)
                    throw runtime_error("window changed token boundaries");
            }
            for (auto & component : part.components(mode)) {
                component.token += first;
                component.start_byte += offset;
                component.end_byte += offset;
                result.push_back(std::move(component));
            }
            first = last;
            offset = end;
        }
        return result;
    }
}

static string encode_components(const vector<Component> & pieces) {
    ostringstream out;
    out << '[';
    bool first = true;
    for (const auto & c : pieces) {
        if (!first) out << ',';
        first = false;
        out << "{\"token\":" << c.token << ",\"start_byte\":" << c.start_byte << ",\"end_byte\":" << c.end_byte
            << ",\"text\":" << quote(c.text) << ",\"upos\":" << quote(c.upos) << '}';
    }
    out << ']';
    return out.str();
}

string Document::components_json(ComponentMode mode) const {
    return encode_components(components(mode));
}

string Analyzer::components_json(const string & text, ComponentMode mode) {
    return encode_components(components(text, mode));
}

string Document::json() const {
    ostringstream out;
    out << "{\"native\":" << native.json() << ",\"readings\":[";
    bool comma = false;
    for (auto & r : readings) {
        if (comma) out << ',';
        comma = true;
        out << "{";
        if (!r.feature_source.empty()) out << "\"feature_source\":" << quote(r.feature_source) << ',';
        if (!r.upos.empty()) out << "\"upos\":" << quote(r.upos) << ',';
        out << "\"lemma\":" << quote(r.lemma) << ",\"feats\":" << quote(r.feats) << ",\"source\":" << quote(r.source)
            << ",\"candidates\":[";
        for (size_t i = 0; i < r.candidates.size(); ++i) out << (i ? "," : "") << quote(r.candidates[i]);
        out << "]}";
    }
    auto spans = [&](const vector<Span> & rows) {
        bool sep = false;
        for (auto & s : rows) {
            if (sep) out << ',';
            sep = true;
            out << "{\"begin\":" << s.begin << ",\"end\":" << s.end
                << ",\"start_byte\":" << native.tokens.at(s.begin).start
                << ",\"end_byte\":" << native.tokens.at(s.end - 1).end << ",\"label\":" << quote(s.label) << "}";
        }
    };
    if (!words.empty()) {
        out << "],\"words\":[";
        bool first = true;
        for (size_t i = 0; i < words.size(); ++i)
            for (auto & w : words[i]) {
                if (!first) out << ',';
                first = false;
                out << "{\"token\":" << i << ",\"form\":" << quote(w.form) << ",\"upos\":" << quote(w.upos)
                    << ",\"lemma\":" << quote(w.lemma) << ",\"feats\":" << quote(w.feats) << "}";
            }
    }
    out << "],\"entities\":[";
    spans(entities);
    out << "],\"noun_chunks\":[";
    spans(noun_chunks);
    out << "]}";
    return out.str();
}
string Document::conllu() const {
    ostringstream out;
    size_t number = 0;
    for (auto s : native.sentences) {
        out << "# sent_id = " << ++number << '\n';
        for (size_t i = s.begin; i < s.end; ++i) {
            auto & t = native.tokens[i];
            auto & r = readings.at(i);
            string head = "_";
            if (t.head >= 0) {
                if (size_t(t.head) < s.begin || size_t(t.head) >= s.end) throw logic_error("cross-sentence head");
                head = t.head == int(i) ? "0" : to_string(size_t(t.head) - s.begin + 1);
            }
            out << i - s.begin + 1 << '\t' << t.text << '\t' << present(r.lemma) << '\t' << present(upos(i)) << "\t_\t"
                << present(r.feats) << '\t' << head << '\t' << (t.dep == "other" ? "dep" : present(t.dep))
                << "\t_\tStartByte=" << t.start << "|EndByte=" << t.end;
            if (i + 1 < native.tokens.size() && native.tokens[i + 1].start == t.end) out << "|SpaceAfter=No";
            out << '\n';
        }
        out << '\n';
    }
    return out.str();
}
string Document::expanded_conllu() const {
    if (words.size() != native.tokens.size()) throw invalid_argument("expanded format requires an active clitic model");
    ostringstream out;
    size_t number = 0;
    for (auto s : native.sentences) {
        size_t id = 1;
        out << "# sent_id = " << ++number << '\n';
        for (size_t i = s.begin; i < s.end; ++i) {
            auto & t = native.tokens[i];
            auto & parts = words.at(i);
            if (parts.empty()) throw logic_error("empty expansion");
            string offsets = "StartByte=" + to_string(t.start) + "|EndByte=" + to_string(t.end);
            if (i + 1 < native.tokens.size() && native.tokens[i + 1].start == t.end) offsets += "|SpaceAfter=No";
            if (parts.size() > 1)
                out << id << '-' << id + parts.size() - 1 << '\t' << t.text << "\t_\t_\t_\t_\t_\t_\t_\t" << offsets
                    << '\n';
            for (auto & w : parts) {
                out << id++ << '\t' << w.form << '\t' << present(w.lemma) << '\t' << present(w.upos) << "\t_\t"
                    << present(w.feats) << "\t_\t_\t_\t" << (parts.size() == 1 ? offsets : "_") << '\n';
            }
        }
        out << '\n';
    }
    return out.str();
}
} // namespace crispnlp
