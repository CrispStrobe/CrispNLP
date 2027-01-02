#pragma once
#include "nlp/pipeline.h"
#include <iosfwd>
#include <memory>

namespace crispnlp {
struct Reading {
    std::string lemma, feats, source;
    std::vector<std::string> candidates;
    std::string upos{};           // Optional corpus prediction. Native tags stay in Doc.
    std::string feature_source{}; // Populated only by conditional morphology.
};

struct Span {
    size_t begin, end; // half-open token indices
    std::string label;
};

struct AnalyzedWord {
    std::string form, upos, lemma, feats;
    bool dictionary_tag = false; // Exact form or contextual choice among known analyses.
};

// Combine independent, opt-in conventions with |. Native is the identity.
enum class ComponentMode : unsigned {
    Native = 0,
    ArabicArticles = 1,
    ArabicNames = 2,
    ArabicArticlesAndNames = 3,
    ArabicNominalAdverbs = 4,
    LearnedSplits = 8,
    ArabicPudTags = 16,
    ArabicNamesWithOrganizations = 32 | ArabicNames,
    ArabicNominalContext = 64,
    ArabicNewsPos = 128,
    ArabicNewsSplits = 256 | ArabicNewsPos,
    ArabicPudContext = ArabicNominalContext | ArabicPudTags,
};

constexpr ComponentMode operator|(ComponentMode a, ComponentMode b) {
    return static_cast<ComponentMode>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}

struct Component {
    size_t token, start_byte, end_byte; // zero-based parent and half-open UTF-8 byte range
    std::string text, upos;
};

class ComponentPos;
class NewsPos;
struct Document {
    Doc native;
    std::vector<Reading> readings;
    std::vector<Span> entities, noun_chunks;
    std::vector<std::vector<size_t>> children;
    // Optional ordered words per original token. Restored letters have no independent byte offsets.
    std::vector<std::vector<AnalyzedWord>> words;
    std::shared_ptr<const ComponentPos> component_pos;
    std::vector<bool> name_candidates; // Optional word-level predictions. Read only in ArabicNames mode.
    std::shared_ptr<const NewsPos> news_pos;
    // Native uses literal components when fully tagged, otherwise the written token.
    // For Arabic input only, ArabicArticles can separate a written DET from a nominal.
    // ArabicNames projects one unknown component to PROPN using native PER or LOC evidence.
    // ArabicNamesWithOrganizations also accepts exact ORG evidence.
    // A configured name model also proposes a unique X or NOUN, preserving adjectives.
    // ArabicNominalAdverbs reads selected time and place adpositions as NOUN.
    // LearnedSplits uses literal boundary changes from words. It requires a clitic model.
    // ArabicPudTags applies selected PUD conventions to final Arabic component tags.
    // ArabicNominalContext considers adjacent words and predicted grammatical roles.
    // ArabicPudContext combines this with ArabicPudTags, including the copula guard.
    // ArabicNewsPos applies supervised corrections on unchanged native intervals.
    // ArabicNewsSplits additionally edits literal boundaries inside unpointed words.
    // All views use the original UTF-8 bytes.
    std::vector<Component> components(ComponentMode mode = ComponentMode::Native) const;
    std::string components_json(ComponentMode mode = ComponentMode::Native) const;
    std::string expanded_conllu() const;
    std::string json() const;
    std::string conllu() const;
    const std::string & upos(size_t i) const;
};

struct Config {
    Options runtime;
    std::string morphology, inflections, entities, entity_model, lemma_model, pos_model, context_model, joint_model;
    bool joint_retag = false; // Preserve features if POS and lemma already agree.
    std::string selector_model;
    std::string paradigm_model;
    bool paradigm_all = false;
    std::string clitic_model;
    std::string word_model;
    bool word_backoff = false;
    std::string case_model; // Optional case correction on expanded Arabic words.
    std::string fallback_inflections; // Consult only when the primary pack has no candidates.
    bool resolve_names = false; // Arabic surface readings only. Component views have their own flags.
    std::string component_pos_model; // Only used with ComponentMode::LearnedSplits.
    std::string name_model; // Additional Arabic PROPN proposals for the requested name view.
    bool pud_tags = false; // Written Arabic readings. Components use ComponentMode::ArabicPudTags.
    bool include_organizations = false; // Extend Arabic name resolution to ORG in written readings.
    bool nominal_context = false; // Independent of pud_tags. Enables its copula guard when combined.
    bool embedded_news_pos = false; // Read the classifier from runtime.model.
    std::string news_pos_model; // ArabicNewsPos only, trained on labeled literal components.
};

class Analyzer {
    struct Impl;
    std::unique_ptr<Impl> impl;

public:
    explicit Analyzer(const Config &);
    ~Analyzer();
    Document process(const std::string & text);
    // Component-only analysis can window overlong sentences without inventing syntax.
    std::vector<Component> components(const std::string & text, ComponentMode mode = ComponentMode::Native);
    std::string components_json(const std::string & text, ComponentMode mode = ComponentMode::Native);
};

void train_case(const std::string & language, std::istream & input, std::ostream & output);
void train_words(const std::string & language, std::istream & input, std::ostream & output);
// Offline peers see only the decoder's ordered forms. One sentence per passage.
void export_words(const Config & cfg, std::istream & corpus, std::ostream & output);
void compare_words(const Config & cfg, std::istream & corpus, std::istream & peer, std::ostream & output,
                   bool review = false);
void audit_words(const Config & cfg, std::istream & gold, std::ostream & report);
void train_name_net(const Options &, std::istream &, std::istream &, std::ostream &);
// Limit validation decisions to word readings the native partition can accept.
void train_name_net(const Options &, std::istream &, std::istream &, std::ostream &, bool projectable);
void pack_news_pos(const std::string & base, const std::string & model, const std::string & destination);
void train_news_pos(const Options &, std::istream &, std::istream &, std::ostream &);
void train_news_pos(const Options &, std::istream &, std::istream &, std::ostream &, bool boundaries);
void train_news_pos(const Options &, std::istream &, std::istream &, std::ostream &, bool boundaries, bool crossfit);
void train_component_pos(const Config &, std::istream &, std::ostream &);
void train_clitics(const std::string & language, std::istream & input, std::ostream & output);
void audit_clitics(const Config & cfg, std::istream & gold, std::ostream & report);

// Count contextual readings from CoNLL-U. Multiword ranges and their
// component words are excluded because they have different boundaries.
void train(const std::string & language, std::istream & input, std::ostream & model);
void train_lemma(const std::string & language, std::istream & input, std::ostream & output, bool unpointed = false);
enum class LemmaMode { Standard, Unpointed, Vocalized };
void train_lemma(const std::string & language, std::istream & input, std::ostream & output, LemmaMode mode);
void train_pos(const std::string & language, std::istream & input, std::ostream & model);
enum class ContextMode { Surface, Agreement, Wide, Compact, Paradigm };
void train_context(const std::string & language, std::istream & input, std::ostream & model,
                   ContextMode mode = ContextMode::Surface);
void train_joint(const std::string & language, std::istream & input, std::ostream & model, bool suffixes = false);
void select_examples(const Config & cfg, std::istream & held_out, std::ostream & output, bool inventory = false);
void train_selector(const std::string & language, std::istream & first, std::istream & second, std::ostream & output,
                    bool rank = false);
void train_split(const std::string & language, std::istream & input, std::ostream & model);
void evaluate(const std::string & language, std::istream & model, std::istream & gold, std::ostream & report);
void evaluate_pipeline(const Config & cfg, std::istream & gold, std::ostream & report);
void export_surfaces(std::istream & corpus, std::ostream & output);
void audit(const Config & cfg, std::istream & gold, std::istream * peer, std::ostream & output,
           bool prior_retag = false);
// One JSON object per line. Entity boundaries are Unicode scalar offsets.
void train_entities(const std::string & language, std::istream & input, std::ostream & model);
void evaluate_entities(const Config & config, std::istream & gold, std::ostream & report);
} // namespace crispnlp
