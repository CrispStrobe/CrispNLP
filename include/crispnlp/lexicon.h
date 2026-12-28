#pragma once
#include <iosfwd>
#include <map>
#include <string>
#include <vector>

namespace crispnlp {

enum class LexiconTier { A, B };
enum class LexiconQuery { Form, Lemma, Root };
enum class LexiconMatchKind { Exact, Folded };

// A declaration is a policy check, not a proof of permission. The importer
// must independently review the pinned artifact and its complete lineage.
LexiconTier lexical_license_tier(const std::string & license);

struct LexicalSource {
    std::string id, language, license, url, revision, sha256, attribution, license_url;
};
struct LexicalForm {
    std::string kind, surface, features, evidence, reference;
};
struct LexicalDefinition {
    std::string language, text, evidence, reference;
};
struct LexicalRelation {
    std::string kind, target, reference; // target is a source-local entry ID
};
struct LexicalExample {
    std::string text, reference, translation, translation_language;
};
struct LexicalEntry {
    std::string id, lemma, root, pos, pattern, reference;
    std::vector<LexicalForm> forms;
    std::vector<LexicalDefinition> definitions;
    std::vector<LexicalRelation> relations;
    std::vector<LexicalExample> examples;
};
struct LexicalMatch {
    std::string source, id;
    LexiconMatchKind kind;
};

// Conservative Arabic vowel folding; does not merge hamza seats, alif
// maqsura and ya, or ta marbuta and ha. Wasla folds to bare alif. Other
// languages match literally.
std::string lexical_fold(const std::string & language, const std::string & word);

// Packs remain separate, with source-local IDs. A is the default even if
// a pack is supplied explicitly. Load rejects unknown/ND licences and bad
// references; a failed load does not partially mutate the index.
class Lexicon {
    struct Pack {
        LexicalSource source;
        std::map<std::string, LexicalEntry> entries;
    };
    using Index = std::map<std::string, std::vector<LexicalMatch>>;
    std::map<std::string, Pack> packs;
    Index exact[3], folded[3];

public:
    void load(std::istream & input, LexiconTier maximum = LexiconTier::A);
    const LexicalSource * source(const std::string & id) const;
    const LexicalEntry * entry(const std::string & source, const std::string & id) const;
    std::vector<LexicalMatch> lookup(const std::string & language, const std::string & query,
                                    LexiconQuery field = LexiconQuery::Form, bool fold = true) const;
    size_t entry_count() const;
};
std::string lexical_json(const Lexicon & lexicon, const std::vector<LexicalMatch> & matches);

} // namespace crispnlp
