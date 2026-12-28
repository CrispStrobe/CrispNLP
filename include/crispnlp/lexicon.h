#pragma once
#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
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
struct LexicalHead { std::string lemma, pos; };
struct LexicalMatch {
    std::string source, id;
    LexiconMatchKind kind;
};

// Conservative Arabic vowel folding; does not merge hamza seats, alif
// maqsura and ya, or ta marbuta and ha. Wasla folds to bare alif. Other
// languages match literally.
std::string lexical_fold(const std::string & language, const std::string & word);

// Common read-only API: records are returned by value, so a file-backed
// reader need not keep an unbounded cache of borrowed entry pointers.
class LexicalReader {
public:
    virtual ~LexicalReader() = default;
    virtual const LexicalSource * source(const std::string & id) const = 0;
    virtual std::optional<LexicalEntry> find_entry(const std::string & source, const std::string & id) const = 0;
    virtual std::optional<LexicalHead> find_head(const std::string & source, const std::string & id) const = 0;
    virtual std::vector<LexicalMatch> lookup(const std::string & language, const std::string & query,
                             LexiconQuery field = LexiconQuery::Form, bool fold = true) const = 0;
    virtual size_t entry_count() const = 0;
};

// Packs remain separate, with source-local IDs. A is the default even if
// a pack is supplied explicitly. Load rejects unknown/ND licences and bad
// references; a failed load does not partially mutate the index.
class Lexicon : public LexicalReader {
    struct Pack {
        LexicalSource source;
        std::map<std::string, LexicalEntry> entries;
    };
    using Index = std::map<std::string, std::vector<LexicalMatch>>;
    std::map<std::string, Pack> packs;
    Index exact[3], folded[3];

public:
    void load(std::istream & input, LexiconTier maximum = LexiconTier::A);
    const LexicalSource * source(const std::string & id) const override;
    const LexicalEntry * entry(const std::string & source, const std::string & id) const;
    std::optional<LexicalEntry> find_entry(const std::string & source, const std::string & id) const override;
    std::optional<LexicalHead> find_head(const std::string & source, const std::string & id) const override;
    std::vector<std::string> source_ids() const;
    // Write a single already validated source in deterministic CRLEX2 format.
    void write_compact(const std::string & source, std::ostream & output) const;
    std::vector<LexicalMatch> lookup(const std::string & language, const std::string & query,
                                    LexiconQuery field = LexiconQuery::Form, bool fold = true) const override;
    size_t entry_count() const override;
};
std::string lexical_json(const LexicalReader & lexicon, const std::vector<LexicalMatch> & matches);

// A single immutable, file-backed compact pack. Only queried records and
// index pages are read; digest authentication is the host's responsibility.
class CompactLexicon : public LexicalReader {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    explicit CompactLexicon(const std::string & path, LexiconTier maximum = LexiconTier::A);
    ~CompactLexicon() override;
    const LexicalSource & metadata() const;
    const LexicalSource * source(const std::string & id) const override;
    std::optional<LexicalEntry> find_entry(const std::string & source, const std::string & id) const override;
    std::optional<LexicalHead> find_head(const std::string & source, const std::string & id) const override;
    std::vector<LexicalMatch> lookup(const std::string & language, const std::string & query,
                            LexiconQuery field = LexiconQuery::Form, bool fold = true) const override;
    size_t entry_count() const override;
};

// A collection of separately licensed text and compact sources. Loading a
// duplicate source ID fails rather than mixing versions or licences.
class LexiconCollection : public LexicalReader {
    std::map<std::string,std::unique_ptr<LexicalReader>> packs;
public:
    void load_file(const std::string & path, LexiconTier maximum = LexiconTier::A);
    const LexicalSource * source(const std::string & id) const override;
    std::optional<LexicalEntry> find_entry(const std::string & source, const std::string & id) const override;
    std::optional<LexicalHead> find_head(const std::string & source, const std::string & id) const override;
    std::vector<LexicalMatch> lookup(const std::string & language, const std::string & query,
                            LexiconQuery field = LexiconQuery::Form, bool fold = true) const override;
    size_t entry_count() const override;
};

} // namespace crispnlp
