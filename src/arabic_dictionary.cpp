#include "crispnlp/arabic_dictionary.h"
#include "arabic_morph.h"
#include "core/json.h"
#include "core/json_value.h"
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

namespace crispnlp {
namespace {
using core_json_value::value;
std::string q(const std::string & s) { return "\"" + core_json::json_escape_strict(s) + "\""; }
std::string field(const value & v, const char * k) {
    auto x = v.get(k);
    return x && x->kind == value::string_t ? x->s : "";
}
std::string take(int status, char * result, size_t n, const char * error) {
    std::unique_ptr<char, decltype(&crispembed_ar_morph_string_free)> owner(result,crispembed_ar_morph_string_free);
    if (status != CRISPEMBED_AR_MORPH_OK || !result) throw std::runtime_error(error);
    return std::string(result,n);
}
std::string generate(const crispembed_ar_morph & morph, const std::string & lemma, const std::string & features) {
    char error[512] = {}, *result = nullptr; size_t n = 0;
    int status = crispembed_ar_morph_generate(&morph,lemma.data(),lemma.size(),features.data(),features.size(),&result,&n,error,sizeof(error));
    return take(status,result,n,error);
}
std::string family_root(std::string root) {
    // Camel Morph separates Arabic radicals with ASCII dots. Do not repair
    // unknown/Latin/punctuation roots, and do not infer missing radicals.
    std::string out;
    for (unsigned char c : root) {
        if (c == '.') continue;
        if (c < 0x80) return "";
        out += char(c);
    }
    return out;
}
// ChainBank labels derivational classes, not independently verified event
// senses. For example n_verb_i also contains lexicalized concrete nouns.
// Expose only explicitly labelled candidates and preserve this uncertainty.
std::string masdar_class(const std::string & kind) {
    std::string k = kind;
    for (auto & c : k) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    if (k == "derives:masdar_m") return "mim-masdar-class";
    if (k == "derives:n_masdar") return "nominal-masdar-class";
    static const std::set<std::string> verbal = {
        "derives:n_verb_i", "derives:n_verb_ii", "derives:n_verb_iii",
        "derives:n_verb_iv", "derives:n_verb_v", "derives:n_verb_vi",
        "derives:n_verb_vii", "derives:n_verb_viii", "derives:n_verb_ix",
        "derives:n_verb_x", "derives:n_verb_!", "derives:n_verb",
        "derives:n_quad_verb_i", "derives:n_quad_verb_iv"
    };
    return verbal.count(k) ? "verbal-noun-class" : "";
}
std::string masdar_candidates(const LexicalReader & lexicon, const std::string & lemma,
                              const std::set<std::string> & roots) {
    std::string out = "[";
    bool first = true;
    if (!roots.empty()) {
        // Use exact vocalized parents, not a folded match and not all nouns
        // sharing the root. Keep source-local parent/child IDs and every edge.
        for (const auto & m : lexicon.lookup("ar",lemma,LexiconQuery::Lemma,false)) {
            if (m.source != "arabic-chainbank-v1.3") continue;
            const auto * source = lexicon.source(m.source);
            const auto parent = lexicon.find_entry(m.source,m.id);
            if (!source || !parent || parent->pos != "verb" ||
                !roots.count(parent->root) || parent->lemma != lemma) continue;
            for (const auto & edge : parent->relations) {
                const auto category = masdar_class(edge.kind);
                if (category.empty()) continue;
                const auto target = lexicon.find_entry(m.source,edge.target);
                if (!target || target->pos != "noun" || target->root != parent->root) continue;
                if (!first) out += ',';
                first = false;
                out += "{\"lemma\":"+q(target->lemma)+",\"root\":"+q(target->root)+
                    ",\"category\":"+q(category)+",\"evidence\":\"unreviewed-derivation\",\"relation\":"+q(edge.kind)+
                    ",\"parentEntry\":"+q(parent->id)+",\"targetEntry\":"+q(target->id)+
                    ",\"reference\":"+q(edge.reference)+",\"source\":"+q(source->id)+
                    ",\"sourceRevision\":"+q(source->revision)+",\"license\":"+q(source->license)+"}";
            }
        }
    }
    return out + "]";
}
}
std::string arabic_dictionary_json(const crispembed_ar_morph & morph,
                                   const LexicalReader & lexicon, const std::string & word) {
    if (crispembed_ar_morph_abi_version() < 4) throw std::runtime_error("Arabic morphology ABI 4 required");
    char error[512] = {}, *result = nullptr; size_t n = 0;
    int status = crispembed_ar_morph_analyze(&morph,word.data(),word.size(),&result,&n,error,sizeof(error));
    auto raw = take(status,result,n,error);
    auto analysis = core_json_value::parse(raw);
    if (analysis.kind != value::array_t) throw std::runtime_error("invalid analyzer result");
    // Keep every original analysis. Group only requests to the generator by
    // exact vocalized lexeme/POS; its raw results retain individual roots.
    std::map<std::pair<std::string,std::string>,std::set<std::string>> candidates;
    std::set<std::string> roots;
    for (const auto & a : analysis.a) {
        auto lemma = field(a,"lex"), pos = field(a,"pos"), root = family_root(field(a,"root"));
        if (!lemma.empty() && !pos.empty()) {
            auto & candidate_roots = candidates[{lemma,pos}];
            if (!root.empty()) candidate_roots.insert(root);
        }
        if (!root.empty()) roots.insert(root);
    }
    if (candidates.size() > 128 || roots.size() > 128) throw std::runtime_error("too many candidates; refine query");
    std::string out = "{\"word\":"+q(word)+",\"morphologySource\":"+crispembed_ar_morph_info(&morph)+
        ",\"analyses\":"+raw+",\"writtenFormMatches\":"+lexical_json(lexicon,lexicon.lookup("ar",word))+",\"candidates\":[";
    bool first = true;
    for (const auto & [c,candidate_roots] : candidates) {
        if (!first) out += ',';
        first = false;
        out += "{\"lemma\":"+q(c.first)+",\"pos\":"+q(c.second)+",\"lemmaMatches\":"+
            lexical_json(lexicon,lexicon.lookup("ar",c.first,LexiconQuery::Lemma));
        if (c.second == "verb") out += ",\"masdarCandidates\":"+
            masdar_candidates(lexicon,c.first,candidate_roots);
        out += ",\"generated\":{";
        if (c.second == "verb") {
            out += "\"past\":"+generate(morph,c.first,R"({"pos":"verb","asp":"p","per":"3","num":"s","gen":"m","vox":"a"})")+
                ",\"present\":"+generate(morph,c.first,R"({"pos":"verb","asp":"i","per":"3","num":"s","gen":"m","vox":"a","mod":"i"})")+
                ",\"imperative\":"+generate(morph,c.first,R"({"pos":"verb","asp":"c","per":"2","num":"s","gen":"m","mod":"i"})");
        } else if (c.second == "noun" || c.second == "adj") {
            out += "\"plural\":"+generate(morph,c.first,"{\"pos\":"+q(c.second)+",\"num\":\"p\"}");
        }
        out += "}}";
    }
    out += "],\"rootFamilies\":["; first = true;
    for (const auto & root : roots) {
        if (!first) out += ',';
        first = false;
        out += "{\"root\":"+q(root)+",\"matches\":"+lexical_json(lexicon,lexicon.lookup("ar",root,LexiconQuery::Root))+"}";
    }
    return out + "]}";
}
}
