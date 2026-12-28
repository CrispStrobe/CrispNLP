#include "crispnlp/arabic_dictionary.h"
#include "arabic_morph.h"
#include "core/json.h"
#include "core/json_value.h"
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
    std::set<std::pair<std::string,std::string>> candidates;
    std::set<std::string> roots;
    for (const auto & a : analysis.a) {
        auto lemma = field(a,"lex"), pos = field(a,"pos"), root = family_root(field(a,"root"));
        if (!lemma.empty() && !pos.empty()) candidates.emplace(lemma,pos);
        if (!root.empty()) roots.insert(root);
    }
    if (candidates.size() > 128 || roots.size() > 128) throw std::runtime_error("too many candidates; refine query");
    std::string out = "{\"word\":"+q(word)+",\"morphologySource\":"+crispembed_ar_morph_info(&morph)+
        ",\"analyses\":"+raw+",\"writtenFormMatches\":"+lexical_json(lexicon,lexicon.lookup("ar",word))+",\"candidates\":[";
    bool first = true;
    for (const auto & c : candidates) {
        if (!first) out += ',';
        first = false;
        out += "{\"lemma\":"+q(c.first)+",\"pos\":"+q(c.second)+",\"lemmaMatches\":"+
            lexical_json(lexicon,lexicon.lookup("ar",c.first,LexiconQuery::Lemma))+",\"generated\":{";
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
