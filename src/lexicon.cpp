#include "crispnlp/lexicon.h"
#include <algorithm>
#include <cstdint>
#include <istream>
#include <set>
#include <stdexcept>
#include <tuple>

namespace crispnlp {
namespace {
void require(bool ok, const std::string & message) {
    if (!ok) throw std::invalid_argument("lexicon: " + message);
}
bool in(const std::string & value, std::initializer_list<const char *> candidates) {
    for (auto candidate : candidates)
        if (value == candidate) return true;
    return false;
}
bool lower_hex(const std::string & s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}
bool identifier(const std::string & s) {
    return !s.empty() && s.size() <= 256 &&
           s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-") == std::string::npos;
}
bool url(const std::string & s) {
    return s.rfind("https://", 0) == 0 && s.size() > 8 && s.find(' ') == std::string::npos;
}
uint32_t scalar(const std::string & s, size_t & i) {
    auto byte = [&](size_t n) { return static_cast<unsigned char>(s[n]); };
    unsigned a = byte(i++);
    if (a < 0x80) return a;
    unsigned count = a >= 0xc2 && a <= 0xdf ? 1 : a >= 0xe0 && a <= 0xef ? 2 : a >= 0xf0 && a <= 0xf4 ? 3 : 0;
    require(count && count <= s.size() - i, "invalid UTF-8");
    uint32_t cp = a & (0x7f >> (count + 1));
    for (unsigned j = 0; j < count; ++j) {
        unsigned b = byte(i++);
        require((b & 0xc0) == 0x80, "invalid UTF-8");
        cp = (cp << 6) | (b & 0x3f);
    }
    require(cp >= (count == 1 ? 0x80u : count == 2 ? 0x800u : 0x10000u) &&
                cp <= 0x10ffff && !(cp >= 0xd800 && cp <= 0xdfff), "invalid UTF-8");
    return cp;
}
void validate(const std::string & s) {
    for (size_t i = 0; i < s.size();) {
        auto cp = scalar(s, i);
        require(cp >= 32 && cp != 127, "control character in field");
    }
}
std::vector<std::string> split(const std::string & line) {
    std::vector<std::string> fields;
    size_t start = 0;
    for (;;) {
        size_t end = line.find('\t', start);
        fields.push_back(line.substr(start, end == std::string::npos ? end : end - start));
        validate(fields.back());
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return fields;
}
std::string key(const std::string & language, const std::string & value) {
    return language + "\t" + value;
}
bool evidence(const std::string & s) {
    return in(s, {"attested", "reviewed", "generated", "predicted", "unreviewed"});
}
std::string quote(const std::string & text) {
    std::string out = "\"";
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        if (c < 32) {
            static const char * hex = "0123456789abcdef";
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        } else out += static_cast<char>(c);
    }
    return out + '"';
}
} // namespace

LexiconTier lexical_license_tier(const std::string & l) {
    if (in(l, {"MIT","BSD-2-Clause","BSD-3-Clause","Apache-2.0","MPL-2.0","CC0-1.0","PDM-1.0",
               "CC-BY-2.0","CC-BY-2.0-FR","CC-BY-3.0","CC-BY-4.0"})) return LexiconTier::A;
    if (in(l, {"CC-BY-SA-3.0","CC-BY-SA-3.0-US","CC-BY-SA-4.0","CC-BY-NC-3.0","CC-BY-NC-4.0",
               "CC-BY-NC-SA-3.0","CC-BY-NC-SA-4.0","GPL-2.0-only","GPL-2.0-or-later",
               "GPL-3.0-only","GPL-3.0-or-later","LGPL-2.1-only","LGPL-3.0-only"})) return LexiconTier::B;
    throw std::invalid_argument("lexicon: unknown or excluded licence: " + l);
}

std::string lexical_fold(const std::string & language, const std::string & word) {
    std::string out;
    for (size_t i = 0; i < word.size();) {
        auto begin = i;
        auto cp = scalar(word, i);
        require(cp >= 32 && cp != 127, "control character in query");
        if (language == "ar" &&
            ((cp >= 0x0610 && cp <= 0x061a) || (cp >= 0x064b && cp <= 0x0652) ||
             (cp >= 0x0656 && cp <= 0x065f) || cp == 0x0670 || cp == 0x0640 ||
             (cp >= 0x06d6 && cp <= 0x06dc) || (cp >= 0x06df && cp <= 0x06e4) ||
             (cp >= 0x06e7 && cp <= 0x06e8) || (cp >= 0x06ea && cp <= 0x06ed))) continue;
        if (language == "ar" && cp == 0x0671) out += "ا"; // orthographic wasla
        else out.append(word, begin, i - begin);
    }
    return out;
}

void Lexicon::load(std::istream & input, LexiconTier maximum) {
    std::string line;
    size_t n = 0;
    Pack pack;
    while (std::getline(input, line)) {
        ++n;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        require(line.size() <= 1024 * 1024, "line too long");
        auto f = split(line);
        auto count = [&](size_t size) { require(f.size() == size, "wrong field count on line " + std::to_string(n)); };
        if (n == 1) {
            count(2);
            require(f[0] == "CRISP-LEXICON" && f[1] == "1", "unsupported format");
        } else if (n == 2) {
            count(9);
            require(f[0] == "source" && identifier(f[1]) && identifier(f[2]) &&
                    url(f[4]) && !f[5].empty() && lower_hex(f[6]) && !f[7].empty() &&
                    url(f[8]), "invalid source declaration");
            require(maximum == LexiconTier::B || lexical_license_tier(f[3]) == LexiconTier::A,
                    "Tier B pack requires explicit opt-in");
            lexical_license_tier(f[3]);
            require(!source(f[1]), "duplicate source ID");
            pack.source = {f[1],f[2],f[3],f[4],f[5],f[6],f[7],f[8]};
        } else if (f[0] == "entry") {
            count(7);
            require(identifier(f[1]) && !f[2].empty() && !f[4].empty() && !f[6].empty(),
                    "entry missing identity, lemma, POS or reference");
            require(!lexical_fold(pack.source.language, f[2]).empty(), "empty folded lemma");
            if (!f[3].empty()) require(!lexical_fold(pack.source.language, f[3]).empty(), "empty folded root");
            LexicalEntry e;
            e.id=f[1]; e.lemma=f[2]; e.root=f[3]; e.pos=f[4]; e.pattern=f[5]; e.reference=f[6];
            require(pack.entries.emplace(e.id, e).second, "duplicate entry ID");
        } else {
            require(f.size() >= 2, "missing entry ID");
            auto it = pack.entries.find(f[1]);
            require(it != pack.entries.end(), "unknown entry ID");
            auto & e = it->second;
            if (f[0] == "form") {
                count(7);
                require(!f[2].empty() && !f[3].empty() && !lexical_fold(pack.source.language,f[3]).empty() &&
                        evidence(f[5]) && !f[6].empty(), "invalid form");
                e.forms.push_back({f[2],f[3],f[4],f[5],f[6]});
            } else if (f[0] == "definition") {
                count(6);
                require(identifier(f[2]) && !f[3].empty() && evidence(f[4]) && !f[5].empty(), "invalid definition");
                e.definitions.push_back({f[2],f[3],f[4],f[5]});
            } else if (f[0] == "relation") {
                count(5);
                require(!f[2].empty() && identifier(f[3]) && !f[4].empty(), "invalid relation");
                e.relations.push_back({f[2],f[3],f[4]});
            } else if (f[0] == "example") {
                count(6);
                require(!f[2].empty() && !f[3].empty() && (f[4].empty() == f[5].empty()) &&
                        (f[5].empty() || identifier(f[5])), "invalid example");
                e.examples.push_back({f[2],f[3],f[4],f[5]});
            } else throw std::invalid_argument("lexicon: unknown record on line " + std::to_string(n));
        }
    }
    require(!input.bad() && n >= 3 && !pack.entries.empty(), "empty or unreadable pack");
    for (const auto & item : pack.entries)
        for (const auto & relation : item.second.relations)
            require(pack.entries.count(relation.target) != 0, "dangling relation");
    // All validation is complete before modifying the live index.
    const std::string id = pack.source.id, lang = pack.source.language;
    auto add = [&](LexiconQuery query, const std::string & value, const std::string & entry_id) {
        if (value.empty()) return;
        auto i = static_cast<unsigned>(query);
        exact[i][key(lang,value)].push_back({id,entry_id,LexiconMatchKind::Exact});
        auto f = lexical_fold(lang,value);
        if (!f.empty()) folded[i][key(lang,f)].push_back({id,entry_id,LexiconMatchKind::Folded});
    };
    for (const auto & item : pack.entries) {
        const auto & e = item.second;
        add(LexiconQuery::Lemma,e.lemma,e.id);
        add(LexiconQuery::Form,e.lemma,e.id);
        add(LexiconQuery::Root,e.root,e.id);
        for (const auto & f : e.forms) add(LexiconQuery::Form,f.surface,e.id);
    }
    packs.emplace(id,std::move(pack));
}

const LexicalSource * Lexicon::source(const std::string & id) const {
    auto it = packs.find(id);
    return it == packs.end() ? nullptr : &it->second.source;
}
const LexicalEntry * Lexicon::entry(const std::string & source_id, const std::string & id) const {
    auto p = packs.find(source_id);
    if (p == packs.end()) return nullptr;
    auto it = p->second.entries.find(id);
    return it == p->second.entries.end() ? nullptr : &it->second;
}
std::optional<LexicalEntry> Lexicon::find_entry(const std::string & source_id,const std::string & id) const {
    auto e = entry(source_id,id);
    return e ? std::optional<LexicalEntry>(*e) : std::nullopt;
}
std::optional<LexicalHead> Lexicon::find_head(const std::string & source_id,const std::string & id) const {
    auto e = entry(source_id,id);
    if (!e) return std::nullopt;
    return LexicalHead{e->lemma,e->pos};
}
std::vector<std::string> Lexicon::source_ids() const {
    std::vector<std::string> out;
    for (const auto & p : packs) out.push_back(p.first);
    return out;
}
size_t Lexicon::entry_count() const {
    size_t n = 0;
    for (const auto & p : packs) n += p.second.entries.size();
    return n;
}
std::vector<LexicalMatch> Lexicon::lookup(const std::string & lang, const std::string & q,
                                       LexiconQuery field, bool fold) const {
    auto normalized = lexical_fold(lang,q);
    if (normalized.empty()) return {};
    auto i = static_cast<unsigned>(field);
    require(i < 3, "invalid query field");
    std::vector<LexicalMatch> result;
    std::set<std::pair<std::string,std::string>> seen;
    auto collect = [&](const Index & idx, const std::string & value) {
        auto it = idx.find(key(lang,value));
        if (it == idx.end()) return;
        for (const auto & m : it->second)
            if (seen.emplace(m.source,m.id).second) result.push_back(m);
    };
    collect(exact[i],q);
    if (fold) collect(folded[i],normalized);
    std::sort(result.begin(),result.end(),[](const auto & a,const auto & b) {
        return std::tie(a.kind,a.source,a.id) < std::tie(b.kind,b.source,b.id);
    });
    return result;
}

std::string lexical_json(const LexicalReader & lexicon,const std::vector<LexicalMatch> & matches) {
    std::string out = "[";
    auto prop = [](const char * name,const std::string & value) {return quote(name) + ":" + quote(value);};
    for (const auto & m : matches) {
        auto e = lexicon.find_entry(m.source,m.id);
        auto s = lexicon.source(m.source);
        require(e && s,"invalid match");
        if (out.size() > 1) out += ',';
        out += "{" + prop("id",e->id) + "," + prop("lemma",e->lemma) + "," + prop("root",e->root) +
               "," + prop("pos",e->pos) + "," + prop("pattern",e->pattern) + "," + prop("reference",e->reference) +
               "," + prop("match",m.kind == LexiconMatchKind::Exact ? "exact" : "folded") +
               ",\"source\":{" + prop("id",s->id) + "," + prop("language",s->language) + "," + prop("license",s->license) +
               "," + prop("url",s->url) + "," + prop("revision",s->revision) + "," + prop("sha256",s->sha256) +
               "," + prop("attribution",s->attribution) + "," + prop("licenseUrl",s->license_url) + "}";
        auto array = [&](const std::string & name,const auto & values,auto encode) {
            out += "," + quote(name) + ":[";
            bool first = true;
            for (const auto & v : values) {
                if (!first) out += ',';
                first = false;
                out += "{" + encode(v) + "}";
            }
            out += "]";
        };
        array("forms",e->forms,[&](const auto & v) {return prop("kind",v.kind)+","+prop("surface",v.surface)+","+prop("features",v.features)+","+prop("evidence",v.evidence)+","+prop("reference",v.reference);});
        array("definitions",e->definitions,[&](const auto & v) {return prop("language",v.language)+","+prop("text",v.text)+","+prop("evidence",v.evidence)+","+prop("reference",v.reference);});
        array("relations",e->relations,[&](const auto & v) {auto target = lexicon.find_head(m.source,v.target); require(target.has_value(),"invalid relation target"); return prop("kind",v.kind)+","+prop("target",v.target)+","+prop("targetLemma",target->lemma)+","+prop("targetPos",target->pos)+","+prop("reference",v.reference);});
        array("examples",e->examples,[&](const auto & v) {return prop("text",v.text)+","+prop("reference",v.reference)+","+prop("translation",v.translation)+","+prop("translationLanguage",v.translation_language);});
        out += "}";
    }
    return out + "]";
}

} // namespace crispnlp
