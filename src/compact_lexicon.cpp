#include "crispnlp/lexicon.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>

namespace crispnlp {
namespace {
constexpr char magic[] = "CRLEX2\r\n";
constexpr uint64_t header_size = 160;
constexpr uint64_t max_record = 16 * 1024 * 1024;
constexpr uint64_t max_string = 1024 * 1024;
constexpr uint64_t max_postings = 1000000;
void check(bool yes,const char * why) {
    if (!yes) throw std::invalid_argument(std::string("compact lexicon: ")+why);
}
void put32(std::ostream & o,uint32_t x) {
    char b[4]; for (unsigned i=0;i<4;++i) b[i]=static_cast<char>(x>>(8*i)); o.write(b,4);
}
void put64(std::ostream & o,uint64_t x) {
    char b[8]; for (unsigned i=0;i<8;++i) b[i]=static_cast<char>(x>>(8*i)); o.write(b,8);
}
uint32_t get32(const char * b) {
    uint32_t x=0; for (unsigned i=0;i<4;++i) x |= uint32_t(static_cast<unsigned char>(b[i]))<<(8*i); return x;
}
uint64_t get64(const char * b) {
    uint64_t x=0; for (unsigned i=0;i<8;++i) x |= uint64_t(static_cast<unsigned char>(b[i]))<<(8*i); return x;
}
uint32_t narrow(uint64_t n) {
    check(n<=std::numeric_limits<uint32_t>::max(),"32-bit count overflow"); return static_cast<uint32_t>(n);
}
std::array<const std::string *,8> source_fields(const LexicalSource & s) {
    return {&s.id,&s.language,&s.license,&s.url,&s.revision,&s.sha256,&s.attribution,&s.license_url};
}
// All strings in each entry, in the same order as the record layout.
template<class F> void strings_of(const LexicalEntry & e,F fn) {
    for (auto s : {&e.id,&e.lemma,&e.root,&e.pos,&e.pattern,&e.reference}) fn(*s);
    for (const auto & x:e.forms) for(auto s:{&x.kind,&x.surface,&x.features,&x.evidence,&x.reference}) fn(*s);
    for (const auto & x:e.definitions) for(auto s:{&x.language,&x.text,&x.evidence,&x.reference}) fn(*s);
    for (const auto & x:e.relations) for(auto s:{&x.kind,&x.target,&x.reference}) fn(*s);
    for (const auto & x:e.examples) for(auto s:{&x.text,&x.reference,&x.translation,&x.translation_language}) fn(*s);
}
uint64_t record_size(const LexicalEntry & e) {
    return 40 + 20*uint64_t(e.forms.size()) + 16*uint64_t(e.definitions.size()) +
                   12*uint64_t(e.relations.size()) + 16*uint64_t(e.examples.size());
}
struct Dir { uint32_t key, count; uint64_t offset; };
struct Section { uint64_t offset=0, count=0; };
bool ident(const std::string & s) {
    return !s.empty() && s.size()<=256 && s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-")==std::string::npos;
}
bool web_url(const std::string & s) { return s.size()>8 && s.rfind("https://",0)==0 && s.find(' ')==std::string::npos; }
void validate_source(const LexicalSource & s,LexiconTier maximum) {
    check(ident(s.id)&&ident(s.language)&&web_url(s.url)&&web_url(s.license_url)&&!s.revision.empty()&&
          s.sha256.size()==64&&s.sha256.find_first_not_of("0123456789abcdef")==std::string::npos&&!s.attribution.empty(),"bad source metadata");
    const auto tier=lexical_license_tier(s.license);
    check(tier==LexiconTier::A||maximum==LexiconTier::B,"Tier B pack requires explicit opt-in");
}
void order(std::vector<LexicalMatch> & out) {
    std::sort(out.begin(),out.end(),[](const auto & a,const auto & b){return std::tie(a.kind,a.source,a.id)<std::tie(b.kind,b.source,b.id);});
}
}

void Lexicon::write_compact(const std::string & id,std::ostream & out) const {
    auto it=packs.find(id); check(it!=packs.end(),"unknown source");
    const auto & pack=it->second;
    struct Group { std::string key; std::vector<uint32_t> posts; };
    std::array<std::vector<Group>,6> groups;
    std::map<std::string,uint32_t> pool, ord;
    auto intern=[&](const std::string & s){check(s.size()<=max_string,"oversized string");pool.emplace(s,0);};
    for (auto s:source_fields(pack.source)) intern(*s);
    uint32_t j=0;
    for (const auto & e:pack.entries) {
        check(record_size(e.second)<=max_record,"oversized entry");
        ord.emplace(e.first,j++); strings_of(e.second,intern);
    }
    for (unsigned k=0;k<6;++k) {
        const auto & idx=k<3?exact[k]:folded[k-3];
        const auto prefix=pack.source.language+'\t';
        for (auto iter=idx.lower_bound(prefix);iter!=idx.end()&&iter->first.compare(0,prefix.size(),prefix)==0;++iter) {
            Group g{iter->first.substr(prefix.size()),{}};
            for (const auto & m:iter->second) if (m.source==id) g.posts.push_back(ord.at(m.id));
            if (g.posts.empty()) continue;
            std::sort(g.posts.begin(),g.posts.end()); g.posts.erase(std::unique(g.posts.begin(),g.posts.end()),g.posts.end());
            check(g.posts.size()<=max_postings,"oversized posting list"); intern(g.key); groups[k].push_back(std::move(g));
        }
    }
    narrow(pool.size()); narrow(pack.entries.size());
    j=0; for (auto & s:pool) s.second=j++;
    auto sid=[&](const std::string & s){return pool.at(s);};
    const uint64_t source_off=header_size, strings_off=source_off+32,
        entries_off=strings_off+8*(uint64_t(pool.size())+1);
    uint64_t cursor=entries_off+16*uint64_t(pack.entries.size());
    std::array<Section,6> secs; for (unsigned k=0;k<6;++k) {
        secs[k]={cursor,groups[k].size()}; cursor+=16*secs[k].count;
    }
    const uint64_t string_data=cursor;
    for (const auto & s:pool) cursor+=s.first.size();
    const uint64_t entry_data=cursor;
    for (const auto & e:pack.entries) cursor+=record_size(e.second);
    const uint64_t post_data=cursor;
    for (const auto & gs:groups) for (const auto & g:gs) cursor+=4*uint64_t(g.posts.size());
    out.write(magic,8); put32(out,2); put32(out,header_size); put64(out,cursor);
    put64(out,pool.size()); put64(out,pack.entries.size()); put64(out,strings_off); put64(out,entries_off); put64(out,source_off);
    for (const auto & s:secs) {put64(out,s.offset);put64(out,s.count);}
    for (auto s:source_fields(pack.source)) put32(out,sid(*s));
    cursor=string_data; for (const auto & s:pool) {put64(out,cursor);cursor+=s.first.size();} put64(out,cursor);
    cursor=entry_data; for (const auto & e:pack.entries) {put32(out,sid(e.first));put32(out,narrow(record_size(e.second)));put64(out,cursor);cursor+=record_size(e.second);}
    cursor=post_data; for (const auto & gs:groups) for (const auto & g:gs) {put32(out,sid(g.key));put32(out,narrow(g.posts.size()));put64(out,cursor);cursor+=4*uint64_t(g.posts.size());}
    for (const auto & s:pool) out.write(s.first.data(),static_cast<std::streamsize>(s.first.size()));
    for (const auto & e:pack.entries) {
        const auto & v=e.second; put32(out,narrow(v.forms.size()));put32(out,narrow(v.definitions.size()));put32(out,narrow(v.relations.size()));put32(out,narrow(v.examples.size()));
        strings_of(v,[&](const std::string & s){put32(out,sid(s));});
    }
    for (const auto & gs:groups) for (const auto & g:gs) for (auto x:g.posts) put32(out,x);
    check(bool(out),"output write failed");
}

struct CompactLexicon::Impl {
    mutable std::ifstream file;
    mutable std::mutex mutex;
    uint64_t size=0, ns=0, ne=0, sd=0, ed=0, strings_begin=0, strings_end=0, entries_end=0;
    std::array<Section,6> sections;
    LexicalSource source;
    std::string read(uint64_t offset,uint64_t n) const {
        check(offset<=size&&n<=size-offset&&n<=max_record,"read outside bounds");
        std::string v(static_cast<size_t>(n),'\0');
        if (!n) return v;
        std::lock_guard<std::mutex> guard(mutex);
        file.clear(); file.seekg(static_cast<std::streamoff>(offset)); file.read(&v[0],static_cast<std::streamsize>(n));
        check(bool(file),"short read"); return v;
    }
    std::string str(uint32_t id) const {
        check(id<ns,"invalid string ID"); auto d=read(sd+8*uint64_t(id),16);
        auto a=get64(d.data()), b=get64(d.data()+8);
        check(a>=strings_begin&&b>=a&&b<=strings_end&&b-a<=max_string,"invalid string range");
        auto s=read(a,b-a); (void)lexical_fold("",s); return s;
    }
    Dir dir(uint64_t base,uint64_t n,uint64_t i) const {
        check(i<n,"invalid directory index"); auto d=read(base+16*i,16);
        Dir r{get32(d.data()),get32(d.data()+4),get64(d.data()+8)};
        check(r.key<ns,"invalid directory key"); return r;
    }
    Impl(const std::string & path,LexiconTier tier):file(path,std::ios::binary) {
        check(bool(file),"cannot open file"); file.seekg(0,std::ios::end); auto end=file.tellg();
        check(end>=static_cast<std::streamoff>(header_size),"truncated header"); size=static_cast<uint64_t>(end);
        auto h=read(0,header_size); const char * p=h.data();
        check(std::memcmp(p,magic,8)==0&&get32(p+8)==2&&get32(p+12)==header_size&&get64(p+16)==size,"unsupported format or size mismatch");
        ns=get64(p+24);ne=get64(p+32);sd=get64(p+40);ed=get64(p+48);auto so=get64(p+56);
        check(ns>0&&ns<=UINT32_MAX&&ne>0&&ne<=UINT32_MAX,"invalid counts");
        check(so==header_size&&sd==so+32&&ed==sd+8*(ns+1),"invalid directory offsets");
        uint64_t next=ed+16*ne;
        for (unsigned k=0;k<6;++k) {
            sections[k]={get64(p+64+16*k),get64(p+72+16*k)};
            check(sections[k].count<=UINT32_MAX&&sections[k].offset==next,"invalid index section");next+=16*sections[k].count;
        }
        check(next<=size,"truncated directories"); strings_begin=get64(read(sd,8).data());strings_end=get64(read(sd+8*ns,8).data());
        check(strings_begin==next&&strings_end>=strings_begin&&strings_end<=size,"bad string table");
        auto first=dir(ed,ne,0),last=dir(ed,ne,ne-1);
        check(first.offset==strings_end&&last.offset>=strings_end&&last.offset<=size&&last.count>=40&&last.count<=max_record&&last.count<=size-last.offset,"invalid entry section");
        entries_end=last.offset+last.count;
        auto s=read(so,32); const char * q=s.data();
        source={str(get32(q)),str(get32(q+4)),str(get32(q+8)),str(get32(q+12)),str(get32(q+16)),str(get32(q+20)),str(get32(q+24)),str(get32(q+28))};
        validate_source(source,tier);
    }
    std::optional<Dir> search(uint64_t base,uint64_t count,const std::string & key) const {
        uint64_t lo=0,hi=count;
        while(lo<hi) { auto m=lo+(hi-lo)/2; auto d=dir(base,count,m); auto s=str(d.key); if(s<key) lo=m+1; else hi=m; }
        if(lo==count) return std::nullopt;
        auto d=dir(base,count,lo); if(str(d.key)!=key) return std::nullopt; return d;
    }
    LexicalEntry decode(const Dir & d) const {
        check(d.offset>=strings_end&&d.offset<=entries_end&&d.count>=40&&d.count<=max_record&&d.count<=entries_end-d.offset,"bad entry extent");
        auto raw=read(d.offset,d.count); const char * p=raw.data();
        uint32_t nf=get32(p),nd=get32(p+4),nr=get32(p+8),nx=get32(p+12);
        check(40+20*uint64_t(nf)+16*uint64_t(nd)+12*uint64_t(nr)+16*uint64_t(nx)==d.count,"bad entry counts");
        check(nf<=max_postings&&nd<=max_postings&&nr<=max_postings&&nx<=max_postings,"too many records");
        size_t at=16; auto next=[&](){auto s=str(get32(p+at));at+=4;return s;};
        LexicalEntry e; e.id=next();e.lemma=next();e.root=next();e.pos=next();e.pattern=next();e.reference=next();
        check(e.id==str(d.key)&&ident(e.id)&&!e.lemma.empty()&&!e.pos.empty()&&!e.reference.empty(),"bad record identity");
        for(uint32_t i=0;i<nf;++i) e.forms.push_back({next(),next(),next(),next(),next()});
        for(uint32_t i=0;i<nd;++i) e.definitions.push_back({next(),next(),next(),next()});
        for(uint32_t i=0;i<nr;++i) e.relations.push_back({next(),next(),next()});
        for(uint32_t i=0;i<nx;++i) e.examples.push_back({next(),next(),next(),next()});
        return e;
    }
    void collect(unsigned k,const std::string & key,LexiconMatchKind kind,std::set<uint32_t> & seen,std::vector<LexicalMatch> & out) const {
        const auto & s=sections[k]; auto d=search(s.offset,s.count,key); if(!d)return;
        check(d->count>0&&d->count<=max_postings&&d->offset>=entries_end&&d->offset<=size&&4*uint64_t(d->count)<=size-d->offset,"bad posting extent");
        auto data=read(d->offset,4*uint64_t(d->count)); uint32_t prev=0;
        for(uint32_t i=0;i<d->count;++i) {
            auto idx=get32(data.data()+4*uint64_t(i)); check(idx<ne&&(!i||idx>prev),"invalid or unsorted posting");prev=idx;
            if(seen.insert(idx).second) out.push_back({source.id,str(dir(ed,ne,idx).key),kind});
        }
    }
};
CompactLexicon::CompactLexicon(const std::string & path,LexiconTier maximum):impl(std::make_unique<Impl>(path,maximum)){}
CompactLexicon::~CompactLexicon()=default;
const LexicalSource & CompactLexicon::metadata() const {return impl->source;}
const LexicalSource * CompactLexicon::source(const std::string & id) const {return id==impl->source.id?&impl->source:nullptr;}
std::optional<LexicalEntry> CompactLexicon::find_entry(const std::string & id,const std::string & entry) const {
    if(!source(id)) return std::nullopt;
    auto d=impl->search(impl->ed,impl->ne,entry);
    return d?std::optional<LexicalEntry>(impl->decode(*d)):std::nullopt;
}
std::optional<LexicalHead> CompactLexicon::find_head(const std::string & id,const std::string & entry) const {
    if(!source(id)) return std::nullopt;
    auto d=impl->search(impl->ed,impl->ne,entry);
    if(!d) return std::nullopt;
    check(d->offset>=impl->strings_end&&d->offset<=impl->entries_end&&d->count>=40&&d->count<=max_record&&d->count<=impl->entries_end-d->offset,"bad entry extent");
    const auto h=impl->read(d->offset,40);const char * p=h.data();
    check(40+20*uint64_t(get32(p))+16*uint64_t(get32(p+4))+12*uint64_t(get32(p+8))+16*uint64_t(get32(p+12))==d->count,"bad entry counts");
    check(impl->str(get32(p+16))==entry,"bad record identity");
    return LexicalHead{impl->str(get32(p+20)),impl->str(get32(p+28))};
}
size_t CompactLexicon::entry_count() const {return static_cast<size_t>(impl->ne);}
std::vector<LexicalMatch> CompactLexicon::lookup(const std::string & lang,const std::string & query,LexiconQuery field,bool fold) const {
    auto normalized=lexical_fold(lang,query); if(lang!=impl->source.language||normalized.empty()) return {};
    auto k=static_cast<unsigned>(field);check(k<3,"invalid query field");std::set<uint32_t> seen;std::vector<LexicalMatch> out;
    impl->collect(k,query,LexiconMatchKind::Exact,seen,out);if(fold)impl->collect(k+3,normalized,LexiconMatchKind::Folded,seen,out);order(out);return out;
}
void LexiconCollection::load_file(const std::string & path,LexiconTier tier) {
    std::ifstream in(path,std::ios::binary);check(bool(in),"cannot open pack");char h[8]={};in.read(h,8);
    std::unique_ptr<LexicalReader> pack;std::string id;
    if(in.gcount()==8&&std::memcmp(magic,h,8)==0) {auto c=std::make_unique<CompactLexicon>(path,tier);id=c->metadata().id;pack=std::move(c);}
    else {in.clear();in.seekg(0);auto t=std::make_unique<Lexicon>();t->load(in,tier);id=t->source_ids().at(0);pack=std::move(t);}
    check(!source(id),"duplicate source ID");packs.emplace(id,std::move(pack));
}
const LexicalSource * LexiconCollection::source(const std::string & id) const {auto p=packs.find(id);return p==packs.end()?nullptr:p->second->source(id);}
std::optional<LexicalEntry> LexiconCollection::find_entry(const std::string & source,const std::string & id) const {auto p=packs.find(source);return p==packs.end()?std::nullopt:p->second->find_entry(source,id);}
std::optional<LexicalHead> LexiconCollection::find_head(const std::string & source,const std::string & id) const {auto p=packs.find(source);return p==packs.end()?std::nullopt:p->second->find_head(source,id);}
size_t LexiconCollection::entry_count() const {size_t n=0;for(const auto & p:packs)n+=p.second->entry_count();return n;}
std::vector<LexicalMatch> LexiconCollection::lookup(const std::string & lang,const std::string & query,LexiconQuery kind,bool fold) const {
    std::vector<LexicalMatch> out;for(const auto & p:packs){auto r=p.second->lookup(lang,query,kind,fold);out.insert(out.end(),r.begin(),r.end());}order(out);return out;
}
}
