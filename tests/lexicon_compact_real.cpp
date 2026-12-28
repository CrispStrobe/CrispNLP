// Offline real-data parity. Run against explicit local validated text/binary packs.
#include "crispnlp/lexicon.h"
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
using namespace crispnlp;
int main(int argc,char ** argv) {
    try {
        if(argc!=3)throw std::invalid_argument("expected TEXT COMPACT");
        std::ifstream in(argv[1],std::ios::binary);Lexicon text;text.load(in);CompactLexicon binary(argv[2]);
        if(text.entry_count()!=binary.entry_count())throw std::runtime_error("entry count mismatch");
        const auto lang=binary.metadata().language;
        using Query=std::pair<LexiconQuery,std::string>;
        std::vector<Query> sample;std::mt19937 rng(1701);uint32_t seen=0;
        auto add=[&](LexiconQuery field,const std::string & q){
            if(q.empty())return;
            ++seen;
            if(sample.size()<96)sample.emplace_back(field,q);
            else {auto slot=rng()%seen;if(slot<sample.size())sample[slot]={field,q};}
        };
        in.clear();in.seekg(0);std::string line;
        while(std::getline(in,line)){
            std::vector<std::string> f;size_t p=0;
            while(p<=line.size()){auto n=line.find('\t',p);f.push_back(line.substr(p,n-p));if(n==std::string::npos)break;p=n+1;}
            if(f.size()==7&&f[0]=="entry"){add(LexiconQuery::Lemma,f[2]);add(LexiconQuery::Root,f[3]);}
            else if(f.size()==7&&f[0]=="form")add(LexiconQuery::Form,f[3]);
        }
        for(auto q:{"غفر","استغفر","قَالَ","قول","قُلْ","كتب","عقل","كِتَاب","غغغغغغغ"})for(auto f:{LexiconQuery::Form,LexiconQuery::Lemma,LexiconQuery::Root})sample.emplace_back(f,q);
        std::set<Query> unique;
        for(const auto & q:sample){unique.insert(q);unique.emplace(q.first,lexical_fold(lang,q.second));}
        size_t queries=0,matches=0;
        for(const auto & [f,q]:unique)for(bool fold:{false,true}){
            auto a=text.lookup(lang,q,f,fold),b=binary.lookup(lang,q,f,fold);
            if(lexical_json(text,a)!=lexical_json(binary,b))throw std::runtime_error("JSON mismatch: "+q);
            ++queries;matches+=a.size();
        }
        std::cout<<binary.metadata().id<<": "<<queries<<" queries exact JSON parity, "<<matches<<" returned records\n";
    } catch(const std::exception & e){std::cerr<<e.what()<<'\n';return 1;}
}
