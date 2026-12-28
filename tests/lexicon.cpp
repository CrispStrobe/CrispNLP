#include "crispnlp/lexicon.h"
#include <iostream>
#include <filesystem>
#include <fstream>
#include <chrono>
#include <sstream>
#include <stdexcept>
using namespace crispnlp;
namespace {
void check(bool value) {
    if (!value) throw std::runtime_error("lexical contract failed");
}
std::string header(std::string id = "sample", std::string lang = "ar", std::string license = "CC-BY-4.0") {
    return "CRISP-LEXICON\t1\nsource\t"+id+"\t"+lang+"\t"+license+
           "\thttps://example.org/data\tv1\t" + std::string(64,'a') +
           "\tOriginal test examples\thttps://example.org/license\n";
}
void fails(Lexicon & lex,const std::string & input,LexiconTier tier = LexiconTier::A) {
    const auto n = lex.entry_count();
    std::istringstream stream(input);
    try {lex.load(stream,tier);} catch (const std::invalid_argument &) {
        check(lex.entry_count() == n);
        return;
    }
    throw std::runtime_error("accepted invalid pack");
}
}
int main() {
    try {
        Lexicon lex;
        std::istringstream sample(header()+
            "entry\tverb\tكَتَبَ\tكتب\tverb\tI\t1\n"
            "form\tverb\timperfect\tيَكْتُبُ\tPerson=3|Number=Sing\tgenerated\t2\n"
            "definition\tverb\ten\twrite\treviewed\t3\n"
            "entry\tnoun\tكِتَاب\tكتب\tnoun\t\t4\n"
            "form\tnoun\tplural\tكُتُب\tNumber=Plur\tattested\t5\n"
            "entry\tmasdar\tكِتَابَة\tكتب\tnoun\t\t6\n"
            "relation\tverb\tmasdar\tmasdar\t7\n"
            "entry\tweak\tقَالَ\tقول\tverb\tI\t8\n"
            "form\tweak\timperative\tقُلْ\tPerson=2\tgenerated\t9\n"
            "entry\twasla\tٱِسْتَغْفَرَ\tغفر\tverb\tX\t10\n"
            "example\tverb\tكَتَبَ زَيْدٌ.\tOriginal test example 11\tZayd wrote.\ten\n");
        lex.load(sample);
        check(lex.entry_count()==5);
        auto m = lex.lookup("ar","كتب");
        check(m.size()==2 && m[0].kind==LexiconMatchKind::Folded);
        check(lex.lookup("ar","كَتَبَ",LexiconQuery::Form,false).size()==1);
        check(lex.lookup("ar","كتب",LexiconQuery::Root).size()==3);
        check(lex.lookup("ar","كتب",LexiconQuery::Lemma).size()==1);
        check(lex.lookup("ar","يكتب").front().id=="verb");
        check(lex.lookup("ar","قل").front().id=="weak");
        check(lex.lookup("ar","استغفر").front().id=="wasla");
        check(lex.lookup("ar","نونه").empty());
        check(lex.lookup("ar","َ").empty());
        check(lexical_fold("ar","سَأَلَ")=="سأل");
        check(lexical_fold("ar","سُؤَال")=="سؤال");
        check(lexical_fold("ar","عَلَى")=="على");
        check(lexical_fold("ar","مَدْرَسَة")=="مدرسة");
        check(lexical_fold("ar","س\u0654")=="س\u0654");
        check(lexical_json(lex,lex.lookup("ar","يكتب")).find("generated")!=std::string::npos);
        check(lexical_json(lex,lex.lookup("ar","يكتب")).find("targetLemma")!=std::string::npos);
        check(lexical_json(lex,{} )=="[]");
        const std::string simple = "entry\tother\tλόγος\t\tnoun\t\t1\n";
        fails(lex,header("nd","grc","CC-BY-ND-4.0")+simple,LexiconTier::B);
        fails(lex,header("unknown","grc","research-only")+simple,LexiconTier::B);
        fails(lex,header("sa","grc","CC-BY-SA-4.0")+simple);
        fails(lex,header()+simple);
        fails(lex,header("dangling")+ "entry\ta\tكتب\tكتب\tnoun\t\t1\nrelation\ta\tderived\tmissing\t2\n");
        fails(lex,header("dup")+simple+simple);
        fails(lex,header("invalid")+ "entry\ta\t\xc0\x80\t\tnoun\t\t1\n");
        std::istringstream sa(header("sa","grc","CC-BY-SA-4.0")+simple);
        lex.load(sa,LexiconTier::B);
        check(lex.lookup("grc","λόγος").size()==1 && lex.lookup("ar","λόγος").empty());
        check(lex.lookup("grc","λογος").empty());
        // A file-backed pack must preserve *all* JSON evidence and match precedence.
        const auto temporary = std::filesystem::temp_directory_path() /
            ("crisp-lex-test-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directory(temporary);
        struct Cleanup { std::filesystem::path path; ~Cleanup(){std::error_code e;std::filesystem::remove_all(path,e);} } cleanup{temporary};
        const auto a=(temporary/"ar.clx").string(), b=(temporary/"grc.clx").string();
        auto write=[&](const std::string & source,const std::string & path) {
            std::ofstream out(path,std::ios::binary);lex.write_compact(source,out);
        };
        write("sample",a);write("sa",b);
        LexiconCollection collection; collection.load_file(a);
        bool rejected=false;try { collection.load_file(b); } catch(const std::invalid_argument &) {rejected=true;}
        check(rejected&&collection.entry_count()==5);
        collection.load_file(b,LexiconTier::B);
        rejected=false;try { collection.load_file(a); } catch(const std::invalid_argument &) {rejected=true;}
        check(rejected&&collection.entry_count()==6);
        for (auto q : {"كتب","كَتَبَ","يكتب","كُتُب","قول","قُلْ","استغفر","مجهول","َ","λόγος"})
            for (auto f : {LexiconQuery::Form,LexiconQuery::Lemma,LexiconQuery::Root})
                for (auto lang : {"ar","grc"}) for (bool fold : {false,true})
                    check(lexical_json(lex,lex.lookup(lang,q,f,fold))==lexical_json(collection,collection.lookup(lang,q,f,fold)));
        std::ostringstream bytes(std::ios::binary);lex.write_compact("sample",bytes);
        auto data=bytes.str();
        const auto broken=(temporary/"bad.clx").string();
        auto invalid_binary=[&](std::string value) {
            {std::ofstream f(broken,std::ios::binary);f.write(value.data(),static_cast<std::streamsize>(value.size()));}
            try{CompactLexicon x(broken); (void)x.lookup("ar","كتب");}catch(const std::invalid_argument &){return;}
            throw std::runtime_error("accepted malformed binary header or queried index");
        };
        invalid_binary(data.substr(0,100));
        invalid_binary(data.substr(0,data.size()-1));
        auto damaged=data; damaged[24]=static_cast<char>(255);damaged[25]=static_cast<char>(255);invalid_binary(damaged);
        damaged=data;damaged[8]=3;invalid_binary(damaged);
        // Bad exact form posting for the first key must fail if accessed.
        auto read64=[](const std::string & v,size_t n){uint64_t x=0;for(unsigned i=0;i<8;++i)x|=uint64_t(static_cast<unsigned char>(v[n+i]))<<(8*i);return x;};
        const auto keyDir=read64(data,64);const auto postOff=read64(data,keyDir+8);
        damaged=data;for(unsigned n=0;n<4;++n)damaged[postOff+n]=static_cast<char>(255);
        const auto badPost=(temporary/"bad-post.clx").string();
        {std::ofstream f(badPost,std::ios::binary);f.write(damaged.data(),static_cast<std::streamsize>(damaged.size()));}
        // At least one exact query reaches the corrupted posting list.
        rejected=false;try {CompactLexicon x(badPost);for(auto q:{"كَتَبَ","كِتَاب","كُتُب","كِتَابَة","قَالَ","قُلْ","يَكْتُبُ","ٱِسْتَغْفَرَ"}) (void)x.lookup("ar",q,LexiconQuery::Form,false);}catch(const std::invalid_argument &){rejected=true;}
        check(rejected);
        std::cout << "lexical contract passed\n";
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
