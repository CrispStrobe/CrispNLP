#include "crispnlp/lexicon.h"
#include <fstream>
#include <filesystem>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
    using namespace crispnlp;
    try {
        if (argc >= 2 && std::string(argv[1]) == "--compact") {
            if (argc != 4 && !(argc == 5 && std::string(argv[4]) == "--tier-b"))
                throw std::invalid_argument("expected --compact INPUT OUTPUT [--tier-b]");
            std::ifstream in(argv[2],std::ios::binary);
            if (!in) throw std::runtime_error("cannot open text pack");
            Lexicon lexicon;
            lexicon.load(in,argc==5?LexiconTier::B:LexiconTier::A);
            std::filesystem::path target=argv[3],temp=target; temp+=".tmp";
            if (std::filesystem::exists(target)||std::filesystem::exists(temp))
                throw std::invalid_argument("output or temporary output already exists");
            try {
                std::ofstream out(temp,std::ios::binary);
                if (!out) throw std::runtime_error("cannot open compact output");
                lexicon.write_compact(lexicon.source_ids().at(0),out);
                out.close();
                if (!out) throw std::runtime_error("cannot close compact output");
                std::filesystem::rename(temp,target);
            } catch (...) {
                std::error_code ignored; std::filesystem::remove(temp,ignored); throw;
            }
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "crispnlp-lexicon LANG form|lemma|root QUERY PACK [PACK ...] [--exact] [--tier-b]\ncrispnlp-lexicon --compact INPUT OUTPUT [--tier-b]\n";
            return 0;
        }
        if (argc < 5) throw std::invalid_argument("expected language, query field, query and at least one pack");
        std::string field = argv[2];
        LexiconQuery kind;
        if (field == "form") kind = LexiconQuery::Form;
        else if (field == "lemma") kind = LexiconQuery::Lemma;
        else if (field == "root") kind = LexiconQuery::Root;
        else throw std::invalid_argument("unknown query field");
        LexiconTier tier = LexiconTier::A;
        bool fold = true;
        std::vector<std::string> paths;
        for (int i = 4; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--tier-b") tier = LexiconTier::B;
            else if (arg == "--exact") fold = false;
            else paths.push_back(arg);
        }
        if (paths.empty()) throw std::invalid_argument("missing pack");
        LexiconCollection lexicon;
        for (auto & path : paths) lexicon.load_file(path,tier);
        std::cout << lexical_json(lexicon,lexicon.lookup(argv[1],argv[3],kind,fold)) << '\n';
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
