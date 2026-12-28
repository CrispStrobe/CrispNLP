#include "crispnlp/lexicon.h"
#include <fstream>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
    using namespace crispnlp;
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "crispnlp-lexicon LANG form|lemma|root QUERY PACK [PACK ...] [--exact] [--tier-b]\n";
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
        Lexicon lexicon;
        for (auto & path : paths) {
            std::ifstream input(path,std::ios::binary);
            if (!input) throw std::runtime_error("cannot open " + path);
            lexicon.load(input,tier);
        }
        std::cout << lexical_json(lexicon,lexicon.lookup(argv[1],argv[3],kind,fold)) << '\n';
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
