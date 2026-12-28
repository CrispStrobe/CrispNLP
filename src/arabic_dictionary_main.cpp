#include "crispnlp/arabic_dictionary.h"
#include "arabic_morph.h"
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
int main(int argc, char ** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "crispnlp-arabic-dictionary --manifest|--db PATH SHA256 WORD PACK [PACK ...]\n";
            return 0;
        }
        if (argc < 6) throw std::invalid_argument("expected --manifest or --db, trusted SHA256, word and lexical pack");
        std::string kind = argv[1];
        if (kind != "--manifest" && kind != "--db") throw std::invalid_argument("expected --manifest or --db");
        char error[512] = {};
        auto open = kind == "--manifest" ? crispembed_ar_morph_open : crispembed_ar_morph_open_db;
        std::unique_ptr<crispembed_ar_morph,decltype(&crispembed_ar_morph_free)> morph(
            open(argv[2],argv[3],CRISPEMBED_AR_MORPH_BACKOFF_NONE,error,sizeof(error)),crispembed_ar_morph_free);
        if (!morph) throw std::runtime_error(error);
        crispnlp::Lexicon lexicon;
        for (int i = 5; i < argc; ++i) {
            std::ifstream input(argv[i],std::ios::binary);
            if (!input) throw std::runtime_error(std::string("cannot open ")+argv[i]);
            lexicon.load(input); // Tier A only; opt-in overlays belong in app policy.
        }
        std::cout << crispnlp::arabic_dictionary_json(*morph,lexicon,argv[4]) << '\n';
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
