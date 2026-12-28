#pragma once
#include <string>
#include "crispnlp/lexicon.h"

struct crispembed_ar_morph;
namespace crispnlp {
// Combines ABI 4 analyses and generated principal forms with separately
// evidenced lexical matches. Caller owns the already verified morphology DB
// and lexical packs. No network, disambiguator, or implicit fallback.
std::string arabic_dictionary_json(const crispembed_ar_morph & morph,
                                   const LexicalReader & lexicon, const std::string & word);
}
