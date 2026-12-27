#include "entities.h"
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace crispnlp;
using namespace std;

void check(bool valid) {
    if (!valid) throw runtime_error("entity test failed");
}

template <class F> void reject(F fn) {
    try {
        fn();
    } catch (const invalid_argument &) {
        return;
    }
    throw runtime_error("accepted invalid entity data");
}

int main() {
    // Invalid I-PER at start has by far the largest emission. The best
    // complete path begins B-PER even though B-LOC wins the first word.
    istringstream scores("CrispNLP-ner-1\tla\n"
                         "w=marcus\t0\t1\t90\t3\t0\t0\t0\n"
                         "w=tullius\t0\t0\t8\t0\t0\t0\t0\n"
                         "w=roma\t0\t0\t0\t6\t0\t0\t0\n");
    EntityModel model;
    model.load(scores, "la");
    auto spans = model.predict({ "", "marcus", "tullius", "roma" }, { 1, 4 });
    check(spans.size() == 2 && spans[0].begin == 1 && spans[0].end == 3 && spans[0].label == "PER");
    check(spans[1].begin == 3 && spans[1].end == 4 && spans[1].label == "LOC");
    // Code points, not bytes. The shorter overlapping label is suppressed.
    string example = R"({"text":"תל אביב","label":[[0,2,"PER"],[0,7,"GPE"]]})";
    auto fit = [&]() {
        istringstream in(example);
        ostringstream out;
        train_entities("he", in, out);
        return out.str();
    };
    string learned = fit();
    check(learned == fit());
    istringstream saved(learned);
    model.load(saved, "he");
    auto result = model.predict({ "תל", "אביב" }, { 0, 2 });
    check(result.size() == 1 && result.front().label == "LOC" && result.front().begin == 0 && result.front().end == 2);
    reject([&] {
        istringstream stale(learned);
        model.load(stale, "ar");
    });
    reject([&] {
        istringstream truncated("CrispNLP-ner-1\tla\nbias\t1\n");
        model.load(truncated, "la");
    });
    for (auto line : { R"({"text":"ابن","label":[[0,4,"PER"]]})", R"({"text":"ابن","label":[[1,2,"PER"]]})",
                       R"({"text":"ابن","label":[[2,1,"PER"]]})", R"({"text":"ابن","label":[]})" }) {
        reject([&] {
            istringstream input(line);
            ostringstream out;
            train_entities("ar", input, out);
        });
    }
    cout << "Entity contracts passed\n";
}
