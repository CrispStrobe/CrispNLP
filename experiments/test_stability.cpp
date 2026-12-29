// Exhaust all small report subsets, using the native edition trainer and decoder.
#include "edition.h"
#include <iostream>

using namespace std;
struct Word {
    string text;
    edition::Tags compact, placed, gold;
};
using Report = vector<Word>;

edition::Tags tags(const string &digits, size_t n) {
    if (digits.size() != n || digits.find_first_not_of(edition::alphabet) != string::npos)
        throw runtime_error("invalid mark sequence");
    edition::Tags result;
    for (char c : digits)
        result.push_back(find(edition::alphabet, edition::alphabet+15, c)-edition::alphabet);
    return result;
}

Report read_report() {
    size_t count;
    if (!(cin >> count) || !count || count > 100000) throw runtime_error("invalid report");
    Report result;
    while (count--) {
        string w, a, b, g;
        if (!(cin >> w >> a >> b >> g)) throw runtime_error("missing word");
        size_t n = w.size()/2;
        result.push_back({w, tags(a, n), tags(b, n), tags(g, n)});
    }
    return result;
}

int main() {
    unsigned n;
    if (!(cin >> n) || n < 6 || n > 16) return 1;
    vector<Report> fit;
    for (unsigned i = 0; i < n; ++i) fit.push_back(read_report());
    const auto test = read_report();
    for (unsigned mask = 1; mask < (1u << n); ++mask) {
        unsigned count = 0;
        for (unsigned m = mask; m; m >>= 1) count += m&1;
        if (count != 1 && count != 3 && count != 5 && count != n) continue;
        edition::Trainer trainer;
        for (unsigned i = 0; i < n; ++i) {
            if (!(mask & (1u << i))) continue;
            for (auto &w : fit[i]) trainer.add(w.text, w.compact, w.placed, w.gold);
            trainer.end_report();
        }
        auto original = trainer.finish();
        auto stable = trainer.finish(true);
        auto evaluate = [&](const edition::Profile &profile) {
            size_t correct = 0;
            for (auto &w : test) {
                auto labels = profile.placed ? w.placed : w.compact;
                if (!profile.edits.empty()) profile.apply(w.text, labels);
                correct += labels == w.gold;
            }
            return correct;
        };
        auto direct = evaluate(original);
        auto cautious = stable.placed == original.placed ? direct : evaluate(stable);
        cout << mask << ' ' << original.placed << ' ' << stable.placed << ' '
             << direct << ' ' << cautious << '\n';
    }
}
