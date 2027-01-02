// Experimental, normalized Arabic reports only. Run both native Q8 models.
#include "diacritizer.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
using namespace std;
using Features = array<double, 15>;
using Counts = array<unsigned, 15>;
using Engine = unique_ptr<crispembed_diacritizer, decltype(&crispembed_diacritizer_close)>;
using Prior = map<string, vector<Counts>>;

void require(bool ok, const char *reason) {
    if (!ok) throw runtime_error(reason);
}

Engine open_engine(const char *file) {
    char error[512] = {};
    auto *model = crispembed_diacritizer_open(file, 1, error, sizeof(error));
    if (!model) throw runtime_error(error);
    return Engine(model, crispembed_diacritizer_close);
}

struct Result {
    crispembed_diacritizer_result data{};
    Result(const Engine &engine, const string &text) {
        require(!crispembed_diacritizer_restore(engine.get(), text.data(), text.size(), 0, &data),
                "restoration failed");
    }
    Result(const Result &) = delete;
    ~Result() { crispembed_diacritizer_result_free(&data); }
    string reading(size_t i) const {
        auto &v = data.letters[i];
        return string(data.text + v.output_offset, v.output_length);
    }
    double prob(size_t i) const { return data.letters[i].probability; }
};

int label(const string &word) {
    static const array<string, 15> labels = {"", "َ", "ُ", "ِ", "ْ", "ً", "ٌ", "ٍ",
                                             "ّ", "َّ", "ُّ", "ِّ", "ًّ", "ٌّ", "ٍّ"};
    string vowel, shadda;
    for (size_t j = 2; j < word.size(); j += 2) {
        string c = word.substr(j, 2);
        if (c == "ّ") shadda = c;
        else if (c != "ٰ") vowel += c;
    }
    auto it = find(labels.begin(), labels.end(), shadda + vowel);
    return it == labels.end() ? -100 : int(it - labels.begin());
}

double logit(double p) {
    return log(max(p, .0001) / max(1-p, .0001));
}

struct Selector {
    Features weights;
    Prior prior;

    explicit Selector(const char *path) {
        ifstream input(path);
        string version;
        require(bool(input >> version) && version == "crispnlp-vowels-1", "unknown version");
        for (auto &v : weights) require(bool(input >> v) && isfinite(v), "invalid parameters");
        for (string word; input >> word;) {
            require(word.size() % 2 == 0 && word.size() <= 512, "invalid key");
            auto &rows = prior[word];
            require(rows.empty(), "duplicate key");
            rows.resize(word.size()/2);
            for (auto &row : rows)
                for (auto &value : row) require(bool(input >> value), "missing count");
        }
        require(input.eof() && !prior.empty(), "missing lexical counts");
    }

    string apply(const string &text, const Result &a, const Result &b) const {
        size_t n = a.data.letter_count;
        require(n == b.data.letter_count, "letter count mismatch");
        string output;
        size_t start = 0, index = 0;
        while (start < text.size()) {
            if (text[start] == ' ') { output += ' '; ++start; continue; }
            size_t stop = min(text.size(), text.find(' ', start));
            size_t count = (stop - start)/2;
            require(count && index + count <= n && count*2 == stop-start, "expected unpointed Arabic");
            auto found = prior.find(text.substr(start, stop-start));
            double min_a = 1, min_b = 1, differences = 0;
            vector<pair<int, int>> labels;
            for (size_t j = 0; j < count; ++j) {
                size_t i = index+j;
                for (const Result *r : {&a, &b}) {
                    auto &v = r->data.letters[i];
                    require(v.input_offset == start+2*j && v.input_length == 2 &&
                            r->reading(i).substr(0, 2) == text.substr(start+2*j, 2), "alignment mismatch");
                }
                labels.emplace_back(label(a.reading(i)), label(b.reading(i)));
                differences += labels.back().first != labels.back().second;
                min_a = min(min_a, a.prob(i));
                min_b = min(min_b, b.prob(i));
            }
            for (size_t j = 0; j < count; ++j) {
                size_t i = index+j;
                auto [x, y] = labels[j];
                if (x == y) { output += a.reading(i); continue; }
                auto support = [&](int v) {
                    if (v < 0 || found == prior.end()) return 0.;
                    return log1p(double(found->second[j][v]));
                };
                double last = (j+1 == count), p = logit(a.prob(i)), q = logit(b.prob(i));
                Features values = {1, last, p, q, min_a, min_b, p*last, q*last,
                                   double(x == 0), double(y == 0), double(x >= 8), double(y >= 8),
                                   support(x), support(y), differences/count};
                double z = inner_product(values.begin(), values.end(), weights.begin(), 0.);
                output += z > 0 ? b.reading(i) : a.reading(i);
            }
            start = stop;
            index += count;
        }
        require(index == n, "unused letters");
        return output;
    }
};
} // namespace

int main(int argc, char **argv) {
    try {
        bool tagged = argc == 5 && string(argv[4]) == "--by-reader";
        require(argc == 4 || tagged, "usage: crispnlp-combine ICHKIL PILOT SELECTOR [--by-reader]");
        auto a = open_engine(argv[1]), b = open_engine(argv[2]);
        Selector model(argv[3]);
        for (string line; getline(cin, line);) {
            bool combine = true;
            if (tagged) {
                auto split = line.find('\t');
                require(split != string::npos && split > 0, "expected reader id and tab");
                auto id = line.substr(0, split);
                line.erase(0, split + 1);
                combine = false;
                for (int i = 2; i <= 4; ++i)
                    combine |= id == "al-kulayni/al-kafi-vol-2-book-" + to_string(i) + "/thaqalayn/ar-vocalized";
            }
            Result first(a, line);
            if (combine) cout << model.apply(line, first, Result(b, line));
            else cout << first.data.text;
            cout << '\n';
        }
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 2;
    }
}
