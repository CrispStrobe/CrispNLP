// CPU reference for experimental crispnlp-marks GGUF files. Compressed tensors are expanded once.
// Read normalized, unpointed Arabic reports, one per line.
#include "encoder.h"

namespace {
constexpr int window = 176;
constexpr int classes = 15;

struct Marks : Encoder {
    string alphabet;
    set<string> lex;
    vector<string> labels;

    explicit Marks(const char *file) : Encoder(file, "crispnlp-marks") {
        check(gguf_get_val_u32(meta.get(), key("marks.window", GGUF_TYPE_UINT32)) == window, "window");
        alphabet = gguf_get_val_str(meta.get(), key("marks.alphabet", GGUF_TYPE_STRING));
        check(alphabet == " ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة", "alphabet");
        for (string field : {"marks.labels", "marks.lexicon"}) {
            if (field == "marks.lexicon" && gguf_find_key(meta.get(), field.c_str()) < 0) continue;
            int k = key(field, GGUF_TYPE_ARRAY);
            check(gguf_get_arr_type(meta.get(), k) == GGUF_TYPE_STRING, field);
            for (size_t j = 0; j < gguf_get_arr_n(meta.get(), k); ++j) {
                string s = gguf_get_arr_str(meta.get(), k, j);
                if (field == "marks.labels") labels.push_back(s);
                else lex.insert(s);
            }
        }
        check(labels.size() == classes, "labels");
    }

    Matrix run(const vector<int> &ids, const vector<int> &final) const {
        int n = int(ids.size()), w = width, vocab = int(alphabet.size()) + 2;
        check(n > 0 && n <= window && ids.size() == final.size(), "invalid length");
        const auto *embedding = tensor("encoder.embed.weight", w, vocab);
        Matrix x(window, Row(w));
        for (int t = 0; t < n; ++t) {
            check(ids[t] > 0 && ids[t] < vocab, "invalid id");
            copy_n(embedding + ids[t] * w, w, x[t].begin());
        }
        x = encode(move(x), n, 3);
        auto ending = linear("ending", w, classes), internal = linear("internal", w, classes);
        for (int t = 0; t < n; ++t) x[t] = (final[t] ? ending : internal)(x[t]);
        return x;
    }

    string restore(const string &line) const {
        istringstream words(line);
        string word, out;
        vector<int> ids, final;
        auto flush = [&] {
            if (ids.empty()) return;
            auto logits = run(ids, final);
            if (!out.empty()) out += ' ';
            for (size_t t = 0; t < ids.size(); ++t) {
                if (ids[t] == 1) { out += ' '; continue; }
                int id = (ids[t]-1) % ((alphabet.size()+1)/2) + 1;
                out += alphabet.substr((id-2)*2+1, 2);
                auto &scores = logits[t];
                out += labels[max_element(scores.begin(), scores.end()) - scores.begin()];
            }
            ids.clear();
            final.clear();
        };
        while (words >> word) {
            check(word.size() % 2 == 0 && word.size() <= 2*window, "expected normalized Arabic");
            if (ids.size() + 1 + word.size()/2 > window) flush();
            if (!ids.empty()) { ids.push_back(1); final.push_back(0); }
            int offset = lex.count(word) ? (alphabet.size()+1)/2 : 0;
            for (size_t j = 0; j < word.size(); j += 2) {
                size_t k = alphabet.find(word.substr(j, 2));
                check(k != string::npos && k % 2 == 1, "unsupported letter");
                ids.push_back(int(k/2)+2+offset);
                final.push_back(j+2 == word.size());
            }
        }
        flush();
        return out;
    }
};
} // namespace

int main(int argc, char **argv) {
    try {
        check(argc == 2 || argc == 3, "usage: marks MODEL.gguf [probe.tsv]");
        Marks model(argv[1]);
        if (argc == 2) {
            for (string line; getline(cin, line);) cout << model.restore(line) << '\n';
            return 0;
        }
        ifstream probe(argv[2]);
        vector<int> ids, final;
        Matrix gold;
        for (int id, end; probe >> id >> end;) {
            Row row(classes);
            for (float &value : row) check(bool(probe >> value) && isfinite(value), "invalid probe");
            if (id) { ids.push_back(id); final.push_back(end); gold.push_back(row); }
        }
        auto result = model.run(ids, final);
        float error = 0;
        int changes = 0;
        auto argmax = [](const Row &v) { return max_element(v.begin(), v.end()) - v.begin(); };
        for (size_t i = 0; i < result.size(); ++i) {
            changes += argmax(result[i]) != argmax(gold[i]);
            for (int j = 0; j < classes; ++j) {
                check(isfinite(result[i][j]), "nonfinite logit");
                error = max(error, abs(result[i][j] - gold[i][j]));
            }
        }
        cout << "positions " << ids.size() << " max_error " << error << " changed " << changes << '\n';
        return changes || error > .001f;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 2;
    }
}
