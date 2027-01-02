// Decode presegmented sentences with the experimental neural heads.
#include "encoder.h"
#include "nlp/arborescence.h"
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>
#include <unicode/unistr.h>
#include <zlib.h>

namespace {
constexpr int buckets = 32768;
using Text = icu::UnicodeString;

string utf8(const Text &text) {
    string s;
    text.toUTF8String(s);
    return s;
}

vector<int> features(const string &word, const string &language) {
    Text raw = Text::fromUTF8(word);
    check(utf8(raw) == word, "invalid UTF-8");
    bool title = true, previous = false, cased = false;
    for (int i = 0; i < raw.length();) {
        auto c = raw.char32At(i);
        i += U16_LENGTH(c);
        if (u_hasBinaryProperty(c, UCHAR_UPPERCASE) || u_istitle(c)) {
            title &= !previous;
            previous = cased = true;
        } else if (u_hasBinaryProperty(c, UCHAR_LOWERCASE)) {
            title &= previous;
            previous = cased = true;
        } else previous = false;
    }
    UErrorCode err = U_ZERO_ERROR;
    auto *norm = icu::Normalizer2::getNFCInstance(err);
    check(U_SUCCESS(err), "NFC unavailable");
    auto text = norm->normalize(raw, err);
    check(U_SUCCESS(err), "normalization");
    text.foldCase();
    if (language == "fa") {
        text.findAndReplace(Text(u"ي"), Text(u"ی"));
        text.findAndReplace(Text(u"ك"), Text(u"ک"));
    }
    int length = text.countChar32();
    vector<string> values = {utf8(text)};
    for (int i = 1; i <= 3; ++i) values.push_back(utf8(text.tempSubStringBetween(0, text.moveIndex32(0, i))));
    for (int i = 1; i <= 3; ++i) values.push_back(utf8(text.tempSubString(text.moveIndex32(text.length(), -i))));
    values.push_back(title && cased ? "True" : "False");
    values.push_back(text.indexOf(UChar(0x200c)) >= 0 ? "True" : "False");
    values.push_back(to_string(min(length, 12)));
    vector<int> ids;
    for (auto &value : values) {
        string key = to_string(ids.size()) + ":" + value;
        ids.push_back(1 + crc32(0, reinterpret_cast<const Bytef *>(key.data()), key.size()) % (buckets-1));
    }
    return ids;
}

string lemma(const string &form, const string &edit) {
    auto delimiter = edit.find(':');
    check(delimiter != string::npos, "edit");
    int count = stoi(edit.substr(0, delimiter));
    auto text = Text::fromUTF8(form);
    if (count < 0 || count > text.countChar32()) return "_";
    text.truncate(text.moveIndex32(text.length(), -count));
    auto result = utf8(text) + edit.substr(delimiter+1);
    return result.empty() ? "_" : result;
}

struct Words : Encoder {
    string language;
    int layers;
    vector<vector<string>> labels;
    explicit Words(const char *file) : Encoder(file, "crispnlp-words") {
        language = gguf_get_val_str(meta.get(), key("words.language", GGUF_TYPE_STRING));
        layers = int(gguf_get_val_u32(meta.get(), key("words.layers", GGUF_TYPE_UINT32)));
        for (int task = 0; task < 6; ++task) {
            labels.emplace_back();
            auto k = gguf_find_key(meta.get(), ("words.labels." + to_string(task)).c_str());
            if (k < 0) continue;
            check(gguf_get_kv_type(meta.get(), k) == GGUF_TYPE_ARRAY &&
                  gguf_get_arr_type(meta.get(), k) == GGUF_TYPE_STRING &&
                  gguf_get_arr_n(meta.get(), k) <= 2048, "labels");
            for (size_t j = 0; j < gguf_get_arr_n(meta.get(), k); ++j)
                labels.back().push_back(gguf_get_arr_str(meta.get(), k, j));
        }
        check(!labels[0].empty() && !labels[1].empty(), "missing readings");
    }

    void process(const vector<string> &forms, bool probe) const {
        int n = int(forms.size());
        check(n > 0 && n <= 512, "sentence length outside 1..512");
        auto *emb = tensor("encoder.embed.weight", width, buckets);
        Matrix x(n, Row(width));
        for (int t = 0; t < n; ++t) {
            auto ids = features(forms[t], language);
            for (int id : ids)
                for (int j = 0; j < width; ++j) x[t][j] += emb[id*width+j];
        }
        auto h = encode(move(x), n, layers);
        vector<vector<string>> tags(n, vector<string>(6, "_"));
        vector<string> nonroot(n);
        Row root_priority(n);
        for (int task = 0; task < 6; ++task) {
            const auto &vocab = labels[task];
            if (vocab.empty()) continue;
            auto classify = linear("heads." + to_string(task), width, int(vocab.size()));
            for (int t = 0; t < n; ++t) {
                Row scores = classify(h[t]);
                auto best = [&] { return max_element(scores.begin(), scores.end()) - scores.begin(); };
                tags[t][task] = vocab[best()];
                if (task == 3) {
                    auto root = find(vocab.begin(), vocab.end(), "root");
                    if (root == vocab.end()) continue;
                    auto idx = root - vocab.begin();
                    float score = scores[idx];
                    scores[idx] = -1e8f;
                    nonroot[t] = vocab[best()];
                    root_priority[t] = score - scores[best()];
                }
            }
        }

        vector<string> heads(n, "_");
        if (!labels[3].empty()) {
            auto dep = linear("dependent", width, width), gov = linear("governor", width, width);
            auto root = tensor("root", width);
            Matrix keys;
            for (auto &v : h) keys.push_back(gov(v));
            Row arcs(n*n);
            for (int t = 0; t < n; ++t) {
                auto d = dep(h[t]);
                auto arc = [&](const float *k) {
                    return inner_product(d.begin(), d.end(), k, 0.f) / sqrt(float(width));
                };
                int selected = 0;
                float best_score = arc(root);
                for (int j = 0; j < n; ++j) {
                    float val = arcs[t*n+j] = arc(keys[j].data());
                    if (j != t && val > best_score) { selected = j+1; best_score = val; }
                }
                heads[t] = to_string(selected);
            }
            if (!probe) {
                size_t r = max_element(root_priority.begin(), root_priority.end()) - root_priority.begin();
                auto tree = crisparabic::maximum_tree(arcs, n, r);
                for (int t = 0; t < n; ++t) {
                    heads[t] = to_string(size_t(t) == r ? 0 : tree[t]+1);
                    tags[t][3] = size_t(t) == r ? "root" : nonroot[t];
                }
            }
        }
        for (int t = 0; t < n; ++t) {
            auto &a = tags[t];
            cout << t+1 << '\t' << forms[t] << '\t' << (probe ? a[1] : lemma(forms[t], a[1]))
                 << '\t' << a[0] << "\t_\t" << a[2] << '\t' << heads[t] << '\t' << a[3] << "\t_\t"
                 << "Component=" << a[4];
            if (a[5] != "_") {
                replace(a[5].begin(), a[5].end(), '|', ',');
                cout << "|Entity=" << a[5];
            }
            cout << '\n';
        }
        cout << '\n';
    }
};
} // namespace

int main(int argc, char **argv) {
    try {
        bool probe = argc == 3 && string(argv[2]) == "--probe";
        check(argc == 2 || probe, "usage: crispnlp-sentence MODEL.gguf [--probe]");
        Words model(argv[1]);
        for (string line; getline(cin, line);) {
            istringstream input(line);
            vector<string> words;
            if (line.find('\t') == string::npos) {
                for (string w; input >> w;) words.push_back(w);
            } else {
                for (string w; getline(input, w, '\t');) if (!w.empty()) words.push_back(w);
            }
            if (!words.empty()) model.process(words, probe);
        }
        return 0;
    } catch (const exception &e) {
        cerr << e.what() << '\n';
        return 2;
    }
}
