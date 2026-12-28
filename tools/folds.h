#pragma once
#include "exclude.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <optional>
#include <string_view>

namespace crispnlp {
namespace fold_detail {
struct Sentence {
    std::string raw;
    size_t parent, count = 1;
    unsigned fold = 0;
};

inline size_t root(std::vector<Sentence> & sentences, size_t i) {
    while (i != sentences[i].parent) {
        sentences[i].parent = sentences[sentences[i].parent].parent;
        i = sentences[i].parent;
    }
    return i;
}

inline void unite(std::vector<Sentence> & sentences, size_t a, size_t b) {
    a = root(sentences, a);
    b = root(sentences, b);
    if (a == b) return;
    if (sentences[a].count < sentences[b].count) std::swap(a, b);
    sentences[b].parent = a;
    sentences[a].count += sentences[b].count;
}

inline std::string_view trim(std::string_view value) {
    size_t begin = value.find_first_not_of(" \t");
    if (begin == std::string_view::npos) return {};
    return value.substr(begin, value.find_last_not_of(" \t") - begin + 1);
}

inline size_t number(std::string_view value) {
    if (value.empty()) throw std::invalid_argument("missing CoNLL-U ID");
    size_t n = 0;
    auto end = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end) throw std::invalid_argument("invalid CoNLL-U ID");
    return n;
}

inline std::vector<Sentence> read_sentences(const std::string & language, std::istream & input) {
    std::vector<Sentence> sentences;
    std::unordered_map<std::string, size_t> signatures, documents;
    std::optional<size_t> document_head;
    std::unordered_map<std::string, size_t> references;
    std::string charter;
    std::string document, raw, surface, line;
    size_t next = 1, through = 0, empty_node = 0;
    bool new_document = false, in_document = false;
    auto finish = [&]() {
        if (raw.empty()) return;
        if (through >= next) throw std::invalid_argument("unfinished multiword token");
        auto signature = surface_signature(surface, language);
        if (signature.empty()) throw std::invalid_argument("empty CoNLL-U sentence");
        auto i = sentences.size();
        sentences.push_back({ std::move(raw), i });
        auto [seen, inserted] = signatures.emplace(std::move(signature), i);
        if (!inserted) unite(sentences, i, seen->second);
        if (!charter.empty()) {
            unite(sentences, i, references.emplace(charter, i).first->second);
            charter.clear();
        }
        if (in_document) {
            if (!document_head) {
                document_head = document.empty() ? i : documents.emplace(document, i).first->second;
            }
            unite(sentences, i, *document_head);
        }
        raw.clear();
        surface.clear();
        next = 1;
        through = empty_node = 0;
        new_document = false;
    };
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            finish();
            continue;
        }
        if (line.find('\0') != std::string::npos) throw std::invalid_argument("NUL in CoNLL-U input");
        raw += line + '\n';
        if (line.front() == '#') {
            auto comment = trim(std::string_view(line).substr(1));
            auto eq = comment.find('=');
            // LLCT identifies the charter on each span instead of using newdoc.
            if (language == "la" && eq != std::string_view::npos && trim(comment.substr(0, eq)) == "reference") {
                auto value = trim(comment.substr(eq + 1));
                constexpr std::string_view prefix = "document_id='";
                if (value.substr(0, prefix.size()) == prefix) {
                    auto end = value.find("'", prefix.size());
                    if (!charter.empty() || end == std::string_view::npos || end == prefix.size())
                        throw std::invalid_argument("invalid charter reference");
                    charter = value.substr(prefix.size(), end - prefix.size());
                }
            }
            if (comment == "newdoc" || trim(comment.substr(0, eq)) == "newdoc id") {
                if (new_document || !surface.empty()) throw std::invalid_argument("misplaced CoNLL-U newdoc");
                document.clear();
                if (comment != "newdoc") {
                    if (eq == std::string_view::npos || trim(comment.substr(eq + 1)).empty())
                        throw std::invalid_argument("missing CoNLL-U newdoc id");
                    document = trim(comment.substr(eq + 1));
                }
                document_head.reset();
                new_document = in_document = true;
            }
            continue;
        }
        auto row = fields(line);
        if (row.size() != 10 || row[1].empty() || row[2].empty() || row[3].empty() || row[5].empty())
            throw std::invalid_argument("expected ten CoNLL-U columns");
        std::string_view id = row[0];
        auto split = id.find_first_of("-.");
        auto first = number(id.substr(0, split));
        if (split != std::string_view::npos) {
            auto last = number(id.substr(split + 1));
            if (id[split] == '.') {
                if (first != next - 1 || last != ++empty_node)
                    throw std::invalid_argument("invalid CoNLL-U empty node");
                continue;
            }
            if (first != next || through >= next || last <= first)
                throw std::invalid_argument("invalid CoNLL-U multiword range");
            through = last;
        } else {
            if (first != next++) throw std::invalid_argument("nonconsecutive CoNLL-U IDs");
            empty_node = 0;
            if (first <= through) continue;
        }
        surface += row[1] + ' ';
    }
    if (!input.eof()) throw std::runtime_error("corpus read failed");
    finish();
    return sentences;
}

struct Staging {
    std::filesystem::path path;
    explicit Staging(const std::filesystem::path & prefix) : path(prefix.string() + ".folds.tmp") {
        if (!std::filesystem::create_directory(path)) throw std::runtime_error("fold staging directory exists");
    }
    ~Staging() {
        std::error_code ignored;
        std::filesystem::remove(path / "0.conllu", ignored);
        std::filesystem::remove(path / "1.conllu", ignored);
        std::filesystem::remove(path, ignored);
    }
};
} // namespace fold_detail

inline void folds(const std::string & language, const std::string & source, const std::string & prefix) {
    namespace fs = std::filesystem;
    auto input = open_file(source);
    auto sentences = fold_detail::read_sentences(language, input);
    input.close();
    std::vector<size_t> groups;
    for (size_t i = 0; i < sentences.size(); ++i)
        if (sentences[i].parent == i) groups.push_back(i);
    if (groups.size() < 2) throw std::invalid_argument("need two disjoint CoNLL-U groups");
    std::stable_sort(groups.begin(), groups.end(),
                     [&](size_t a, size_t b) { return sentences[a].count > sentences[b].count; });
    std::array<size_t, 2> counts{};
    for (auto i : groups) {
        unsigned fold = counts[0] <= counts[1] ? 0 : 1;
        counts[fold] += sentences[i].count;
        sentences[i].fold = fold;
    }

    std::array<fs::path, 2> destinations{ prefix + ".0.conllu", prefix + ".1.conllu" };
    for (auto & path : destinations) {
        auto status = fs::symlink_status(path);
        if (fs::exists(status) && (!fs::is_regular_file(status) || fs::equivalent(source, path)))
            throw std::invalid_argument("unsafe fold destination " + path.string());
    }
    fold_detail::Staging staged(prefix);
    std::array<fs::path, 2> scratch{ staged.path / "0.conllu", staged.path / "1.conllu" };
    std::array<std::ofstream, 2> output;
    for (unsigned i = 0; i < 2; ++i) {
        output[i].exceptions(std::ios::badbit | std::ios::failbit);
        output[i].open(scratch[i], std::ios::binary);
    }
    for (size_t i = 0; i < sentences.size(); ++i)
        output[sentences[fold_detail::root(sentences, i)].fold] << sentences[i].raw << '\n';
    for (auto & file : output) file.close();
    for (unsigned i = 0; i < 2; ++i) fs::rename(scratch[i], destinations[i]);
    std::cerr << language << " folds sentences0=" << counts[0] << " sentences1=" << counts[1]
              << " groups=" << groups.size() << '\n';
}
} // namespace crispnlp
