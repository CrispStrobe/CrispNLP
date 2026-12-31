#ifndef CRISP_READING_SUPPORT_H
#define CRISP_READING_SUPPORT_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace reading_support {

class Table {
    using Id = std::uint32_t;
    using Key = std::uint64_t;
    using Scores = std::array<float, 15>;
    using Row = std::tuple<char, std::string, std::string>;

    static constexpr std::string_view version = "crisp-reading-support-1";
    static constexpr std::string_view alphabet = "ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة";
    static constexpr std::string_view digits = "0123456789abcdef";
    static constexpr Id max_id = std::numeric_limits<Id>::max();

    struct Strings {
        std::unordered_map<std::string, Id> ids;
        std::vector<std::string> values{std::string{}};

        Id find(const std::string &value) const {
            auto it = ids.find(value);
            return it == ids.end() ? 0 : it->second;
        }

        Id intern(const std::string &value) {
            require(values.size() <= max_id / 2, "too many reading support strings");
            auto [it, inserted] = ids.try_emplace(value, static_cast<Id>(values.size()));
            if (inserted) values.push_back(value);
            return it->second;
        }
    };

    struct Vote {
        Id pattern;
        Id count;
        Id next;
    };

    struct Bucket {
        Id first = 0;
        Id total = 0;
    };

    Strings words_;
    Strings patterns_;
    std::unordered_map<Key, Bucket> buckets_;
    std::vector<Vote> votes_{{0, 0, 0}};

    static void require(bool condition, const char *reason) {
        if (!condition) throw std::runtime_error(reason);
    }

    static bool valid_word(std::string_view word) {
        if (word.empty() || word.size() % 2 || word.size() > 512) return false;
        for (std::size_t i = 0; i < word.size(); i += 2) {
            auto pos = alphabet.find(word.substr(i, 2));
            if (pos == std::string_view::npos || pos % 2) return false;
        }
        return true;
    }

    static bool valid_pattern(std::string_view pattern, std::size_t length) {
        return pattern.size() == length && pattern.find_first_not_of(digits) == std::string_view::npos;
    }

    static bool scored(std::string_view pattern) {
        return pattern.find('f') == std::string_view::npos &&
               pattern.find_first_not_of('0') != std::string_view::npos;
    }

    static Key key(Id word, Id neighbor = 0, bool right = false) {
        return (Key(word) << 32) | (neighbor * 2 + Id(right));
    }

    static Id neighbor_id(Key k) { return Id(k) / 2; }

    static char kind(Key k) {
        return Id(k) == 0 ? 'W' : (Id(k) % 2 ? 'R' : 'L');
    }

    static Id minimum(char type) { return type == 'W' ? 2 : 3; }

    auto order(Key k) const {
        return std::tuple<char, const std::string &, const std::string &>{
            kind(k), words_.values[Id(k >> 32)], words_.values[neighbor_id(k)]
        };
    }

    static Id checked_add(Id old, Id count) {
        require(count <= max_id - old, "reading support count overflow");
        return old + count;
    }

    void prepend(Bucket &bucket, Id pattern, Id count) {
        require(votes_.size() <= max_id, "too many reading support patterns");
        bucket.total = checked_add(bucket.total, count);
        votes_.push_back({pattern, count, bucket.first});
        bucket.first = static_cast<Id>(votes_.size() - 1);
    }

    void observe(Key k, Id pattern) {
        auto &bucket = buckets_[k];
        for (Id i = bucket.first; i; i = votes_[i].next) {
            auto &vote = votes_[i];
            if (vote.pattern == pattern) {
                bucket.total = checked_add(bucket.total, 1);
                ++vote.count;
                return;
            }
        }
        prepend(bucket, pattern, 1);
    }

    void read_training(const std::string &path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open reading support training input " + path);
        bool has_rows = false;
        for (std::string line; std::getline(in, line);) {
            std::istringstream row(line);
            std::string source;
            require(bool(row >> source), "missing reading support training source");
            std::vector<std::pair<Id, Id>> tokens;
            for (std::string token; row >> token;) {
                auto split = token.find(':');
                require(split != std::string::npos, "missing reading support training label");
                auto word = token.substr(0, split);
                auto pattern = token.substr(split + 1);
                require(valid_word(word) && valid_pattern(pattern, word.size() / 2),
                        "invalid reading support training token");
                tokens.emplace_back(words_.intern(word), scored(pattern) ? patterns_.intern(pattern) : 0);
            }
            require(!tokens.empty(), "empty reading support training row");
            has_rows = true;
            for (std::size_t i = 0; i < tokens.size(); ++i) {
                auto [word, pattern] = tokens[i];
                if (!pattern) continue;
                observe(key(word), pattern);
                if (i) observe(key(word, tokens[i - 1].first), pattern);
                if (i + 1 < tokens.size()) observe(key(word, tokens[i + 1].first, true), pattern);
            }
        }
        require(in.eof() && !in.bad() && has_rows, "missing reading support training data");
    }

    void write(std::ostream &out) const {
        std::vector<Key> keys;
        for (const auto &[k, bucket] : buckets_)
            if (bucket.total >= minimum(kind(k))) keys.push_back(k);
        std::sort(keys.begin(), keys.end(), [&](Key a, Key b) { return order(a) < order(b); });

        out << version << ' ' << std::to_string(keys.size()) << '\n';
        std::vector<Id> indices;
        for (Key k : keys) {
            auto [type, word, neighbor] = order(k);
            out << type << ' ' << word;
            if (type != 'W') out << ' ' << neighbor;
            indices.clear();
            for (Id i = buckets_.at(k).first; i; i = votes_[i].next) indices.push_back(i);
            std::sort(indices.begin(), indices.end(), [&](Id a, Id b) {
                return patterns_.values[votes_[a].pattern] < patterns_.values[votes_[b].pattern];
            });
            for (Id i : indices) {
                const auto &vote = votes_[i];
                out << ' ' << patterns_.values[vote.pattern] << ' ' << std::to_string(vote.count);
            }
            out << '\n';
        }
        require(bool(out), "cannot write reading support table");
    }

    static Id parse_count(std::string_view digits) {
        require(!digits.empty() && (digits.size() == 1 || digits.front() != '0'),
                "invalid reading support count");
        Id result = 0;
        for (char c : digits) {
            require(c >= '0' && c <= '9', "invalid reading support count");
            Id digit = c - '0';
            require(result <= (max_id - digit) / 10, "reading support count overflow");
            result = result * 10 + digit;
        }
        return result;
    }

    void read(std::istream &in) {
        std::string line, signature, count, extra;
        require(bool(std::getline(in, line)) && !in.eof(), "missing reading support header");
        std::istringstream header(line);
        require(bool(header >> signature >> count) && signature == version && !(header >> extra),
                "invalid reading support header");
        Id rows = parse_count(count);
        Row previous{};
        for (Id i = 0; i < rows; ++i) {
            require(bool(std::getline(in, line)) && !in.eof(), "truncated reading support table");
            std::istringstream row(line);
            char type;
            std::string word, neighbor;
            require(bool(row >> type) && row.peek() == ' ' && (type == 'W' || type == 'L' || type == 'R') &&
                    bool(row >> word) && valid_word(word), "invalid reading support key");
            if (type != 'W')
                require(bool(row >> neighbor) && valid_word(neighbor), "invalid reading support neighbor");
            Row current{type, word, neighbor};
            require(previous < current, "duplicate or unordered reading support key");
            previous = std::move(current);
            Id word_id = words_.intern(word);
            Id adj = neighbor.empty() ? 0 : words_.intern(neighbor);
            auto &bucket = buckets_[key(word_id, adj, type == 'R')];
            std::string last;
            for (std::string pattern; row >> pattern;) {
                require(valid_pattern(pattern, word.size() / 2) && scored(pattern) && last < pattern,
                        "invalid, duplicate or unordered reading support pattern");
                require(bool(row >> count), "missing reading support count");
                Id amount = parse_count(count);
                require(amount > 0, "zero reading support count");
                prepend(bucket, patterns_.intern(pattern), amount);
                last = std::move(pattern);
            }
            require(bucket.total >= minimum(type), "insufficient reading support count");
        }
        require(in.peek() == std::char_traits<char>::eof() && in.eof() && !in.bad(),
                "trailing reading support data");
    }

    void add(Key k, std::vector<Scores> &evidence) const {
        auto found = buckets_.find(k);
        if (found == buckets_.end()) return;
        for (Id i = found->second.first; i; i = votes_[i].next) {
            const auto &vote = votes_[i];
            const auto &pattern = patterns_.values[vote.pattern];
            for (std::size_t j = 0; j < pattern.size(); ++j)
                evidence[j][digits.find(pattern[j])] += static_cast<float>(vote.count);
        }
    }

public:
    void train(const std::vector<std::string> &paths, std::ostream &out) {
        require(!paths.empty(), "missing reading support training inputs");
        Table trained;
        for (const auto &path : paths) trained.read_training(path);
        trained.write(out);
    }

    void load(const char *path) {
        require(path && *path, "missing reading support table path");
        std::ifstream in(path);
        require(bool(in), "cannot open reading support table");
        Table loaded;
        loaded.read(in);
        *this = std::move(loaded);
    }

    void evidence(const std::vector<std::string> &words, std::size_t i,
                  std::vector<Scores> &lexical, std::vector<Scores> &neighbor) const {
        const auto &word = words.at(i);
        lexical.assign(word.size() / 2, Scores{});
        neighbor.assign(word.size() / 2, Scores{});
        Id center = words_.find(word);
        if (!center) return;
        add(key(center), lexical);
        if (i) {
            Id left = words_.find(words[i - 1]);
            if (left) add(key(center, left), neighbor);
        }
        if (i + 1 < words.size()) {
            Id right = words_.find(words[i + 1]);
            if (right) add(key(center, right, true), neighbor);
        }
    }
};

} // namespace reading_support

#endif
