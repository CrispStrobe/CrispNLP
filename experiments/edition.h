// Small correction tables fitted to the conventions of a pointed Arabic sample.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace edition {
using Tags = std::vector<size_t>;
constexpr char alphabet[] = "0123456789abcde";

inline std::string encode(const Tags &tags) {
    std::string result;
    for (size_t t : tags) result += alphabet[t];
    return result;
}

inline std::string window(const std::string &word, size_t i, char tag) {
    auto left = i ? word.substr(2*i-2, 2) : "^";
    auto right = 2*i+2 < word.size() ? word.substr(2*i+2, 2) : "$";
    return "L"+left+word.substr(2*i, 2)+right+":"+tag;
}

struct Profile {
    bool placed = false;
    std::map<std::string, std::string> edits;

    void write(std::ostream &out) const {
        out << "crisp-edition-1 " << int(placed) << ' ' << edits.size() << '\n';
        for (auto &entry : edits) out << entry.first << ' ' << entry.second << '\n';
    }

    void load(const char *file) {
        std::ifstream in(file);
        read(in);
    }

    void read(std::istream &in) {
        std::string version, key, value;
        size_t count;
        int choice;
        if (!(in >> version >> choice >> count) || version != "crisp-edition-1" ||
            (choice != 0 && choice != 1) || count > 100000)
            throw std::runtime_error("invalid edition profile");
        placed = choice == 1;
        for (size_t i = 0; i < count; ++i) {
            if (!(in >> key >> value)) throw std::runtime_error("incomplete edition profile");
            auto sep = key.find(':');
            if (sep == std::string::npos || sep < 3 || key.size() > 770 ||
                (key[0] != 'L' && key[0] != 'I' && key[0] != 'W') ||
                key.size()-sep-1 != value.size() || value.size() > 256 ||
                (key[0] == 'L' ? value.size() != 1 : sep != 1+2*(value.size()+(key[0] == 'I'))) ||
                key.find_first_not_of(alphabet, sep+1) != std::string::npos ||
                value.find_first_not_of(alphabet) != std::string::npos ||
                !edits.emplace(key, value).second)
                throw std::runtime_error("invalid edition edit");
        }
        if (in >> key) throw std::runtime_error("trailing edition data");
    }

    void apply(const std::string &word, Tags &tags) const {
        const auto initial = encode(tags);
        auto replace = [&](const std::string &key, size_t pos) {
            auto it = edits.find(key);
            if (it == edits.end()) return false;
            for (char c : it->second)
                tags.at(pos++) = std::find(alphabet, alphabet+15, c)-alphabet;
            return true;
        };
        if (replace("W"+word+":"+initial, 0)) return;
        const size_t last = tags.size()-1;
        bool stem = last && replace("I"+word+":"+initial.substr(0, last), 0);
        for (size_t i = stem ? last : 0; i <= last; ++i)
            replace(window(word, i, initial[i]), i);
    }
};

struct Trainer {
    using Counts = std::map<std::string, size_t>;
    struct Candidate {
        size_t correct = 0;
        std::map<std::string, Counts> votes;
    };
    std::array<Candidate, 2> candidates;
    size_t words = 0;
    int64_t gain = 0, strongest = 0;

    void end_report() {
        strongest = std::max(strongest, gain);
        gain = 0;
    }

    void add(const std::string &word, const Tags &compact, const Tags &placed, const Tags &gold) {
        if (std::all_of(gold.begin(), gold.end(), [](size_t t) { return !t; })) return;
        ++words;
        gain += int(placed == gold)-int(compact == gold);
        const auto target = encode(gold);
        for (size_t k = 0; k < candidates.size(); ++k) {
            auto &c = candidates[k];
            const auto source = encode(k ? placed : compact);
            c.correct += source == target;
            ++c.votes["W"+word+":"+source][target];
            const auto last = source.size()-1;
            if (last)
                ++c.votes["I"+word+":"+source.substr(0, last)][target.substr(0, last)];
            for (size_t i = 0; i < source.size(); ++i)
                ++c.votes[window(word, i, source[i])][target.substr(i, 1)];
        }
    }

    Profile finish(bool stable = false) const {
        if (!words) throw std::runtime_error("edition sample has no pointed words");
        Profile model;
        // For stable selection the gain must survive removing any one report.
        const auto net = int64_t(candidates[1].correct)-int64_t(candidates[0].correct);
        model.placed = net > (stable ? std::max(strongest, gain) : 0);
        for (auto &[key, votes] : candidates[model.placed].votes) {
            const bool local = key[0] == 'L';
            size_t total = 0;
            auto best = votes.begin();
            for (auto it = votes.begin(); it != votes.end(); ++it) {
                total += it->second;
                if (it->second > best->second) best = it;
            }
            // Count unchanged predictions too. Sparse local rules need stronger evidence.
            if (best->second >= (local ? 4u : 2u) && best->second*10 >= total*(local ? 9 : 8) &&
                key.substr(key.find(':')+1) != best->first)
                model.edits.emplace(key, best->first);
        }
        if (model.edits.size() > 100000) throw std::runtime_error("edition profile too large");
        return model;
    }
};
} // namespace edition
