#include "internal.h"
#include "core/json.h"
#include "core/py_str.h"
#include <iostream>
#include <sstream>
#include <tuple>

namespace {
using namespace std;
using namespace crispnlp;
struct SentenceData {
    string text;
    size_t chars = 0;
    vector<tuple<size_t, size_t, string>> labels;
    size_t append(const string & word) {
        if (!text.empty()) {
            text += ' ';
            ++chars;
        }
        auto start = chars;
        text += word;
        chars += py_str::from_utf8(word).size();
        return start;
    }
    void emit() const {
        cout << "{\"text\":\"" << core_json::json_escape_strict(text) << "\",\"label\":[";
        bool sep = false;
        for (auto & [a, b, t] : labels) {
            if (sep) cout << ',';
            sep = true;
            cout << '[' << a << ',' << b << ",\"" << t << "\"]";
        }
        cout << "]}\n";
    }
};

using Block = vector<string>;
bool block(istream & in, Block & rows) {
    rows.clear();
    string s;
    while (getline(in, s)) {
        if (!s.empty() && s.back() == '\r') s.pop_back();
        if (s.find_first_not_of(" \t") == string::npos) {
            if (!rows.empty()) return true;
        } else if (s.front() != '#')
            rows.push_back(s);
    }
    if (!in.eof()) throw runtime_error("corpus read failed");
    return !rows.empty();
}

// Link each BIOSE word to its printed CoNLL-U surface. Keep nested types
// separate until the generic longest-span projection.
bool hebrew(const Block & syntax, const Block & annotations, SentenceData & s) {
    size_t index = 0, through = 0, start = 0;
    map<string, vector<size_t>> open;
    for (auto & line : syntax) {
        auto row = fields(line);
        if (row.size() != 10) throw invalid_argument("invalid CoNLL-U row");
        if (row[0].find('.') != string::npos) continue;
        auto dash = row[0].find('-');
        if (dash != string::npos) {
            auto a = stoul(row[0].substr(0, dash)), b = stoul(row[0].substr(dash + 1));
            if (a != index + 1 || through > index || a >= b) throw invalid_argument("invalid surface range");
            through = b;
            start = s.append(row[1]);
            continue;
        }
        if (index >= annotations.size()) return false;
        auto ann = fields(annotations[index++]);
        if (ann.size() != 2 || ann[0] != row[1] || stoul(row[0]) != index) return false;
        if (index > through) start = s.append(row[1]);
        istringstream tags(ann[1]);
        string tag;
        while (getline(tags, tag, '|')) {
            if (tag.size() < 3 || tag[1] != '-') continue;
            auto type = tag.substr(2);
            if (type != "PER" && type != "LOC" && type != "GPE" && type != "ORG") continue;
            auto & stack = open[type];
            if (tag[0] == 'S')
                s.labels.emplace_back(start, s.chars, type);
            else if (tag[0] == 'B')
                stack.push_back(start);
            else if (stack.empty())
                return false;
            else if (tag[0] == 'E') {
                s.labels.emplace_back(stack.back(), s.chars, type);
                stack.pop_back();
            } else if (tag[0] != 'I')
                return false;
        }
    }
    for (auto & p : open)
        if (!p.second.empty()) return false;
    return index == annotations.size() && index >= through;
}

bool persian(const Block & rows, SentenceData & s) {
    static const map<string, string> groups = {
        { "Facility", "LOC" },      { "OtherLOC", "LOC" },        { "HumanSettlement", "LOC" },
        { "Station", "LOC" },       { "Scientist", "PER" },       { "Artist", "PER" },
        { "Athlete", "PER" },       { "Politician", "PER" },      { "Cleric", "PER" },
        { "SportsManager", "PER" }, { "OtherPER", "PER" },        { "MusicalGRP", "ORG" },
        { "PublicCORP", "ORG" },    { "PrivateCORP", "ORG" },     { "AerospaceManufacturer", "ORG" },
        { "SportsGRP", "ORG" },     { "CarManufacturer", "ORG" }, { "ORG", "ORG" }
    };
    string last;
    for (auto & row : rows) {
        auto at = row.rfind(" _ _ ");
        if (at == string::npos || !at) throw invalid_argument("expected MultiCoNER form _ _ tag");
        auto start = s.append(row.substr(0, at));
        auto tag = row.substr(at + 5);
        if (tag == "O") {
            last.clear();
            continue;
        }
        if (tag.size() < 3 || tag[1] != '-' || (tag.front() != 'B' && tag.front() != 'I'))
            throw invalid_argument("invalid MultiCoNER tag");
        auto type = tag.substr(2);
        if (tag.front() == 'I' && type != last) return false;
        last = type;
        auto group = groups.find(type);
        if (group == groups.end()) continue;
        if (tag.front() == 'B')
            s.labels.emplace_back(start, s.chars, group->second);
        else
            get<1>(s.labels.back()) = s.chars;
    }
    return true;
}
} // namespace
int main(int argc, char ** argv) {
    try {
        bool he = argc == 4 && string(argv[1]) == "he";
        if (!he && !(argc == 3 && string(argv[1]) == "fa"))
            throw invalid_argument("ner-data he SYNTAX.conllu ANNOTATIONS.biose | fa MULTICONER.conll");
        auto input = open_file(argv[2]);
        ifstream bio;
        if (he) bio = open_file(argv[3]);
        Block rows, ann;
        size_t used = 0, excluded = 0, spans = 0;
        while (block(input, rows)) {
            if (he && !block(bio, ann)) throw invalid_argument("missing BIOSE sentence");
            SentenceData sentence;
            if (he ? hebrew(rows, ann, sentence) : persian(rows, sentence)) {
                sentence.emit();
                ++used;
                spans += sentence.labels.size();
            } else
                ++excluded;
        }
        if (he && block(bio, ann)) throw invalid_argument("extra BIOSE sentence");
        cerr << argv[1] << " sentences=" << used << " excluded=" << excluded << " spans=" << spans << '\n';
        if (!spans || !cout.flush()) throw runtime_error("no usable annotations written");
    } catch (const exception & e) {
        cerr << e.what() << '\n';
        return 1;
    }
}
