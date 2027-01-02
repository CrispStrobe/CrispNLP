// Apply unambiguous training readings to presegmented crispnlp-sentence output.
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace std;

vector<string> fields(const string &line, size_t size) {
    vector<string> values;
    for (size_t start = 0;;) {
        size_t end = line.find('\t', start);
        if (start == end || start == line.size()) throw runtime_error("empty field");
        values.push_back(line.substr(start, end-start));
        if (end == string::npos) break;
        start = end+1;
    }
    if (values.size() != size) throw runtime_error("unexpected field count");
    return values;
}

void restore_lemmas(const string &path, const string &language) {
    ifstream in(path);
    string line;
    if (!getline(in, line) || line != "crispnlp-lemmas-1\t" + language)
        throw runtime_error("wrong index or language");
    map<pair<string, string>, string> lemmas;
    while (getline(in, line)) {
        auto row = fields(line, 3);
        if (!lemmas.emplace(make_pair(row[0], row[1]), row[2]).second)
            throw runtime_error("duplicate entry");
    }
    if (!in.eof() || lemmas.empty()) throw runtime_error("incomplete index");
    while (getline(cin, line)) {
        if (line.empty() || line[0] == '#') {
            cout << line << '\n';
            continue;
        }
        auto row = fields(line, 10);
        auto it = lemmas.find({row[1], row[3]});
        if (it != lemmas.end()) row[2] = it->second;
        for (size_t i = 0; i < row.size(); ++i) cout << (i ? "\t" : "") << row[i];
        cout << '\n';
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3) throw runtime_error("usage: crispnlp-restore LANGUAGE LEMMAS.tsv");
        restore_lemmas(argv[2], argv[1]);
        return 0;
    } catch (const exception &e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
