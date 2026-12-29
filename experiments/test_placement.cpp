// Replay cached letter scores through the very same C++ trees used by the CLI.
#include "placement.h"
#include <iostream>

template <class T>
void read_array(std::vector<T> &values) {
    if (!std::cin.read(reinterpret_cast<char *>(values.data()), sizeof(T)*values.size()))
        throw std::runtime_error("short score array");
}

int main(int argc, char **argv) {
    try {
        if (argc != 2) throw std::runtime_error("expected placement model");
        placement::Model model(argv[1]);
        uint32_t n;
        while (std::cin.peek() != EOF) {
            if (!std::cin.read(reinterpret_cast<char *>(&n), sizeof(n)) || !n || n > 256)
                throw std::runtime_error("invalid word length");
            std::vector<int32_t> ids(n);
            std::vector<placement::Scores> a(n), b(n);
            read_array(ids);
            read_array(a);
            read_array(b);
            std::vector<size_t> tags(n);
            for (size_t j = 0; j < n; ++j) {
                auto x = std::max_element(a[j].begin(), a[j].end())-a[j].begin();
                auto y = std::max_element(b[j].begin(), b[j].end())-b[j].begin();
                tags[j] = x && y ? y : x;
            }
            std::vector<double> scores(n);
            model.apply(tags, ids.data(), a.data(), b.data(), scores.data());
            for (size_t j = 0; j < n; ++j) {
                std::cout.put(char(tags[j]));
                std::cout.write(reinterpret_cast<const char *>(&scores[j]), sizeof(double));
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
