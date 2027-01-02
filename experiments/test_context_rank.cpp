// Offline parity test for the ranker's pre-decision scores. Never linked into the CLI.
#include "context_rank.h"
#include <iostream>

int main(int argc, char **argv) {
    using namespace context_rank;
    if (argc != 2) return 2;
    Scores s{}, d{};
    s[0] = 4;
    s[1] = 3;
    s[2] = 2;
    s[3] = 1;
    d[3] = 5;
    d[4] = 100;
    if (select(s, d, 1, 0).label != 0 || select(s, d, 0, 1).label != 1 ||
        select(s, d, 1, 1).label != 3 || select(s, d, 1, 0).nonempty != 3) return 3;
    s[1] = 5;
    d[0] = 10;
    if (select(s, d, 0, 0).label != 1 || select(s, d, 1, 1).label != 0) return 4;
    Model model(argv[1]);
    int32_t n;
    while (std::cin.read(reinterpret_cast<char *>(&n), sizeof(n))) {
        if (n < 0 || n > 1000000) return 5;
        std::vector<int32_t> ids(n);
        std::vector<Scores> scores(n);
        if (!std::cin.read(reinterpret_cast<char *>(ids.data()), n*sizeof(int32_t)) ||
            !std::cin.read(reinterpret_cast<char *>(scores.data()), n*sizeof(Scores))) return 6;
        auto residuals = model.residuals(ids, scores);
        for (int i = 0; i < n; ++i)
            if (ids[i] != 1)
                std::cout.write(reinterpret_cast<const char *>(residuals[i].data()), sizeof(Scores));
    }
    return std::cin.eof() ? 0 : 7;
}
