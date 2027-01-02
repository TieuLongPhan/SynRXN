// Exact Tanimoto nearest neighbour over packed 2048-bit vectors.
// The first training row wins ties. No targets enter the search.
#include <cstdint>
#include <vector>
#include <thread>
using Word = std::uint64_t;

static int weight(const Word *v) {
    int s = 0;
    for (int b = 0; b < 32; b++) s += __builtin_popcountll(v[b]);
    return s;
}

extern "C" void nearest(const Word *train, int n, const Word *test, int m, int *index, int threads) {
    std::vector<int> sizes(n);
    for (int j = 0; j < n; j++) sizes[j] = weight(train + j*32);
    auto batch = [&](int worker) {
      for (int i = worker; i < m; i += threads) {
        const Word *q = test + i*32;
        int w = weight(q), num = -1, den = 1, best = 0;
        for (int j = 0; j < n; j++) {
            int v = sizes[j];
            if (den * (w < v ? w : v) <= num * (w > v ? w : v)) continue;
            int hit = 0;
            const Word *t = train + j*32;
            for (int b = 0; b < 32; b++) hit += __builtin_popcountll(t[b] & q[b]);
            int count = w + v - hit;
            if (count && hit * den > num * count) {
                num = hit;
                den = count;
                best = j;
            }
        }
        index[i] = best;
      }
    };
    std::vector<std::thread> workers;
    for (int worker = 1; worker < threads; ++worker) workers.emplace_back(batch, worker);
    batch(0);
    for (auto &worker : workers) worker.join();
}
