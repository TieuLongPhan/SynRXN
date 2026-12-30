// Exact top-k binary Tanimoto search. Input vectors are 1024 bits per row.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

struct Bits { std::uint64_t words[16]; };
std::vector<Bits> load(const char* filename) {
    std::ifstream stream(filename, std::ios::binary | std::ios::ate);
    if (!stream || stream.tellg() <= 0 || stream.tellg() % sizeof(Bits))
        throw std::runtime_error("invalid fingerprint file");
    std::vector<Bits> data(stream.tellg()/sizeof(Bits));
    stream.seekg(0);
    if (!stream.read(reinterpret_cast<char*>(data.data()),data.size()*sizeof(Bits)))
        throw std::runtime_error("short read");
    return data;
}
int intersect(const Bits &x,const Bits &y) {
    int n=0;
    for (int j=0;j<16;++j) n+=__builtin_popcountll(x.words[j]&y.words[j]);
    return n;
}
int main(int argc,char** argv) {
    if (argc!=3) return 1;
    auto train=load("train"),test=load("test");
    int cores=std::stoi(argv[1]),k=std::stoi(argv[2]);
    if (cores<1 || k<1 || train.size()<size_t(k)) return 2;
    std::vector<int> sizes;
    for (auto &v:train) sizes.push_back(intersect(v,v));
    std::vector<std::int32_t> result(test.size()*k);
    std::atomic<size_t> next{0};
    auto work=[&]() {
        using Item=std::pair<double,int>;
        while (true) {
            size_t row=next++;
            if (row>=test.size()) break;
            auto &q=test[row];
            int base=intersect(q,q);
            std::priority_queue<Item> heap;
            for (int j=0;j<(int)train.size();++j) {
                int count=intersect(q,train[j]);
                int total=base+sizes[j]-count;
                Item v(-double(count)/std::max(1,total),j);
                if (int(heap.size())==k) {
                    if (!(v<heap.top())) continue;
                    heap.pop();
                }
                heap.push(v);
            }
            for (int j=k-1;j>=0;--j) {
                result[row*k+j]=heap.top().second;
                heap.pop();
            }
        }
    };
    std::vector<std::thread> jobs;
    for (int i=0;i<cores;++i) jobs.emplace_back(work);
    for (auto &t:jobs) t.join();
    std::ofstream out("indices",std::ios::binary);
    out.write(reinterpret_cast<char*>(result.data()),result.size()*sizeof(std::int32_t));
    return out?0:3;
}
