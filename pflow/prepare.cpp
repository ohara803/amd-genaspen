// Matrix Market to one-based COO in GH1 prefix order, little-endian host.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

template<class T> void save(const char* path, const std::vector<T>& data) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data.data()), data.size()*sizeof(T));
    out.close();
    if (!out) throw std::runtime_error(path);
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream in(argv[1]);
    std::string line;
    std::getline(in,line);
    if (line != "%%MatrixMarket matrix coordinate real symmetric") return 3;
    while (in.peek() == '%') std::getline(in,line);
    int m,n,stored;
    if (!(in >> m >> n >> stored) || m!=742793 || n!=m || stored!=18940627) return 4;
    constexpr int total = 37138461;
    std::vector<int32_t> row,col;
    std::vector<double> val;
    row.reserve(total); col.reserve(total); val.reserve(total);
    for (int i=0; i<stored; ++i) {
        int r,c;
        double v;
        if (!(in >> r >> c >> v) || r<1 || r>m || c<1 || c>n || !std::isfinite(v)) return 5;
        row.push_back(r); col.push_back(c); val.push_back(v);
        if (r!=c) {row.push_back(c); col.push_back(r); val.push_back(v);}
    }
    if (val.size()!=total || (in >> line)) return 6;
    std::cout << "rows=" << m << " stored=" << stored << " expanded=" << val.size() << '\n';
    save("row.i32",row); save("col.i32",col); save("vals.f64",val);
}
