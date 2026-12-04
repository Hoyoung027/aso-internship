// Run the original ZipServ CPU encoder without a CUDA device.
// Build with -I /path/to/ZipServ_ASPLOS26/kernel_benchmark.
#include "utils.h"
#include <cstdlib>

template<class T> void write_array(std::ofstream& out, const T* data, size_t n) {
    if (n) out.write(reinterpret_cast<const char*>(data), n * sizeof(T));
}

int main(int argc, char** argv) {
    if (argc != 6) return 2;  // input.bin output.bin M K first_exponent
    int m = std::stoi(argv[3]), k = std::stoi(argv[4]), start = std::stoi(argv[5]);
    if (m <= 0 || k <= 0 || m % 64 || k % 64 || start < 0 || start > 249) return 2;
    std::vector<__nv_bfloat16> input(size_t(m) * k);
    std::ifstream in(argv[1], std::ios::binary);
    in.read(reinterpret_cast<char*>(input.data()), input.size() * 2);
    if (!in) return 3;
    int exponents[7];
    for (int i = 0; i < 7; ++i) exponents[i] = start + i;
    __nv_bfloat16* full = nullptr;
    uint8_t* signs = nullptr;
    uint64_t *b1 = nullptr, *b2 = nullptr, *b3 = nullptr;
    int *counts = nullptr, *median = nullptr, *global = nullptr, max_high = 0, max_full = 0;
    int g = CompressBF16MatrixTripleBitmap_Host(input.data(), m, k,
        8, 16, 64, 8, 64, 64, exponents, &full, &signs, &b1, &b2, &b3,
        &counts, &median, &global, max_high, max_full);
    if (g <= 0) return 4;
    std::ofstream out(argv[2], std::ios::binary);
    int header[] = {global[g * 2], global[g * 2 + 1], max_high, max_full};
    write_array(out, header, 4);
    write_array(out, b1, g * 64); write_array(out, b2, g * 64); write_array(out, b3, g * 64);
    write_array(out, signs, header[0]); write_array(out, full, header[1]);
    write_array(out, counts, g * 64 * 2); write_array(out, median, g * 4 * 2);
    write_array(out, global, (g + 1) * 2);
    free(full); free(signs); free(b1); free(b2); free(b3);
    free(counts); free(median); free(global);
    return out ? 0 : 5;
}
