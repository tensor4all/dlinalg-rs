#include "generator.h"

#include <math.h>

double dl_random(uint64_t i, uint64_t j, uint64_t salt) {
    uint64_t x = (i << 32) ^ j ^ (salt << 48) ^ UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return (double)((x ^ (x >> 31)) >> 11) / (double)(UINT64_C(1) << 53) - 0.5;
}

void dl_hermitian_entry(int i, int j, uint64_t salt, double *re, double *im) {
    int row = i > j ? i : j;
    int col = i < j ? i : j;
    *re = dl_random((uint64_t)row, (uint64_t)col, salt);
    double value = row == col
        ? 0.0
        : dl_random((uint64_t)row, (uint64_t)col, salt + 1);
    *im = i >= j ? value : -value;
}

void dl_spd_entry(int n, int i, int j, uint64_t salt, double *re, double *im) {
    int row = i > j ? i : j;
    int col = i < j ? i : j;
    if (row == col) {
        *re = (double)n + 1.0 + dl_random((uint64_t)row, (uint64_t)col, salt);
        *im = 0.0;
        return;
    }
    *re = dl_random((uint64_t)row, (uint64_t)col, salt);
    double value = dl_random((uint64_t)row, (uint64_t)col, salt + 1);
    *im = i > j ? value : -value;
}

int dl_axis_local_len(int n, int block, int rank, int ranks) {
    int q = n / block;
    int tail = q % ranks;
    int full = q / ranks;
    int len = full * block;
    if (rank < tail) {
        len += block;
    }
    if (rank == tail) {
        len += n % block;
    }
    return len;
}

int dl_local_to_global(int local, int block, int rank, int ranks) {
    int local_block = local / block;
    int offset = local % block;
    return (local_block * ranks + rank) * block + offset;
}

int dl_full_solver_band_size(int tile) {
    int divisor = tile / 100;
    while (divisor > 1) {
        if (tile % divisor == 0) {
            return tile / divisor;
        }
        divisor -= 1;
    }
    return tile;
}

int dl_default_grid_rows(int world_size) {
    for (int rows = world_size; rows >= 1; --rows) {
        if (world_size % rows == 0 && rows * rows <= world_size) {
            return rows;
        }
    }
    return 1;
}
