/*
 * Standalone test of the external driver's problem generator and block-cyclic
 * mapping. It needs no MPI, ScaLAPACK or ELPA:
 *
 *   cc -O2 -std=c11 generator_test.c generator.c -lm -o generator_test
 */
#include "generator.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int failures = 0;

static void expect_near(const char *name, double actual, double expected, double tol) {
    if (fabs(actual - expected) > tol) {
        fprintf(stderr, "FAIL %s: got %.17g, expected %.17g\n", name, actual, expected);
        failures += 1;
    }
}

static void expect_int(const char *name, int actual, int expected) {
    if (actual != expected) {
        fprintf(stderr, "FAIL %s: got %d, expected %d\n", name, actual, expected);
        failures += 1;
    }
}

int main(void) {
    /* Values computed from dlinalg/benches/support/mod.rs. */
    expect_near("random(0,0,1)", dl_random(0, 0, 1), 0.03340936707397646, 1e-15);
    expect_near("random(3,1,1)", dl_random(3, 1, 1), 0.32529930729435164, 1e-15);
    expect_near("random(5,2,2)", dl_random(5, 2, 2), 0.1171562434083131, 1e-15);

    double re = 0.0, im = 0.0;
    dl_hermitian_entry(0, 1, 1, &re, &im);
    expect_near("hermitian(0,1) re", re, -0.47838671999293114, 1e-15);
    expect_near("hermitian(0,1) im", im, -0.47170067653835845, 1e-15);
    dl_hermitian_entry(1, 0, 1, &re, &im);
    expect_near("hermitian(1,0) re", re, -0.47838671999293114, 1e-15);
    expect_near("hermitian(1,0) im", im, 0.47170067653835845, 1e-15);
    dl_hermitian_entry(3, 2, 1, &re, &im);
    expect_near("hermitian(3,2) re", re, 0.020078291756779665, 1e-15);
    expect_near("hermitian(3,2) im", im, -0.3592700124015933, 1e-15);
    dl_hermitian_entry(2, 2, 1, &re, &im);
    expect_near("hermitian(2,2) im", im, 0.0, 0.0);

    dl_spd_entry(9, 2, 2, 1, &re, &im);
    expect_near("spd(2,2) re", re, 9.79710647177301, 1e-14);
    expect_near("spd(2,2) im", im, 0.0, 0.0);
    dl_spd_entry(9, 1, 2, 1, &re, &im);
    expect_near("spd(1,2) re", re, 0.1992588736208587, 1e-15);
    expect_near("spd(1,2) im", im, -0.43384785400665116, 1e-15);
    dl_spd_entry(9, 2, 1, 1, &re, &im);
    expect_near("spd(2,1) re", re, 0.1992588736208587, 1e-15);
    expect_near("spd(2,1) im", im, 0.43384785400665116, 1e-15);

    /* n=9, block=4 on a 2x3 grid: row lengths [5,4], column lengths [4,4,1]. */
    expect_int("row0 len", dl_axis_local_len(9, 4, 0, 2), 5);
    expect_int("row1 len", dl_axis_local_len(9, 4, 1, 2), 4);
    expect_int("col0 len", dl_axis_local_len(9, 4, 0, 3), 4);
    expect_int("col1 len", dl_axis_local_len(9, 4, 1, 3), 4);
    expect_int("col2 len", dl_axis_local_len(9, 4, 2, 3), 1);
    expect_int("row0 local 4", dl_local_to_global(4, 4, 0, 2), 8);
    expect_int("row1 local 0", dl_local_to_global(0, 4, 1, 2), 4);
    expect_int("col2 local 0", dl_local_to_global(0, 4, 2, 3), 8);

    expect_int("band tile 64", dl_full_solver_band_size(64), 64);
    expect_int("band tile 256", dl_full_solver_band_size(256), 128);
    expect_int("band tile 512", dl_full_solver_band_size(512), 128);
    expect_int("grid rows 6", dl_default_grid_rows(6), 2);
    expect_int("grid rows 4", dl_default_grid_rows(4), 2);
    expect_int("grid rows 3", dl_default_grid_rows(3), 1);

    if (failures != 0) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    puts("generator test passed");
    return 0;
}
