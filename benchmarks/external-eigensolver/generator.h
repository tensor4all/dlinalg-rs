/*
 * Deterministic problem generator shared by the external eigensolver driver
 * and its standalone test. It reproduces the matrix entries and block-cyclic
 * distribution of dlinalg/benches/support/mod.rs so that both programs solve
 * the same problem with the same distribution settings.
 */
#ifndef DLINALG_EXTERNAL_GENERATOR_H
#define DLINALG_EXTERNAL_GENERATOR_H

#include <stdint.h>

double dl_random(uint64_t i, uint64_t j, uint64_t salt);

/* Hermitian entry at global (i, j): lower triangle (i >= j) has +im. */
void dl_hermitian_entry(int i, int j, uint64_t salt, double *re, double *im);

/* Hermitian positive definite entry at global (i, j), same convention. */
void dl_spd_entry(int n, int i, int j, uint64_t salt, double *re, double *im);

/* Local length of one block-cyclic axis (offset 0, source rank 0). */
int dl_axis_local_len(int n, int block, int rank, int ranks);

/* Global index of local packed index `local` on a block-cyclic axis. */
int dl_local_to_global(int local, int block, int rank, int ranks);

/* Same derivation as dlinalg::eigensolver::getBandSize. */
int dl_full_solver_band_size(int tile);

/* Largest divisor of world_size not exceeding its square root. */
int dl_default_grid_rows(int world_size);

#endif
