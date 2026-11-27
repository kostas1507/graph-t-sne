/* main.c -- read a graph, compute the t-SNE gradient at Y0 phase by phase,
 * time each phase, and check against the reference.
 *
 *   tsne_<version> data/<graph> [-p threads] [-m leaf] [-t theta]
 *                  [-r reps] [-o out.mat] [-D] [-s N]
 *
 *   -D    also the direct O(n^2) repulsion
 *   -s N  only the repulsion on N random points (points in random order)
 */
#define _GNU_SOURCE
#include "../starter/data.h"
#include "tsne.h"
#include <malloc.h>
#include <math.h>
#include <matio.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static double median(double *t, int r) {
  qsort(t, r, sizeof *t, cmp_double);
  return r % 2 ? t[r / 2] : (t[r / 2 - 1] + t[r / 2]) / 2;
}

/* max |x - ref| / max |ref| */
static double rel_err(const double *x, const double *ref, int64_t len) {
  double e = 0, m = 0;
  for (int64_t i = 0; i < len; i++) {
    e = fmax(e, fabs(x[i] - ref[i]));
    m = fmax(m, fabs(ref[i]));
  }
  return e / m;
}

static double abs_err(const double *x, const double *ref, int64_t len) {
  double e = 0;
  for (int64_t i = 0; i < len; i++) e = fmax(e, fabs(x[i] - ref[i]));
  return e;
}

static uint64_t fnv(uint64_t h, const void *p, size_t len) {  /* FNV-1a */
  const unsigned char *s = p;
  for (size_t i = 0; i < len; i++) h = (h ^ s[i]) * 1099511628211ull;
  return h;
}

static void write_var(mat_t *f, const char *name, double *x, size_t r, size_t c) {
  size_t dims[2] = {r, c};
  matvar_t *v = Mat_VarCreate(name, MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims, x,
                              MAT_F_DONT_COPY_DATA);
  Mat_VarWrite(f, v, MAT_COMPRESSION_ZLIB);
  Mat_VarFree(v);
}

/* CSC (int64 rows) -> CSR (int32 columns); the same matrix, W symmetric. */
static void to_csr(const graph_t *G, csr_t *W) {
  W->n = G->n;
  W->nnz = G->nnz;
  W->ptr = malloc((G->n + 1) * sizeof *W->ptr);
  W->col = malloc(G->nnz * sizeof *W->col);
  W->val = malloc(G->nnz * sizeof *W->val);
  memcpy(W->ptr, G->colptr, (G->n + 1) * sizeof *W->ptr);
  memcpy(W->val, G->val, G->nnz * sizeof *W->val);
  for (int64_t k = 0; k < G->nnz; k++) W->col[k] = (int32_t)G->row[k];
  for (int64_t i = 0; i < G->n; i++)
    for (int64_t k = W->ptr[i] + 1; k < W->ptr[i + 1]; k++)
      if (W->col[k] <= W->col[k - 1]) { fprintf(stderr, "rows not sorted\n"); exit(1); }
}

/* -s N: Barnes-Hut and direct repulsion on N random points of Y0. */
static void subsample_run(const char *name, const double *Y0, int64_t n0,
                          int64_t N, int m, double theta, int reps, int p, int direct) {
  double *Y = malloc(2 * n0 * sizeof *Y);
  memcpy(Y, Y0, 2 * n0 * sizeof *Y);
  srand(1);
  for (int64_t i = 0; i < N; i++) {  /* partial Fisher-Yates */
    const int64_t j = i + (int64_t)(((double)rand() / ((double)RAND_MAX + 1)) * (n0 - i));
    double t0 = Y[2 * i], t1 = Y[2 * i + 1];
    Y[2 * i] = Y[2 * j]; Y[2 * i + 1] = Y[2 * j + 1];
    Y[2 * j] = t0; Y[2 * j + 1] = t1;
  }
  double *F = malloc(2 * N * sizeof *F), *Fd = malloc(2 * N * sizeof *Fd);
  double *zp = malloc(N * sizeof *zp);
  double tt[4][64] = {{0}}, Z = 0, Zd = 0;
  for (int r = -1; r < reps; r++) {  /* r = -1: warm up */
    tree_t T;
    double t0 = now();
    build_tree(Y, N, m, &T);
    double t1 = now();
    compute_com(&T);
    double t2 = now();
    Z = bh_walk(&T, theta, F, zp);
    double t3 = now();
    tree_free(&T);
    if (r >= 0) { tt[0][r] = t1 - t0; tt[1][r] = t2 - t1; tt[2][r] = t3 - t2; }
  }
  for (int r = -1; direct && r < reps; r++) {  /* after Barnes-Hut, as in the full run */
    double t0 = now();
    Zd = direct_rep(Y, N, Fd, zp);
    if (r >= 0) tt[3][r] = now() - t0;
  }
  printf("SUB,%s,%s,%d,%lld,%d,%g,%.6e,%.6e,%.6e,%.6e,%.3e,%.3e\n", version_name, name, p,
         (long long)N, m, theta, median(tt[0], reps), median(tt[1], reps),
         median(tt[2], reps), median(tt[3], reps), direct ? rel_err(F, Fd, 2 * N) : 0,
         direct ? fabs(Z - Zd) / Zd : 0);
  free(Y); free(F); free(Fd); free(zp);
}

int main(int argc, char **argv) {
  int p = (int)sysconf(_SC_NPROCESSORS_ONLN), m = 16, reps = 5, direct = 0;
  double theta = -1;
  int64_t sub = 0;
  const char *out = NULL;
  int opt;
  while ((opt = getopt(argc, argv, "p:m:t:r:o:Ds:")) != -1) {
    switch (opt) {
      case 'p': p = atoi(optarg); break;
      case 'm': m = atoi(optarg); break;
      case 't': theta = atof(optarg); break;
      case 'r': reps = atoi(optarg); break;
      case 'o': out = optarg; break;
      case 'D': direct = 1; break;
      case 's': sub = atoll(optarg); break;
      default: return 1;
    }
  }
  if (optind != argc - 1 || reps < 1 || reps > 64) {
    fprintf(stderr, "usage: %s data/<graph> [-p threads] [-m leaf] [-t theta] "
                    "[-r reps<=64] [-o out.mat] [-D] [-s N]\n", argv[0]);
    return 1;
  }
  /* keep freed memory in the heap, so repetitions do not page-fault again */
  mallopt(M_MMAP_MAX, 0);
  mallopt(M_TRIM_THRESHOLD, 1 << 30);

  const char *base = argv[optind], *name = strrchr(base, '/') ? strrchr(base, '/') + 1 : base;
  graph_t G; state_t S; ref_t R;
  if (read_graph(base, &G) || read_state(base, &S)) return 1;
  if (theta < 0) theta = S.theta;
  p = version_threads(p);

  if (sub) {
    subsample_run(name, S.Y0, S.n, sub < S.n ? sub : S.n, m, theta, reps, p, direct);
    return 0;
  }
  if (read_ref(base, &R)) return 1;

  csr_t W, P;
  to_csr(&G, &W);
  free_graph(&G);
  const int64_t n = W.n;
  P = W;
  P.val = malloc(W.nnz * sizeof *P.val);
  double *beta = malloc(n * sizeof *beta), *Fa = malloc(2 * n * sizeof *Fa);
  double *Fr = malloc(2 * n * sizeof *Fr), *g = malloc(2 * n * sizeof *g);
  double *Fd = malloc(2 * n * sizeof *Fd), *zp = malloc(n * sizeof *zp);
  double Z = 0, Zd = 0;
  enum { TP, TA, TT, TC, TW, TG, TD, NT };
  double t[NT][64];
  int64_t nnodes = 0;
  int nlevels = 0;

  for (int r = -1; r < reps; r++) {  /* r = -1: warm up, not timed */
    double c[NT + 1];
    tree_t T;
    c[0] = now();
    compute_P(&W, S.u, beta, &P);
    c[1] = now();
    compute_attr(&P, S.Y0, Fa);
    c[2] = now();
    build_tree(S.Y0, n, m, &T);
    c[3] = now();
    compute_com(&T);
    c[4] = now();
    Z = bh_walk(&T, theta, Fr, zp);
    c[5] = now();
    gradient(Fa, Fr, n, g);
    c[6] = now();
    if (direct) Zd = direct_rep(S.Y0, n, Fd, zp);
    c[7] = now();
    nnodes = T.nnodes;
    nlevels = T.nlevels;
    tree_free(&T);
    if (r >= 0)
      for (int k = 0; k < NT; k++) t[k][r] = c[k + 1] - c[k];
  }
  double med[NT];
  for (int k = 0; k < NT; k++) med[k] = median(t[k], reps);

  const double eb = abs_err(beta, R.beta, n), ea = rel_err(Fa, R.Fattr, 2 * n);
  const double er = rel_err(Fr, R.Frep, 2 * n), ez = fabs(Z - R.Z) / R.Z;
  uint64_t h = 14695981039346656037ull;
  h = fnv(h, beta, n * sizeof *beta);
  h = fnv(h, Fa, 2 * n * sizeof *Fa);
  h = fnv(h, Fr, 2 * n * sizeof *Fr);
  h = fnv(h, &Z, sizeof Z);

  printf("%s  %s  n=%lld nnz=%lld  p=%d m=%d theta=%g  (median of %d)\n", version_name,
         name, (long long)n, (long long)W.nnz, p, m, theta, reps);
  printf("  time [s]  P %.4f  attr %.4f  tree %.4f  com %.4f  walk %.4f  grad %.4f",
         med[TP], med[TA], med[TT], med[TC], med[TW], med[TG]);
  if (direct) printf("  direct %.4f", med[TD]);
  printf("\n  tree: %lld nodes, %d levels\n", (long long)nnodes, nlevels);
  printf("  error   beta %.2e  Fattr %.2e  Frep %.2e  Z %.2e\n", eb, ea, er, ez);
  if (direct)
    printf("  direct  Frep %.2e  Z %.2e  (vs reference)\n",
           rel_err(Fd, R.Frep, 2 * n), fabs(Zd - R.Z) / R.Z);
  printf("  hash %016llx\n", (unsigned long long)h);
  printf("RUN,%s,%s,%lld,%lld,%d,%d,%g,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,"
         "%.3e,%.3e,%.3e,%.3e,%lld,%d,%016llx\n", version_name, name, (long long)n,
         (long long)W.nnz, p, m, theta, med[TP], med[TA], med[TT], med[TC], med[TW],
         med[TG], direct ? med[TD] : 0.0, eb, ea, er, ez, (long long)nnodes, nlevels,
         (unsigned long long)h);

  if (out) {
    mat_t *f = Mat_CreateVer(out, NULL, MAT_FT_MAT73);
    if (!f) { fprintf(stderr, "cannot write %s\n", out); return 1; }
    write_var(f, "beta", beta, n, 1);
    write_var(f, "Fattr", Fa, 2, n);
    write_var(f, "Frep", Fr, 2, n);
    write_var(f, "Z", &Z, 1, 1);
    write_var(f, "grad", g, 2, n);
    Mat_Close(f);
  }
  return 0;
}
