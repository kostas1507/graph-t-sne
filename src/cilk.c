/* cilk.c -- cilk_for and cilk_spawn; the work-stealing scheduler balances
 * the rows and points of different cost. Threads: CILK_NWORKERS. */
#include "tsne.h"
#include <cilk/cilk.h>
#include <cilk/cilk_api.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

const char *version_name = "cilk";

int version_threads(int p) { (void)p; return __cilkrts_get_nworkers(); }

void compute_P(const csr_t *W, double u, double *beta, csr_t *P) {
  double *c = malloc(W->nnz * sizeof *c);
  #pragma cilk grainsize 256
  cilk_for (int64_t i = 0; i < W->n; i++) beta[i] = row_beta(W, i, u, c);
  #pragma cilk grainsize 256
  cilk_for (int64_t i = 0; i < W->n; i++)
    for (int64_t k = W->ptr[i]; k < W->ptr[i + 1]; k++) P->val[k] = sym_entry(W, c, i, k);
  free(c);
}

void compute_attr(const csr_t *P, const double *Y, double *F) {
  #pragma cilk grainsize 256
  cilk_for (int64_t i = 0; i < P->n; i++) attr_row(P, Y, i, F);
}

/* bounding box b = {xmin, xmax, ymin, ymax} by divide and conquer */
static void bbox(const double *Y, int64_t lo, int64_t hi, double b[4]) {
  if (hi - lo < 8192) {
    b[0] = b[2] = INFINITY;
    b[1] = b[3] = -INFINITY;
    for (int64_t i = lo; i < hi; i++) {
      b[0] = fmin(b[0], Y[2 * i]); b[1] = fmax(b[1], Y[2 * i]);
      b[2] = fmin(b[2], Y[2 * i + 1]); b[3] = fmax(b[3], Y[2 * i + 1]);
    }
    return;
  }
  double r[4];
  const int64_t mid = (lo + hi) / 2;
  cilk_spawn bbox(Y, lo, mid, b);
  bbox(Y, mid, hi, r);
  cilk_sync;
  b[0] = fmin(b[0], r[0]); b[1] = fmax(b[1], r[1]);
  b[2] = fmin(b[2], r[2]); b[3] = fmax(b[3], r[3]);
}

/* merge sort: the two halves in parallel, then a sequential merge */
static void psort(kv_t *a, kv_t *tmp, int64_t n) {
  if (n < 16384) { msort(a, tmp, n); return; }
  const int64_t h = n / 2;
  cilk_spawn psort(a, tmp, h);
  psort(a + h, tmp + h, n - h);
  cilk_sync;
  merge(a, h, a + h, n - h, tmp);
  memcpy(a, tmp, n * sizeof *a);
}

void build_tree(const double *Y, int64_t n, int m, tree_t *T) {
  double b[4];
  bbox(Y, 0, n, b);
  tree_init(T, n, m, b[0], b[1], b[2], b[3]);

  kv_t *a = malloc(n * sizeof *a), *tmp = malloc(n * sizeof *tmp);
  cilk_for (int64_t i = 0; i < n; i++) a[i] = (kv_t){morton(Y[2 * i], Y[2 * i + 1], T), i};
  psort(a, tmp, n);
  cilk_for (int64_t k = 0; k < n; k++) {
    T->code[k] = a[k].key;
    T->perm[k] = a[k].idx;
    T->ys[2 * k] = Y[2 * a[k].idx];
    T->ys[2 * k + 1] = Y[2 * a[k].idx + 1];
  }
  free(a); free(tmp);

  int *nk = malloc(n * sizeof *nk);
  for (;;) {  /* one level at a time */
    const int l = T->nlevels - 1;
    const int64_t a0 = T->lev[l], cnt = T->lev[l + 1] - a0;
    cilk_for (int64_t id = 0; id < cnt; id++) nk[id] = node_split(T, &T->node[a0 + id], NULL);
    if (tree_add_level(T, nk) == 0) break;
    cilk_for (int64_t id = a0; id < a0 + cnt; id++)
      if (T->node[id].nchild) node_children(T, &T->node[id], &T->node[T->node[id].child]);
  }
  free(nk);
}

void compute_com(tree_t *T) {
  for (int l = T->nlevels - 1; l >= 0; l--)
    cilk_for (int64_t id = T->lev[l]; id < T->lev[l + 1]; id++) node_com(T, id);
}

double bh_walk(const tree_t *T, double theta, double *F, double *zp) {
  #pragma cilk grainsize 256
  cilk_for (int64_t k = 0; k < T->n; k++) {
    const int64_t i = T->perm[k];
    bh_point(T, k, theta, &F[2 * i], &F[2 * i + 1], &zp[i]);
  }
  const double Z = sum_fixed(zp, T->n);
  cilk_for (int64_t i = 0; i < 2 * T->n; i++) F[i] /= Z;
  return Z;
}

double direct_rep(const double *Y, int64_t n, double *F, double *zp) {
  #pragma cilk grainsize 256
  cilk_for (int64_t i = 0; i < n; i++) direct_point(Y, n, i, &F[2 * i], &F[2 * i + 1], &zp[i]);
  const double Z = sum_fixed(zp, n);
  cilk_for (int64_t i = 0; i < 2 * n; i++) F[i] /= Z;
  return Z;
}

void gradient(const double *Fa, const double *Fr, int64_t n, double *g) {
  cilk_for (int64_t i = 0; i < 2 * n; i++) g[i] = 4 * (Fa[i] - Fr[i]);
}
