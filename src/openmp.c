/* openmp.c -- parallel for loops. Loops over rows or points use
 * schedule(runtime): dynamic,256 by default, or set OMP_SCHEDULE. */
#include "tsne.h"
#include <math.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>

const char *version_name = "openmp";

int version_threads(int p) {
  omp_set_num_threads(p);
  if (!getenv("OMP_SCHEDULE")) omp_set_schedule(omp_sched_dynamic, 256);
  return p;
}

void compute_P(const csr_t *W, double u, double *beta, csr_t *P) {
  double *c = malloc(W->nnz * sizeof *c);
  #pragma omp parallel
  {
    #pragma omp for schedule(runtime)
    for (int64_t i = 0; i < W->n; i++) beta[i] = row_beta(W, i, u, c);
    /* implicit barrier: all p_{j|i} are ready */
    #pragma omp for schedule(runtime)
    for (int64_t i = 0; i < W->n; i++)
      for (int64_t k = W->ptr[i]; k < W->ptr[i + 1]; k++) P->val[k] = sym_entry(W, c, i, k);
  }
  free(c);
}

void compute_attr(const csr_t *P, const double *Y, double *F) {
  #pragma omp parallel for schedule(runtime)
  for (int64_t i = 0; i < P->n; i++) attr_row(P, Y, i, F);
}

/* merge sort: the two halves as tasks, then a sequential merge */
static void psort(kv_t *a, kv_t *tmp, int64_t n) {
  if (n < 16384) { msort(a, tmp, n); return; }
  const int64_t h = n / 2;
  #pragma omp task
  psort(a, tmp, h);
  psort(a + h, tmp + h, n - h);
  #pragma omp taskwait
  merge(a, h, a + h, n - h, tmp);
  memcpy(a, tmp, n * sizeof *a);
}

void build_tree(const double *Y, int64_t n, int m, tree_t *T) {
  double xmin = INFINITY, xmax = -INFINITY, ymin = INFINITY, ymax = -INFINITY;
  #pragma omp parallel for reduction(min: xmin, ymin) reduction(max: xmax, ymax)
  for (int64_t i = 0; i < n; i++) {
    xmin = fmin(xmin, Y[2 * i]); xmax = fmax(xmax, Y[2 * i]);
    ymin = fmin(ymin, Y[2 * i + 1]); ymax = fmax(ymax, Y[2 * i + 1]);
  }
  tree_init(T, n, m, xmin, xmax, ymin, ymax);

  kv_t *a = malloc(n * sizeof *a), *tmp = malloc(n * sizeof *tmp);
  #pragma omp parallel for
  for (int64_t i = 0; i < n; i++) a[i] = (kv_t){morton(Y[2 * i], Y[2 * i + 1], T), i};
  #pragma omp parallel
  #pragma omp single
  psort(a, tmp, n);
  #pragma omp parallel for
  for (int64_t k = 0; k < n; k++) {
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
    #pragma omp parallel for
    for (int64_t id = 0; id < cnt; id++) nk[id] = node_split(T, &T->node[a0 + id], NULL);
    if (tree_add_level(T, nk) == 0) break;
    #pragma omp parallel for
    for (int64_t id = a0; id < a0 + cnt; id++)
      if (T->node[id].nchild) node_children(T, &T->node[id], &T->node[T->node[id].child]);
  }
  free(nk);
}

void compute_com(tree_t *T) {
  for (int l = T->nlevels - 1; l >= 0; l--) {
    #pragma omp parallel for
    for (int64_t id = T->lev[l]; id < T->lev[l + 1]; id++) node_com(T, id);
  }
}

double bh_walk(const tree_t *T, double theta, double *F, double *zp) {
  #pragma omp parallel for schedule(runtime)
  for (int64_t k = 0; k < T->n; k++) {
    const int64_t i = T->perm[k];
    bh_point(T, k, theta, &F[2 * i], &F[2 * i + 1], &zp[i]);
  }
  const double Z = sum_fixed(zp, T->n);
  #pragma omp parallel for
  for (int64_t i = 0; i < 2 * T->n; i++) F[i] /= Z;
  return Z;
}

double direct_rep(const double *Y, int64_t n, double *F, double *zp) {
  #pragma omp parallel for schedule(runtime)
  for (int64_t i = 0; i < n; i++) direct_point(Y, n, i, &F[2 * i], &F[2 * i + 1], &zp[i]);
  const double Z = sum_fixed(zp, n);
  #pragma omp parallel for
  for (int64_t i = 0; i < 2 * n; i++) F[i] /= Z;
  return Z;
}

void gradient(const double *Fa, const double *Fr, int64_t n, double *g) {
  #pragma omp parallel for
  for (int64_t i = 0; i < 2 * n; i++) g[i] = 4 * (Fa[i] - Fr[i]);
}
