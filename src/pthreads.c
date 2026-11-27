/* pthreads.c -- one team of p threads per phase (SPMD, thread tid of p).
 * Rows with very different degrees: static blocks of equal nnz, or
 * dynamic chunks taken from an atomic counter. Steps that depend on each
 * other are separated by a barrier. */
#include "tsne.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

const char *version_name = "pthreads";

#define CHUNK 256
static int NT = 1;
static pthread_barrier_t bar;

int version_threads(int p) {
  NT = p < 1 ? 1 : p > 256 ? 256 : p;
  pthread_barrier_init(&bar, NULL, NT);
  return NT;
}

typedef struct { void (*fn)(int, void *); void *arg; int tid; } job_t;

static void *start(void *j) {
  job_t *J = j;
  J->fn(J->tid, J->arg);
  return NULL;
}

/* Run fn(tid, arg) on NT threads; the calling thread is tid 0. */
static void run(void (*fn)(int, void *), void *arg) {
  pthread_t th[NT];
  job_t job[NT];
  for (int t = 0; t < NT; t++) job[t] = (job_t){fn, arg, t};
  for (int t = 1; t < NT; t++) pthread_create(&th[t], NULL, start, &job[t]);
  fn(0, arg);
  for (int t = 1; t < NT; t++) pthread_join(th[t], NULL);
}

static int64_t blk(int64_t n, int t) { return n * t / NT; }  /* block t is [blk(t), blk(t+1)) */

/* First row of thread t when the rows are split into blocks of equal nnz. */
static int64_t nnz_blk(const csr_t *A, int t) {
  const int64_t target = A->nnz * t / NT;
  int64_t lo = 0, hi = A->n;
  while (lo < hi) {
    const int64_t mid = (lo + hi) / 2;
    if (A->ptr[mid] < target) lo = mid + 1; else hi = mid;
  }
  return lo;
}

/* ---------------- P ---------------- */

typedef struct { const csr_t *W; double u, *beta, *c; csr_t *P; atomic_llong next; } p_args;

static void p_worker(int tid, void *v) {
  p_args *A = v;
  const csr_t *W = A->W;
  for (int64_t s; (s = atomic_fetch_add(&A->next, CHUNK)) < W->n;)
    for (int64_t i = s; i < s + CHUNK && i < W->n; i++) A->beta[i] = row_beta(W, i, A->u, A->c);
  pthread_barrier_wait(&bar);  /* all p_{j|i} are needed below */
  for (int64_t i = nnz_blk(W, tid); i < nnz_blk(W, tid + 1); i++)
    for (int64_t k = W->ptr[i]; k < W->ptr[i + 1]; k++) A->P->val[k] = sym_entry(W, A->c, i, k);
}

void compute_P(const csr_t *W, double u, double *beta, csr_t *P) {
  p_args A = {W, u, beta, malloc(W->nnz * sizeof(double)), P, 0};
  run(p_worker, &A);
  free(A.c);
}

/* ---------------- attraction ---------------- */

typedef struct { const csr_t *P; const double *Y; double *F; } a_args;

static void a_worker(int tid, void *v) {
  a_args *A = v;
  for (int64_t i = nnz_blk(A->P, tid); i < nnz_blk(A->P, tid + 1); i++) attr_row(A->P, A->Y, i, A->F);
}

void compute_attr(const csr_t *P, const double *Y, double *F) {
  a_args A = {P, Y, F};
  run(a_worker, &A);
}

/* ---------------- quadtree ---------------- */

typedef struct {
  const double *Y; int64_t n; int m; tree_t *T;
  double bb[256][4];
  kv_t *a, *tmp;
  int *nk;
  int64_t added;
} t_args;

static void t_worker(int tid, void *v) {
  t_args *A = v;
  tree_t *T = A->T;
  const double *Y = A->Y;
  const int64_t n = A->n, lo = blk(n, tid), hi = blk(n, tid + 1);

  /* 1. bounding box: partial per thread, then combined by thread 0 */
  double *b = A->bb[tid];
  b[0] = b[2] = INFINITY;
  b[1] = b[3] = -INFINITY;
  for (int64_t i = lo; i < hi; i++) {
    b[0] = fmin(b[0], Y[2 * i]); b[1] = fmax(b[1], Y[2 * i]);
    b[2] = fmin(b[2], Y[2 * i + 1]); b[3] = fmax(b[3], Y[2 * i + 1]);
  }
  pthread_barrier_wait(&bar);
  if (tid == 0) {
    for (int t = 1; t < NT; t++) {
      b[0] = fmin(b[0], A->bb[t][0]); b[1] = fmax(b[1], A->bb[t][1]);
      b[2] = fmin(b[2], A->bb[t][2]); b[3] = fmax(b[3], A->bb[t][3]);
    }
    tree_init(T, n, A->m, b[0], b[1], b[2], b[3]);
  }
  pthread_barrier_wait(&bar);

  /* 2. Morton codes, each thread sorts its block */
  for (int64_t i = lo; i < hi; i++) A->a[i] = (kv_t){morton(Y[2 * i], Y[2 * i + 1], T), i};
  msort(A->a + lo, A->tmp + lo, hi - lo);
  pthread_barrier_wait(&bar);

  /* 3. merge the sorted blocks pairwise: log2(p) rounds */
  for (int w = 1; w < NT; w *= 2) {
    if (tid % (2 * w) == 0 && tid + w < NT) {
      const int64_t a0 = blk(n, tid), a1 = blk(n, tid + w);
      const int64_t a2 = blk(n, tid + 2 * w < NT ? tid + 2 * w : NT);
      merge(A->a + a0, a1 - a0, A->a + a1, a2 - a1, A->tmp + a0);
      memcpy(A->a + a0, A->tmp + a0, (a2 - a0) * sizeof(kv_t));
    }
    pthread_barrier_wait(&bar);
  }
  for (int64_t k = lo; k < hi; k++) {
    const int64_t i = A->a[k].idx;
    T->code[k] = A->a[k].key;
    T->perm[k] = i;
    T->ys[2 * k] = Y[2 * i];
    T->ys[2 * k + 1] = Y[2 * i + 1];
  }
  pthread_barrier_wait(&bar);

  /* 4. the tree, one level at a time */
  for (;;) {
    const int l = T->nlevels - 1;
    const int64_t a0 = T->lev[l], cnt = T->lev[l + 1] - a0;
    for (int64_t id = blk(cnt, tid); id < blk(cnt, tid + 1); id++)
      A->nk[id] = node_split(T, &T->node[a0 + id], NULL);
    pthread_barrier_wait(&bar);
    if (tid == 0) A->added = tree_add_level(T, A->nk);
    pthread_barrier_wait(&bar);
    if (A->added == 0) break;
    for (int64_t id = a0 + blk(cnt, tid); id < a0 + blk(cnt, tid + 1); id++)
      if (T->node[id].nchild) node_children(T, &T->node[id], &T->node[T->node[id].child]);
    pthread_barrier_wait(&bar);
  }
}

void build_tree(const double *Y, int64_t n, int m, tree_t *T) {
  t_args *A = malloc(sizeof *A);
  *A = (t_args){.Y = Y, .n = n, .m = m, .T = T};
  A->a = malloc(n * sizeof(kv_t));
  A->tmp = malloc(n * sizeof(kv_t));
  A->nk = malloc(n * sizeof(int));
  run(t_worker, A);
  free(A->a); free(A->tmp); free(A->nk); free(A);
}

/* ---------------- centers of mass ---------------- */

static void c_worker(int tid, void *v) {
  tree_t *T = v;
  for (int l = T->nlevels - 1; l >= 0; l--) {  /* deepest level first */
    const int64_t a0 = T->lev[l], cnt = T->lev[l + 1] - a0;
    for (int64_t id = a0 + blk(cnt, tid); id < a0 + blk(cnt, tid + 1); id++) node_com(T, id);
    pthread_barrier_wait(&bar);
  }
}

void compute_com(tree_t *T) { run(c_worker, T); }

/* ---------------- repulsion ---------------- */

typedef struct {
  const tree_t *T; const double *Y; int64_t n; double theta, *F, *zp, Z; atomic_llong next;
} r_args;

static void normalize(r_args *A, int tid) {
  pthread_barrier_wait(&bar);
  if (tid == 0) A->Z = sum_fixed(A->zp, A->n);
  pthread_barrier_wait(&bar);
  for (int64_t i = 2 * blk(A->n, tid); i < 2 * blk(A->n, tid + 1); i++) A->F[i] /= A->Z;
}

static void bh_worker(int tid, void *v) {
  r_args *A = v;
  const tree_t *T = A->T;
  for (int64_t s; (s = atomic_fetch_add(&A->next, CHUNK)) < T->n;)
    for (int64_t k = s; k < s + CHUNK && k < T->n; k++) {
      const int64_t i = T->perm[k];
      bh_point(T, k, A->theta, &A->F[2 * i], &A->F[2 * i + 1], &A->zp[i]);
    }
  normalize(A, tid);
}

double bh_walk(const tree_t *T, double theta, double *F, double *zp) {
  r_args A = {.T = T, .n = T->n, .theta = theta, .F = F, .zp = zp};
  run(bh_worker, &A);
  return A.Z;
}

static void d_worker(int tid, void *v) {
  r_args *A = v;
  for (int64_t s; (s = atomic_fetch_add(&A->next, CHUNK)) < A->n;)
    for (int64_t i = s; i < s + CHUNK && i < A->n; i++)
      direct_point(A->Y, A->n, i, &A->F[2 * i], &A->F[2 * i + 1], &A->zp[i]);
  normalize(A, tid);
}

double direct_rep(const double *Y, int64_t n, double *F, double *zp) {
  r_args A = {.Y = Y, .n = n, .F = F, .zp = zp};
  run(d_worker, &A);
  return A.Z;
}

/* ---------------- gradient ---------------- */

typedef struct { const double *Fa, *Fr; int64_t n; double *g; } g_args;

static void g_worker(int tid, void *v) {
  g_args *A = v;
  for (int64_t i = 2 * blk(A->n, tid); i < 2 * blk(A->n, tid + 1); i++) A->g[i] = 4 * (A->Fa[i] - A->Fr[i]);
}

void gradient(const double *Fa, const double *Fr, int64_t n, double *g) {
  g_args A = {Fa, Fr, n, g};
  run(g_worker, &A);
}
