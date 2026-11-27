/* tsne.h -- data structures and the sequential building blocks shared by
 * the four versions (seq, pthreads, openmp, cilk). Each version only
 * decides how the work is split among threads. */
#ifndef TSNE_H
#define TSNE_H
#include <stdint.h>

/* Symmetric sparse matrix in CSR (= CSC, since it is symmetric). */
typedef struct {
  int64_t n, nnz;
  int64_t *ptr;   /* n + 1 */
  int32_t *col;   /* nnz, sorted within each row */
  double  *val;   /* nnz */
} csr_t;

/* A quadtree cell: the points ys[lo..hi) in Morton order.
 * Children are nodes child..child+nchild-1 (nchild = 0 for a leaf). */
typedef struct {
  int64_t lo, hi;
  int32_t child, nchild, level, pad;
  double cx, cy;  /* center of mass */
} node_t;

#define MORTON_BITS 30  /* per coordinate; also the maximum depth */

typedef struct {
  int64_t n;
  int m;                /* leaf capacity */
  double x0, y0, side;  /* bounding square */
  double diag2[MORTON_BITS + 1];  /* squared cell diagonal per level */
  uint64_t *code;       /* n, sorted Morton codes */
  int64_t *perm;        /* n, perm[k] = original index of sorted point k */
  double *ys;           /* 2n, sorted coordinates */
  node_t *node;         /* nodes, level by level (breadth first) */
  int64_t nnodes, cap;
  int nlevels;
  int64_t lev[MORTON_BITS + 2];  /* level l is node[lev[l]..lev[l+1]) */
} tree_t;

typedef struct { uint64_t key; int64_t idx; } kv_t;

/* ---- building blocks (kernels.c), all sequential ---- */
double row_beta(const csr_t *W, int64_t i, double u, double *c);
double sym_entry(const csr_t *W, const double *c, int64_t i, int64_t k);
void   attr_row(const csr_t *P, const double *Y, int64_t i, double *F);

uint64_t morton(double x, double y, const tree_t *T);
void   tree_init(tree_t *T, int64_t n, int m, double xmin, double xmax,
                 double ymin, double ymax);
void   msort(kv_t *a, kv_t *tmp, int64_t n);
void   merge(const kv_t *a, int64_t na, const kv_t *b, int64_t nb, kv_t *out);
int    node_split(const tree_t *T, const node_t *nd, int64_t b[5]);
void   node_children(const tree_t *T, const node_t *nd, node_t *out);
int64_t tree_add_level(tree_t *T, const int *nk);
void   node_com(tree_t *T, int64_t id);
void   bh_point(const tree_t *T, int64_t k, double theta, double *fx,
                double *fy, double *z);
void   direct_point(const double *Y, int64_t n, int64_t i, double *fx,
                    double *fy, double *z);
void   tree_free(tree_t *T);
double sum_fixed(const double *z, int64_t n);

/* ---- one parallel version (seq.c, pthreads.c, openmp.c, cilk.c) ---- */
extern const char *version_name;
int  version_threads(int p);  /* set up p threads; returns the number used */
void compute_P(const csr_t *W, double u, double *beta, csr_t *P);
void compute_attr(const csr_t *P, const double *Y, double *F);
void build_tree(const double *Y, int64_t n, int m, tree_t *T);
void compute_com(tree_t *T);
double bh_walk(const tree_t *T, double theta, double *F, double *zp);
double direct_rep(const double *Y, int64_t n, double *F, double *zp);
void gradient(const double *Fa, const double *Fr, int64_t n, double *g);

#endif
