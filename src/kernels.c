/* kernels.c -- the sequential pieces of work; the versions call them on
 * the rows, points, or tree nodes each thread owns. */
#include "tsne.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- P ---------------- */

/* Conditional probabilities p_{j|i} of row i into c[], returns beta_i. */
double row_beta(const csr_t *W, int64_t i, double u, double *c) {
  const int64_t a = W->ptr[i], b = W->ptr[i + 1], d = b - a;
  if (d == 0) return 0;
  double wmax = W->val[a], wmin = W->val[a];
  for (int64_t k = a; k < b; k++) {
    if (W->val[k] > wmax) wmax = W->val[k];
    if (W->val[k] < wmin) wmin = W->val[k];
  }
  if (u >= d || wmax == wmin) {
    for (int64_t k = a; k < b; k++) c[k] = 1.0 / d;
    return 0;
  }
  const double target = log(u);
  for (int64_t k = a; k < b; k++) c[k] = log(W->val[k] / wmax);  /* <= 0 */

  /* H(beta) decreases in beta: double beta until H < target, then bisect */
  double beta = 1, lo = 0, hi = INFINITY;
  for (int it = 0; it < 200; it++) {
    double s = 0, sl = 0;
    for (int64_t k = a; k < b; k++) {
      const double e = exp(beta * c[k]);
      s += e;
      sl += e * c[k];
    }
    const double H = log(s) - beta * sl / s;
    if (fabs(H - target) < 1e-5) break;
    if (H > target) { lo = beta; beta = isinf(hi) ? 2 * beta : (lo + hi) / 2; }
    else            { hi = beta; beta = (lo + hi) / 2; }
  }
  double s = 0;
  for (int64_t k = a; k < b; k++) { c[k] = exp(beta * c[k]); s += c[k]; }
  for (int64_t k = a; k < b; k++) c[k] /= s;
  return beta;
}

/* p_ij = (p_{j|i} + p_{i|j}) / 2n for the entry k = (i, j). */
double sym_entry(const csr_t *W, const double *c, int64_t i, int64_t k) {
  const int64_t j = W->col[k];
  int64_t lo = W->ptr[j], hi = W->ptr[j + 1];
  while (lo < hi) {  /* find i in row j */
    const int64_t mid = (lo + hi) / 2;
    if (W->col[mid] < i) lo = mid + 1; else hi = mid;
  }
  const double cji = (lo < W->ptr[j + 1] && W->col[lo] == i) ? c[lo] : 0;
  return (c[k] + cji) / (2.0 * W->n);
}

/* ---------------- attraction ---------------- */

/* Row i of (D - A) Y^T, with A_ij = p_ij / (1 + d_ij^2) made on the fly. */
void attr_row(const csr_t *P, const double *Y, int64_t i, double *F) {
  const double xi = Y[2 * i], yi = Y[2 * i + 1];
  double fx = 0, fy = 0;
  for (int64_t k = P->ptr[i]; k < P->ptr[i + 1]; k++) {
    const int64_t j = P->col[k];
    const double dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];
    const double a = P->val[k] / (1 + dx * dx + dy * dy);
    fx += a * dx;
    fy += a * dy;
  }
  F[2 * i] = fx;
  F[2 * i + 1] = fy;
}

/* ---------------- quadtree ---------------- */

static uint64_t spread(uint64_t x) {  /* put a 0 bit between the bits of x */
  x &= 0xFFFFFFFFull;
  x = (x | (x << 16)) & 0x0000FFFF0000FFFFull;
  x = (x | (x << 8))  & 0x00FF00FF00FF00FFull;
  x = (x | (x << 4))  & 0x0F0F0F0F0F0F0F0Full;
  x = (x | (x << 2))  & 0x3333333333333333ull;
  x = (x | (x << 1))  & 0x5555555555555555ull;
  return x;
}

/* Morton (Z-order) code: interleaved bits of the cell of (x, y) in the
 * 2^30 x 2^30 grid over the bounding square. */
uint64_t morton(double x, double y, const tree_t *T) {
  const double s = (double)(1u << MORTON_BITS) / T->side;
  const uint64_t top = (1u << MORTON_BITS) - 1;
  uint64_t ix = (uint64_t)((x - T->x0) * s), iy = (uint64_t)((y - T->y0) * s);
  if (ix > top) ix = top;
  if (iy > top) iy = top;
  return (spread(ix) << 1) | spread(iy);
}

void tree_init(tree_t *T, int64_t n, int m, double xmin, double xmax,
               double ymin, double ymax) {
  T->n = n;
  T->m = m;
  T->x0 = xmin;
  T->y0 = ymin;
  T->side = fmax(xmax - xmin, ymax - ymin);
  if (T->side == 0) T->side = 1;
  for (int l = 0; l <= MORTON_BITS; l++) {
    const double s = T->side / (double)(1ull << l);
    T->diag2[l] = 2 * s * s;
  }
  T->code = malloc(n * sizeof *T->code);
  T->perm = malloc(n * sizeof *T->perm);
  T->ys = malloc(2 * n * sizeof *T->ys);
  T->cap = 1024;
  T->node = malloc(T->cap * sizeof *T->node);
  T->node[0] = (node_t){.lo = 0, .hi = n, .child = 0, .nchild = 0, .level = 0};
  T->nnodes = 1;
  T->nlevels = 1;
  T->lev[0] = 0;
  T->lev[1] = 1;
}

/* Stable merge; ties keep a before b, so every version sorts alike. */
void merge(const kv_t *a, int64_t na, const kv_t *b, int64_t nb, kv_t *out) {
  int64_t i = 0, j = 0, k = 0;
  while (i < na && j < nb) out[k++] = (b[j].key < a[i].key) ? b[j++] : a[i++];
  while (i < na) out[k++] = a[i++];
  while (j < nb) out[k++] = b[j++];
}

void msort(kv_t *a, kv_t *tmp, int64_t n) {
  if (n < 32) {  /* insertion sort */
    for (int64_t i = 1; i < n; i++) {
      kv_t x = a[i];
      int64_t j = i;
      for (; j > 0 && a[j - 1].key > x.key; j--) a[j] = a[j - 1];
      a[j] = x;
    }
    return;
  }
  const int64_t h = n / 2;
  msort(a, tmp, h);
  msort(a + h, tmp + h, n - h);
  merge(a, h, a + h, n - h, tmp);
  memcpy(a, tmp, n * sizeof *a);
}

/* Bounds b[0..4] of the four quadrants of a node (its codes are sorted).
 * Returns the number of nonempty children, 0 if the node stays a leaf. */
int node_split(const tree_t *T, const node_t *nd, int64_t b[5]) {
  if (nd->hi - nd->lo <= T->m || nd->level == MORTON_BITS) return 0;
  if (T->code[nd->lo] == T->code[nd->hi - 1]) return 0;  /* coincident points */
  const int shift = 2 * (MORTON_BITS - 1 - nd->level);
  int64_t bb[5];
  if (!b) b = bb;
  b[0] = nd->lo;
  b[4] = nd->hi;
  for (int q = 1; q < 4; q++) {  /* first point with quadrant >= q */
    int64_t lo = b[q - 1], hi = nd->hi;
    while (lo < hi) {
      const int64_t mid = (lo + hi) / 2;
      if ((int)((T->code[mid] >> shift) & 3) < q) lo = mid + 1; else hi = mid;
    }
    b[q] = lo;
  }
  int c = 0;
  for (int q = 0; q < 4; q++) c += b[q + 1] > b[q];
  return c;
}

/* Write the nonempty children of nd at out[0..nd->nchild). */
void node_children(const tree_t *T, const node_t *nd, node_t *out) {
  int64_t b[5];
  node_split(T, nd, b);
  for (int q = 0, c = 0; q < 4; q++)
    if (b[q + 1] > b[q])
      out[c++] = (node_t){.lo = b[q], .hi = b[q + 1], .level = nd->level + 1};
}

/* Given the child counts nk[] of the last level, give each of its nodes
 * the index of its first child and reserve the next level.
 * Returns the size of the new level (0: the tree is complete). */
int64_t tree_add_level(tree_t *T, const int *nk) {
  const int l = T->nlevels - 1;
  const int64_t a = T->lev[l], b = T->lev[l + 1];
  int64_t next = b;
  for (int64_t id = a; id < b; id++) {
    T->node[id].child = (int32_t)next;
    T->node[id].nchild = nk[id - a];
    next += nk[id - a];
  }
  if (next > T->cap) {
    while (T->cap < next) T->cap *= 2;
    T->node = realloc(T->node, T->cap * sizeof *T->node);
  }
  T->nnodes = next;
  if (next > b) {
    T->nlevels++;
    T->lev[l + 2] = next;
  }
  return next - b;
}

/* Center of mass of a node, from its points (leaf) or its children. */
void node_com(tree_t *T, int64_t id) {
  node_t *nd = &T->node[id];
  double sx = 0, sy = 0;
  if (nd->nchild == 0) {
    for (int64_t k = nd->lo; k < nd->hi; k++) {
      sx += T->ys[2 * k];
      sy += T->ys[2 * k + 1];
    }
  } else {
    for (int c = 0; c < nd->nchild; c++) {
      const node_t *ch = &T->node[nd->child + c];
      const double w = (double)(ch->hi - ch->lo);
      sx += w * ch->cx;
      sy += w * ch->cy;
    }
  }
  const double N = (double)(nd->hi - nd->lo);
  nd->cx = sx / N;
  nd->cy = sy / N;
}

/* Barnes-Hut walk for the sorted point k: unnormalized repulsion and its
 * share of Z. A cell is one body if r_cell / d < theta and it does not
 * hold the point itself. */
void bh_point(const tree_t *T, int64_t k, double theta, double *fx,
              double *fy, double *z) {
  const double xi = T->ys[2 * k], yi = T->ys[2 * k + 1], t2 = theta * theta;
  int32_t stack[4 * MORTON_BITS + 8];
  int sp = 0;
  double sx = 0, sy = 0, sz = 0;
  stack[sp++] = 0;
  while (sp) {
    const node_t *nd = &T->node[stack[--sp]];
    const double dx = xi - nd->cx, dy = yi - nd->cy, d2 = dx * dx + dy * dy;
    const int inside = k >= nd->lo && k < nd->hi;
    if (!inside && T->diag2[nd->level] < t2 * d2) {
      const double q = 1 / (1 + d2), N = (double)(nd->hi - nd->lo);
      sz += N * q;
      sx += N * q * q * dx;
      sy += N * q * q * dy;
    } else if (nd->nchild == 0) {
      for (int64_t j = nd->lo; j < nd->hi; j++) {
        if (j == k) continue;
        const double ex = xi - T->ys[2 * j], ey = yi - T->ys[2 * j + 1];
        const double q = 1 / (1 + ex * ex + ey * ey);
        sz += q;
        sx += q * q * ex;
        sy += q * q * ey;
      }
    } else {
      for (int c = 0; c < nd->nchild; c++) stack[sp++] = nd->child + c;
    }
  }
  *fx = sx;
  *fy = sy;
  *z = sz;
}

void tree_free(tree_t *T) {
  free(T->code); free(T->perm); free(T->ys); free(T->node);
}

/* ---------------- direct O(n^2) repulsion ---------------- */

void direct_point(const double *Y, int64_t n, int64_t i, double *fx,
                  double *fy, double *z) {
  const double xi = Y[2 * i], yi = Y[2 * i + 1];
  double sx = 0, sy = 0, sz = 0;
  for (int64_t j = 0; j < n; j++) {
    if (j == i) continue;
    const double dx = xi - Y[2 * j], dy = yi - Y[2 * j + 1];
    const double q = 1 / (1 + dx * dx + dy * dy);
    sz += q;
    sx += q * q * dx;
    sy += q * q * dy;
  }
  *fx = sx;
  *fy = sy;
  *z = sz;
}

/* Z in a fixed order, so that all versions give the same bits. */
double sum_fixed(const double *z, int64_t n) {
  double s = 0;
  for (int64_t i = 0; i < n; i++) s += z[i];
  return s;
}
