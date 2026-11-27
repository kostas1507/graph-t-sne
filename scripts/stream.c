/* stream.c -- read bandwidth of this machine: sum of a 1 GB array.
 *   gcc -O3 -march=native -fopenmp scripts/stream.c -o bin/stream */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
  const long n = 1L << 27;  /* 1 GB of doubles */
  double *a = malloc(n * sizeof *a);
  #pragma omp parallel for
  for (long i = 0; i < n; i++) a[i] = 1;
  for (int p = 1; p <= omp_get_max_threads(); p *= 2) {
    double best = 1e9, s = 0;
    for (int r = 0; r < 5; r++) {
      double t = omp_get_wtime();
      #pragma omp parallel for num_threads(p) reduction(+: s)
      for (long i = 0; i < n; i++) s += a[i];
      t = omp_get_wtime() - t;
      if (t < best) best = t;
    }
    printf("p=%2d  %.1f GB/s  (%g)\n", p, n * sizeof *a / best / 1e9, s);
  }
  return 0;
}
