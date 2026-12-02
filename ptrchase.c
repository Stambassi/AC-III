// Pointer-chasing: lista encadeada embaralhada (ciclo unico, algoritmo de Sattolo).
// Uso: ./ptrchase <MB> <passos>   -> imprime o tempo em segundos
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

static uint64_t s = 88172645463325252ULL;
static inline uint64_t rnd(void) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return s;
}

int main(int argc, char **argv) {
    size_t mb = argc > 1 ? (size_t)atol(argv[1]) : 1024;
    size_t steps = argc > 2 ? (size_t)atol(argv[2]) : 50000000UL;
    size_t n = mb * 1024 * 1024 / sizeof(size_t);
    size_t *a = malloc(n * sizeof(size_t));
    if (!a) { fprintf(stderr, "malloc falhou\n"); return 1; }
    for (size_t i = 0; i < n; i++) a[i] = i;
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = rnd() % i;
        size_t t = a[i]; a[i] = a[j]; a[j] = t;
    }
    struct timespec t0, t1;
    volatile size_t sink;
    size_t idx = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (size_t k = 0; k < steps; k++) idx = a[idx];
    clock_gettime(CLOCK_MONOTONIC, &t1);
    sink = idx; (void)sink;
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("%.6f\n", sec);
    return 0;
}
