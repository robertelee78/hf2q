/* Evidence-only fixed-order candidate; not a claim about NVIDIA T.gemm lanes.
 * Each F32 product is formed in F64; ordered F64 sums need not be exact.
 * Quantized: sum32 -> F32 -> F32 scale -> F32 ordered accumulation -> BF16.
 * Plain: ordered sumK -> F32 -> optional F32 bias -> requested BF16/F32 dtype.
 */
#include <fenv.h>
#include <float.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

#ifndef ADR066_SOURCE_SHA256
#error "Build explicitly with the Python build helper"
#endif
#ifndef ADR066_BUILD_SHA256
#error "Build metadata binding is required"
#endif
_Static_assert(sizeof(float) == 4 && sizeof(double) == 8 && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && DBL_MANT_DIG == 53, "IEEE F32/F64 required");

const char *adr066_source_sha256(void) { return ADR066_SOURCE_SHA256; }
const char *adr066_build_sha256(void) { return ADR066_BUILD_SHA256; }
int adr066_abi(void) { return 2; }

/* SIMD lanes are independent output cells, never a reduction over K.
 * Volatile stores retain each named F32 boundary; contraction stays disabled.
 */
typedef double double2 __attribute__((vector_size(16)));
typedef float float2 __attribute__((vector_size(8)));
enum { ROW_TILE = 32, COL_TILE = 8, MICRO_ROWS = 4, PAIRS = COL_TILE / 2 };
static float2 f32_pair(double2 x) {
    volatile float2 v = __builtin_convertvector(x, float2);
    return v;
}
static float2 mul32_pair(float2 x, float2 y) { volatile float2 v = x * y; return v; }
static float2 add32_pair(float2 x, float2 y) { volatile float2 v = x + y; return v; }

static float from_bf16(uint16_t x) {
    uint32_t bits = (uint32_t)x << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static uint16_t to_bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    /* Preserve a NaN instead of rounding its payload to infinity. */
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu))
        return (uint16_t)((bits >> 16) | 0x0040u);
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

typedef struct {
    const void *x, *weight, *bias;
    const float *scales;
    const double *small_x;
    void *out;
    size_t rows, n, k, groups, weight_row_stride, weight_k_stride, tile_rows, tasks;
    size_t column_tiles, column_width;
    atomic_size_t *next;
    int mode, output_bf16, reverse_groups; /* 0 group32, 1 plain F32, 2 plain BF16 */
} job;

typedef struct pool pool;
typedef struct { pool *owner; double *x64; size_t capacity; } worker;
struct pool {
    pthread_mutex_t mutex;
    pthread_cond_t ready, done;
    pthread_t *threads;
    worker *workers;
    double *small_x;
    size_t small_capacity, workspace_bytes, workspace_peak;
    size_t count, started, pending, epoch;
    atomic_size_t next;
    int stop, env_error;
    job work;
};

static size_t ceiling(size_t n, size_t d) { return n / d + (n % d != 0); }
static size_t minimum(size_t a, size_t b) { return a < b ? a : b; }

static int buffer(pool *p, double **values, size_t *capacity, size_t count) {
    if (count <= *capacity) return 1;
    if (count > SIZE_MAX / sizeof(double)) return 0;
    size_t extra = (count - *capacity) * sizeof(double);
    if (p->workspace_bytes > SIZE_MAX - extra) return 0;
    double *next = realloc(*values, count * sizeof(double));
    if (!next) return 0;
    *values = next;
    *capacity = count;
    p->workspace_bytes += extra;
    if (p->workspace_bytes > p->workspace_peak) p->workspace_peak = p->workspace_bytes;
    return 1;
}

static void convert_rows(const job *j, double *out, size_t group, size_t first, size_t rows) {
    for (size_t r = 0; r < rows; ++r) {
        size_t a = ((first + r) * j->groups + group) * j->k;
        for (size_t k = 0; k < j->k; ++k)
            out[r * j->k + k] = j->mode == 2
                ? (double)from_bf16(((const uint16_t *)j->x)[a + k])
                : (double)((const float *)j->x)[a + k];
    }
}

static void weight_tile(const job *j, double out[32][COL_TILE], size_t group,
                        size_t col, size_t columns, size_t first, size_t count) {
    size_t base = group * j->n * j->k + col * j->weight_row_stride;
    for (size_t k = 0; k < count; ++k)
        for (size_t c = 0; c < COL_TILE; ++c) {
            if (c >= columns) { out[k][c] = 0.; continue; }
            size_t at = base + c * j->weight_row_stride + (first + k) * j->weight_k_stride;
            out[k][c] = j->mode == 2
                ? (double)from_bf16(((const uint16_t *)j->weight)[at])
                : (double)((const float *)j->weight)[at];
        }
}

/* Up to sixteen independent two-cell accumulators fit in vector registers.
 * K is still visited in its original ascending order in every single lane.
 */
static inline void accumulate(double2 dot[MICRO_ROWS][PAIRS], const double *restrict x,
                              size_t width, size_t row, size_t rows, size_t first,
                              size_t count, const double weight[32][COL_TILE]) {
    for (size_t k = 0; k < count; ++k) {
        double2 w[PAIRS];
        for (size_t p = 0; p < PAIRS; ++p)
            memcpy(&w[p], &weight[k][p * 2], sizeof(w[p]));
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (size_t r = 0; r < MICRO_ROWS; ++r) {
            if (r >= rows) continue;
            double a = x[(row + r) * width + first + k];
            double2 value = {a, a};
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
            for (size_t p = 0; p < PAIRS; ++p) {
                double2 product = value * w[p];
                dot[r][p] = dot[r][p] + product;
            }
        }
    }
}

static void store_pair(const job *j, size_t row, size_t col, size_t columns,
                       float2 value) {
    for (size_t lane = 0; lane < 2 && lane < columns; ++lane) {
        size_t at = row * j->n + col + lane;
        if (j->output_bf16) ((uint16_t *)j->out)[at] = to_bf16(value[lane]);
        else ((float *)j->out)[at] = value[lane];
    }
}

static void columns(const job *j, const double *x, size_t group, size_t first,
                    size_t rows, size_t begin, size_t end) {
    for (size_t col = begin; col < end; col += COL_TILE) {
        size_t nc = minimum(COL_TILE, end - col);
        double2 total[ROW_TILE][PAIRS];
        float2 running[ROW_TILE][PAIRS];
        for (size_t r = 0; r < rows; ++r)
            for (size_t p = 0; p < PAIRS; ++p) {
                if (j->mode == 0) running[r][p] = (float2){0., 0.};
                else total[r][p] = (double2){0., 0.};
            }
        for (size_t ordinal = 0; ordinal < ceiling(j->k, 32); ++ordinal) {
            size_t group_index = j->reverse_groups ? j->k / 32 - 1 - ordinal : ordinal;
            size_t k = group_index * 32;
            size_t count = minimum(32, j->k - k);
            double weights[32][COL_TILE];
            weight_tile(j, weights, group, col, nc, k, count);
            for (size_t row = 0; row < rows; row += MICRO_ROWS) {
                size_t nr = minimum(MICRO_ROWS, rows - row);
                double2 dot[MICRO_ROWS][PAIRS] = {0};
                if (j->mode != 0)
                    for (size_t r = 0; r < nr; ++r)
                        for (size_t p = 0; p < PAIRS; ++p) dot[r][p] = total[row + r][p];
                accumulate(dot, x, j->k, row, nr, k, count, weights);
                for (size_t r = 0; r < nr; ++r) {
                    size_t global_row = (first + row + r) * j->groups + group;
                    for (size_t p = 0; p < PAIRS; ++p) {
                        if (j->mode == 0) {
                            float scale = j->scales[global_row * (j->k / 32) + k / 32];
                            float2 scaled = mul32_pair(f32_pair(dot[r][p]), (float2){scale, scale});
                            running[row + r][p] = add32_pair(running[row + r][p], scaled);
                        } else total[row + r][p] = dot[r][p];
                    }
                }
            }
        }
        for (size_t row = 0; row < rows; ++row)
            for (size_t p = 0; p * 2 < nc; ++p) {
                float2 result = j->mode == 0 ? running[row][p] : f32_pair(total[row][p]);
                if (j->bias) {
                    float2 bias = {0., 0.};
                    for (size_t lane = 0; lane < 2 && p * 2 + lane < nc; ++lane) {
                        size_t c = col + p * 2 + lane;
                        bias[lane] = j->mode == 2 ? from_bf16(((const uint16_t *)j->bias)[c])
                                                 : ((const float *)j->bias)[c];
                    }
                    result = add32_pair(result, bias);
                }
                store_pair(j, (first + row) * j->groups + group, col + p * 2,
                           nc - p * 2, result);
            }
    }
}

static void execute(const job *j, worker *w) {
    for (;;) {
        size_t task = atomic_fetch_add_explicit(j->next, 1, memory_order_relaxed);
        if (task >= j->tasks) return;
        if (j->small_x) {
            size_t row_task = task / j->column_tiles;
            size_t group = row_task % j->groups, first = row_task / j->groups * j->tile_rows;
            size_t rows = minimum(j->tile_rows, j->rows / j->groups - first);
            size_t col = (task % j->column_tiles) * j->column_width;
            const double *x = j->small_x + (group * (j->rows / j->groups) + first) * j->k;
            columns(j, x, group, first, rows, col, col + minimum(j->column_width, j->n - col));
        } else {
            size_t group = task % j->groups, first = task / j->groups * j->tile_rows;
            size_t rows = minimum(j->tile_rows, j->rows / j->groups - first);
            convert_rows(j, w->x64, group, first, rows);
            columns(j, w->x64, group, first, rows, 0, j->n);
        }
    }
}

static void *run_worker(void *arg) {
    worker *w = arg;
    pool *p = w->owner;
    size_t seen = 0;
    /* Default environment includes RN and gradual underflow on supported hosts.
     * This is thread-local; the submitter's environment is restored separately.
     */
    int env_error = fesetenv(FE_DFL_ENV);
    pthread_mutex_lock(&p->mutex);
    if (env_error) p->env_error = 1;
    for (;;) {
        while (!p->stop && seen == p->epoch) pthread_cond_wait(&p->ready, &p->mutex);
        if (p->stop) break;
        seen = p->epoch;
        pthread_mutex_unlock(&p->mutex);
        if (!env_error) execute(&p->work, w);
        pthread_mutex_lock(&p->mutex);
        if (--p->pending == 0) pthread_cond_signal(&p->done);
    }
    pthread_mutex_unlock(&p->mutex);
    return NULL;
}

void adr066_destroy(void *handle) {
    pool *p = handle;
    if (!p) return;
    pthread_mutex_lock(&p->mutex);
    p->stop = 1;
    pthread_cond_broadcast(&p->ready);
    pthread_mutex_unlock(&p->mutex);
    for (size_t i = 0; i < p->started; ++i) pthread_join(p->threads[i], NULL);
    pthread_cond_destroy(&p->done);
    pthread_cond_destroy(&p->ready);
    pthread_mutex_destroy(&p->mutex);
    for (size_t i = 0; p->workers && i < p->count; ++i) free(p->workers[i].x64);
    free(p->workers);
    free(p->threads);
    free(p->small_x);
    free(p);
}

size_t adr066_workspace(void *handle, int peak) {
    pool *p = handle;
    return p ? (peak ? p->workspace_peak : p->workspace_bytes) : 0;
}

void *adr066_create(size_t threads) {
    long cores = sysconf(_SC_NPROCESSORS_ONLN);
    size_t maximum = cores > 12 ? (size_t)cores : 12;
    if (threads < 1 || threads > maximum) return NULL;
    /* Confirm the environment can be installed before starting workers. */
    fenv_t previous;
    if (fegetenv(&previous)) return NULL;
    int env_error = fesetenv(FE_DFL_ENV);
    int restore_error = fesetenv(&previous);
    if (env_error || restore_error) return NULL;
    pool *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->count = threads;
    atomic_init(&p->next, 0);
    if (pthread_mutex_init(&p->mutex, NULL)) { free(p); return NULL; }
    if (pthread_cond_init(&p->ready, NULL)) {
        pthread_mutex_destroy(&p->mutex); free(p); return NULL;
    }
    if (pthread_cond_init(&p->done, NULL)) {
        pthread_cond_destroy(&p->ready); pthread_mutex_destroy(&p->mutex); free(p); return NULL;
    }
    p->workers = calloc(threads, sizeof(*p->workers));
    p->threads = threads > 1 ? calloc(threads - 1, sizeof(*p->threads)) : NULL;
    if (!p->workers || (threads > 1 && !p->threads)) { adr066_destroy(p); return NULL; }
    for (size_t i = 0; i < threads; ++i) p->workers[i].owner = p;
    for (size_t i = 1; i < threads; ++i) {
        if (pthread_create(&p->threads[i - 1], NULL, run_worker, &p->workers[i])) {
            adr066_destroy(p); return NULL;
        }
        ++p->started;
    }
    return p;
}

int adr066_project(void *handle, const void *x, const void *weight, const float *scales,
                   const void *bias, void *out, size_t rows, size_t n, size_t k,
                   size_t groups, size_t weight_row_stride, size_t weight_k_stride,
                   int mode, int output_bf16, int reverse_groups) {
    pool *p = handle;
    if (!p || !x || !weight || !out || !rows || !n || !k || !groups || rows % groups ||
        mode < 0 || mode > 2 || (output_bf16 != 0 && output_bf16 != 1) ||
        (reverse_groups != 0 && reverse_groups != 1) || (reverse_groups && mode != 0) ||
        (mode == 0 && (!scales || k % 32 || bias || groups != 1 || !output_bf16)) ||
        (groups != 1 && bias) || rows > SIZE_MAX / n || rows > SIZE_MAX / k ||
        n > SIZE_MAX / k || groups > SIZE_MAX / (n * k) ||
        !((weight_row_stride == k && weight_k_stride == 1) ||
          (mode != 0 && groups == 1 && weight_row_stride == 1 && weight_k_stride == n)))
        return 1;
    fenv_t previous;
    if (fegetenv(&previous)) return 2;
    if (fesetenv(FE_DFL_ENV)) { fesetenv(&previous); return 2; }
    size_t logical_rows = rows / groups;
    size_t tile_rows = minimum(ROW_TILE, logical_rows);
    size_t tasks = ceiling(logical_rows, tile_rows) * groups;
    p->work = (job){.x=x, .weight=weight, .bias=bias, .scales=scales, .out=out,
                    .rows=rows, .n=n, .k=k, .groups=groups,
                    .weight_row_stride=weight_row_stride, .weight_k_stride=weight_k_stride,
                    .tile_rows=tile_rows, .tasks=tasks, .next=&p->next,
                    .mode=mode, .output_bf16=output_bf16, .reverse_groups=reverse_groups};
    if (tasks < p->count * 2) {
        if (!buffer(p, &p->small_x, &p->small_capacity, rows * k)) {
            fesetenv(&previous); return 3;
        }
        for (size_t group = 0; group < groups; ++group)
            convert_rows(&p->work, p->small_x + group * logical_rows * k,
                         group, 0, logical_rows);
        size_t splits = ceiling(p->count * 2, tasks);
        size_t width = minimum(128, ceiling(ceiling(n, splits), COL_TILE) * COL_TILE);
        p->work.small_x = p->small_x;
        p->work.column_width = width;
        p->work.column_tiles = ceiling(n, width);
        p->work.tasks = tasks * p->work.column_tiles;
    } else {
        if (k > SIZE_MAX / tile_rows) { fesetenv(&previous); return 3; }
        for (size_t i = 0; i < p->count; ++i)
            if (!buffer(p, &p->workers[i].x64, &p->workers[i].capacity, tile_rows * k)) {
                fesetenv(&previous); return 3;
            }
    }
    atomic_store_explicit(&p->next, 0, memory_order_relaxed);
    if (p->count > 1) {
        pthread_mutex_lock(&p->mutex);
        p->pending = p->started;
        ++p->epoch;
        pthread_cond_broadcast(&p->ready);
        pthread_mutex_unlock(&p->mutex);
    }
    execute(&p->work, &p->workers[0]);
    if (p->count > 1) {
        pthread_mutex_lock(&p->mutex);
        while (p->pending) pthread_cond_wait(&p->done, &p->mutex);
        pthread_mutex_unlock(&p->mutex);
    }
    int restore_error = fesetenv(&previous);
    return restore_error || p->env_error ? 2 : 0;
}
