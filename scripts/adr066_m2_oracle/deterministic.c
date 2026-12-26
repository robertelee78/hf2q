/* Evidence-only fixed-order candidate; not a claim about NVIDIA T.gemm lanes.
 * Each F32 product is formed in F64; ordered F64 sums need not be exact.
 * Quantized: sum32 -> F32 -> F32 scale -> F32 ordered accumulation -> BF16.
 * Plain: ordered sumK -> F32 -> optional F32 bias -> requested BF16/F32 dtype.
 */
#include <fenv.h>
#include <float.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
int adr066_abi(void) { return 1; }

/* Volatile stores make the named rounding boundaries explicit, independently
 * of the caller's tensor dtype. No expression combines multiplication/addition.
 */
static float f32(double x) { volatile float v = (float)x; return v; }
static float mul32(float x, float y) { volatile float v = x * y; return v; }
static float add32(float x, float y) { volatile float v = x + y; return v; }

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
    void *out;
    size_t rows, n, k, groups, weight_row_stride, weight_k_stride;
    int mode, output_bf16; /* mode: 0 group32, 1 plain F32 input, 2 plain BF16 input */
} job;

typedef struct pool pool;
typedef struct { pool *owner; size_t id; } worker;
struct pool {
    pthread_mutex_t mutex;
    pthread_cond_t ready, done;
    pthread_t threads[7];
    worker workers[7];
    size_t count, started, pending, epoch;
    int stop, env_error;
    job work;
};

static void execute(const job *j, size_t id, size_t count) {
    size_t cells = j->rows * j->n;
    /* Divide without overflowing cells * id. */
    size_t begin = cells / count * id + (cells % count < id ? cells % count : id);
    size_t end = begin + cells / count + (id < cells % count);
    for (size_t cell = begin; cell < end; ++cell) {
        size_t row = cell / j->n, col = cell % j->n;
        size_t a = row * j->k;
        size_t b = (row % j->groups) * j->n * j->k + col * j->weight_row_stride;
        float result;
        if (j->mode == 0) {
            const float *x = j->x, *w = j->weight;
            result = 0.0f;
            for (size_t group = 0; group < j->k / 32; ++group) {
                double dot = 0.0;
                for (size_t lane = 0; lane < 32; ++lane) {
                    size_t k = group * 32 + lane;
                    double product = (double)x[a + k] * (double)w[b + k];
                    dot = dot + product;
                }
                float rounded_dot = f32(dot);
                float scaled = mul32(rounded_dot, j->scales[row * (j->k / 32) + group]);
                result = add32(result, scaled);
            }
            ((uint16_t *)j->out)[cell] = to_bf16(result);
        } else {
            double dot = 0.0;
            for (size_t k = 0; k < j->k; ++k) {
                float x, w;
                if (j->mode == 2) {
                    x = from_bf16(((const uint16_t *)j->x)[a + k]);
                    w = from_bf16(((const uint16_t *)j->weight)[b + k * j->weight_k_stride]);
                } else {
                    x = ((const float *)j->x)[a + k];
                    w = ((const float *)j->weight)[b + k * j->weight_k_stride];
                }
                double product = (double)x * (double)w;
                dot = dot + product;
            }
            result = f32(dot);
            if (j->bias) {
                float bias = j->mode == 2 ? from_bf16(((const uint16_t *)j->bias)[col])
                                         : ((const float *)j->bias)[col];
                result = add32(result, bias);
            }
            if (j->output_bf16) ((uint16_t *)j->out)[cell] = to_bf16(result);
            else ((float *)j->out)[cell] = result;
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
        if (!env_error) execute(&p->work, w->id, p->count);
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
    free(p);
}

void *adr066_create(size_t threads) {
    if (threads < 1 || threads > 8) return NULL;
    /* Confirm the environment can be installed before starting workers. */
    fenv_t previous;
    if (fegetenv(&previous)) return NULL;
    int env_error = fesetenv(FE_DFL_ENV);
    int restore_error = fesetenv(&previous);
    if (env_error || restore_error) return NULL;
    pool *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->count = threads;
    if (pthread_mutex_init(&p->mutex, NULL)) { free(p); return NULL; }
    if (pthread_cond_init(&p->ready, NULL)) {
        pthread_mutex_destroy(&p->mutex); free(p); return NULL;
    }
    if (pthread_cond_init(&p->done, NULL)) {
        pthread_cond_destroy(&p->ready); pthread_mutex_destroy(&p->mutex); free(p); return NULL;
    }
    for (size_t i = 0; i + 1 < threads; ++i) {
        p->workers[i].owner = p;
        p->workers[i].id = i + 1;
        if (pthread_create(&p->threads[i], NULL, run_worker, &p->workers[i])) {
            adr066_destroy(p); return NULL;
        }
        ++p->started;
    }
    return p;
}

int adr066_project(void *handle, const void *x, const void *weight, const float *scales,
                   const void *bias, void *out, size_t rows, size_t n, size_t k,
                   size_t groups, size_t weight_row_stride, size_t weight_k_stride,
                   int mode, int output_bf16) {
    pool *p = handle;
    if (!p || !x || !weight || !out || !rows || !n || !k || !groups || rows % groups ||
        mode < 0 || mode > 2 || (output_bf16 != 0 && output_bf16 != 1) ||
        (mode == 0 && (!scales || k % 32 || bias || groups != 1 || !output_bf16)) ||
        (groups != 1 && bias) || rows > SIZE_MAX / n || rows > SIZE_MAX / k ||
        n > SIZE_MAX / k || groups > SIZE_MAX / (n * k) ||
        !((weight_row_stride == k && weight_k_stride == 1) ||
          (mode != 0 && groups == 1 && weight_row_stride == 1 && weight_k_stride == n)))
        return 1;
    fenv_t previous;
    if (fegetenv(&previous)) return 2;
    if (fesetenv(FE_DFL_ENV)) { fesetenv(&previous); return 2; }
    p->work = (job){x, weight, bias, scales, out, rows, n, k, groups,
                    weight_row_stride, weight_k_stride, mode, output_bf16};
    if (p->count > 1) {
        pthread_mutex_lock(&p->mutex);
        p->pending = p->started;
        ++p->epoch;
        pthread_cond_broadcast(&p->ready);
        pthread_mutex_unlock(&p->mutex);
    }
    execute(&p->work, 0, p->count);
    if (p->count > 1) {
        pthread_mutex_lock(&p->mutex);
        while (p->pending) pthread_cond_wait(&p->done, &p->mutex);
        pthread_mutex_unlock(&p->mutex);
    }
    int restore_error = fesetenv(&previous);
    return restore_error || p->env_error ? 2 : 0;
}
