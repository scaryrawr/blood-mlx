#include <pthread.h>
#include <stdint.h>

#include "mlx/c/array.h"
#include "mlx/c/error.h"
#include "mlx/c/ops.h"

static pthread_once_t error_handler_once = PTHREAD_ONCE_INIT;
static _Thread_local int reported_error;

static void record_error(const char *message, void *data) {
    (void)message;
    (void)data;
    reported_error = 1;
}

static void install_error_handler(void) {
    mlx_set_error_handler(record_error, NULL, NULL);
}

void prepare_mlx(void) {
    pthread_once(&error_handler_once, install_error_handler);
    reported_error = 0;
}

static void *take_array(mlx_array array, int status) {
    if (status != 0 || reported_error) {
        mlx_array_free(array);
        return NULL;
    }
    return array.ctx;
}

int blood_mlx_eval(void *array) {
    return mlx_array_eval((mlx_array){array});
}

// Test-only probe against the pinned MLX C version. It does not evaluate the graph.
int blood_mlx_test_is_available(void *array) {
    bool available = false;
    if (_mlx_array_is_available(&available, (mlx_array){array}) != 0) {
        return -1;
    }
    return available;
}

void blood_mlx_release(void *array) {
    mlx_array_free((mlx_array){array});
}

typedef int (*binary_op)(mlx_array *, mlx_array, mlx_array, mlx_stream);

static void *apply(binary_op op, void *left, void *right, uint8_t gpu) {
    reported_error = 0;
    mlx_stream stream = gpu ? mlx_default_gpu_stream_new() : mlx_default_cpu_stream_new();
    if (!stream.ctx || reported_error) {
        mlx_stream_free(stream);
        return NULL;
    }
    mlx_array result = {0};
    int status = op(&result, (mlx_array){left}, (mlx_array){right}, stream);
    mlx_stream_free(stream);
    return take_array(result, status);
}

void *blood_mlx_add(void *left, void *right, uint8_t gpu) {
    return apply(mlx_add, left, right, gpu);
}

void *blood_mlx_matmul(void *left, void *right, uint8_t gpu) {
    return apply(mlx_matmul, left, right, gpu);
}
