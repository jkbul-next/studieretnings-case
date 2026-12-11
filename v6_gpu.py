# version 6: horner på grafikkortet (cuda via cupy)
# kilde: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
import cupy
import numpy as np

from common import binomials

# horner skrevet i cuda c, så den kører på grafikkortet.
# hver tråd regner ét punkt på én bane
KERNEL_SOURCE = r'''
typedef REAL_TYPE real;

extern "C" __global__
void horner_batch(const real* control_points, const real* binom_coeffs,
                  const real* t_values, real* out,
                  int path_count, int degree, int point_count) {

    // trådens nummer. long long fordi tallet kan blive meget stort
    long long thread_idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;

    // der kan være nogle tråde i overskud i den sidste blok
    if (thread_idx >= (long long)path_count * point_count) return;

    int path_idx = thread_idx / point_count;
    int point_idx = thread_idx % point_count;

    // find starten på banens punkter (x0, y0, x1, y1, ...)
    const real* path_points = control_points + (long long)path_idx * (degree + 1) * 2;

    real t_value = t_values[point_idx];

    // vend om hvis t > 1/2, ligesom i version 2
    bool is_mirrored = t_value > (real)0.5;
    if (is_mirrored) t_value = (real)1 - t_value;

    real one_minus_t = (real)1 - t_value;
    real ratio = t_value / one_minus_t;

    int coord_idx = is_mirrored ? 0 : degree;

    real x_sum = binom_coeffs[degree] * path_points[2 * coord_idx];
    real y_sum = binom_coeffs[degree] * path_points[2 * coord_idx + 1];

    for (int idx = degree - 1; idx >= 0; --idx) {
        coord_idx = is_mirrored ? degree - idx : idx;

        x_sum = x_sum * ratio + binom_coeffs[idx] * path_points[2 * coord_idx];
        y_sum = y_sum * ratio + binom_coeffs[idx] * path_points[2 * coord_idx + 1];
    }

    // (1-t)^n
    real scale = (real)1;
    for (int idx = 0; idx < degree; ++idx) scale *= one_minus_t;

    out[2 * thread_idx] = x_sum * scale;
    out[2 * thread_idx + 1] = y_sum * scale;
}
'''

# en version til double og en til float
KERNELS = {
    "float64": cupy.RawKernel(KERNEL_SOURCE.replace("REAL_TYPE", "double"), "horner_batch"),
    "float32": cupy.RawKernel(KERNEL_SOURCE.replace("REAL_TYPE", "float"), "horner_batch"),
}

# 256 tråde pr. blok er et normalt valg
BLOCK_SIZE = 256


def to_gpu(control_points, t_values, dtype):
    # kopier data over på grafikkortet
    degree = control_points.shape[1] - 1

    points_gpu = cupy.asarray(control_points, dtype=dtype)
    coeffs_gpu = cupy.asarray(binomials(degree), dtype=dtype)
    t_values_gpu = cupy.asarray(t_values, dtype=dtype)

    return points_gpu, coeffs_gpu, t_values_gpu


def gpu_horner_batch(points_gpu, coeffs_gpu, t_values_gpu):
    # kør kernen. resultatet bliver liggende på grafikkortet
    path_count, point_count_per_path, _ = points_gpu.shape
    point_count = len(t_values_gpu)

    out_gpu = cupy.empty((path_count, point_count, 2), dtype=t_values_gpu.dtype)

    # rund op, så der er tråde nok
    block_count = (path_count * point_count + BLOCK_SIZE - 1) // BLOCK_SIZE

    kernel = KERNELS[t_values_gpu.dtype.name]
    kernel(
        (block_count,),
        (BLOCK_SIZE,),
        (
            points_gpu,
            coeffs_gpu,
            t_values_gpu,
            out_gpu,
            np.int32(path_count),
            np.int32(point_count_per_path - 1),
            np.int32(point_count),
        ),
    )

    return out_gpu


def gpu_horner_roundtrip(control_points, t_values, dtype=np.float64):
    # det hele: kopier over, regn, og hent resultatet tilbage
    out_gpu = gpu_horner_batch(*to_gpu(control_points, t_values, dtype))

    return cupy.asnumpy(out_gpu)
