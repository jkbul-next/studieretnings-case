# version 5: regn mange baner på en gang (batching) på processoren
#
# batch-funktionerne tager k baner med form (k, n+1, 2)
# og m t-værdier og giver (k, m, 2) tilbage
import numpy as np

from common import binomials, derivative_points
from v4_cubic import choose_segment_count, hermite_segments


def one_at_a_time(evaluate, control_points, t_values):
    # uden batching: én bane ad gangen
    return np.stack([evaluate(path_points, t_values) for path_points in control_points])


def horner_half(control_points, t_values):
    # horner fra version 2, men for alle baner på en gang (kun t <= 1/2)
    degree = control_points.shape[1] - 1
    binom_coeffs = binomials(degree)

    one_minus_t = 1 - t_values
    ratio = (t_values / one_minus_t)[None, :, None]

    first_term = (binom_coeffs[degree] * control_points[:, degree])[:, None, :]
    horner_sum = np.repeat(first_term, len(t_values), axis=1)

    for idx in range(degree - 1, -1, -1):
        horner_sum *= ratio
        horner_sum += (binom_coeffs[idx] * control_points[:, idx])[:, None, :]

    horner_sum *= (one_minus_t**degree)[None, :, None]

    return horner_sum


def horner_batch(control_points, t_values):
    # t over 1/2 klares ved at vende banerne om, ligesom i version 2
    is_low = t_values <= 0.5
    mirrored_points = control_points[:, ::-1]

    result = np.empty((len(control_points), len(t_values), 2))
    result[:, is_low] = horner_half(control_points, t_values[is_low])
    result[:, ~is_low] = horner_half(mirrored_points, 1 - t_values[~is_low])

    return result


def horner_one_path(path_points, t_values):
    # horner_batch for kun én bane
    return horner_batch(path_points[None], t_values)[0]


def bernstein_basis(degree, t_values):
    # basis[j, i] = c(n,i) * t_j^i * (1-t_j)^(n-i)
    # den er den samme for alle baner, så den regnes kun én gang
    powers = np.arange(degree + 1)

    t_powers = t_values[:, None] ** powers
    one_minus_t_powers = (1 - t_values[:, None]) ** (degree - powers)

    return binomials(degree) * t_powers * one_minus_t_powers


def cached_basis_batch(basis, control_points):
    # alle baner sat op som søjler i én matrix, så det hele er ét matrixprodukt
    path_count, point_count_per_path, _ = control_points.shape

    columns = control_points.transpose(1, 0, 2).reshape(point_count_per_path, -1)

    product = basis @ columns

    return product.reshape(len(basis), path_count, 2).transpose(1, 0, 2)


def cubic_approx_batch(control_points, tolerance):
    # alle baner får samme antal stykker, så de kan regnes sammen.
    # vi vælger efter den værste bane, så alle holder sig inden for tolerancen
    segment_count = max(
        choose_segment_count(path_points, tolerance) for path_points in control_points
    )

    knots = np.linspace(0, 1, segment_count + 1)

    curve_points = horner_batch(control_points, knots)
    tangents = horner_batch(derivative_points(control_points), knots)

    return hermite_segments(curve_points, tangents)


def cubic_eval_batch(segments, t_values):
    # som evaluate_segments i v4_cubic, bare for alle baner
    segment_count = segments.shape[1]

    scaled_t = t_values * segment_count
    segment_idx = np.minimum(scaled_t.astype(np.int64), segment_count - 1)

    local_t = (scaled_t - segment_idx)[None, :, None]
    one_minus_local = 1 - local_t

    return (
        one_minus_local**3 * segments[:, segment_idx, 0]
        + 3 * one_minus_local * one_minus_local * local_t * segments[:, segment_idx, 1]
        + 3 * one_minus_local * local_t * local_t * segments[:, segment_idx, 2]
        + local_t**3 * segments[:, segment_idx, 3]
    )
