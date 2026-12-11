# version 4: del kurven op i små kubiske stykker
# kilder:
#   https://www.uio.no/studier/emner/matnat/math/nedlagte-emner/MAT-INF4140/v14/undervisningsmateriale/hermite.pdf
#   burden m.fl. (2016), numerical analysis
#   bruun m.fl. (2023), matematikken bag arkitekturen hos big, kap. 3
#
# [0, 1] deles i k stykker. hvert stykke er en kubisk hermite-kurve, der har
# samme punkt og tangent som den rigtige kurve i begge ender. det giver en fejl
# vi kan regne en grænse for, og kurven bliver glat i samlingerne.
from math import ceil, sqrt

import numpy as np

import v2_horner
from common import derivative_points


def error_bound(control_points, segment_count):
    # hvor langt approksimationen højst kan være fra den rigtige kurve
    degree = len(control_points) - 1

    # grad 3 eller lavere kan kubiske stykker ramme præcist
    if degree <= 3:
        return 0.0

    # den 4. afledte er en bezierkurve, så den er højst lige så stor som
    # dens største kontrolpunkt
    fourth_differences = np.diff(control_points, n=4, axis=0)
    largest_difference = np.max(np.linalg.norm(fourth_differences, axis=1))

    falling_factorial = degree * (degree - 1) * (degree - 2) * (degree - 3)
    max_fourth_derivative = falling_factorial * largest_difference

    # sqrt(2) fordi grænsen gælder for x og y hver for sig
    return sqrt(2) * max_fourth_derivative / 384 / segment_count**4


def choose_segment_count(control_points, tolerance):
    # fejlen falder som 1/k^4, så vi kan regne det mindste k der er godt nok
    bound_one_segment = error_bound(control_points, 1)

    return max(1, ceil((bound_one_segment / tolerance) ** 0.25))


def hermite_segments(curve_points, tangents):
    # laver punkter og tangenter om til kubiske bezier-stykker
    # de to midterste punkter ligger h/3 ude ad tangenten
    segment_width = 1.0 / (curve_points.shape[-2] - 1)

    start_points = curve_points[..., :-1, :]
    end_points = curve_points[..., 1:, :]

    segments = np.empty(start_points.shape[:-1] + (4, 2))
    segments[..., 0, :] = start_points
    segments[..., 1, :] = start_points + segment_width / 3 * tangents[..., :-1, :]
    segments[..., 2, :] = end_points - segment_width / 3 * tangents[..., 1:, :]
    segments[..., 3, :] = end_points

    return segments


def approximate(control_points, segment_count):
    knots = np.linspace(0, 1, segment_count + 1)

    # det er kun få punkter, så horner fra version 2 er fin her
    curve_points = v2_horner.evaluate(control_points, knots)
    tangents = v2_horner.evaluate(derivative_points(control_points), knots)

    return hermite_segments(curve_points, tangents)


def evaluate_segments(segments, t_values):
    segment_count = len(segments)

    # find ud af hvilket stykke hvert t ligger i, og hvor i stykket
    scaled_t = t_values * segment_count
    segment_idx = np.minimum(scaled_t.astype(np.int64), segment_count - 1)

    local_t = (scaled_t - segment_idx)[:, None]
    one_minus_local = 1 - local_t

    # vægtene for en kubisk bezierkurve
    weight_0 = one_minus_local * one_minus_local * one_minus_local
    weight_1 = 3 * one_minus_local * one_minus_local * local_t
    weight_2 = 3 * one_minus_local * local_t * local_t
    weight_3 = local_t * local_t * local_t

    # lægges sammen et punkt ad gangen for at spare hukommelse
    result = weight_0 * segments[segment_idx, 0]
    result += weight_1 * segments[segment_idx, 1]
    result += weight_2 * segments[segment_idx, 2]
    result += weight_3 * segments[segment_idx, 3]

    return result
