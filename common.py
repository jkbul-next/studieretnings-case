# små hjælpefunktioner som de andre filer bruger
# kilde: bruun m.fl. (2023), matematikken bag arkitekturen hos big, kap. 3
from fractions import Fraction
from math import comb

import numpy as np


def binomials(degree):
    # alle binomialkoefficienter c(n, 0) til c(n, n)
    return np.array([comb(degree, idx) for idx in range(degree + 1)], dtype=np.float64)


def derivative_points(control_points):
    # den afledte er også en bezierkurve, bare med punkterne n * (p_{i+1} - p_i)
    # "..." gør at den virker på både én bane og mange på en gang
    degree = control_points.shape[-2] - 1

    return degree * (control_points[..., 1:, :] - control_points[..., :-1, :])


def evaluate_point_by_point(point_at, control_points, t_values):
    # kører point_at for hvert t, med almindelige python-tupler
    point_list = [tuple(map(float, point)) for point in control_points]

    return np.array([point_at(point_list, float(t_value)) for t_value in t_values])


def exact_reference(control_points, t_values):
    # de casteljau med brøker, så der er ingen afrundingsfejl. bruges som facit
    exact_points = [
        (Fraction(float(x_coord)), Fraction(float(y_coord)))
        for x_coord, y_coord in control_points
    ]

    result = []

    for t_float in t_values:
        t_value = Fraction(float(t_float))
        points = exact_points

        while len(points) > 1:
            points = [
                ((1 - t_value) * left[0] + t_value * right[0],
                 (1 - t_value) * left[1] + t_value * right[1])
                for left, right in zip(points, points[1:])
            ]

        result.append((float(points[0][0]), float(points[0][1])))

    return np.array(result)


def example_curve(degree, seed=0):
    # en tilfældig bølget kurve til at teste med
    rng = np.random.default_rng(seed)

    x_coords = np.linspace(0, 1, degree + 1)
    y_coords = rng.uniform(-1, 1, degree + 1)

    return np.column_stack([x_coords, y_coords])
