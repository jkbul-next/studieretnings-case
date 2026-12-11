# version 2: bernstein-formen regnet med horners metode
# kilder:
#   bruun m.fl. (2023), matematikken bag arkitekturen hos big, kap. 3
#   burden m.fl. (2016), numerical analysis, afsnit 2.6
#   https://doi.org/10.1016/0167-8396(87)90012-4
#
# b(t) = (1-t)^n * sum c(n,i) * p_i * s^i, hvor s = t / (1-t)
from common import evaluate_point_by_point


def point_at(points, t_value):
    degree = len(points) - 1

    # er t over 1/2, vender vi kurven om, så vi ikke deler med noget tæt på 0
    if t_value > 0.5:
        points = points[::-1]
        t_value = 1 - t_value

    one_minus_t = 1 - t_value
    ratio = t_value / one_minus_t

    binom_coeff = 1
    x_sum, y_sum = points[degree]

    for idx in range(degree - 1, -1, -1):
        # næste binomialkoefficient ud fra den forrige
        binom_coeff = binom_coeff * (idx + 1) // (degree - idx)

        x_sum = x_sum * ratio + binom_coeff * points[idx][0]
        y_sum = y_sum * ratio + binom_coeff * points[idx][1]

    scale = one_minus_t**degree

    return (x_sum * scale, y_sum * scale)


def evaluate(control_points, t_values):
    return evaluate_point_by_point(point_at, control_points, t_values)
