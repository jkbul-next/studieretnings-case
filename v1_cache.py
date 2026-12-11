# version 1a: rekursion, men vi husker de svar vi allerede har regnet
# kilde: cormen m.fl. (2022), introduction to algorithms, afsnit 14.3
#
# nu regnes hvert delresultat kun én gang, så det går fra o(2^n) til o(n^2)
from common import evaluate_point_by_point


def point_at(points, t_value):
    cache = {}

    def sub_curve(first_idx, last_idx):
        # punktet for kurven fra p_first til p_last
        key = (first_idx, last_idx)

        if key in cache:
            return cache[key]

        if first_idx == last_idx:
            result = points[first_idx]
        else:
            left = sub_curve(first_idx, last_idx - 1)
            right = sub_curve(first_idx + 1, last_idx)

            x_coord = (1 - t_value) * left[0] + t_value * right[0]
            y_coord = (1 - t_value) * left[1] + t_value * right[1]

            result = (x_coord, y_coord)

        cache[key] = result

        return result

    return sub_curve(0, len(points) - 1)


def evaluate(control_points, t_values):
    return evaluate_point_by_point(point_at, control_points, t_values)
