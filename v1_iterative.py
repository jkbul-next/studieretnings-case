# version 1b: de casteljau med en løkke i stedet for rekursion
# kilde: cormen m.fl. (2022), introduction to algorithms, kap. 14
#
# o(n^2) tid, men kun o(n) plads
from common import evaluate_point_by_point


def point_at(points, t_value):
    points = list(points)
    degree = len(points) - 1
    one_minus_t = 1 - t_value

    # vi overskriver listen, for den gamle række skal ikke bruges igen
    for level in range(1, degree + 1):
        for idx in range(degree - level + 1):
            left = points[idx]
            right = points[idx + 1]

            x_coord = one_minus_t * left[0] + t_value * right[0]
            y_coord = one_minus_t * left[1] + t_value * right[1]

            points[idx] = (x_coord, y_coord)

    return points[0]


def evaluate(control_points, t_values):
    return evaluate_point_by_point(point_at, control_points, t_values)
