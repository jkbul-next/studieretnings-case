# version 0: de casteljau med ren rekursion
# kilde: bruun m.fl. (2023), matematikken bag arkitekturen hos big, kap. 3
#
# hvert kald laver to nye kald, så det bliver hurtigt meget langsomt
from common import evaluate_point_by_point


def point_at(points, t_value):
    if len(points) == 1:
        return points[0]

    # de to dele regner mange af de samme ting igen
    left = point_at(points[:-1], t_value)
    right = point_at(points[1:], t_value)

    x_coord = (1 - t_value) * left[0] + t_value * right[0]
    y_coord = (1 - t_value) * left[1] + t_value * right[1]

    return (x_coord, y_coord)


def evaluate(control_points, t_values):
    return evaluate_point_by_point(point_at, control_points, t_values)
