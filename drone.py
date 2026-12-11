# drone-casen: laver de tilfældige kandidatbaner, som de andre filer regner på
# kilder:
#   https://doi.org/10.1109/icra.2018.8462878
#   https://doi.org/10.1109/icra.2011.5980409
#
# alt er i meter
import numpy as np


def candidate_paths(path_count, degree, seed):
    # tilfældige baner ca. 5 m frem, alle med start i (0, 0)
    length_m = 5.0
    rng = np.random.default_rng(seed)

    x_base = np.linspace(0, length_m, degree + 1)
    x_jitter = rng.uniform(-0.2, 0.2, (path_count, degree + 1)) * (length_m / degree)

    # banerne starter samlet og spreder sig ud længere fremme
    y_spread = np.linspace(0, 1, degree + 1) ** 0.5
    y_offset_m = rng.uniform(-1.0, 1.0, (path_count, degree + 1))

    control_points = np.empty((path_count, degree + 1, 2))
    control_points[:, :, 0] = x_base + x_jitter
    control_points[:, :, 1] = y_offset_m * y_spread
    control_points[:, 0] = 0.0

    return control_points
