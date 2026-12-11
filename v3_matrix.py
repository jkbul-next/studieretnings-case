# version 3: kurven som et almindeligt polynomium (matrixform)
# kilder:
#   https://doi.org/10.1145/103162.103163
#   https://doi.org/10.1016/0167-8396(87)90012-4
#
# virker fint for lav grad, men ved høj grad bliver tallene store med skiftende
# fortegn, og så går der præcision tabt
from math import comb

import numpy as np


def bezier_matrix(degree):
    matrix = np.zeros((degree + 1, degree + 1))

    # m[k, i] = c(n,k) * c(k,i) * (-1)^(k-i), og 0 over diagonalen
    for row in range(degree + 1):
        for col in range(row + 1):
            sign = (-1) ** (row - col)

            matrix[row, col] = comb(degree, row) * comb(row, col) * sign

    return matrix


def evaluate(control_points, t_values):
    degree = len(control_points) - 1

    # koefficienterne foran 1, t, t^2, ...
    coefficients = bezier_matrix(degree) @ control_points

    # powers[j, k] = t_j^k
    powers = np.vander(t_values, degree + 1, increasing=True)

    return powers @ coefficients
