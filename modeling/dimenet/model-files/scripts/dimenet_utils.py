"""Dimenet utilities for computing spherical Bessel functions and spherical harmonics.

Copied from: https://github.com/klicperajo/dimenet.
"""

import math
from typing import Any

import numpy as np
import sympy as sym
from scipy import special as sp
from scipy.optimize import brentq


def Jn(r: float, n: int) -> float:
    """Calculate the spherical Bessel function of the first kind.

    Args:
        r: Radial distance.
        n: Order of the Bessel function.

    Returns:
        Value of the spherical Bessel function at r.
    """
    return np.sqrt(np.pi / (2 * r)) * sp.jv(n + 0.5, r)


def Jn_zeros(n: int, k: int) -> np.ndarray:
    """Compute zeros of the spherical Bessel functions.

    Args:
        n: Order of the Bessel function.
        k: Number of zeros to compute.

    Returns:
        Array of shape (n, k) containing the zeros.
    """
    zerosj = np.zeros((n, k), dtype="float32")
    zerosj[0] = np.arange(1, k + 1) * np.pi
    points = np.arange(1, k + n) * np.pi
    racines = np.zeros(k + n - 1, dtype="float32")
    for i in range(1, n):
        for j in range(k + n - 1 - i):
            foo = brentq(Jn, points[j], points[j + 1], (i,))
            racines[j] = foo
        points = racines
        zerosj[i][:k] = racines[:k]

    return zerosj


def spherical_bessel_formulas(n: int) -> list[Any]:
    """Compute the symbolic formulas for the spherical Bessel functions.

    Args:
        n: Maximum order of the Bessel functions.

    Returns:
        List of sympy expressions for the spherical Bessel functions up to order n-1.
    """
    x = sym.symbols("x")

    f = [sym.sin(x) / x]
    a = sym.sin(x) / x
    for i in range(1, n):
        b = sym.diff(a, x) / x
        f += [sym.simplify(b * (-x) ** i)]
        a = sym.simplify(b)
    return f


def bessel_basis(n: int, k: int) -> list[list[Any]]:
    """Compute the radial basis functions based on spherical Bessel functions.

    Args:
        n: Maximum order of the Bessel functions.
        k: Number of zeros/frequencies to use.

    Returns:
        List of lists of sympy expressions representing the radial basis functions.
    """
    zeros = Jn_zeros(n, k)
    normalizer = []
    for order in range(n):
        normalizer_tmp = []
        for i in range(k):
            normalizer_tmp += [0.5 * Jn(zeros[order, i], order + 1) ** 2]
        normalizer_tmp = 1 / np.array(normalizer_tmp) ** 0.5
        normalizer += [normalizer_tmp]

    f = spherical_bessel_formulas(n)
    x = sym.symbols("x")
    bess_basis = []
    for order in range(n):
        bess_basis_tmp = []
        for i in range(k):
            bess_basis_tmp += [
                sym.simplify(
                    normalizer[order][i] * f[order].subs(x, zeros[order, i] * x)
                )
            ]
        bess_basis += [bess_basis_tmp]
    return bess_basis


def sph_harm_prefactor(k: int, m: int) -> float:
    """Calculate the prefactor for the spherical harmonics.

    Args:
        k: Degree of the spherical harmonic.
        m: Order of the spherical harmonic.

    Returns:
        Prefactor value.
    """
    return (
        (2 * k + 1)
        * math.factorial(k - abs(m))
        / (4 * np.pi * math.factorial(k + abs(m)))
    ) ** 0.5


def associated_legendre_polynomials(
    k: int, zero_m_only: bool = True
) -> list[list[Any]]:
    """Calculate the associated Legendre polynomials up to order k.

    Args:
        k: Maximum degree of the polynomials.
        zero_m_only: If True, only calculate for m=0.

    Returns:
        A list of lists of sympy expressions representing the associated Legendre polynomials.
    """
    z = sym.symbols("z")
    P_l_m = [[0] * (j + 1) for j in range(k)]

    P_l_m[0][0] = 1
    if k > 0:
        P_l_m[1][0] = z

        for j in range(2, k):
            # Use the property of Eq (7) in
            # https://mathworld.wolfram.com/AssociatedLegendrePolynomial.html:
            P_l_m[j][0] = sym.simplify(
                ((2 * j - 1) * z * P_l_m[j - 1][0] - (j - 1) * P_l_m[j - 2][0]) / j
            )
        if not zero_m_only:
            for i in range(1, k):
                P_l_m[i][i] = sym.simplify(
                    (1 - 2 * i) * P_l_m[i - 1][i - 1] * (1 - z**2) ** 0.5
                )
                if i + 1 < k:
                    # Use the property of Eq (11) in
                    # https://mathworld.wolfram.com/AssociatedLegendrePolynomial.html:
                    P_l_m[i + 1][i] = sym.simplify((2 * i + 1) * z * P_l_m[i][i])
                for j in range(i + 2, k):
                    # Use the property of Eq (7) in
                    # https://mathworld.wolfram.com/AssociatedLegendrePolynomial.html:
                    P_l_m[j][i] = sym.simplify(
                        (
                            (2 * j - 1) * z * P_l_m[j - 1][i]
                            - (i + j - 1) * P_l_m[j - 2][i]
                        )
                        / (j - i)
                    )

    return P_l_m


def real_sph_harm(
    k: int, zero_m_only: bool = True, spherical_coordinates: bool = True
) -> list[list[Any]]:
    """Compute the real spherical harmonics.

    Args:
        k: Maximum degree of the spherical harmonics.
        zero_m_only: If True, only calculate for m=0.
        spherical_coordinates: If True, use spherical coordinates instead of Cartesian.

    Returns:
        List of lists of sympy expressions representing the real spherical harmonics.
    """
    if not zero_m_only:
        S_m = [0]
        C_m = [1]
        for i in range(1, k):
            x = sym.symbols("x")
            y = sym.symbols("y")
            S_m += [x * S_m[i - 1] + y * C_m[i - 1]]
            C_m += [x * C_m[i - 1] - y * S_m[i - 1]]

    P_l_m = associated_legendre_polynomials(k, zero_m_only)
    if spherical_coordinates:
        theta = sym.symbols("theta")
        z = sym.symbols("z")
        for i in range(len(P_l_m)):
            for j in range(len(P_l_m[i])):
                if not isinstance(P_l_m[i][j], int):
                    P_l_m[i][j] = P_l_m[i][j].subs(z, sym.cos(theta))
        if not zero_m_only:
            phi = sym.symbols("phi")
            for i in range(len(S_m)):
                S_m[i] = (
                    S_m[i]
                    .subs(x, sym.sin(theta) * sym.cos(phi))
                    .subs(y, sym.sin(theta) * sym.sin(phi))
                )
            for i in range(len(C_m)):
                C_m[i] = (
                    C_m[i]
                    .subs(x, sym.sin(theta) * sym.cos(phi))
                    .subs(y, sym.sin(theta) * sym.sin(phi))
                )

    Y_func_l_m = [["0"] * (2 * j + 1) for j in range(k)]
    for i in range(k):
        Y_func_l_m[i][0] = sym.simplify(sph_harm_prefactor(i, 0) * P_l_m[i][0])

    if not zero_m_only:
        for i in range(1, k):
            for j in range(1, i + 1):
                Y_func_l_m[i][j] = sym.simplify(
                    2**0.5 * sph_harm_prefactor(i, j) * C_m[j] * P_l_m[i][j]
                )
        for i in range(1, k):
            for j in range(1, i + 1):
                Y_func_l_m[i][-j] = sym.simplify(
                    2**0.5 * sph_harm_prefactor(i, -j) * S_m[j] * P_l_m[i][j]
                )

    return Y_func_l_m
