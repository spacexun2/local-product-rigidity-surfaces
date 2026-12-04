"""Compare curvature jets from metric coordinates with the curl formula.

Requires NumPy and SymPy. Data consist of smooth tensors on products of the
unit sphere and spheroids of equatorial radius one. Quadruple tensors use
L[a,b,c,d] = g(R(e_c,e_d)e_b,e_a), positive on L(X,Y,X,Y).
"""

from itertools import product

import numpy as np
import sympy as sp


S, P, T, Q, POLAR = sp.symbols("s p t q polar", real=True)
COORDS = (S, P, T, Q, POLAR)
CHART = COORDS[:4]
NIDX = np.indices((4, 4, 4))
I, J, H = NIDX


def vector_function(expressions):
    function = sp.lambdify(COORDS, expressions, "numpy", cse=True)

    def evaluate(points, polar):
        values = function(*points.T, polar)
        return np.column_stack([np.broadcast_to(v, (len(points),)) for v in values])

    return evaluate


def coordinate_metric_jet(entries):
    """Compile g_ab, ∂_c g_ab and ∂_c∂_d g_ab, using matrix symmetry."""
    expressions = []
    locations = []
    for (a, b), value in entries.items():
        expressions.extend([value, *(sp.diff(value, u) for u in CHART)])
        expressions.extend(sp.diff(value, u, v) for u in CHART for v in CHART)
        locations.append((a, b))
    evaluate = vector_function(expressions)

    def jet(points, polar):
        blocks = evaluate(points, polar).reshape(len(points), len(locations), 21)
        g = np.zeros((len(points), 4, 4))
        dg = np.zeros((*g.shape, 4))
        ddg = np.zeros((*dg.shape, 4))
        for index, (a, b) in enumerate(locations):
            g[:, a, b] = g[:, b, a] = blocks[:, index, 0]
            dg[:, a, b] = dg[:, b, a] = blocks[:, index, 1:5]
            ddg[:, a, b] = ddg[:, b, a] = blocks[:, index, 5:].reshape(-1, 4, 4)

        # Lowered Christoffel symbols and their partial derivatives.
        C = (dg[:, I, J, H] + dg[:, I, H, J] - dg[:, J, H, I]) / 2
        dC = (ddg[:, I, J, H] + ddg[:, I, H, J] - ddg[:, J, H, I]) / 2
        linear = dC.swapaxes(-1, -2) - dC
        return g, C, linear

    return jet


def curvature_product(C, inverse, D):
    value = np.einsum("niac,nij,njbd->nabcd", C, inverse, D, optimize="greedy")
    return value.swapaxes(-1, -2) - value


def curvature_coefficients(jets):
    g, C, linear = zip(*jets)
    inverse0 = np.linalg.inv(g[0])
    inverse1 = -inverse0 @ g[1] @ inverse0
    inverse2 = -inverse1 @ g[1] @ inverse0 - inverse0 @ g[2] @ inverse0
    inverse = (inverse0, inverse1, inverse2)
    coefficients = []
    for order in range(3):
        value = linear[order].copy()
        for i in range(order + 1):
            for j in range(order - i + 1):
                value += curvature_product(C[i], inverse[j], C[order - i - j])
        coefficients.append(value)
    return coefficients


def spheroid_area_and_metric():
    A = sp.sqrt(sp.cos(T)**2 + POLAR**2 * sp.sin(T)**2)
    B = sp.sin(T)
    return A, B, A * B


def star_derivative(potential, theta, phi, A, B):
    return (-A / B * sp.diff(potential, phi), B / A * sp.diff(potential, theta))


def derivative_data(form, theta, phi, A, B):
    curl = (sp.diff(form[1], theta) - sp.diff(form[0], phi)) / (A * B)
    return [form[0] / A, form[1] / B, curl, sp.diff(curl, theta) / A, sp.diff(curl, phi) / B]


def models():
    A, B, _ = spheroid_area_and_metric()
    A1, B1 = sp.S.One, sp.sin(S)
    heights = (sp.sin(S) * sp.cos(P), sp.sin(S) * sp.sin(P), sp.cos(S))
    x, y, z = sp.sin(T) * sp.cos(Q), sp.sin(T) * sp.sin(Q), sp.cos(T)
    potentials = (sp.legendre(2, z), sp.legendre(3, z) + x / 5, sp.legendre(4, z) + 3 * x * y / 20)
    kappas = [star_derivative(height, S, P, A1, B1) for height in heights]
    etas = [star_derivative(potential, T, Q, A, B) for potential in potentials]
    base = coordinate_metric_jet({(i, i): term for i, term in enumerate((1, B1**2, A**2, B**2))})
    controls = (
        ("single-z-P2", [(kappas[2], etas[0])], sp.S.Zero),
        ("single-x-P3+x/5", [(kappas[0], etas[1])], sp.S.Zero),
        ("three-rotations-plus-h2", list(zip(kappas, etas)), z**2),
        ("rotational-equality-control", [(kappas[2], (sp.S.Zero, B**2))], sp.S.Zero),
    )
    for label, pairs, sigma in controls:
        h1 = coordinate_metric_jet({
            (i, j + 2): sum(kappa[i] * eta[j] for kappa, eta in pairs)
            for i, j in product(range(2), repeat=2)
        })
        h2 = coordinate_metric_jet({(0, 0): sigma, (1, 1): sigma * B1**2})
        directions = []
        for kappa, eta in pairs:
            directions.extend(derivative_data(kappa, S, P, A1, B1))
            directions.extend(derivative_data(eta, T, Q, A, B))
        dsigma = sp.diff(sigma, T)
        # Hess_N(sigma) in the positive orthonormal coordinate frame.
        directions += [(sp.diff(dsigma, T) - sp.diff(A, T) * dsigma / A) / A**2,
                       sp.diff(B, T) * dsigma / (A**2 * B)]
        yield label, (base, h1, h2), vector_function(directions)


def quadrature(level, polar):
    x, wx = np.polynomial.legendre.leggauss(level)
    lon = 2 * np.pi * np.arange(7) / 7
    lat = np.arccos(x)
    shape = (level, 7, level, 7)
    chart = np.stack(np.broadcast_arrays(lat[:, None, None, None], lon[None, :, None, None],
                                         lat[None, None, :, None], lon[None, None, None, :]), axis=-1)
    meridian = np.sqrt(x**2 + polar**2 * (1 - x**2))
    weights = np.broadcast_to(wx[:, None, None, None] * (wx * meridian)[None, None, :, None], shape)
    return chart.reshape(-1, 4), weights.reshape(-1) / weights.sum()


def statistics(evaluators, formula, level, polar):
    points, weights = quadrature(level, polar)
    t = np.arange(8) * np.pi / 4
    circle = np.stack((np.cos(t), np.sin(t)), axis=1)
    rot = np.stack((-np.sin(t), np.cos(t)), axis=1)
    zero = np.zeros_like(circle)
    X, Y = np.hstack((circle, zero)), np.hstack((zero, circle))
    JX, JY = np.hstack((rot, zero)), np.hstack((zero, rot))
    averages = np.zeros(4)
    errors = np.zeros(6)
    for start in range(0, len(points), 128):
        p = points[start:start + 128]
        w = weights[start:start + 128]
        jets = [eval_jet(p, polar) for eval_jet in evaluators]
        g0 = jets[0][0]
        R0, R1, R2 = curvature_coefficients(jets)
        frame = 1 / np.sqrt(g0.diagonal(axis1=1, axis2=2))

        def contract(R, pattern, first, second, third, fourth):
            value = np.einsum("nijkl,ni,nj,nk,nl->nijkl", R, frame, frame, frame, frame)
            return np.einsum(pattern, value, first, second, third, fourth, optimize="greedy")

        meridian_sq = g0[:, 2, 2]
        K_N = polar**2 / meridian_sq**2
        K_direct = R0[:, 2, 3, 2, 3] * frame[:, 2]**2 * frame[:, 3]**2
        K_round = R0[:, 0, 1, 0, 1] * frame[:, 0]**2 * frame[:, 1]**2
        U = "nijkl,ai,bj,ak,bl->nab"
        F1 = contract(R1, U, X, Y, X, Y)
        Q2 = contract(R2, U, X, Y, X, Y)
        b_right = contract(R1, "nijkl,bi,bj,ak,bl->nab", JY, Y, X, Y)
        b_left = contract(R1, "nijkl,ai,aj,bk,al->nab", JX, X, Y, X)
        Psi_direct = Q2 - b_left**2 / K_round[:, None, None] - b_right**2 / K_direct[:, None, None]

        coeffs = formula(p, polar)
        entries = coeffs[:, :-2].reshape(len(p), -1, 2, 5)
        k_form, n_form = entries[:, :, 0], entries[:, :, 1]
        kappa_X = np.einsum("nmi,ai->nma", k_form[:, :, :2], circle)
        eta_Y = np.einsum("nmi,bi->nmb", n_form[:, :, :2], circle)
        df_Y = np.einsum("nmi,bi->nmb", n_form[:, :, 3:], circle)
        dk_X = np.einsum("nmi,ai->nma", k_form[:, :, 3:], circle)
        f = np.einsum("nma,nm->na", kappa_X, n_form[:, :, 2])
        k = np.einsum("nmb,nm->nb", eta_Y, k_form[:, :, 2])
        Yf = np.einsum("nma,nmb->nab", kappa_X, df_Y)
        Xk = np.einsum("nmb,nma->nab", eta_Y, dk_X)
        Hess_YY = coeffs[:, -2:] @ (circle**2).T
        F2 = -Hess_YY[:, None, :] / 2
        point_Q = (f[:, :, None]**2 + k[:, None, :]**2) / 4 + F2
        Psi_formula = point_Q - Xk**2 / 4 - Yf**2 / (4 * K_N[:, None, None])
        Psi_without_F2 = Psi_formula - F2

        # Deliberately wrong extension that keeps the right-hand round weight.
        Psi_round_weight = Psi_formula + Yf**2 * (1 / K_N[:, None, None] - 1) / 4
        averages += np.array([w @ arr.mean(axis=(1, 2)) for arr in (
            Psi_direct, Psi_formula, Psi_without_F2, Psi_round_weight
        )])
        errors = np.maximum(errors, [np.max(np.abs(arr)) for arr in (
            K_round - 1, K_direct - K_N, F1, Q2 - point_Q, b_right + Yf / 2, b_left + Xk / 2
        )])
    return averages, errors


def main():
    print("Spheroids: equatorial radius one. All reported averages use background Liouville probability.")
    print("Per factor: Gauss-Legendre in cos(theta), 7 longitudes, 8 unit directions. Two mesh levels.")
    print("Direct: coordinate metric Taylor series through second order; no finite-difference subtraction.")
    print("Columns: polar, direction, level, direct, weighted formula, formula without Fh2, round-weight control")
    models_to_check = list(models())
    for polar in (1.3, 0.72):
        for label, evaluators, formula in models_to_check:
            for level in (7, 12):
                means, errors = statistics(evaluators, formula, level, polar)
                print(f"{polar:4.2f}  {label:29s}  {level:2d} " + " ".join(f"{x:+.12e}" for x in means))
                print("      max errors K_S, K_N, Fh1, Q, b_N, b_S: " + " ".join(f"{x:.2e}" for x in errors))
                if np.max(errors) >= 2e-9 or abs(means[0] - means[1]) >= 2e-10:
                    raise ValueError("Coordinate curvature and curl formulas disagree")
                if abs(means[0] - means[3]) < 1e-4:
                    raise ValueError("Spheroid control failed to distinguish the variable curvature weight")
                if level == 12 and abs(means[1] - means[2]) >= 5e-8:
                    raise ValueError("Nonzero mean for the second-coefficient linear term")
                if level == 12 and label == "rotational-equality-control" and abs(means[0]) >= 5e-8:
                    raise ValueError("The two-Killing-direction mean did not converge to zero")

        # At the first equator X is the meridional vector. Take Y azimuthal
        # on N, where eta=*dP_2 has a nonzero component, and h2=0.
        point = np.array([[np.pi / 2, 0, np.pi / 3, 0]])
        _, evaluate, local_formula = models_to_check[0]
        jets = [eval_jet(point, polar) for eval_jet in evaluate]
        _, R1, R2 = curvature_coefficients(jets)
        scale_Y = 1 / np.sqrt(jets[0][0][0, 3, 3])
        b1 = R1[0, 1, 0, 3, 0] * scale_Y
        b2 = R1[0, 2, 3, 0, 3] * scale_Y**2 / np.sqrt(jets[0][0][0, 2, 2])
        Q2 = R2[0, 0, 3, 0, 3] * scale_Y**2
        curvature = polar**2 / jets[0][0][0, 2, 2]**2
        direct = Q2 - b1**2 - b2**2 / curvature
        eta_Y = local_formula(point, polar)[0, 6]
        expected = -eta_Y**2
        print(f"{polar:4.2f}  BDS equator test: Q={Q2:+.3e}, b_N={b2:+.3e}, "
              f"direct Psi={direct:+.12e}, -eta(Y)^2={expected:+.12e}")
        if not (direct < 0 and abs(direct - expected) < 1e-10):
            raise ValueError("The BDS equatorial obstruction did not reproduce")


if __name__ == "__main__":
    main()
