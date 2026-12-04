"""Small coordinate-curvature audit of the moving-product curvature identities.

Run with Python 3, NumPy and SymPy: python -B check_neighbourhood.py
The old audit supplies only the metric-jet and coordinate-Riemann routines.
"""

import os
import sys
from itertools import combinations

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'
sys.dont_write_bytecode = True

import numpy as np
from numpy.polynomial import chebyshev as cheb
import sympy as sp

from check_spheroids import (
    COORDS, coordinate_metric_jet, curvature_product, derivative_data,
    star_derivative, vector_function,
)


POLAR = (1.05, 1.3)
LEVELS = ((8, 7), (14, 9))  # latitude and longitude counts per surface
STEPS = (0.02, 0.01, 0.005)
BATCH = 64
I, J = np.array(list(combinations(range(4), 2))).T
S, P, T, U = COORDS[:4]


def hodge_coefficients(z):
    e = POLAR[0]**2 - 1
    s = 1 - z*z
    a2 = 1 + e*s
    log_derivative = -e*z/a2
    # ∆(sin(theta) q(z) sin(phi)) = sin(theta) sin(phi) Lq,
    # with ∆=div grad. The RHS is div of the old x rotation, in this form.
    return (s/a2, (-4*z - s*log_derivative)/a2,
            (-(2 + e) + z*log_derivative)/a2,
            (-e*z + log_derivative)/a2)


def hodge_solve(degree):
    z = cheb.chebpts1(degree + 1)
    a, b, c, rhs = hodge_coefficients(z)
    basis = np.eye(degree + 1)
    matrix = (a[:, None] * cheb.chebval(z, cheb.chebder(basis, 2)).T
              + b[:, None] * cheb.chebval(z, cheb.chebder(basis)).T
              + c[:, None] * cheb.chebvander(z, degree))
    return np.linalg.solve(matrix, rhs)


def hodge_data():
    z = np.linspace(-1, 1, 401)
    a, b, c, rhs = hodge_coefficients(z)
    previous = None
    for degree in (7, 13, 19):
        coeff = hodge_solve(degree)
        q, dq, ddq = [cheb.chebval(z, cheb.chebder(coeff, k)) for k in range(3)]
        residual = np.max(np.abs(a*ddq + b*dq + c*q - rhs))
        change = np.max(np.abs(np.array([q, dq, ddq]) - previous)) if previous is not None else None
        print(f'  degree {degree:2d}: max |Lq-rhs|={residual:.3e}, '
              f'max change in q,q\',q\'\'={"--" if change is None else f"{change:.3e}"}')
        previous = np.array([q, dq, ddq])

    z, weight = np.polynomial.legendre.leggauss(48)
    a = np.sqrt(1 + (POLAR[0]**2 - 1)*(1 - z*z))
    q = cheb.chebval(z, coeff)
    a_weight = weight * a / np.dot(weight, a)
    # Components of the x potential gradient after removing sin(phi), cos(phi).
    exact_theta = z*q - (1 - z*z)*cheb.chebval(z, cheb.chebder(coeff))
    exact_sq = np.dot(a_weight, ((exact_theta/a)**2 + q*q)/2)
    raw_xy = np.dot(a_weight, (1/a**2 + z*z)/2)
    raw_z = np.dot(a_weight, 1 - z*z)
    moving_xy = np.dot(a_weight, (((1 - exact_theta)/a)**2 + (z - q)**2)/2)
    raw_exact = np.dot(a_weight, (exact_theta/a**2 + z*q)/2)
    # Axisymmetry and the Fourier modes make both Gram matrices diagonal.
    raw_norms = np.sqrt([raw_xy, raw_xy, raw_z])
    moving_norms = np.sqrt([moving_xy, moving_xy, raw_z])
    print(f'  raw L2 norms: {raw_norms}; projected L2 norms: {moving_norms}')
    print(f'  squared L2 norm of removed exact x-form: {exact_sq:.12e}')
    print(f'  L2 pairing of projected x-form with its removed gradient: {raw_exact-exact_sq:+.3e}')
    return coeff, raw_norms, moving_norms, exact_sq


def build_fields(coeff, raw_norms, moving_norms):
    theta = (S, T)
    phi = (P, U)
    b = tuple(sp.sin(t) for t in theta)
    a = tuple(sp.sqrt(1 + (sp.Float(p)**2 - 1)*s**2) for p, s in zip(POLAR, b))
    x1, x2 = (s*sp.cos(p) for s, p in zip(b, phi))
    y1, y2 = (s*sp.sin(p) for s, p in zip(b, phi))
    z1, z2 = map(sp.cos, theta)
    polys = cheb.cheb2poly(coeff)
    q = sum(sp.Float(c)*z1**k for k, c in enumerate(polys))
    raw = [star_derivative(h, S, P, 1, b[0]) for h in (x1, y1, z1)]
    exact = [tuple(sp.diff(h*q, t) for t in (S, P)) for h in (y1, -x1, sp.S.Zero)]
    moving = [tuple((k - d)/norm for k, d in zip(form, gradient))
              for form, gradient, norm in zip(raw, exact, moving_norms)]
    fixed = [tuple(k/norm for k in form) for form, norm in zip(raw, raw_norms)]

    def star(h, i):
        return star_derivative(h, theta[i], phi[i], a[i], b[i])

    eta = [star(h, 1) for h in (
        sp.legendre(2, z2)/3, (sp.legendre(3, z2) + x2/4)/4, (x2*z2 + y2/3)/3)]
    exact_second = tuple(sp.diff(z2 + x2/5, t) for t in (T, U))
    w_pairs = list(zip(moving, eta))
    fixed_pairs = list(zip(fixed, eta))
    v_pairs = [(exact[0], eta[0]), (moving[1], exact_second),
               (star(sp.legendre(2, z1), 0), star(z2 + 3*y2/10, 1))]
    profiles = ((z1 + x1/5, y2 + z2/5), (z1 + 3*(x1*x1 - y1*y1)/10, x2 + z2*z2))
    metric = (a[0]**2, b[0]**2, a[1]**2, b[1]**2)

    def mixed(pairs):
        return {(i, 2+j): sum(left[i]*right[j] for left, right in pairs)
                for i in range(2) for j in range(2)}

    v = mixed(v_pairs)
    for j, (left, right) in enumerate(profiles):
        for i in (2*j, 2*j+1):
            v[i, i] = metric[i]*left*right
    jets = [coordinate_metric_jet(entries) for entries in (
        {(i, i): g for i, g in enumerate(metric)}, mixed(w_pairs), v, mixed(fixed_pairs))]

    def curl_data(pairs):
        entries = []
        for pair in pairs:
            for i, form in enumerate(pair):
                entries.extend(derivative_data(form, theta[i], phi[i], a[i], b[i]))
        return vector_function(entries)

    gradients = [sp.diff(h, t)/scale for profile in profiles for i, h in enumerate(profile)
                 for t, scale in zip((theta[i], phi[i]), (a[i], b[i]))]
    return jets, curl_data(w_pairs), curl_data(v_pairs), vector_function(gradients)


def quadrature(nlat, nlon):
    z, weight = np.polynomial.legendre.leggauss(nlat)
    longitude = 2*np.pi*np.arange(nlon)/nlon
    theta, phi = np.meshgrid(np.arccos(z), longitude, indexing='ij')
    factor = np.column_stack((theta.ravel(), phi.ravel()))
    points = np.column_stack((np.repeat(factor, len(factor), axis=0), np.tile(factor, (len(factor), 1))))
    weights = [np.repeat(weight*np.sqrt(1 + (p*p - 1)*(1 - z*z)), nlon) for p in POLAR]
    joint = np.outer(*weights).ravel()
    return points, joint/joint.sum()


def bivector(u, v):
    return u[..., I]*v[..., J] - u[..., J]*v[..., I]


def curvature_matrix(tensor, frame):
    scale = frame[:, I]*frame[:, J]
    return tensor[:, I[:, None], J[:, None], I, J]*scale[:, :, None]*scale[:, None, :]


def bilinear(matrix, left, right):
    return np.einsum('nabi,nij,nabj->nab', left, matrix, right, optimize='greedy')


def variation(h, base_c, inverse, gamma, frame):
    metric, c, linear = h
    # Differentiate coordinate curvature, including derivative of g^{-1}.
    dr = (linear + curvature_product(c, inverse, base_c)
          + curvature_product(base_c, inverse, c)
          - curvature_product(base_c, inverse @ metric @ inverse, base_c))
    # Independently form the lowered variation of the connection.
    dc = c - np.einsum('nij,njkl->nikl', metric, gamma)
    dc *= frame[:, :, None, None]*frame[:, None, :, None]*frame[:, None, None, :]
    return curvature_matrix(dr, frame), dc


def connection_q(dc, x, y):
    xy = np.einsum('nijk,aj,bk->nabi', dc, x, y, optimize='greedy')
    xx = np.einsum('nijk,aj,ak->nai', dc, x, x, optimize='greedy')
    yy = np.einsum('nijk,bj,bk->nbi', dc, y, y, optimize='greedy')
    return np.sum(xy*xy, axis=-1) - np.einsum('nai,nbi->nab', xx, yy)


def curls(evaluate, points, circle):
    left, right = np.moveaxis(evaluate(points, 0).reshape(-1, 3, 2, 5), 2, 0)
    f = np.einsum('nmi,ai,nm->na', left[..., :2], circle, right[..., 2])
    k = np.einsum('nmi,bi,nm->nb', right[..., :2], circle, left[..., 2])
    df = np.einsum('nmi,ai,nmj->naj', left[..., :2], circle, right[..., 3:])
    dk = np.einsum('nmi,bi,nmj->nbj', right[..., :2], circle, left[..., 3:])
    bn = -np.einsum('naj,bj->nab', df, circle)/2
    bs = -np.einsum('nbj,aj->nab', dk, circle)/2
    return f, k, df, dk, bn, bs, right[:, 0, 3:]


def three_terms(q, bn, bs, k1, k2):
    return (q, -bn**2/k2, -bs**2/k1)


def integrate(weights, field):
    return weights @ field.reshape(len(weights), -1).mean(axis=1)


def run_level(fields, exact_factor, level):
    jets, formula_w, formula_v, gradient_profiles = fields
    points, weights = quadrature(*level)
    angles = np.pi*np.arange(8)/4
    circle = np.column_stack((np.cos(angles), np.sin(angles)))
    turned = np.column_stack((-circle[:, 1], circle[:, 0]))
    zero = np.zeros_like(circle)
    x, y = np.hstack((circle, zero)), np.hstack((zero, circle))
    jx, jy = np.hstack((turned, zero)), np.hstack((zero, turned))
    plane = bivector(x[:, None], y[None, :])[None, ...]
    e_s, e_n = bivector(jx[:, None], x[:, None])[None, ...], bivector(jy[None, :], y[None, :])[None, ...]
    means = np.zeros(9)
    diagnostic = np.zeros(7)
    errors = np.zeros((len(STEPS), 9))
    errors[:, -1] = 1

    for start in range(0, len(points), BATCH):
        p = points[start:start+BATCH]
        weights_batch = weights[start:start+BATCH]
        g, c, linear = jets[0](p, 0)
        inverse = np.linalg.inv(g)
        gamma = np.einsum('nij,njkl->nikl', inverse, c)
        frame = 1/np.sqrt(np.diagonal(g, axis1=1, axis2=2))
        g_w, g_v, g_fixed = [evaluate(p, 0) for evaluate in jets[1:]]
        r0 = curvature_matrix(linear + curvature_product(c, inverse, c), frame)
        rw, cw = variation(g_w, c, inverse, gamma, frame)
        rv, cv = variation(g_v, c, inverse, gamma, frame)
        rf, _ = variation(g_fixed, c, inverse, gamma, frame)

        def pair(matrix):
            return bilinear(matrix, e_n, plane), bilinear(matrix, e_s, -plane)

        k1, k2 = [(p_axis**2/g[:, i, i]**2)[:, None, None] for i, p_axis in zip((0, 2), POLAR)]
        bn, bs = pair(rw)
        bnv, bsv = pair(rv)
        bnf, _ = pair(rf)
        f, k, df, dk, bn_curl, bs_curl, omega_x_grad = curls(formula_w, p, circle)
        _, _, _, _, bnv_curl, bsv_curl, _ = curls(formula_v, p, circle)
        b1x, b1y, b2x, b2y = gradient_profiles(p, 0).reshape(-1, 4, 2).transpose(1, 0, 2)
        # For v_22=a_2 B(x)D(y), the diagonal term in (8) is -XB JY D/2.
        bnv_curl -= ((b2x @ circle.T)[:, :, None]*(b2y @ turned.T)[:, None, :])/2
        bsv_curl -= ((b1x @ turned.T)[:, :, None]*(b1y @ circle.T)[:, None, :])/2
        q_w = connection_q(cw, x, y)
        q_curl = (f[:, :, None]**2 + k[:, None, :]**2)/4
        # These three terms give I. The right of (12) is four times their sum.
        rhs = (q_curl, -np.sum(df**2, axis=-1)[:, :, None]/(8*k2),
               -np.sum(dk**2, axis=-1)[:, None, :]/(8*k1))
        fixed_expected = exact_factor*np.sum(omega_x_grad**2, axis=1)/k2[:, 0, 0]
        means += [integrate(weights_batch, field) for field in (
            bn*bnv/k2, bnf*bnv/k2, fixed_expected, *three_terms(q_w, bn, bs, k1, k2), *rhs)]
        diagnostic = np.maximum(diagnostic, [np.max(np.abs(field)) for field in (
            r0[:, 0, 0] - k1.ravel(), r0[:, -1, -1] - k2.ravel(), q_w-q_curl,
            bn-bn_curl, bs-bs_curl, bnv-bnv_curl, bsv-bsv_curl)])

        f_w, f_v = [bilinear(matrix, plane, plane) for matrix in (rw, rv)]
        for index, t in enumerate(STEPS):
            u, s = -t*bn_curl/k2, -t*bs_curl/k1
            rho = np.abs(u) + np.abs(s)
            tilted = bivector(x[None, :, None, :] + u[..., None]*jy[None, None, :, :],
                              y[None, None, :, :] + s[..., None]*jx[None, :, None, :])
            perturbation = tuple(t*w + t*t*v for w, v in zip(g_w, g_v))
            gt, ct, lt = [a + b for a, b in zip((g, c, linear), perturbation)]
            # Unexpanded Riemann tensor of the actual metric at this finite t.
            actual_r = curvature_matrix(lt + curvature_product(ct, np.linalg.inv(gt), ct), frame)
            actual = bilinear(actual_r, tilted, tilted)
            cr = t*cw + t*t*cv
            principal = (t*f_w + t*t*f_v + connection_q(cr, x, y)
                         + 2*u*(t*bn_curl + t*t*bnv_curl) + 2*s*(t*bs_curl + t*t*bsv_curl)
                         + k2*u*u + k1*s*s)
            error = actual - principal
            dr = cr + cr.swapaxes(1, 2)  # (∇_k r)_ij = C'_ijk + C'_jik
            grad_sq = np.sum(dr**2, axis=(1, 2, 3))
            tensor = perturbation[0]*frame[:, :, None]*frame[:, None, :]
            errors[index, :4] += [integrate(weights_batch, field) for field in (
                error**2, np.sum(tensor**2, axis=(1, 2)), grad_sq, rho**2)]
            errors[index, 4:8] = np.maximum(errors[index, 4:8], [
                np.max(np.abs(error)), np.max(rho), np.max(np.abs(actual)),
                np.max(np.abs(error)/(t*(grad_sq[:, None, None] + rho**2)))])
            smallest = np.min(np.linalg.eigvalsh(tensor + np.eye(4)))
            errors[index, -1] = min(errors[index, -1], smallest)
    return means, diagnostic, errors


def main():
    print('Finite comparison of the moving-product curvature identities, NumPy', np.__version__, 'SymPy', sp.__version__)
    print(f'  spheroid axes (1,1,{POLAR[0]}) and (1,1,{POLAR[1]}); standard theta,phi identification')
    print('  normalized background areas and unit-circle probabilities; J e_theta = e_phi')
    print(f'  one BLAS/OpenMP thread, fixed batch {BATCH}; at most {np.prod(LEVELS[-1])**2} base points')
    print('Hodge subtraction: raw=*round d(x,y,z); potentials sin(theta) q(cos(theta)) (sin phi,-cos phi,0).')
    print('  Solve div_a d psi=div_a raw. Polynomial q regular at poles; off-grid equation residual below.')
    coeff, raw, moving, exact_sq = hodge_data()
    fields = build_fields(coeff, raw, moving)
    exact_factor = exact_sq/(16*raw[0])
    print('\nSame v in both (10) runs. Moved w uses normalized (raw-d psi); fixed w uses normalized raw.')
    print('  v12=d psi_x tensor eta_x + moving_y tensor d(z2+x2/5)')
    print('      + (*_1 d P2(z1)) tensor (*_2 d(z2+3y2/10)); latter first slot is Pi_1-orthogonal.')
    print('  v11=a1 (z1+x1/5)(y2+z2/5); v22=a2 (z1+3(x1^2-y1^2)/10)(x2+z2^2).')
    print('  Fixed control prediction: ||d psi_x||_2^2/(16 ||raw_x||_2) * avg(|d curl eta_x|^2/K2).')
    results = []
    for level in LEVELS:
        means, diag, errors = run_level(fields, exact_factor, level)
        results.append((means, errors))
        print(f'\nGrid {level[0]} lat x {level[1]} lon x 8 directions per factor')
        print('  (10) moving, fixed, fixed prediction: ' + ' '.join(f'{v:+.12e}' for v in means[:3]))
        print('  (12) terms Q, -b_N^2/K2, -b_S^2/K1, sum I:')
        for name, terms in (('coordinate', means[3:6]), ('curl RHS / 4', means[6:9])):
            print(f'       {name:13s} ' + ' '.join(f'{v:+.12e}' for v in (*terms, terms.sum())))
        print(f'       4I - RHS = {4*(means[3:6]-means[6:9]).sum():+.3e}')
        print('  pointwise max disagreement K1,K2,Q(w),b_N(w),b_S(w),b_N(v),b_S(v) against formulas:')
        print('       ' + ' '.join(f'{d:.2e}' for d in diag))
        print('  (9) use u=-t b_N(w)/K2, s=-t b_S(w)/K1; Q evaluated on all of r=t w+t^2 v.')
        print('       F is the derivative of lowered coordinate curvature, b uses (8), Q uses C_r.')
        print('       t        RMS error     max error   RMS error/t^3   max error/t^3  max |numerator|')
        for t, row in zip(STEPS, errors):
            rms = np.sqrt(row[0])
            print(f'       {t:.3f}    {rms:.6e}  {row[4]:.6e}  {rms/t**3:.6e}    '
                  f'{row[4]/t**3:.6e}    {row[6]:.6e}')
        print('       t        RMS |r|     RMS |∇r|     RMS rho      max rho      min eig(g/a)  max error/[t(|∇r|^2+rho^2)]')
        for t, row in zip(STEPS, errors):
            print(f'       {t:.3f}    ' + '  '.join(f'{d:.5e}' for d in (*np.sqrt(row[1:4]), row[5], row[-1], row[7])))
        print('       RMS error ratios on halving t: ' + ' '.join(f'{d:.5f}' for d in np.sqrt(errors[:-1, 0]/errors[1:, 0])))

    (low, err_low), (high, err_high) = results
    print('\nAbsolute change under grid refinement (empirical quadrature indicator):')
    print('  (10) moving, fixed, fixed prediction: ' + ' '.join(f'{d:.3e}' for d in np.abs(high[:3]-low[:3])))
    for label, sl in (('coordinate', slice(3, 6)), ('curl RHS / 4', slice(6, 9))):
        diff = high[sl]-low[sl]
        print(f'  (12) {label} terms and sum: ' + ' '.join(f'{abs(d):.3e}' for d in (*diff, diff.sum())))
    print('  (9) RMS error / t^3, by t: ' + ' '.join(
        f'{d:.3e}' for d in np.abs(np.sqrt(err_high[:, 0])-np.sqrt(err_low[:, 0]))/np.array(STEPS)**3))
    print('Scope: finite sampling at two symmetric moving backgrounds, without imposing curvature or the full §1 slice.')


if __name__ == '__main__':
    main()
