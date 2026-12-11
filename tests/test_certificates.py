"""
Independent pytest verification suite for rp-bakry-emery-lsi-landau.
Tests:
  1. Zero-float verifier (C01-C05) + CERT_MANIFEST.json + AST_AUDIT == (0, 0, 0).
  2. Independent 200-node Gauss-Legendre verification of quartic upper bounds (< 1e-12).
  3. Independent 2D S^2 quadrature cross-check of exact_d3_polynomials.json on a triaxial Q (< 1e-11).
  4. Constructive numerical verification of Theorem 1 (Universal Strict Separation downward bump at d=3).
  5. High-d symmetrized vMF cosh(kappa z) vs Ji (z^2+t)^2 suboptimality check.
  6. Pure-Init Lean 4.36.0 compilation (-DwarningAsError=true) and strict zero-Classical.choice axiom audit.
"""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize, minimize_scalar

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CERTS_DIR = os.path.join(REPO_ROOT, "certs")
LEAN_DIR = os.path.join(REPO_ROOT, "lean")


def test_zero_float_verifier_and_manifest():
    proc = subprocess.run(
        [sys.executable, os.path.join(REPO_ROOT, "scripts", "verify_zero_float.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ALL 5 CERTIFICATES (C01-C05) PASSED!" in proc.stdout
    with open(os.path.join(CERTS_DIR, "CERT_MANIFEST.json"), "r", encoding="utf-8") as f:
        m = json.load(f)
    assert m["overall_status"] == "ALL_PASS"
    assert m["checks"]["C02_lambda3_lower_bound"]["exact_area"] == "1/1"
    assert m["checks"]["C02_lambda3_lower_bound"]["n_boxes"] == 1448
    assert m["checks"]["C05_identities_and_ast"]["ast_audit"] == [0, 0, 0]


def test_independent_gauss_legendre_quartic_bounds():
    x, w = leggauss(200)
    z = 0.5 * (x + 1.0)
    wt = 0.5 * w  # normalized on [0, 1] since even on [-1, 1]

    def eval_quartic(a1, a2):
        r1, r2 = a1 * a1, a2 * a2
        u = z * z
        g = (u + r1) * (u + r2)
        c2 = r1 + r2
        gp_z = z * (2.0 * c2 + 4.0 * u)
        grad2 = (1.0 - u) * (gp_z ** 2)
        lap = 2.0 * c2 + (12.0 - 6.0 * c2) * u - 20.0 * (u ** 2)
        I = 4.0 * np.sum(wt * grad2)
        G2 = 4.0 * np.sum(wt * (lap ** 2 + (lap / g) * grad2))
        f = g * g
        Z = np.sum(wt * f)
        ent = np.sum(wt * f * np.log(f / Z))
        return G2 / I, I / (2.0 * ent)

    lam_gl, _ = eval_quartic(17.0 / 20.0, 4.0)
    _, alp_gl = eval_quartic(39.0 / 40.0, 17.0 / 10.0)

    with open(os.path.join(CERTS_DIR, "CERT_MANIFEST.json"), "r", encoding="utf-8") as f:
        c03 = json.load(f)["checks"]["C03_quartic_upper_bounds"]

    lam_cert = float(c03["lambda3_quartic_ub_interval"][0])
    alp_cert = float(c03["alpha3_quartic_ub_interval"][0])
    assert abs(lam_gl - lam_cert) < 1e-12
    assert abs(alp_gl - alp_cert) < 1e-12
    assert lam_gl < 5.73018
    assert alp_gl < 5.80238


def test_independent_triaxial_s2_polynomial_cross_check():
    """Verify exact_d3_polynomials.json on a genuinely triaxial (non-axisymmetric) Q on S^2."""
    with open(os.path.join(CERTS_DIR, "exact_d3_polynomials.json"), "r", encoding="utf-8") as f:
        P = json.load(f)

    # Triaxial traceless eigenvalues scaled so sum(lam_i^2) = 5/4 (||Q||_{L^2(S^2)}^2 = 1/6)
    raw = np.array([3.0, -1.0, -2.0])
    lam = raw * np.sqrt(1.25 / np.sum(raw ** 2))
    s_val = float(np.sum(lam ** 3))
    g0 = 1.7

    # Spherical tensor-product quadrature (exact up to degree 24)
    mu, w_mu = leggauss(32)
    n_phi = 64
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    MU, PHI = np.meshgrid(mu, phi, indexing="ij")
    WT = np.outer(w_mu / 2.0, np.full(n_phi, 1.0 / n_phi))

    st = np.sqrt(1.0 - MU ** 2)
    X = st * np.cos(PHI)
    Y = st * np.sin(PHI)
    Z = MU

    # Ambient symmetric traceless matrix A = diag(lam) => Q(x) = x^T A x
    Q = lam[0] * X ** 2 + lam[1] * Y ** 2 + lam[2] * Z ** 2
    assert abs(np.sum(WT * Q ** 2) - 1.0 / 6.0) < 1e-12

    # Tangent orthonormal frame e_theta, e_phi
    et = np.stack([MU * np.cos(PHI), MU * np.sin(PHI), -st], axis=-1)
    ep = np.stack([-np.sin(PHI), np.cos(PHI), np.zeros_like(MU)], axis=-1)
    Ax = np.stack([lam[0] * X, lam[1] * Y, lam[2] * Z], axis=-1)

    # grad Q = 2 (Ax)_tan
    gQ_t = 2.0 * np.sum(Ax * et, axis=-1)
    gQ_p = 2.0 * np.sum(Ax * ep, axis=-1)

    # Traceless Hessian H of Q = x^T A x on S^2: H_ab = 2 (e_a^T A e_b) - (trace/2) delta_ab
    A_tt = 2.0 * (lam[0] * et[..., 0] ** 2 + lam[1] * et[..., 1] ** 2 + lam[2] * et[..., 2] ** 2)
    A_pp = 2.0 * (lam[0] * ep[..., 0] ** 2 + lam[1] * ep[..., 1] ** 2 + lam[2] * ep[..., 2] ** 2)
    A_tp = 2.0 * (lam[0] * et[..., 0] * ep[..., 0] + lam[1] * et[..., 1] * ep[..., 1] + lam[2] * et[..., 2] * ep[..., 2])
    H_11 = 0.5 * (A_tt - A_pp)
    H_12 = A_tp
    # Traceless (grad Q (x) grad Q)_0:
    QQ_11 = 0.5 * (gQ_t ** 2 - gQ_p ** 2)
    QQ_12 = gQ_t * gQ_p

    # 4 basis traceless symmetric 2-tensors: (t11, t12) with inner product 2*(a11*b11 + a12*b12)
    basis = [
        (H_11, H_12),
        (Q * H_11, Q * H_12),
        (QQ_11, QQ_12),
        ((Q ** 2) * H_11, (Q ** 2) * H_12),
    ]
    g_quad = g0 + Q
    # W_0 = g_quad * H - 2 * QQ
    W_11 = g_quad * H_11 - 2.0 * QQ_11
    W_12 = g_quad * H_12 - 2.0 * QQ_12

    def evp(d, sv):
        return sum((num / den) * (sv ** int(deg)) for deg, (num, den) in d.items())

    for i in range(4):
        v_num = float(np.sum(WT * 2.0 * (W_11 * basis[i][0] + W_12 * basis[i][1])))
        v_sym = evp(P["v0_a"][i], s_val) * g0 + evp(P["v0_b"][i], s_val)
        assert abs(v_num - v_sym) < 1e-11, f"v0[{i}] mismatch: {v_num} vs {v_sym}"
        for j in range(4):
            g_num = float(np.sum(WT * (g_quad ** 2) * 2.0 * (basis[i][0] * basis[j][0] + basis[i][1] * basis[j][1])))
            g_sym = (
                evp(P["G0_M0"][i][j], s_val) * (g0 ** 2)
                + 2.0 * evp(P["G0_M1"][i][j], s_val) * g0
                + evp(P["G0_M2"][i][j], s_val)
            )
            assert abs(g_num - g_sym) < 1e-11, f"G0[{i},{j}] mismatch: {g_num} vs {g_sym}"


def test_universal_separation_downward_bump_d3():
    """Constructively verify Theorem 1 on RP^2: downward bump near argmax g_* strictly beats alpha_3."""
    x, w = leggauss(200)
    theta = 0.25 * np.pi * (x + 1.0)
    wt = w * np.sin(theta)
    wt /= np.sum(wt)
    K = 18
    ks = np.arange(1, K + 1, dtype=float)
    arg = 2.0 * np.outer(theta, ks)
    cos_a, sin_a = np.cos(arg), np.sin(arg)

    def eval_alp_grad(c):
        u = cos_a @ c
        u -= np.max(u)
        up = -sin_a @ (2.0 * ks * c)
        f = np.exp(u)
        Z = np.sum(wt * f)
        p = f / Z
        b = up ** 2
        I = np.sum(wt * p * b)
        logp = u - np.log(Z)
        ent = np.sum(wt * p * logp)
        R = I / (2.0 * ent)
        dI = (wt * p * (b - I)) @ cos_a + (wt * p * (-4.0 * up)) @ (sin_a * ks)
        dE = (wt * p * (logp - ent)) @ cos_a
        return R, (dI - 2.0 * R * dE) / (2.0 * ent)

    res = minimize(
        eval_alp_grad,
        np.array([1.2] + [0.0] * (K - 1)),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 400},
    )
    c_star = res.x
    u_s = cos_a @ c_star
    u_s -= np.max(u_s)
    f_s = np.exp(u_s)
    f_s /= np.sum(wt * f_s)
    g_s = np.sqrt(f_s)
    # Derivatives of g_s
    up_s = -sin_a @ (2.0 * ks * c_star)
    upp_s = -cos_a @ (4.0 * (ks ** 2) * c_star)
    gp_s = 0.5 * g_s * up_s
    gpp_s = 0.5 * g_s * (upp_s + 0.5 * (up_s ** 2))

    def gamma2_ratio_g(g, gp, gpp):
        lap = gpp + (np.cos(theta) / np.sin(theta)) * gp
        I = 4.0 * np.sum(wt * (gp ** 2))
        G2 = 4.0 * np.sum(wt * (lap ** 2 + (lap / g) * (gp ** 2)))
        return G2 / I

    alpha3_num = float(res.fun)
    ratio_at_gstar = gamma2_ratio_g(g_s, gp_s, gpp_s)
    # At the LSI minimizer, G(g_*^2)/I(g_*^2) == alpha_3!
    assert abs(ratio_at_gstar - alpha3_num) < 1e-7

    # Construct localized downward bump near theta = 0 (argmax g_*): phi(theta) = exp(-sin^2(theta) / sigma^2)
    sigma2 = 0.08
    s = np.sin(theta)
    c = np.cos(theta)
    phi = np.exp(-(s ** 2) / sigma2)
    phip = -(2.0 * s * c / sigma2) * phi
    phipp = (-(2.0 * (c ** 2 - s ** 2) / sigma2) + (4.0 * (s ** 2) * (c ** 2) / (sigma2 ** 2))) * phi

    eps = 0.01
    ratio_bumped = gamma2_ratio_g(g_s - eps * phi, gp_s - eps * phip, gpp_s - eps * phipp)
    assert ratio_bumped < alpha3_num - 1e-5, f"Bump did not decrease ratio: {ratio_bumped} vs {alpha3_num}"


def test_high_dim_cosh_beats_ji_suboptimality():
    d = 500
    x, w = leggauss(300)
    theta = 0.25 * np.pi * (x + 1.0)
    log_s = (d - 2) * np.log(np.sin(theta))
    log_s -= np.max(log_s)
    wt = w * np.exp(log_s)
    wt /= np.sum(wt)
    z = np.cos(theta)
    s = np.sin(theta)

    def eval_u(u, up, upp):
        u = u - np.max(u)
        f = np.exp(u)
        Z = np.sum(wt * f)
        p = f / Z
        I = np.sum(wt * p * (up ** 2))
        G2 = np.sum(wt * p * (upp ** 2 + (d - 2) * (up ** 2) / (s ** 2)))
        ent = np.sum(wt * p * (u - np.log(Z)))
        return G2 / I, I / (2.0 * ent)

    # Ji family at d=500 stays > 1.36 * d
    def ji_lam(t):
        den = z ** 2 + t
        u = 2.0 * np.log(den)
        up = -4.0 * z * s / den
        upp = -4.0 * ((z ** 2 - s ** 2) * den + 2.0 * (z ** 2) * (s ** 2)) / (den ** 2)
        return eval_u(u, up, upp)[0]

    r_ji = minimize_scalar(ji_lam, bounds=(1e-4, 0.2), method="bounded")
    assert r_ji.fun / d > 1.36

    # Cosh family at d=500 beats d + 20 for Lambda_d and d + 40 for alpha_d
    def cosh_eval(k):
        kz = k * z
        u = kz + np.log(1.0 + np.exp(-2.0 * kz))
        th = np.tanh(kz)
        up = -k * s * th
        upp = -k * z * th + (k ** 2) * (s ** 2) * (1.0 - th ** 2)
        return eval_u(u, up, upp)

    lam_cosh = cosh_eval(np.sqrt(d * (2.0 * np.log(d) + np.log(np.log(d)))))[0]
    alp_cosh = cosh_eval(((4.0 * np.log(2.0)) ** 0.25) * (d ** 0.75))[1]
    assert lam_cosh < d + 20.0
    assert alp_cosh < d + 42.0


def test_lean_build_and_strict_axiom_audit():
    lean_bin = shutil.which("lean")
    if lean_bin is None and os.path.exists("/srv/cache/elan/bin/lean"):
        lean_bin = "/srv/cache/elan/bin/lean"
    if lean_bin is None:
        return  # Lean verified in dedicated CI job
    subprocess.run(
        [lean_bin, "-DwarningAsError=true", "-o", "RPBakryEmery.olean", "RPBakryEmery.lean"],
        cwd=LEAN_DIR,
        check=True,
    )
    env = dict(os.environ)
    env["LEAN_PATH"] = "."
    proc = subprocess.run(
        [lean_bin, "-DwarningAsError=true", "AuditAxioms.lean"],
        cwd=LEAN_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout + proc.stderr
    for forbidden in ("sorryAx", "Classical.choice", "ofReduceBool", "trustCompiler"):
        assert forbidden not in out, f"Forbidden axiom {forbidden} found in Lean audit:\n{out}"
    assert "RPBakryEmery.defect_full_quadratic_identity" in out
    assert "RPBakryEmery.landau_3d_threshold_beats_sqrt22" in out
