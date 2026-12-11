#!/usr/bin/env python3
"""
verify_zero_float.py — Standalone Zero-Float First-Principles Certificate Verifier (C01-C05)
Companion to:
  "Sharp Bakry-Emery Gamma_2 and Log-Sobolev Constants on RP^{d-1},
   Universal Strict Separation Lambda_M < alpha_M, and Expanded Fisher-Information
   Monotonicity for the 3D Landau Equation"
Author: Lluis Eriksson (MIT License)

STRICT ZERO-FLOAT POLICY:
  - Uses ONLY Python stdlib (ast, hashlib, json, os, sys, fractions.Fraction)
    and outward-rounded interval arithmetic (mpmath.iv).
  - ZERO float literals, ZERO float() calls, ZERO numpy/scipy/math/sympy imports.
  - C01 derives EVERY SINGLE ONE of the 104 O(3)-invariant polynomial entries of
    (v0, G0, ML) in exact_d3_polynomials.json from first principles via pure-Fraction
    Cartesian tensor calculus on S^2, exact spherical monomial integration, and exact
    rational harmonic filtering across 4 overdetermined integer traceless triples.
  - C04 certifies c_Ji > 1.3608 strictly inside mpmath.iv using the alternating
    Maclaurin bracket for erf(x) (ZERO point-arithmetic epsilon shifts).
  - Self-audits its own AST in C05 to assert (0, 0, 0).
"""

import ast
import hashlib
import json
import os
import sys
from fractions import Fraction

import mpmath as mp

mp.mp.dps = 55
mp.iv.dps = 40

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CERTS_DIR = os.path.join(REPO_ROOT, "certs")


def to_mpf(x):
    return mp.mpf(x.mid) if hasattr(x, "mid") else mp.mpf(x)


def iv_frac(fr):
    return mp.iv.mpf(fr.numerator) / mp.iv.mpf(fr.denominator)


def frac_from_pair(pair):
    return Fraction(int(pair[0]), int(pair[1]))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# C01: Exhaustive First-Principles Pure-Fraction Derivation & Verification
#      of ALL 104 O(3)-Invariant Polynomials in exact_d3_polynomials.json
# ============================================================================
def _dfact(n):
    res = 1
    while n > 1:
        res *= n
        n -= 2
    return res


def _p_add(a, b, scale=Fraction(1)):
    out = dict(a)
    for m, c in b.items():
        nv = out.get(m, Fraction(0)) + scale * c
        if nv == 0:
            out.pop(m, None)
        else:
            out[m] = nv
    return out


def _p_scale(a, s):
    if s == 0:
        return {}
    return {m: s * c for m, c in a.items()}


def _p_mul(a, b):
    out = {}
    for (i1, j1, k1), c1 in a.items():
        for (i2, j2, k2), c2 in b.items():
            m = (i1 + i2, j1 + j2, k1 + k2)
            nv = out.get(m, Fraction(0)) + c1 * c2
            if nv == 0:
                out.pop(m, None)
            else:
                out[m] = nv
    return out


def _p_diff(a, axis):
    out = {}
    for m, c in a.items():
        e = m[axis]
        if e > 0:
            nm = list(m)
            nm[axis] = e - 1
            out[tuple(nm)] = c * e
    return out


def _p_var(axis):
    m = [0, 0, 0]
    m[axis] = 1
    return {tuple(m): Fraction(1)}


def _solve_linear_q(A, b):
    """Exact Fraction Gaussian elimination for small n x n system A x = b."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = col
        while piv < n and M[piv][col] == 0:
            piv += 1
        assert piv < n, "Singular linear system"
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= pv
        for r in range(n):
            if r != col and M[r][col] != 0:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def verify_c01_exact_polynomials():
    poly_path = os.path.join(CERTS_DIR, "exact_d3_polynomials.json")
    with open(poly_path, "r", encoding="utf-8") as f:
        P_json = json.load(f)

    assert P_json["names"] == ["H", "QH", "QQ", "Q2H"]

    # Precompute exact rational S^2 monomial integrals int_{S^2} x^i y^j z^k dsigma
    monom_cache = {}
    for i in range(0, 35, 2):
        for j in range(0, 35 - i, 2):
            for k in range(0, 35 - i - j, 2):
                monom_cache[(i, j, k)] = Fraction(
                    _dfact(i - 1) * _dfact(j - 1) * _dfact(k - 1),
                    _dfact(i + j + k + 1),
                )

    def int_s2(p):
        tot = Fraction(0)
        for (i, j, k), c in p.items():
            if (i & 1) == 0 and (j & 1) == 0 and (k & 1) == 0:
                tot += c * monom_cache[(i, j, k)]
        return tot

    def int_s2_prod(p1, p2):
        tot = Fraction(0)
        for (i1, j1, k1), c1 in p1.items():
            for (i2, j2, k2), c2 in p2.items():
                ii, jj, kk = i1 + i2, j1 + j2, k1 + k2
                if (ii & 1) == 0 and (jj & 1) == 0 and (kk & 1) == 0:
                    tot += c1 * c2 * monom_cache[(ii, jj, kk)]
        return tot

    # Exact tangential projection P_ij = delta_ij - x_i x_j
    X = [_p_var(0), _p_var(1), _p_var(2)]
    ONE = {(0, 0, 0): Fraction(1)}
    P_proj = [[{} for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            P_proj[i][j] = _p_add(ONE if i == j else {}, _p_mul(X[i], X[j]), Fraction(-1))

    def div_S_vec(v):
        res = {}
        for i in range(3):
            res = _p_add(res, _p_diff(v[i], i))
            for j in range(3):
                res = _p_add(res, _p_mul(_p_mul(X[i], X[j]), _p_diff(v[j], i)), Fraction(-1))
        return res

    def div_S_tensor(Smat):
        u = [{} for _ in range(3)]
        for j in range(3):
            val = {}
            for i in range(3):
                val = _p_add(val, _p_diff(Smat[i][j], i))
                for k in range(3):
                    val = _p_add(val, _p_mul(_p_mul(X[i], X[k]), _p_diff(Smat[k][j], i)), Fraction(-1))
            u[j] = val
        # Tangential projection P * u
        out = [{} for _ in range(3)]
        for i in range(3):
            acc = {}
            for j in range(3):
                acc = _p_add(acc, _p_mul(P_proj[i][j], u[j]))
            out[i] = acc
        return out

    def lap_S_scalar(f):
        res = {}
        for i in range(3):
            df_i = _p_diff(f, i)
            res = _p_add(res, _p_diff(df_i, i))
            res = _p_add(res, _p_mul(X[i], df_i), Fraction(-2))
            for j in range(3):
                res = _p_add(res, _p_mul(_p_mul(X[i], X[j]), _p_diff(df_i, j)), Fraction(-1))
        return res

    def frob(A, B):
        res = {}
        for i in range(3):
            for j in range(3):
                res = _p_add(res, _p_mul(A[i][j], B[i][j]))
        return res

    # Exact Vandermonde spectral filter on even harmonics deg <= 8: mu in {0, 6, 20, 42, 72}
    mus = [Fraction(0), Fraction(6), Fraction(20), Fraction(42), Fraction(72)]
    V_mat = [[mu ** m for m in range(5)] for mu in mus]
    w_spec = [Fraction(0), Fraction(0), Fraction(1, 20 * 14), Fraction(1, 42 * 36), Fraction(1, 72 * 66)]
    c_spec = _solve_linear_q(V_mat, w_spec)

    # 4 overdetermined integer traceless triples (2 determine deg <= 1 in w = I3^2/I2^3; 2 verify!)
    triples = [
        (1, 0, -1),
        (2, -1, -1),
        (3, -1, -2),
        (4, -1, -3),
    ]
    deg_T = [1, 2, 2, 3]
    results = []
    for (av, bv, cv) in triples:
        lams = [Fraction(av), Fraction(bv), Fraction(cv)]
        I2 = sum(l * l for l in lams)
        I3 = sum(l * l * l for l in lams)
        w_inv = (I3 * I3) / (I2 ** 3)

        # Q = sum lam_i x_i^2
        Q = {}
        for i in range(3):
            Q = _p_add(Q, _p_mul(X[i], X[i]), lams[i])
        Q2 = _p_mul(Q, Q)

        # grad Q = 2 (M x - Q x)
        gradQ = [_p_scale(_p_add(_p_scale(X[i], lams[i]), _p_mul(Q, X[i]), Fraction(-1)), Fraction(2)) for i in range(3)]
        grad2 = {}
        for i in range(3):
            grad2 = _p_add(grad2, _p_mul(gradQ[i], gradQ[i]))

        # H = 2 P M P + Q P  (traceless Hessian of Q on S^2)
        H = [[{} for _ in range(3)] for _ in range(3)]
        for i in range(3):
            for j in range(3):
                acc = _p_mul(Q, P_proj[i][j])
                for k in range(3):
                    if lams[k] != 0:
                        acc = _p_add(acc, _p_mul(P_proj[i][k], P_proj[k][j]), Fraction(2) * lams[k])
                H[i][j] = acc

        # QQ = gradQ (x) gradQ - (1/2) |gradQ|^2 P
        QQ = [[{} for _ in range(3)] for _ in range(3)]
        for i in range(3):
            for j in range(3):
                QQ[i][j] = _p_add(_p_mul(gradQ[i], gradQ[j]), _p_mul(grad2, P_proj[i][j]), Fraction(-1, 2))

        QH = [[_p_mul(Q, H[i][j]) for j in range(3)] for i in range(3)]
        Q2H = [[_p_mul(Q2, H[i][j]) for j in range(3)] for i in range(3)]
        Ts = [H, QH, QQ, Q2H]

        # W_b = Q H - 2 QQ
        Wb = [[_p_add(QH[i][j], QQ[i][j], Fraction(-2)) for j in range(3)] for i in range(3)]
        v0a = [int_s2(frob(H, Ti)) for Ti in Ts]
        v0b = [int_s2(frob(Wb, Ti)) for Ti in Ts]

        M0 = [[Fraction(0)] * 4 for _ in range(4)]
        M1 = [[Fraction(0)] * 4 for _ in range(4)]
        M2 = [[Fraction(0)] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(i, 4):
                fij = frob(Ts[i], Ts[j])
                M0[i][j] = M0[j][i] = int_s2(fij)
                M1[i][j] = M1[j][i] = int_s2_prod(fij, Q)
                M2[i][j] = M2[j][i] = int_s2_prod(fij, Q2)

        # Linear remainder adjoints:
        #   A_i = div^2(T_i),  B_i = div^2(Q T_i) + <H, T_i> + 4 div(T_i gradQ)
        A_polys = [div_S_vec(div_S_tensor(Ti)) for Ti in Ts]
        B_polys = []
        for Ti in Ts:
            QTi = [[_p_mul(Q, Ti[r][c]) for c in range(3)] for r in range(3)]
            T_gradQ = [{} for _ in range(3)]
            for r in range(3):
                acc = {}
                for c in range(3):
                    acc = _p_add(acc, _p_mul(Ti[r][c], gradQ[c]))
                T_gradQ[r] = acc
            bi = _p_add(div_S_vec(div_S_tensor(QTi)), frob(H, Ti))
            bi = _p_add(bi, div_S_vec(T_gradQ), Fraction(4))
            B_polys.append(bi)

        all_p = A_polys + B_polys
        L0 = all_p
        L1 = [_p_scale(lap_S_scalar(f), Fraction(-1)) for f in L0]
        L2 = [_p_scale(lap_S_scalar(f), Fraction(-1)) for f in L1]

        def ml_ip(u, v):
            I0 = int_s2_prod(L0[u], L0[v])
            I1 = int_s2_prod(L0[u], L1[v])
            I2v = int_s2_prod(L1[u], L1[v])
            I3v = int_s2_prod(L1[u], L2[v])
            I4 = int_s2_prod(L2[u], L2[v])
            return c_spec[0] * I0 + c_spec[1] * I1 + c_spec[2] * I2v + c_spec[3] * I3v + c_spec[4] * I4

        ML2 = [[Fraction(0)] * 4 for _ in range(4)]
        ML1 = [[Fraction(0)] * 4 for _ in range(4)]
        ML0 = [[Fraction(0)] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(i, 4):
                ML2[i][j] = ML2[j][i] = ml_ip(i, j)
                ML1[i][j] = ML1[j][i] = ml_ip(i, j + 4) + ml_ip(j, i + 4)
                ML0[i][j] = ML0[j][i] = ml_ip(i + 4, j + 4)

        results.append(dict(I2=I2, I3=I3, w=w_inv, v0a=v0a, v0b=v0b, M0=M0, M1=M1, M2=M2, ML2=ML2, ML1=ML1, ML0=ML0))

    # Reconstruct exact Q[s] polynomial at I2 = 5/4 (with 2 overdetermined exact checks!)
    I2_norm = Fraction(5, 4)

    def reconstruct_poly_s(vals_by_triple, D):
        if D % 2 == 0:
            ys = [v / (r["I2"] ** (D // 2)) for v, r in zip(vals_by_triple, results)]
            ws = [r["w"] for r in results]
            c0 = ys[0]
            c1 = (ys[1] - c0) / ws[1]
            for idx in (2, 3):
                assert c0 + c1 * ws[idx] == ys[idx], f"Overdetermined even mismatch D={D}, idx={idx}"
            if D < 6:
                assert c1 == 0
            out = {}
            a0 = c0 * (I2_norm ** (D // 2))
            if a0 != 0:
                out[0] = a0
            if c1 != 0:
                out[2] = c1 * (I2_norm ** ((D - 6) // 2))
            return out
        else:
            assert vals_by_triple[0] == 0
            ys = [v / (r["I3"] * (r["I2"] ** ((D - 3) // 2))) for v, r in zip(vals_by_triple[1:], results[1:])]
            c0 = ys[0]
            for idx in (1, 2):
                assert ys[idx] == c0, f"Overdetermined odd mismatch D={D}, idx={idx + 1}"
            out = {}
            if c0 != 0:
                out[1] = c0 * (I2_norm ** ((D - 3) // 2))
            return out

    def load_dict_q(d):
        out = {}
        for deg_s, pair in d.items():
            deg = int(deg_s)
            assert 0 <= deg <= 2, f"Unexpected degree {deg} > 2 in exact_d3_polynomials.json"
            val = frac_from_pair(pair)
            if val != 0:
                out[deg] = val
        return out

    # Exhaustively assert exact equality for ALL 104 entries of exact_d3_polynomials.json!
    entries_verified = 0
    for i in range(4):
        assert load_dict_q(P_json["v0_a"][i]) == reconstruct_poly_s([r["v0a"][i] for r in results], 1 + deg_T[i])
        assert load_dict_q(P_json["v0_b"][i]) == reconstruct_poly_s([r["v0b"][i] for r in results], 2 + deg_T[i])
        entries_verified += 2

    for i in range(4):
        for j in range(4):
            d_ij = deg_T[i] + deg_T[j]
            assert load_dict_q(P_json["G0_M0"][i][j]) == reconstruct_poly_s([r["M0"][i][j] for r in results], d_ij)
            assert load_dict_q(P_json["G0_M1"][i][j]) == reconstruct_poly_s([r["M1"][i][j] for r in results], d_ij + 1)
            assert load_dict_q(P_json["G0_M2"][i][j]) == reconstruct_poly_s([r["M2"][i][j] for r in results], d_ij + 2)
            assert load_dict_q(P_json["ML2"][i][j]) == reconstruct_poly_s([r["ML2"][i][j] for r in results], d_ij)
            assert load_dict_q(P_json["ML1"][i][j]) == reconstruct_poly_s([r["ML1"][i][j] for r in results], d_ij + 1)
            assert load_dict_q(P_json["ML0"][i][j]) == reconstruct_poly_s([r["ML0"][i][j] for r in results], d_ij + 2)
            entries_verified += 6

    assert entries_verified == 104
    assert load_dict_q(P_json["ML0"][0][0]) == {0: Fraction(648, 1715)}

    return {
        "status": "PASS",
        "exact_d3_polynomials_sha256": sha256_file(poly_path),
        "first_principles_entries_verified": entries_verified,
        "overdetermined_integer_triples": 4,
        "max_s_degree_checked": 2,
        "ML_HH_exact": "648/1715",
    }


# ============================================================================
# C02: Exact Dyadic Cover Completeness + Interval Verification of Lambda_3 >= 571/100
# ============================================================================
def verify_c02_lambda3_lower_bound():
    poly_path = os.path.join(CERTS_DIR, "exact_d3_polynomials.json")
    box_path = os.path.join(CERTS_DIR, "lambda3_box_certificate.json")
    with open(poly_path, "r", encoding="utf-8") as f:
        P = json.load(f)
    with open(box_path, "r", encoding="utf-8") as f:
        B = json.load(f)

    def load_poly(d):
        out = []
        for deg_s, pair in d.items():
            deg = int(deg_s)
            assert 0 <= deg <= 2, f"Degree {deg} exceeds 2"
            out.append((deg, frac_from_pair(pair)))
        return out

    v0_a_P = [load_poly(d) for d in P["v0_a"]]
    v0_b_P = [load_poly(d) for d in P["v0_b"]]
    G0_M0_P = [[load_poly(P["G0_M0"][i][j]) for j in range(4)] for i in range(4)]
    G0_M1_P = [[load_poly(P["G0_M1"][i][j]) for j in range(4)] for i in range(4)]
    G0_M2_P = [[load_poly(P["G0_M2"][i][j]) for j in range(4)] for i in range(4)]
    ML2_P = [[load_poly(P["ML2"][i][j]) for j in range(4)] for i in range(4)]
    ML1_P = [[load_poly(P["ML1"][i][j]) for j in range(4)] for i in range(4)]
    ML0_P = [[load_poly(P["ML0"][i][j]) for j in range(4)] for i in range(4)]

    # 1. Exact Fraction cover completeness of [0, 1]^2
    boxes = B["boxes"]
    assert len(boxes) == B["n_boxes"]
    rects = []
    total_area = Fraction(0)
    x_coords = set()
    for bx in boxes:
        a0 = frac_from_pair(bx["a"][0])
        a1 = frac_from_pair(bx["a"][1])
        b0 = frac_from_pair(bx["b"][0])
        b1 = frac_from_pair(bx["b"][1])
        c_rat = [frac_from_pair(p) for p in bx["c"]]
        assert Fraction(0) <= a0 < a1 <= Fraction(1)
        assert Fraction(0) <= b0 < b1 <= Fraction(1)
        total_area += (a1 - a0) * (b1 - b0)
        x_coords.add(a0)
        x_coords.add(a1)
        rects.append((a0, a1, b0, b1, c_rat))

    assert total_area == Fraction(1, 1), f"Area mismatch: {total_area}"

    xs = sorted(x_coords)
    assert xs[0] == Fraction(0) and xs[-1] == Fraction(1)
    for k in range(len(xs) - 1):
        xm_lo, xm_hi = xs[k], xs[k + 1]
        y_segs = sorted((b0, b1) for (a0, a1, b0, b1, _) in rects if a0 <= xm_lo and a1 >= xm_hi)
        cur = Fraction(0)
        for (y0, y1) in y_segs:
            assert y0 == cur, f"Gap or overlap in strip [{xm_lo},{xm_hi}]: expected {cur}, got {y0}"
            cur = y1
        assert cur == Fraction(1), f"Strip [{xm_lo},{xm_hi}] ends at {cur} != 1"

    # 2. High-epsilon cutoff
    eps_cut = Fraction(27, 100)
    delta_target = Fraction(21, 100)
    cutoff_val = (Fraction(7, 8) * eps_cut) / (Fraction(1) + eps_cut / Fraction(14))
    assert cutoff_val > delta_target

    # 3. Domain overlap + analytic tail g0 >= 4
    s_max_iv = mp.iv.sqrt(mp.iv.mpf(125) / mp.iv.mpf(384))
    sq5_6 = mp.iv.sqrt(mp.iv.mpf(5) / mp.iv.mpf(6))
    sq5_24 = mp.iv.sqrt(mp.iv.mpf(5) / mp.iv.mpf(24))
    C_quad_iv = mp.iv.sqrt(mp.iv.mpf(9) / mp.iv.mpf(3920)) + mp.iv.sqrt(mp.iv.mpf(2)) / mp.iv.mpf(14)
    C_den_iv = mp.iv.sqrt(mp.iv.mpf(1) / mp.iv.mpf(280))
    qq_env_iv = mp.iv.sqrt(mp.iv.mpf(25) / mp.iv.mpf(8))
    TARGET_DELTA_HI = to_mpf(iv_frac(delta_target).b)
    EPS_CUT_IV = iv_frac(eps_cut)

    T_LO_FRAC = frac_from_pair(B["t_lo"])
    T_SPAN_FRAC = frac_from_pair(B["t_span"])
    assert T_LO_FRAC < Fraction(0) and T_SPAN_FRAC > Fraction(0)
    assert Fraction(20) * (T_LO_FRAC ** 2) > eps_cut
    g0_hi_edge = sq5_24 + iv_frac(T_LO_FRAC + T_SPAN_FRAC)
    assert to_mpf(g0_hi_edge.a) > mp.mpf(4)

    def collapse_lin(c_rat, pa, pb):
        A, Bb = {}, {}
        for i in range(4):
            if c_rat[i] == 0:
                continue
            for d, cf in pa[i]:
                A[d] = A.get(d, Fraction(0)) + c_rat[i] * cf
            for d, cf in pb[i]:
                Bb[d] = Bb.get(d, Fraction(0)) + c_rat[i] * cf
        return A, Bb

    def collapse_quad(c_rat, p2, p1, p0, factor_p1=1):
        A, Bb, Cc = {}, {}, {}
        for i in range(4):
            if c_rat[i] == 0:
                continue
            for j in range(4):
                if c_rat[j] == 0:
                    continue
                w = c_rat[i] * c_rat[j]
                for d, cf in p2[i][j]:
                    A[d] = A.get(d, Fraction(0)) + w * cf
                for d, cf in p1[i][j]:
                    Bb[d] = Bb.get(d, Fraction(0)) + w * factor_p1 * cf
                for d, cf in p0[i][j]:
                    Cc[d] = Cc.get(d, Fraction(0)) + w * cf
        return A, Bb, Cc

    def eval_lin_centered_iv(A, Bb, s_iv, g0_iv):
        sm = mp.iv.mpf(to_mpf(s_iv.mid))
        ds = s_iv - sm
        gm = mp.iv.mpf(to_mpf(g0_iv.mid))
        dg = g0_iv - gm
        a0, a1, a2 = iv_frac(A.get(0, Fraction(0))), iv_frac(A.get(1, Fraction(0))), iv_frac(A.get(2, Fraction(0)))
        b0, b1, b2 = iv_frac(Bb.get(0, Fraction(0))), iv_frac(Bb.get(1, Fraction(0))), iv_frac(Bb.get(2, Fraction(0)))
        F0 = (a0 + a1 * sm + a2 * sm ** 2) * gm + (b0 + b1 * sm + b2 * sm ** 2)
        Fs = (a1 + 2 * a2 * sm) * gm + (b1 + 2 * b2 * sm)
        Fg = a0 + a1 * sm + a2 * sm ** 2
        Fss = a2 * gm + b2
        Fsg = a1 + 2 * a2 * sm
        return F0 + Fs * ds + Fg * dg + Fss * (ds ** 2) + Fsg * ds * dg + a2 * (ds ** 2) * dg

    def eval_quad_centered_iv(A, Bb, Cc, s_iv, g0_iv):
        sm = mp.iv.mpf(to_mpf(s_iv.mid))
        ds = s_iv - sm
        gm = mp.iv.mpf(to_mpf(g0_iv.mid))
        dg = g0_iv - gm
        a0, a1, a2 = iv_frac(A.get(0, Fraction(0))), iv_frac(A.get(1, Fraction(0))), iv_frac(A.get(2, Fraction(0)))
        b0, b1, b2 = iv_frac(Bb.get(0, Fraction(0))), iv_frac(Bb.get(1, Fraction(0))), iv_frac(Bb.get(2, Fraction(0)))
        c0, c1, c2 = iv_frac(Cc.get(0, Fraction(0))), iv_frac(Cc.get(1, Fraction(0))), iv_frac(Cc.get(2, Fraction(0)))
        P0 = a0 + a1 * sm + a2 * sm ** 2
        P1 = a1 + 2 * a2 * sm
        P2 = a2
        Q0 = b0 + b1 * sm + b2 * sm ** 2
        Q1 = b1 + 2 * b2 * sm
        Q2 = b2
        R0 = c0 + c1 * sm + c2 * sm ** 2
        R1 = c1 + 2 * c2 * sm
        R2 = c2
        F00 = P0 * gm ** 2 + Q0 * gm + R0
        F10 = P1 * gm ** 2 + Q1 * gm + R1
        F20 = P2 * gm ** 2 + Q2 * gm + R2
        F01 = 2 * P0 * gm + Q0
        F11 = 2 * P1 * gm + Q1
        F21 = 2 * P2 * gm + Q2
        return (
            F00
            + F10 * ds
            + F20 * (ds ** 2)
            + (F01 + F11 * ds + F21 * (ds ** 2)) * dg
            + (P0 + P1 * ds + P2 * (ds ** 2)) * (dg ** 2)
        )

    def lm_iv_from_alpha(a_lo_fr, a_hi_fr):
        iv_lo = -sq5_6 * (mp.iv.mpf(1) - iv_frac(a_lo_fr) / 2)
        iv_hi = -sq5_6 * (mp.iv.mpf(1) - iv_frac(a_hi_fr) / 2)
        return to_mpf(iv_lo.a), to_mpf(iv_hi.b), mp.iv.mpf([to_mpf(iv_lo.a), to_mpf(iv_hi.b)])

    def s_of_lm(lm_iv):
        return mp.iv.mpf(3) * (lm_iv ** 3) - (mp.iv.mpf(15) / 8) * lm_iv

    def lmax_of_lm(lm_iv):
        rad = mp.iv.mpf(5) / 2 - mp.iv.mpf(3) * (lm_iv ** 2)
        rad_pos = mp.iv.mpf([max(mp.mpf(0), to_mpf(rad.a)), to_mpf(rad.b)])
        return (-lm_iv + mp.iv.sqrt(rad_pos)) / 2

    def bound_T_inf_iv(c_iv, q_lo, q_hi, n_sub=24):
        max_val = mp.mpf(0)
        step = (q_hi - q_lo) / n_sub
        for k in range(n_sub):
            ql = q_lo + k * step
            qr = q_lo + (k + 1) * step if k < n_sub - 1 else q_hi
            q_box = mp.iv.mpf([ql, qr])
            poly_box = abs(c_iv[0] + c_iv[1] * q_box + c_iv[3] * (q_box ** 2))
            rad = mp.iv.mpf(5) - mp.iv.mpf(6) * (q_box ** 2)
            rad_hi = mp.iv.sqrt(mp.iv.mpf([max(mp.mpf(0), to_mpf(rad.a)), to_mpf(rad.b)]))
            val_box = poly_box * rad_hi
            if to_mpf(val_box.b) > max_val:
                max_val = to_mpf(val_box.b)
        return to_mpf((mp.iv.mpf(max_val) + abs(c_iv[2]) * qq_env_iv).b)

    def cert_min_over_eps_adaptive(v_lo, sqD_hi, L_hi, T_hi, eps_lo, target):
        eps_cut_hi = to_mpf(EPS_CUT_IV.b)
        if eps_lo >= eps_cut_hi:
            e_iv = mp.iv.mpf(eps_lo)
            val = to_mpf(((mp.iv.mpf(7) / 8) * e_iv / (1 + e_iv / 14)).a)
            return val >= target, val
        u_lo = to_mpf(mp.iv.sqrt(mp.iv.mpf(eps_lo)).a)
        u_hi = to_mpf(mp.iv.sqrt(EPS_CUT_IV).b)
        ustack = [(u_lo + (u_hi - u_lo) * k / 12, u_lo + (u_hi - u_lo) * (k + 1) / 12, 0) for k in range(12)]
        min_lb = mp.mpf(10)
        while ustack:
            ul, ur, ud = ustack.pop()
            u_hi_iv = mp.iv.mpf(ur)
            e_lo_iv = mp.iv.mpf(ul) ** 2
            e_hi_iv = u_hi_iv ** 2
            num = mp.iv.mpf(v_lo) - mp.iv.mpf(L_hi) * u_hi_iv - C_quad_iv * mp.iv.mpf(T_hi) * e_hi_iv
            if to_mpf(num.a) > 0:
                den = mp.iv.mpf(sqD_hi) + C_den_iv * mp.iv.mpf(T_hi) * u_hi_iv
                second = (mp.iv.mpf(1) / 4) * ((mp.iv.mpf(to_mpf(num.a)) / mp.iv.mpf(to_mpf(den.b))) ** 2)
            else:
                second = mp.iv.mpf(0)
            tot_lo = to_mpf((((mp.iv.mpf(7) / 8) * e_lo_iv + second) / (1 + e_hi_iv / 14)).a)
            if tot_lo >= target:
                if tot_lo < min_lb:
                    min_lb = tot_lo
            else:
                if ud >= 12:
                    return False, tot_lo
                um = (ul + ur) / 2
                ustack.append((ul, um, ud + 1))
                ustack.append((um, ur, ud + 1))
        return True, min_lb

    # Analytic tail g0 >= 4 verification
    u_iv = mp.iv.mpf([0, mp.mpf(1) / 4])
    s_full = mp.iv.mpf([-to_mpf(s_max_iv.b), to_mpf(s_max_iv.b)])
    v_tail = mp.iv.mpf(2) - (mp.iv.mpf(128) / 35) * s_full * u_iv
    D_tail = mp.iv.mpf(2) - (mp.iv.mpf(64) / 35) * s_full * u_iv + (mp.iv.mpf(5) / 21) * (u_iv ** 2)
    L_tail = mp.iv.sqrt(mp.iv.mpf(648) / 1715) * u_iv
    T_tail = mp.iv.sqrt(mp.iv.mpf(5)) * u_iv
    ok_tail, lb_tail = cert_min_over_eps_adaptive(
        to_mpf(v_tail.a),
        to_mpf(mp.iv.sqrt(mp.iv.mpf(to_mpf(D_tail.b))).b),
        to_mpf(L_tail.b),
        to_mpf(T_tail.b),
        mp.mpf(0),
        TARGET_DELTA_HI,
    )
    assert ok_tail, f"Tail g0 >= 4 failed: {lb_tail}"

    # Verify all 1,448 dyadic boxes
    global_min_lb = lb_tail
    for idx, (a0, a1, b0, b1, c_rat) in enumerate(rects):
        lm_lo, lm_hi, lm_iv = lm_iv_from_alpha(a0, a1)
        lm_hi_clamped = min(lm_hi, -to_mpf(sq5_24.a))
        t_lo_fr = T_LO_FRAC + b0 * T_SPAN_FRAC
        t_hi_fr = T_LO_FRAC + b1 * T_SPAN_FRAC
        t_iv = mp.iv.mpf([to_mpf(iv_frac(t_lo_fr).a), to_mpf(iv_frac(t_hi_fr).b)])
        s_lo = to_mpf(s_of_lm(mp.iv.mpf(lm_lo)).a)
        s_hi = min(to_mpf(s_max_iv.b), to_mpf(s_of_lm(mp.iv.mpf(lm_hi_clamped)).b))
        s_iv = mp.iv.mpf([s_lo, max(s_lo, s_hi)])
        # lmax(lm) is strictly increasing on [-sqrt(5/6), -sqrt(5/24)] with max at lm_hi_clamped
        lx_hi = to_mpf(lmax_of_lm(mp.iv.mpf(lm_hi_clamped)).b)
        g0_iv = -lm_iv + t_iv
        eps_min = to_mpf((mp.iv.mpf(20) * (iv_frac(t_hi_fr) ** 2)).a) if t_hi_fr < 0 else mp.mpf(0)
        if eps_min >= to_mpf(EPS_CUT_IV.b):
            continue
        Av, Bv = collapse_lin(c_rat, v0_a_P, v0_b_P)
        vv = eval_lin_centered_iv(Av, Bv, s_iv, g0_iv)
        assert to_mpf(vv.a) > 0, f"Box {idx}: v_lo <= 0"
        AD, BD, CD = collapse_quad(c_rat, G0_M0_P, G0_M1_P, G0_M2_P, factor_p1=2)
        D0 = eval_quad_centered_iv(AD, BD, CD, s_iv, g0_iv)
        assert to_mpf(D0.b) > 0, f"Box {idx}: D0 <= 0"
        AM, BM, CM = collapse_quad(c_rat, ML2_P, ML1_P, ML0_P, factor_p1=1)
        MLv = eval_quad_centered_iv(AM, BM, CM, s_iv, g0_iv)
        sqD_hi = to_mpf(mp.iv.sqrt(mp.iv.mpf(to_mpf(D0.b))).b)
        L_hi = to_mpf(mp.iv.sqrt(mp.iv.mpf(max(mp.mpf(0), to_mpf(MLv.b)))).b)
        T_hi = bound_T_inf_iv([iv_frac(x) for x in c_rat], lm_lo, lx_hi, n_sub=24)
        ok, lb = cert_min_over_eps_adaptive(to_mpf(vv.a), sqD_hi, L_hi, T_hi, eps_min, TARGET_DELTA_HI)
        assert ok, f"Box {idx} failed certification: lb={mp.nstr(lb, 12)}"
        if lb < global_min_lb:
            global_min_lb = lb

    lam3_lb = mp.mpf(11) / 2 + global_min_lb
    landau_lb = to_mpf((2 * mp.iv.sqrt(mp.iv.mpf(571) / 100)).a)
    assert lam3_lb >= mp.mpf(571) / 100
    assert landau_lb > mp.mpf("4.779121")

    return {
        "status": "PASS",
        "lambda3_box_certificate_sha256": sha256_file(box_path),
        "n_boxes": len(rects),
        "x_strips_verified_exact": len(xs) - 1,
        "exact_area": "1/1",
        "tail_g0_min": "4",
        "tail_lambda3_lb": mp.nstr(mp.mpf(11) / 2 + lb_tail, 12),
        "certified_lambda3_lb": "571/100",
        "verified_min_box_lambda3": mp.nstr(lam3_lb, 12),
        "certified_landau_threshold_lb": mp.nstr(landau_lb, 12),
    }


# ============================================================================
# C03: Exact Elementary Quartic Upper Bounds for Lambda_3 and alpha_3
# ============================================================================
def verify_c03_quartic_upper_bounds():
    def poly_mul(a, b):
        res = [Fraction(0)] * (len(a) + len(b) - 1)
        for i, ca in enumerate(a):
            for j, cb in enumerate(b):
                res[i + j] += ca * cb
        return res

    def poly_add(a, b):
        n = max(len(a), len(b))
        res = [Fraction(0)] * n
        for i in range(len(a)):
            res[i] += a[i]
        for i in range(len(b)):
            res[i] += b[i]
        return res

    def int_even_poly(p):
        return sum(c / (2 * k + 1) for k, c in enumerate(p))

    def compute_J_table(a_rat, max_k):
        r = a_rat * a_rat
        J = [(Fraction(0), Fraction(1) / a_rat)]
        for k in range(1, max_k + 1):
            rp, ac = J[-1]
            J.append((Fraction(1, 2 * k - 1) - r * rp, -r * ac))
        return J

    def exact_quartic_iv(p1, q1, p2, q2):
        a1 = Fraction(p1, q1)
        r1 = a1 * a1
        a2 = Fraction(p2, q2)
        r2 = a2 * a2
        c0 = r1 * r2
        c2 = r1 + r2
        gp_sq = poly_mul([2 * c2, Fraction(4)], [2 * c2, Fraction(4)])
        grad2 = poly_mul([Fraction(0), Fraction(1), Fraction(-1)], gp_sq)
        lap = [2 * c2, 12 - 6 * c2, Fraction(-20)]
        I = 4 * int_even_poly(grad2)
        G2_1 = 4 * int_even_poly(poly_mul(lap, lap))
        num = poly_mul(lap, grad2)

        def eval_p(p, val):
            tot = Fraction(0)
            for k in range(len(p) - 1, -1, -1):
                tot = tot * val + p[k]
            return tot

        A1 = eval_p(num, -r1) / (r2 - r1)
        A2 = eval_p(num, -r2) / (r1 - r2)
        rem_sub = poly_add([A1 * r2 + A2 * r1, A1 + A2], [Fraction(0)])
        diff = [num[k] - (rem_sub[k] if k < len(rem_sub) else Fraction(0)) for k in range(len(num))]

        def syn_div(p, r):
            q = [Fraction(0)] * (len(p) - 1)
            cur = Fraction(0)
            for k in range(len(p) - 1, 0, -1):
                cur = p[k] - r * cur if k < len(p) - 1 else p[k]
                q[k - 1] = cur
            assert p[0] - r * cur == 0
            return q

        quo = syn_div(syn_div(diff, r1), r2)
        lam_rat = (G2_1 + 4 * int_even_poly(quo)) / I
        lam_at1 = (4 * A1 / a1) / I
        lam_at2 = (4 * A2 / a2) / I
        at1_iv = mp.iv.atan2(mp.iv.mpf(q1), mp.iv.mpf(p1))
        at2_iv = mp.iv.atan2(mp.iv.mpf(q2), mp.iv.mpf(p2))
        lam_iv = iv_frac(lam_rat) + iv_frac(lam_at1) * at1_iv + iv_frac(lam_at2) * at2_iv

        g_u = [c0, c2, Fraction(1)]
        g2_u = poly_mul(g_u, g_u)
        Z = int_even_poly(g2_u)
        J1 = compute_J_table(a1, 5)
        J2 = compute_J_table(a2, 5)
        rat_tot = Fraction(0)
        c_at1 = Fraction(0)
        c_at2 = Fraction(0)
        for k, cf in enumerate(g2_u):
            rp1, ac1 = J1[k + 1]
            rp2, ac2 = J2[k + 1]
            rat_tot += cf * (-Fraction(2, 2 * k + 1)) * (rp1 + rp2)
            c_at1 += cf * (-Fraction(2, 2 * k + 1)) * ac1
            c_at2 += cf * (-Fraction(2, 2 * k + 1)) * ac2
        log_arg = ((1 + r1) ** 2) * ((1 + r2) ** 2) / Z
        ent_iv = (
            iv_frac(2 * rat_tot)
            + iv_frac(Z) * mp.iv.log(iv_frac(log_arg))
            + iv_frac(2 * c_at1) * at1_iv
            + iv_frac(2 * c_at2) * at2_iv
        )
        alp_iv = iv_frac(I) / (2 * ent_iv)
        return lam_iv, alp_iv, lam_rat, lam_at1, lam_at2, I, Z, 2 * rat_tot, log_arg, 2 * c_at1, 2 * c_at2

    lam_iv, _, lam_rat, lam_at1, lam_at2, _, _, _, _, _, _ = exact_quartic_iv(17, 20, 4, 1)
    _, alp_iv, _, _, _, I_a, Z_a, rat_a, log_a, at1_a, at2_a = exact_quartic_iv(39, 40, 17, 10)

    assert lam_rat == Fraction(755395620064423881, 33251799712000)
    assert lam_at1 == Fraction(-31323142162234377, 665035994240000)
    assert lam_at2 == Fraction(-96162496659180, 1039118741)
    assert to_mpf(lam_iv.b) < mp.mpf(573018) / 100000

    assert I_a == Fraction(47925341, 1008000)
    assert Z_a == Fraction(31996944741943, 1612800000000)
    assert log_a == Fraction(92859702815943, 31996944741943)
    assert rat_a == Fraction(-149462626495912223, 4064256000000000)
    assert at1_a == Fraction(4101428810814543, 286720000000000)
    assert at2_a == Fraction(39422348063141, 2520000000000)
    assert to_mpf(alp_iv.b) < mp.mpf(580238) / 100000

    return {
        "status": "PASS",
        "lambda3_quartic_ub_interval": [mp.nstr(to_mpf(lam_iv.a), 16), mp.nstr(to_mpf(lam_iv.b), 16)],
        "alpha3_quartic_ub_interval": [mp.nstr(to_mpf(alp_iv.a), 16), mp.nstr(to_mpf(alp_iv.b), 16)],
        "lambda3_ub_cert": "573018/100000",
        "alpha3_ub_cert": "580238/100000",
        "gap_closed_pct": mp.nstr(100 * (1 - (mp.mpf(573018) / 100000 - mp.mpf(571) / 100) / (mp.mpf(573892) / 100000 - mp.mpf(11) / 2)), 6),
    }


# ============================================================================
# C04: High-d Non-Asymptotic Symmetrized vMF Bounds & Pure-mpmath.iv c_Ji > 1.3608
# ============================================================================
def _erfc_iv(x_iv):
    """Strictly outward-rounded mpmath.iv bracket for erfc(x) on x in [0, sqrt(5)]
    using the exact alternating Maclaurin series erf(x) = (2/sqrt(pi)) sum (-1)^k x^{2k+1}/(k!(2k+1)).
    For x <= sqrt(5), terms strictly decrease in magnitude for k >= 5; stopping at even N=58
    (positive last term) and odd N=59 (negative last term) gives an exact rigorous bracket!"""
    x2 = x_iv * x_iv
    term = x_iv
    s_cur = term
    for k in range(1, 59):
        term = -term * x2 / mp.iv.mpf(k)
        s_cur = s_cur + term / mp.iv.mpf(2 * k + 1)
    # After k = 58 (even, positive term), s_even is a strict UPPER bound on sum;
    # adding k = 59 (odd, negative term) gives s_odd, a strict LOWER bound on sum!
    s_even = s_cur
    term59 = -term * x2 / mp.iv.mpf(59)
    s_odd = s_even + term59 / mp.iv.mpf(119)
    # Verify alternating decay at k = 58 -> 59: |term59/119| < |term58/117| (guaranteed for x^2 <= 5 < 59!)
    assert to_mpf(x2.b) < mp.mpf(50)
    erf_lo = (mp.iv.mpf(2) / mp.iv.sqrt(mp.iv.pi)) * s_odd
    erf_hi = (mp.iv.mpf(2) / mp.iv.sqrt(mp.iv.pi)) * s_even
    erf_iv = mp.iv.mpf([to_mpf(erf_lo.a), to_mpf(erf_hi.b)])
    return mp.iv.mpf(1) - erf_iv


def _mills_iv(t_iv):
    """Strictly outward-rounded mpmath.iv enclosure of sqrt(pi*t/2)*exp(t/2)*erfc(sqrt(t/2))."""
    x_iv = mp.iv.sqrt(t_iv / 2)
    return mp.iv.sqrt(mp.iv.pi) * x_iv * mp.iv.exp(t_iv / 2) * _erfc_iv(x_iv)


def verify_c04_high_dim_bounds():
    # 1. Tail tau >= 10 via exact alternating Mills asymptotic upper bound:
    #    sqrt(pi)*x*exp(x^2)*erfc(x) < 1 - 1/(2x^2) + 3/(4x^4) => Phi_Ji(tau) > 2*(1 - 2/tau - 3/tau^2) >= 154/100!
    assert Fraction(2) * (Fraction(1) - Fraction(2, 10) - Fraction(3, 100)) == Fraction(154, 100) > Fraction(13608, 10000)

    # 2. [0, 1/100] via strict mpmath.iv monotonicity of mills(tau)
    m_small = _mills_iv(mp.iv.mpf(1) / 100)
    assert to_mpf((2 * (1 - (mp.iv.mpf(101) / 100) * m_small)).a) > mp.mpf(13608) / 10000

    # 3. Adaptive bisection on [1/100, 10] strictly inside mpmath.iv!
    #    On [tl, tr], (1+tau) >= (1+tl) and mills(tau) <= mills(tr) (both strictly increasing!).
    stack = [(Fraction(1, 100), Fraction(10, 1), 0)]
    min_cji_lb = mp.mpf(10)
    target_cji = mp.mpf(13608) / 10000
    while stack:
        tl, tr, dp = stack.pop()
        m_tr = _mills_iv(iv_frac(tr))
        lb_iv = mp.iv.mpf(2) * (mp.iv.mpf(1) + iv_frac(tl)) * (mp.iv.mpf(1) - m_tr)
        lb = to_mpf(lb_iv.a)
        if lb >= target_cji:
            if lb < min_cji_lb:
                min_cji_lb = lb
        else:
            assert dp < 26, f"c_Ji failed at [{tl},{tr}]"
            tm = (tl + tr) / 2
            stack.append((tl, tm, dp + 1))
            stack.append((tm, tr, dp + 1))

    tau_star = Fraction(60486884, 100000000)
    cji_star_iv = mp.iv.mpf(2) * (mp.iv.mpf(1) + iv_frac(tau_star)) * (mp.iv.mpf(1) - _mills_iv(iv_frac(tau_star)))
    assert min_cji_lb > mp.mpf(13608) / 10000
    assert to_mpf(cji_star_iv.b) < mp.mpf(136084) / 100000

    # 4. Non-asymptotic elementary continued-fraction bounds for cosh(kappa z)
    high_d_results = []
    for d in (20, 100, 500, 2000):
        d_iv = mp.iv.mpf(d)
        k_lam = mp.iv.sqrt(d_iv * (2 * mp.iv.log(d_iv) + mp.iv.log(mp.iv.log(d_iv))))
        A_lo = k_lam / (d_iv + (k_lam ** 2) / (d_iv + 2))
        logZ_lo = ((d_iv + 2) / 2) * mp.iv.log(1 + (k_lam ** 2) / (d_iv * (d_iv + 2)))
        Z_lo = mp.iv.exp(logZ_lo)
        S1_hi = mp.iv.sqrt(mp.iv.pi * (d_iv - 1) / 2) / k_lam
        S3_hi = mp.iv.sqrt(mp.iv.pi * (d_iv - 1) / 8) / k_lam
        num_lam = k_lam * (d_iv - 1) * (1 - A_lo / k_lam) + (k_lam ** 3) * S3_hi / Z_lo
        den_lam = (d_iv - 1) * A_lo - k_lam * S1_hi / Z_lo
        assert to_mpf(den_lam.a) > 0
        lam_ub = to_mpf((num_lam / den_lam).b)

        k_alp = ((4 * mp.iv.log(mp.iv.mpf(2))) ** (mp.iv.mpf(1) / 4)) * (d_iv ** (mp.iv.mpf(3) / 4))
        M_iv = d_iv + 2 + (k_alp ** 2) / (d_iv + 4)
        A_lo_a = k_alp / (d_iv + (k_alp ** 2) / (d_iv + 2))
        logZ_hi = (M_iv / 2) * mp.iv.log(1 + (k_alp ** 2) / (d_iv * M_iv))
        ent_lo = k_alp * A_lo_a - logZ_hi - mp.iv.log(mp.iv.mpf(2))
        assert to_mpf(ent_lo.a) > 0
        alp_ub = to_mpf((((d_iv - 1) / 2) * (1 + (logZ_hi + mp.iv.log(mp.iv.mpf(2))) / ent_lo)).b)

        high_d_results.append({
            "d": d,
            "lambda_d_elementary_ub": mp.nstr(lam_ub, 10),
            "lambda_d_excess_over_d_plus_2logd_loglogd": mp.nstr(lam_ub - (d + 2 * mp.log(d) + mp.log(mp.log(d))), 6),
            "alpha_d_elementary_ub": mp.nstr(alp_ub, 10),
            "alpha_d_excess_over_d_plus_2sqrtlog2_sqrtd": mp.nstr(alp_ub - (d + 2 * mp.sqrt(mp.log(2)) * mp.sqrt(d)), 6),
        })

    assert mp.mpf(high_d_results[-1]["lambda_d_elementary_ub"]) < mp.mpf(2025)
    assert mp.mpf(high_d_results[-1]["alpha_d_elementary_ub"]) < mp.mpf(2080)

    return {
        "status": "PASS",
        "c_Ji_verified_lb_iv": mp.nstr(min_cji_lb, 12),
        "c_Ji_point_interval_iv": [mp.nstr(to_mpf(cji_star_iv.a), 12), mp.nstr(to_mpf(cji_star_iv.b), 12)],
        "high_d_nonasymptotic_bounds": high_d_results,
    }


# ============================================================================
# C05: Exact Rational Identities + Strict Self-AST Audit (0, 0, 0)
# ============================================================================
def verify_c05_identities_and_ast():
    s_acc = Fraction(0)
    for m in range(2, 51):
        lam_m = 2 * m * (2 * m + 1)
        s_acc += Fraction(4 * m + 1, lam_m * (lam_m - 6))
        expected = Fraction(1, 20) - Fraction(1, 4 * m * (2 * m + 3))
        assert s_acc == expected, f"Telescoping mismatch at m={m}"
        assert s_acc < Fraction(1, 20)

    for d in range(3, 21):
        w1 = Fraction(4 * d - 5, d * d - 1)
        w2 = Fraction(d - 2, d + 1)
        assert w1 + w2 * Fraction(d - 2, d - 1) == Fraction(1, 1)
        ji_c = Fraction(d + 3) - Fraction(1, d - 1)
        assert w1 * 2 * d + Fraction((d - 2) ** 2, d + 1) == ji_c
        assert (4 * d - 5) * (2 * d) + (d - 2) * (d - 2) * (d - 1) == (d * d - 1) * (d + 3) - (d + 1)

    assert Fraction(571, 100) * Fraction(4) > Fraction(22, 1)
    assert Fraction(571, 100) > Fraction(50, 9)

    this_file = os.path.abspath(__file__)
    with open(this_file, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read(), filename=this_file)

    float_literals = 0
    float_calls = 0
    forbidden_imports = 0
    forbidden_mods = {"numpy", "scipy", "math", "cmath", "torch", "jax", "sympy"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_literals += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_mods:
                    forbidden_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden_mods:
                forbidden_imports += 1

    ast_tuple = (float_literals, float_calls, forbidden_imports)
    assert ast_tuple == (0, 0, 0), f"Zero-float AST audit FAILED: {ast_tuple}"

    return {
        "status": "PASS",
        "sobolev_telescoping_checked_up_to_m": 50,
        "defect_identity_dims_checked": "3..20",
        "ast_audit": list(ast_tuple),
        "self_sha256": sha256_file(this_file),
    }


def main():
    results = {}
    print("[C01] Deriving & verifying ALL 104 exact S^2 rational polynomials from first principles ...", flush=True)
    results["C01_exact_polynomials"] = verify_c01_exact_polynomials()
    print(f"  -> PASS ({results['C01_exact_polynomials']['first_principles_entries_verified']}/104 entries exact)", flush=True)

    print("[C02] Verifying 1,448-box exact dyadic cover + interval Lambda_3 >= 571/100 ...", flush=True)
    results["C02_lambda3_lower_bound"] = verify_c02_lambda3_lower_bound()
    print(f"  -> PASS (Lambda_3 >= 571/100, min verified = {results['C02_lambda3_lower_bound']['verified_min_box_lambda3']})", flush=True)

    print("[C03] Verifying exact elementary quartic upper bounds for Lambda_3 and alpha_3 ...", flush=True)
    results["C03_quartic_upper_bounds"] = verify_c03_quartic_upper_bounds()
    print(f"  -> PASS (Lambda_3 <= {results['C03_quartic_upper_bounds']['lambda3_quartic_ub_interval'][1]}, alpha_3 <= {results['C03_quartic_upper_bounds']['alpha3_quartic_ub_interval'][1]})", flush=True)

    print("[C04] Verifying high-d non-asymptotic Bessel/vMF bounds & pure-mpmath.iv c_Ji > 1.3608 ...", flush=True)
    results["C04_high_dim_bounds"] = verify_c04_high_dim_bounds()
    print(f"  -> PASS (c_Ji >= {results['C04_high_dim_bounds']['c_Ji_verified_lb_iv']})", flush=True)

    print("[C05] Verifying exact rational identities + strict zero-float AST audit ...", flush=True)
    results["C05_identities_and_ast"] = verify_c05_identities_and_ast()
    print(f"  -> PASS (AST_AUDIT = {tuple(results['C05_identities_and_ast']['ast_audit'])})", flush=True)

    manifest_path = os.path.join(CERTS_DIR, "CERT_MANIFEST.json")
    manifest = {
        "schema": "airr-zero-float-cert-manifest-v1",
        "overall_status": "ALL_PASS",
        "checks": results,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nALL 5 CERTIFICATES (C01-C05) PASSED! Manifest written to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
