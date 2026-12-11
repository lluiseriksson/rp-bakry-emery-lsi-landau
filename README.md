# Sharp Bakry–Émery $\Gamma_2$ and Log-Sobolev Constants on $\mathbb{RP}^{d-1}$, Universal Strict Separation $\Lambda_M < \alpha_M$, and Expanded Fisher-Information Monotonicity for the 3D Landau Equation

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)  
**License:** MIT (code, certificates, and Lean 4 formalization)  

## Summary of Certified Results

This repository provides machine-checked Lean 4.36.0 proofs and standalone zero-float rational / outward-rounded interval certificates supporting four interlocking theorems on the optimal Bakry–Émery $\Gamma_2$ constant $\Lambda_d$ and optimal Log-Sobolev constant $\alpha_d = \rho_{\mathrm{LSI}}(\mathbb{RP}^{d-1})$:

1. **Universal Strict Separation ($\Lambda_M < \alpha_M < \lambda_M$):** On every closed connected weighted Riemannian manifold $(M^n, g, e^{-V}\,d\mathrm{vol})$ with $\alpha_M < \lambda_M$, we prove $\Lambda_M < \alpha_M$ strictly via the exact first-variation cancellation at the Rothaus–Vázquez positive LSI minimizer and a Bochner contradiction at its global maximum (resolving Remark 1.7 of Ji 2024: $\Lambda_d < \alpha_d < 2d$ for all $d \ge 3$).
2. **Exact Traceless-Hessian Defect Identity & Certified Pinning of $\Lambda_3, \alpha_3$:**
   $$\frac{571}{100} = 5.71 \le \Lambda_3 \le 5.73018, \qquad \frac{571}{100} \le \Lambda_3 < \alpha_3 \le 5.80238 < 6,$$
   closing **91.6%** of the previous gap $[5.5, 5.73892]$ of Ji (2024) (`11.8×` reduction), improving Rothaus (1986) $\alpha_3 \ge \frac{50}{9} \approx 5.5556$, and expanding the Guillen–Silvestre (2025) Fisher-information monotonicity threshold for the 3D Landau equation to:
   $$\sup_{r > 0} \frac{r|\alpha'(r)|}{\alpha(r)} \le 2\sqrt{\Lambda_3}, \qquad 2\sqrt{\Lambda_3} \ge \frac{\sqrt{571}}{5} = 4.77912\ldots > \sqrt{22} \approx 4.6904.$$
3. **Explicit High-Dimensional Upper Bounds & Suboptimality of Ji's Ansatz:** Using the symmetrized von Mises–Fisher family $f_\kappa(\sigma) = \cosh(\kappa \sigma_1)$ and alternating Gauss continued-fraction bounds on $I_{\nu+1}/I_\nu$, we obtain explicit non-asymptotic upper bounds yielding
   $$\Lambda_d \le d + 2\log d + \log\log d + O(1), \qquad \alpha_d \le d + 2\sqrt{\log 2}\,\sqrt{d} + O(1),$$
   (matching lower bounds beyond $d+3-\frac{1}{d-1}$ remain open), whereas Ji's $(z^2+t)^2$ ansatz satisfies $\lim_{d\to\infty}\frac{1}{d}\inf_{t>0}\frac{\mathcal{G}}{I} = c_{\mathrm{Ji}} = 1.36083\ldots > 1$.
4. **Universal Strict Improvement in Every Dimension $d \ge 3$:** Purely analytic compactness + defect-identity proof that $\Lambda_d > d + 3 - \frac{1}{d-1}$ strictly for every $d \ge 3$.

## Repository Layout

- `lean/RPBakryEmery.lean` — Pure-`Init` Lean 4.36.0 formalization (**44 public audited constructive theorems**, constructive multivariate polynomial reflection engine, constructive Machin/Gregory/Mercator bounds for both $\Lambda_3$ and $\alpha_3$, **0 external dependencies**, **0 `sorryAx`**, **0 `Classical.choice`**, **0 `Lean.ofReduceBool`**).
- `lean/AuditAxioms.lean` — Automated `#print axioms` audit script across all 44 public theorems.
- `certs/exact_d3_polynomials.json` — Exact rational $\mathbb{Q}[s, g_0]$ coefficients (all 104 entries derived and verified from first principles in `C01`) for the 4-tensor traceless barrier $\{H, QH, (\nabla Q \otimes \nabla Q)_0, Q^2 H\}$ on $S^2$.
- `certs/lambda3_box_certificate.json` — Exact 1,448-box dyadic partition of $[0, 1]^2$ (exact `Fraction` area $= 1/1$, verified strip-by-strip with zero gaps and zero overlaps, plus 40-digit outward-rounded `mpmath.iv` interval certification) certifying $\Lambda_3 \ge 571/100$.
- `certs/CERT_MANIFEST.json` — SHA-256 manifest emitted by `scripts/verify_zero_float.py`.
- `scripts/verify_zero_float.py` — Standalone exact-rational + outward-rounded `mpmath.iv` certificate verifier (`C01`–`C05`, self-AST audit `(0, 0, 0)` IEEE-754 float literals/casts/imports).
- `tests/test_certificates.py` — Independent `pytest` suite (Gauss–Legendre cross-checks, triaxial $S^2$ quadrature, Theorem 1 downward-bump construction, high-$d$ check, Lean build + axiom audit).

## Reproducing All Checks

```bash
# 1. Pure-Init Lean 4.36.0 build & strict zero-Classical.choice axiom audit
cd lean
lean -DwarningAsError=true -o RPBakryEmery.olean RPBakryEmery.lean
LEAN_PATH=. lean -DwarningAsError=true AuditAxioms.lean
cd ..

# 2. Standalone zero-float verifier (C01-C05, AST_AUDIT = (0, 0, 0))
python scripts/verify_zero_float.py

# 3. Full independent pytest suite
pytest -v -W error
```
