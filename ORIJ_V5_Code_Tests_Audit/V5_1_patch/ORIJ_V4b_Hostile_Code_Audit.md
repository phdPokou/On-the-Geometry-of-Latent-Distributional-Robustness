# Hostile code audit — V4b versus revised ORIJ Sections 2–4

## Decision
**Do not reuse V4b unchanged as the claimed Section 4 implementation.** Preserve it as archived historical experimental evidence. Use V5 as an independently auditable, finite-scenario mathematical baseline. Neither V4b nor V5 is the complete VEP-based manuscript implementation without additional verification.

| Severity | Concrete observation in V4b source | Reviewer implication | Corrective action in V5 |
|---|---|---|---|
| Critical | Lines 23–26 explicitly describe the latent law as a "VEP-style" learned lognormal mixture rather than the full VEP. Implementation at roughly lines 438–499 fits radial proxies by PyTorch likelihood. | Claiming the VEP of Bånkestad et al. is implemented would be unsubstantiated. | Labels the default as `lognormal_radial_proxy_NOT_VEP`, provides a separate, labelled external-scale CSV input. |
| Critical | `solve_portfolio` has four active definitions at approximately lines 562, 1084, 1966 and 2616; later definitions override earlier ones. Many experiments are similarly redefined. | Hard to reconstruct precisely which optimizer produced an output. | One scalar solver, one convex portfolio solver, separately named baseline LP; no function shadowing. |
| Critical | Lines 315–318 implement empirical CVaR as a mean of losses above the empirical quantile. | This is not generally the fractional-tail Rockafellar–Uryasev empirical CVaR, especially with discrete mass at the quantile. | Exact fractional empirical tail formula and independent LP tests. |
| Critical | `softplus` parametrization of the positive multiplier and optimization of `(x,alpha,eta)` does not handle the nominal limit and finite-support boundary exactly. | The current Section 3 distinguishes dual value from existence of an interior optimum. | Separate direct nominal and saturation formulas, positive dual for intermediate radii, feasible KL-primal lower bound. |
| Critical | A projected-gradient residual is labelled "certification" in some code comments; no matching global objective bracket. | A small residual by itself is not a proof of small global suboptimality. | KL primal/dual bound and supporting-hyperplane global bound on the portfolio optimum. |
| High | Conditional excess-loss function clamps zero scales with `EPS`; derivative behavior at zero is implicitly regularized. | The stated model permits `xi=0`, requiring the exact conditional point mass formula. | Exact `g(a,0)=(-a)+` with explicit derivative convention. |
| High | The Monte Carlo log-sum-exp operates on sampled latent scales while text previously treated the nominal fitted-law ambiguity set as unchanged. | The empirical discrete reference defines a distinct KL-ball. | All optimization outputs explicitly identify and store the frozen discrete reference and adversarial weights. |
| High | Line 327 computes wealth with `cumprod(1+r)`. | If `r` is a score built from asset log returns, this is not automatically an economically exact wealth construction. | New engine reports only clearly labelled linear return-score statistics. |
| High | Original experimental output has six benchmark labels, including observable KL and Wasserstein. | The paper's historical benchmark figures cannot be relabelled as results from the new scalar-conic pipeline. | V5 does not silently claim those methods; they need independent compatible implementations. |
| Moderate | The old notebook `Part TH.ipynb` embeds Windows absolute CSV paths. | Figure reproduction is machine-specific and does not establish data provenance. | Relative result paths and `--rebuild` from saved CSVs, plus hashed manifest. |
| Moderate | Old SAA experiment presents a reference-size curve and overlays a square-root rate. | Such a curve is not by itself a theorem for optimized robust values, particularly under changing discrete KL references. | V5 labels it frozen-discrete-reference sensitivity, without a theoretical rate claim. |

## Remaining publication blockers (NOT resolved by V5)

1. **Authentic VEP alignment.** Either supply validated latent draws from the actual fitted VEP for each DGP/seed/window, with structural parameters and normalization aligned, or revise all statistical claims to describe the proxy estimator actually used. The continuous lognormal-mixture proxy does not satisfy the positive exponential moment of `sqrt(xi)` in general; only the finite scenario law satisfies it automatically.
2. **Historical comparisons.** The old observable-space KL-DRO, Wasserstein-DRO and joint mean-scale baselines have not been rebuilt in V5. Their comparison table and related figures cannot be carried over without auditing definitions and common budgets.
3. **Full synthetic run.** Only the V5 smoke profile has been run in this audit. The 30-seed results, paired uncertainty and complete figure interpretations remain pending.
4. **Real-data Section 6.** The synthetic-only engine does not validate chronological rolling windows, actual portfolio wealth, or Sharpe comparisons.
5. **Numerical certification.** All floating-point certificates remain tolerance-dependent. Preserve diagnostics and report any non-certified instance instead of treating them as solved.
6. **Scope of contributions.** Under fixed scalar elliptical mixing, robust CVaR remains `-mu'x + kappa sqrt(x'Sigma x)`; no richer portfolio geometry is generated by changing the radial law alone.

## Reviewer-facing summary
The revised theory implies a simpler numerical problem, not an endorsement of the former joint stochastic optimizer. V5 makes the exact *finite-reference* optimization auditable and exports the raw data necessary to regenerate the new diagnostics, while keeping claims about VEP learning, observable-space benchmarks, and continuum approximation outside its demonstrated scope.
