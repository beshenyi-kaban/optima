"""
    Optima

A production-grade numerical optimisation library for Julia 1.9+.

Provides gradient-based solvers for smooth unconstrained (and simple
box-constrained) optimisation problems:

- `gradient_descent`  — steepest descent with Armijo backtracking
- `heavy_ball`        — Polyak heavy-ball (fixed step, momentum)
- `nesterov_gd`       — Nesterov accelerated gradient
- `adam`              — Adam (adaptive moment estimation)
- `lbfgs`             — L-BFGS with strong Wolfe line search
- `trust_region`      — trust-region with dogleg subproblem solver

Line searches:
- `backtracking_armijo` — simple sufficient-decrease backtracking
- `wolfe_linesearch`    — bracket-and-zoom for strong Wolfe conditions

Utilities:
- `finite_diff_gradient` / `finite_diff_hessian` — gradient checking
- `check_gradient`       — verify analytic gradients
- `rosenbrock` / `rosenbrock_gradient` — standard test problem
- `quadratic_bowl`       — parametric quadratic test problem

# Quick start
```julia
using Optima

f = x -> sum(x.^2)
g = x -> 2 .* x
x0 = [3.0, -2.0, 1.5]

result = lbfgs(f, g, x0)
println(result)           # OptimizationResult(converged, f=0.000000e+00, ‖∇f‖=..., iters=...)
println(result.minimizer) # ≈ [0, 0, 0]
```
"""
module Optima

using LinearAlgebra
using Printf

# ── Public types ──────────────────────────────────────────────────────────────
include("types.jl")
export OptimizationResult, LineSearchResult
export OptimizerOptions, LBFGSOptions, TrustRegionOptions

# ── Utilities ─────────────────────────────────────────────────────────────────
include("utils.jl")
export finite_diff_gradient, finite_diff_hessian
export check_gradient
export rosenbrock, rosenbrock_gradient
export quadratic_bowl, quadratic_bowl_gradient
export project_box!

# ── Line searches ─────────────────────────────────────────────────────────────
include("linesearch.jl")
export backtracking_armijo, wolfe_linesearch

# ── Gradient-based solvers ────────────────────────────────────────────────────
include("gradient_descent.jl")
export gradient_descent, heavy_ball, nesterov_gd, adam

# ── Quasi-Newton ──────────────────────────────────────────────────────────────
include("lbfgs.jl")
export lbfgs

# ── Trust region ──────────────────────────────────────────────────────────────
include("trust_region.jl")
export trust_region, cg_steihaug

end # module Optima
