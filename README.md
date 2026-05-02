# Optima

A production-grade numerical optimisation library for Julia 1.9+.

`Optima` provides gradient-based solvers for smooth unconstrained optimisation,
with a focus on correctness, composability, and numerical robustness.

## Solvers

| Solver | Method | Line Search |
|---|---|---|
| `gradient_descent` | Steepest descent | Armijo backtracking |
| `heavy_ball` | Polyak momentum | Fixed step |
| `nesterov_gd` | Nesterov acceleration | Fixed step |
| `adam` | Adaptive moments | — |
| `lbfgs` | L-BFGS (quasi-Newton) | Strong Wolfe |
| `trust_region` | Trust region + dogleg | — |

## Installation

```julia
] add https://github.com/example/Optima.jl
```

Or from local source:

```julia
] dev /path/to/optima
```

## Quick start

```julia
using Optima

# Define objective and gradient
f  = x -> sum((x .- 1).^2)
g  = x -> 2 .* (x .- 1)
x0 = zeros(10)

# L-BFGS (recommended for smooth problems)
result = lbfgs(f, g, x0)
println(result)           # OptimizationResult(converged, ...)
println(result.minimizer) # ≈ ones(10)

# Gradient descent with custom options
opts   = OptimizerOptions(max_iter=5000, gtol=1e-8, verbose=true)
result = gradient_descent(f, g, x0; options=opts)

# Trust-region with analytic Hessian
H  = x -> 2 * I(10)
result = trust_region(f, g, x0; hess=H)
```

## Gradient checking

```julia
# Verify your gradient before optimising
ok = check_gradient(f, g, x0)
ok || @warn "gradient may be wrong"
```

## Convergence criteria

All solvers stop when **any** of the following hold:

- `‖∇f(x)‖ < gtol` (gradient norm)
- `|Δf| < ftol * (1 + |f|)` (relative function change)
- `‖Δx‖ < xtol * (1 + ‖x‖)` (step size, where applicable)
- `iterations ≥ max_iter`

## Options

```julia
OptimizerOptions(
    max_iter = 1000,
    gtol     = 1e-6,   # gradient norm tolerance
    ftol     = 1e-9,   # function change tolerance
    xtol     = 1e-8,   # step size tolerance
    verbose  = false,
)

LBFGSOptions(
    memory   = 10,     # L-BFGS history window
    # … same fields as OptimizerOptions
)

TrustRegionOptions(
    delta_init = 1.0,   # initial trust-region radius
    delta_max  = 100.0, # maximum radius
    eta        = 0.1,   # acceptance threshold
    # … same convergence fields
)
```

## Test suite

```julia
] test Optima
```

## References

- Nocedal, J. & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer.
- Kingma, D. P. & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*.
- Polyak, B. T. (1964). Some methods of speeding up the convergence of iteration methods.
  *USSR Computational Mathematics and Mathematical Physics*, 4(5), 1–17.
