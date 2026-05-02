"""
Core types and result structures for Optima.
"""

"""
    OptimizationResult{T<:AbstractFloat}

Holds the outcome of an optimization run.

Fields:
- `minimizer`: the point achieving (approximate) minimum
- `minimum`: function value at `minimizer`
- `iterations`: number of iterations performed
- `converged`: whether a convergence criterion was satisfied
- `gradient_norm`: ‖∇f(minimizer)‖ at termination
- `message`: human-readable status string
"""
struct OptimizationResult{T<:AbstractFloat}
    minimizer::Vector{T}
    minimum::T
    iterations::Int
    converged::Bool
    gradient_norm::T
    message::String
end

function Base.show(io::IO, r::OptimizationResult)
    status = r.converged ? "converged" : "did not converge"
    @printf(io, "OptimizationResult(%s, f=%.6e, ‖∇f‖=%.2e, iters=%d)",
            status, r.minimum, r.gradient_norm, r.iterations)
end

"""
    LineSearchResult{T<:AbstractFloat}

Outcome of a single line search call.
"""
struct LineSearchResult{T<:AbstractFloat}
    alpha::T          # accepted step length
    f_new::T          # f(x + alpha*d)
    grad_new::Vector{T}
    calls::Int        # number of function evaluations used
    success::Bool
end

"""
    OptimizerOptions

Shared configuration for all solvers.

# Defaults
- `max_iter = 1000`
- `gtol = 1e-6`   — gradient norm tolerance
- `ftol = 1e-9`   — function-value change tolerance
- `xtol = 1e-8`   — step-size tolerance
- `verbose = false`
"""
Base.@kwdef struct OptimizerOptions
    max_iter::Int     = 1000
    gtol::Float64     = 1e-6
    ftol::Float64     = 1e-9
    xtol::Float64     = 1e-8
    verbose::Bool     = false
end

"""
    LBFGSOptions

L-BFGS-specific options, extending `OptimizerOptions`.
"""
Base.@kwdef struct LBFGSOptions
    max_iter::Int     = 1000
    gtol::Float64     = 1e-6
    ftol::Float64     = 1e-9
    xtol::Float64     = 1e-8
    memory::Int       = 10    # number of curvature pairs to store
    verbose::Bool     = false
end

"""
    TrustRegionOptions

Trust-region-specific options.
"""
Base.@kwdef struct TrustRegionOptions
    max_iter::Int     = 500
    gtol::Float64     = 1e-6
    ftol::Float64     = 1e-9
    delta_init::Float64  = 1.0    # initial trust-region radius
    delta_max::Float64   = 100.0  # maximum radius
    eta::Float64         = 0.1    # acceptance threshold (ρ > eta => accept step)
    verbose::Bool        = false
end
