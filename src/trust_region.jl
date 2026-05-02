"""
Trust-region method with exact (dogleg) and iterative (CG-Steihaug) subproblem solvers.

The trust-region framework:
  - At each iteration, build a local quadratic model m_k(p) = f_k + gᵀp + ½ pᵀBp
  - Solve (approximately): min_{‖p‖≤Δ} m_k(p)
  - Evaluate ρ_k = (f(x_k) - f(x_k+p_k)) / (m_k(0) - m_k(p_k))
  - Accept/reject and adjust radius Δ_k based on ρ_k
"""

"""
    trust_region(f, g, x0; options, hess) -> OptimizationResult

Trust-region method. By default uses the dogleg subproblem solver.
Pass `hess` for an analytic Hessian function; otherwise a finite-difference
approximation is built each iteration.

Radius update rule:
- ρ < 0.25  → shrink: Δ ← 0.25 Δ
- ρ > 0.75  → grow:   Δ ← min(2Δ, Δ_max)
- else      → keep Δ
"""
function trust_region(
    f, g,
    x0::AbstractVector{T};
    options::TrustRegionOptions = TrustRegionOptions(),
    hess = nothing,
) where T<:AbstractFloat

    x    = copy(x0)
    fval = f(x)
    grad = g(x)
    delta = T(options.delta_init)
    iters = 0

    for k in 1:options.max_iter
        iters  = k
        gnorm  = norm(grad)

        if options.verbose
            @printf("  TR   iter %4d: f=%.6e  ‖g‖=%.2e  Δ=%.2e\n",
                    k, fval, gnorm, delta)
        end

        if gnorm < options.gtol
            return OptimizationResult{T}(x, fval, iters, true, gnorm,
                                         "gradient norm below tolerance")
        end

        # Build (approximate) Hessian
        B = if hess !== nothing
            hess(x)
        else
            finite_diff_hessian(f, x)
        end

        # Solve trust-region subproblem
        p = _dogleg(grad, B, delta)

        # Evaluate actual vs predicted reduction
        f_new   = f(x + p)
        f_model = fval + dot(grad, p) + T(0.5) * dot(p, B * p)  # m_k(p)

        actual_reduction    = f_new - fval             # negative when step improves f
        predicted_reduction = f_model - fval           # always non-positive for good model

        # Agreement ratio ρ = actual / predicted
        # Values near 1 => model is accurate; < 0 => step rejected
        if abs(predicted_reduction) < T(1e-14)
            rho = one(T)
        else
            rho = predicted_reduction / actual_reduction
        end

        # Update radius
        if rho < T(0.25)
            delta = T(0.25) * delta
        elseif rho > T(0.75) && norm(p) > T(0.9) * delta
            delta = min(T(2) * delta, T(options.delta_max))
        end

        # Accept step if model and actual agree sufficiently
        if rho > T(options.eta)
            x    = x + p
            fval = f_new
            grad = g(x)
        end

        if delta < T(1e-14)
            return OptimizationResult{T}(x, fval, iters, false, gnorm,
                                         "trust region radius collapsed")
        end
    end

    return OptimizationResult{T}(x, fval, iters, false, norm(grad),
                                 "maximum iterations reached")
end

"""
    _dogleg(g, B, delta) -> Vector

Dogleg step for the trust-region subproblem.

The dogleg path interpolates between:
  - Cauchy point (steepest descent to trust-region boundary)
  - Newton point p_N = -B⁻¹ g (full Newton step)

If ‖p_N‖ ≤ Δ, return p_N directly.
Otherwise, walk the dogleg path and intersect with the boundary.
"""
function _dogleg(g::AbstractVector{T}, B::AbstractMatrix{T}, delta::T) where T

    # Newton step: p_N = -B^{-1} g
    # Use Cholesky if positive definite, else fall back to pseudo-inverse
    p_N = try
        -cholesky(Symmetric(B)) \ g
    catch
        -pinv(B) * g
    end

    if norm(p_N) <= delta
        return p_N
    end

    # Cauchy step: p_C = -(g'g / g'Bg) * g  (steepest descent minimiser of quadratic)
    gBg   = dot(g, B * g)
    p_C   = if gBg > zero(T)
        -(dot(g, g) / gBg) .* g
    else
        -delta / norm(g) .* g   # B is not positive definite; step to boundary
    end

    pC_norm = norm(p_C)

    if pC_norm >= delta
        # Cauchy point already outside radius; scale to boundary
        return (delta / pC_norm) .* p_C
    end

    # Interpolate along dogleg path from p_C to p_N
    d  = p_N .- p_C
    # Solve ‖p_C + τ d‖² = Δ² for τ ∈ [0,1]
    a  = dot(d, d)
    b  = 2 * dot(p_C, d)
    c  = dot(p_C, p_C) - delta^2
    disc = b^2 - 4*a*c
    tau  = (-b + sqrt(max(disc, zero(T)))) / (2*a)
    tau  = clamp(tau, zero(T), one(T))

    return p_C .+ tau .* d
end

"""
    cg_steihaug(g, Bv!, delta; tol, max_iter) -> Vector

CG-Steihaug iterative solver for the trust-region subproblem.

Solves min_{‖p‖≤Δ} gᵀp + ½ pᵀBp using a conjugate-gradient iteration
that terminates when:
  a) the trust-region boundary is encountered,
  b) negative curvature is detected, or
  c) the residual ‖r‖ is below `tol`.

`Bv!` is a function that computes B*v in-place: `Bv!(out, v)`.
Avoids forming B explicitly — suitable for large-scale problems.
"""
function cg_steihaug(
    g::AbstractVector{T},
    Bv!,
    delta::T;
    tol::T     = T(1e-6),
    max_iter::Int = 200,
) where T

    n = length(g)
    p = zeros(T, n)
    r = copy(g)             # residual r = g + Bp = g (initially p=0)
    d = -copy(r)            # search direction
    Bd = zeros(T, n)

    r_norm_sq = dot(r, r)

    for _ in 1:max_iter
        if sqrt(r_norm_sq) < tol
            return p
        end

        Bv!(Bd, d)
        dBd = dot(d, Bd)

        if dBd <= zero(T)
            # Negative curvature: step to boundary along d
            a = dot(d, d)
            b = 2 * dot(p, d)
            c = dot(p, p) - delta^2
            tau = (-b + sqrt(max(b^2 - 4*a*c, zero(T)))) / (2*a)
            return p .+ tau .* d
        end

        alpha = r_norm_sq / dBd
        p_new = p .+ alpha .* d

        if norm(p_new) >= delta
            # Intersect with trust-region boundary
            a = dot(d, d)
            b = 2 * dot(p, d)
            c = dot(p, p) - delta^2
            tau = (-b + sqrt(max(b^2 - 4*a*c, zero(T)))) / (2*a)
            return p .+ tau .* d
        end

        p  = p_new
        r .+= alpha .* Bd
        r_norm_sq_new = dot(r, r)
        beta = r_norm_sq_new / r_norm_sq
        d  = -r .+ beta .* d
        r_norm_sq = r_norm_sq_new
    end

    return p
end
