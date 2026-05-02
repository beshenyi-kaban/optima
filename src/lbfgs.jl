"""
L-BFGS (Limited-memory Broyden-Fletcher-Goldfarb-Shanno) optimizer.

Maintains a sliding window of m curvature pairs (s_i, y_i) to build
an implicit Hessian approximation. Memory usage is O(mn) rather than O(n²).

Reference: Nocedal & Wright, "Numerical Optimization", 2nd ed., Algorithm 7.5.
"""

"""
    lbfgs(f, g, x0; options) -> OptimizationResult

L-BFGS with strong Wolfe line search.

Convergence is declared when ‖∇f(x_k)‖ < gtol.
The Hessian initialisation uses the Barzilai-Borwein scalar H₀ = (sᵀy)/(yᵀy).
"""
function lbfgs(
    f, g,
    x0::AbstractVector{T};
    options::LBFGSOptions = LBFGSOptions(),
) where T<:AbstractFloat

    n  = length(x0)
    m  = options.memory          # history window size

    x    = copy(x0)
    grad = g(x)
    fval = f(x)

    # Circular history buffers (pre-allocated)
    S  = [zeros(T, n) for _ in 1:m]   # s_i = x_{k+1} - x_k
    Y  = [zeros(T, n) for _ in 1:m]   # y_i = g_{k+1} - g_k
    rho = zeros(T, m)                   # ρ_i = 1 / (y_i ⋅ s_i)

    k_total = 0   # total iterations so far
    iters   = 0

    for k in 1:options.max_iter
        iters  = k
        gnorm  = norm(grad)

        if options.verbose
            @printf("  L-BFGS iter %4d: f=%.6e  ‖g‖=%.2e\n", k, fval, gnorm)
        end

        if gnorm < options.gtol
            return OptimizationResult{T}(x, fval, iters, true, gnorm,
                                         "gradient norm below tolerance")
        end

        # Compute search direction via two-loop recursion
        m_eff = min(k_total, m)     # how many valid history entries
        d = _lbfgs_direction(grad, S, Y, rho, m, m_eff, k_total)

        # Safeguard: if direction is not descent, fall back to steepest descent
        if dot(d, grad) >= zero(T)
            d = -grad
        end

        ls = wolfe_linesearch(f, g, x, d, fval, grad)

        if !ls.success
            # Restart with steepest descent on line-search failure
            d  = -grad
            ls = backtracking_armijo(f, g, x, d, fval, grad)
        end

        s = ls.alpha .* d            # step vector
        y = ls.grad_new .- grad      # gradient difference

        sy = dot(s, y)

        # Skip update if curvature condition is not satisfied (sy ≤ 0)
        if sy > T(1e-10) * norm(s) * norm(y)
            idx = mod(k_total, m) + 1   # ring-buffer write index (1-based)
            S[idx]   .= s
            Y[idx]   .= y
            rho[idx]  = one(T) / sy
            k_total  += 1
        end

        x    = x + s
        grad = ls.grad_new
        fval = ls.f_new

        # Step-size convergence guard
        if norm(s) < options.xtol * (one(T) + norm(x))
            return OptimizationResult{T}(x, fval, iters, true, norm(grad),
                                         "step size below tolerance")
        end
    end

    return OptimizationResult{T}(x, fval, iters, false, norm(grad),
                                 "maximum iterations reached")
end

"""
    _lbfgs_direction(grad, S, Y, rho, m, m_eff, k_total) -> Vector

Two-loop recursion (Nocedal & Wright, Algorithm 7.4).

Computes the L-BFGS search direction d = -H_k ∇f(x_k) using the
stored curvature pairs. Indices cycle through the ring buffer so that
the most-recent pair is always used last in the first loop.
"""
function _lbfgs_direction(
    grad::AbstractVector{T},
    S, Y, rho,
    m::Int, m_eff::Int, k_total::Int,
) where T

    q     = copy(grad)
    alpha = zeros(T, m_eff)

    # First loop: most recent to oldest (iterate in reverse storage order)
    for i in 1:m_eff
        # Map loop index to ring-buffer index; newest entry is at k_total % m
        buf_idx = mod(k_total - i, m) + 1
        alpha[i] = rho[buf_idx] * dot(S[buf_idx], q)
        q .-= alpha[i] .* Y[buf_idx]
    end

    # Initial Hessian scaling: H₀ = (s_k ⋅ y_k) / (y_k ⋅ y_k) * I
    latest = mod(k_total - 1, m) + 1
    gamma  = dot(S[latest], Y[latest]) / (dot(Y[latest], Y[latest]) + T(1e-12))
    r      = gamma .* q

    # Second loop: oldest to most recent
    for i in m_eff:-1:1
        buf_idx  = mod(k_total - i, m) + 1
        beta     = rho[buf_idx] * dot(Y[buf_idx], r)
        r      .+= (alpha[i] - beta) .* S[buf_idx]
    end

    return -r
end
