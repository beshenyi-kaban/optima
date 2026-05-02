"""
Line search routines: backtracking Armijo, strong Wolfe conditions.
"""

"""
    backtracking_armijo(f, g, x, d, f0, grad0; alpha0, c1, rho, max_iter)

Backtracking line search satisfying the Armijo (sufficient decrease) condition:

    f(x + α d) ≤ f(x) + c₁ α (∇f(x)⋅d)

Parameters:
- `f`: objective function
- `g`: gradient function
- `x`: current iterate
- `d`: search direction (should be a descent direction, i.e. ∇f(x)⋅d < 0)
- `f0`: precomputed f(x)
- `grad0`: precomputed ∇f(x)
- `alpha0`: initial step length (default 1.0)
- `c1`: sufficient decrease constant ∈ (0,1) (default 1e-4)
- `rho`: contraction factor ∈ (0,1) (default 0.5)
- `max_iter`: maximum number of step halvings (default 50)

Returns a `LineSearchResult`.
"""
function backtracking_armijo(
    f, g,
    x::AbstractVector{T},
    d::AbstractVector{T},
    f0::T,
    grad0::AbstractVector{T};
    alpha0::T   = one(T),
    c1::T       = T(1e-4),
    rho::T      = T(0.5),
    max_iter::Int = 50,
) where T<:AbstractFloat

    slope = dot(grad0, d)   # directional derivative; must be negative for descent
    @assert slope < zero(T) "search direction is not a descent direction (slope=$slope)"

    alpha = alpha0
    calls = 0

    for _ in 1:max_iter
        x_new = x + alpha .* d
        f_new = f(x_new)
        calls += 1

        # Armijo condition: sufficient decrease
        if f_new <= f0 + c1 * alpha * slope
            g_new = g(x_new)
            return LineSearchResult{T}(alpha, f_new, g_new, calls + 1, true)
        end

        alpha *= rho
    end

    # Return best step found even if condition was never satisfied
    x_new = x + alpha .* d
    g_new = g(x_new)
    return LineSearchResult{T}(alpha, f(x_new), g_new, calls + 2, false)
end

"""
    wolfe_linesearch(f, g, x, d, f0, grad0; alpha0, c1, c2, max_iter)

Line search satisfying the strong Wolfe conditions:

  1. Sufficient decrease:  f(x+αd) ≤ f(x) + c₁ α (∇f(x)⋅d)
  2. Curvature (strong):   |∇f(x+αd)⋅d| ≤ c₂ |∇f(x)⋅d|

Uses a bracket-and-zoom strategy. Suitable for quasi-Newton methods
(L-BFGS) where curvature information is required.

Parameters:
- `c1 ∈ (0, 0.5)`: sufficient decrease constant (default 1e-4)
- `c2 ∈ (c1, 1)`: curvature constant (default 0.9 for quasi-Newton)
"""
function wolfe_linesearch(
    f, g,
    x::AbstractVector{T},
    d::AbstractVector{T},
    f0::T,
    grad0::AbstractVector{T};
    alpha0::T    = one(T),
    c1::T        = T(1e-4),
    c2::T        = T(0.9),
    max_iter::Int = 25,
) where T<:AbstractFloat

    slope0 = dot(grad0, d)
    @assert slope0 < zero(T) "search direction is not a descent direction"

    alpha_lo  = zero(T)
    alpha_hi  = alpha0
    f_lo      = f0
    phi_lo    = slope0

    alpha = alpha0
    calls = 0

    for iter in 1:max_iter
        x_new  = x + alpha .* d
        f_new  = f(x_new)
        g_new  = g(x_new)
        calls += 2

        phi_new = dot(g_new, d)

        # Armijo check
        if f_new > f0 + c1 * alpha * slope0 || (iter > 1 && f_new >= f_lo)
            alpha, f_new, g_new, c = _zoom(f, g, x, d, f0, slope0,
                                            alpha_lo, alpha, f_lo, f_new,
                                            phi_lo, phi_new, c1, c2)
            calls += c
            return LineSearchResult{T}(alpha, f_new, g_new, calls, true)
        end

        # Strong Wolfe curvature condition
        # |∇f(x+αd)⋅d| ≤ c₂ * (∇f(x)⋅d)  — note: slope0 < 0 so rhs is negative
        if phi_new <= c2 * slope0
            return LineSearchResult{T}(alpha, f_new, g_new, calls, true)
        end

        if phi_new >= zero(T)
            alpha, f_new, g_new, c = _zoom(f, g, x, d, f0, slope0,
                                            alpha, alpha_lo, f_new, f_lo,
                                            phi_new, phi_lo, c1, c2)
            calls += c
            return LineSearchResult{T}(alpha, f_new, g_new, calls, true)
        end

        alpha_lo = alpha
        f_lo     = f_new
        phi_lo   = phi_new
        alpha    = min(2alpha, alpha0 * T(10))  # expand
    end

    x_new = x + alpha .* d
    return LineSearchResult{T}(alpha, f(x_new), g(x_new), calls + 2, false)
end

# Internal zoom subroutine for the Wolfe line search.
# Narrows the bracket [alpha_lo, alpha_hi] using cubic interpolation.
function _zoom(
    f, g,
    x, d, f0, slope0,
    alpha_lo, alpha_hi, f_lo, f_hi, phi_lo, phi_hi,
    c1, c2,
)
    T = eltype(x)
    calls = 0
    for _ in 1:10
        # Cubic interpolation for trial step
        alpha = _cubic_interpolate(alpha_lo, alpha_hi, f_lo, f_hi, phi_lo, phi_hi)
        alpha = clamp(alpha, alpha_lo + T(1e-10), alpha_hi - T(1e-10))

        x_new = x + alpha .* d
        f_new = f(x_new)
        g_new = g(x_new)
        calls += 2
        phi_new = dot(g_new, d)

        if f_new > f0 + c1 * alpha * slope0 || f_new >= f_lo
            alpha_hi = alpha
            f_hi     = f_new
            phi_hi   = phi_new
        else
            if phi_new <= c2 * slope0
                return alpha, f_new, g_new, calls
            end
            if phi_new * (alpha_hi - alpha_lo) >= zero(T)
                alpha_hi = alpha_lo
                f_hi     = f_lo
                phi_hi   = phi_lo
            end
            alpha_lo = alpha
            f_lo     = f_new
            phi_lo   = phi_new
        end
    end

    x_new = x + alpha_lo .* d
    return alpha_lo, f(x_new), g(x_new), calls + 2
end

# Cubic interpolation of the step length.
# Fits a cubic through (alpha_a, f_a, f'_a) and (alpha_b, f_b, f'_b).
function _cubic_interpolate(alpha_a::T, alpha_b::T, f_a::T, f_b::T, df_a::T, df_b::T) where T
    d1 = df_a + df_b - 3*(f_b - f_a)/(alpha_b - alpha_a)
    disc = d1^2 - df_a * df_b
    disc = max(disc, zero(T))
    d2 = sqrt(disc)
    alpha = alpha_b - (alpha_b - alpha_a) * (df_b + d2 - d1) / (df_b - df_a + 2*d2)
    return alpha
end
