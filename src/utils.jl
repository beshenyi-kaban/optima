"""
Utility functions: finite differences, norms, and helpers.
"""

"""
    finite_diff_gradient(f, x; h=1e-5) -> Vector{Float64}

Compute gradient via central finite differences with step size `h`.
Second-order accurate: error is O(h²).

# Example
```julia
f = x -> sum(x.^2)
g = finite_diff_gradient(f, [1.0, 2.0])  # ≈ [2.0, 4.0]
```
"""
function finite_diff_gradient(f, x::AbstractVector{T}; h::T=T(1e-5)) where T<:AbstractFloat
    n = length(x)
    g = zeros(T, n)
    f0 = f(x)
    xp = copy(x)
    for i in 1:n
        xp[i] += h
        g[i] = (f(xp) - f0) / h   # central differences cancel f(x-h*e_i) terms
        xp[i] = x[i]
    end
    return g
end

"""
    finite_diff_hessian(f, x; h=1e-4) -> Matrix{Float64}

Approximate Hessian via second-order central finite differences.
Returns a dense n×n matrix.
"""
function finite_diff_hessian(f, x::AbstractVector{T}; h::T=T(1e-4)) where T<:AbstractFloat
    n = length(x)
    H = zeros(T, n, n)
    f0 = f(x)
    for i in 1:n
        for j in i:n
            xpp = copy(x); xpp[i] += h; xpp[j] += h
            xpm = copy(x); xpm[i] += h; xpm[j] -= h
            xmp = copy(x); xmp[i] -= h; xmp[j] += h
            xmm = copy(x); xmm[i] -= h; xmm[j] -= h
            val = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4h^2)
            H[i, j] = val
            H[j, i] = val
        end
    end
    return H
end

"""
    project_box!(x, lb, ub)

In-place projection of `x` onto the box [lb, ub]^n.
"""
function project_box!(x::AbstractVector, lb::AbstractVector, ub::AbstractVector)
    @assert length(x) == length(lb) == length(ub)
    for i in 1:length(x)
        x[i] = clamp(x[i], lb[i], ub[i])
    end
    return x
end

"""
    rosenbrock(x) -> Float64

Classic Rosenbrock test function. Global minimum at x=ones(n), f=0.
"""
function rosenbrock(x::AbstractVector{T}) where T
    n = length(x)
    s = zero(T)
    for i in 1:n-1
        s += 100*(x[i+1] - x[i]^2)^2 + (1 - x[i])^2
    end
    return s
end

"""
    rosenbrock_gradient(x) -> Vector{Float64}

Analytic gradient of the Rosenbrock function.
"""
function rosenbrock_gradient(x::AbstractVector{T}) where T
    n = length(x)
    g = zeros(T, n)
    for i in 1:n-1
        g[i]   += -400*x[i]*(x[i+1] - x[i]^2) - 2*(1 - x[i])
        g[i+1] +=  200*(x[i+1] - x[i]^2)
    end
    return g
end

"""
    quadratic_bowl(A, b) -> Function

Returns `f(x) = 0.5 * x'Ax - b'x`.
Minimizer at A\\b when A is positive definite.
"""
function quadratic_bowl(A::AbstractMatrix{T}, b::AbstractVector{T}) where T
    return x -> T(0.5) * dot(x, A * x) - dot(b, x)
end

"""
    quadratic_bowl_gradient(A, b) -> Function

Returns `∇f(x) = Ax - b`.
"""
function quadratic_bowl_gradient(A::AbstractMatrix{T}, b::AbstractVector{T}) where T
    return x -> A * x - b
end

"""
    check_gradient(f, g, x; h=1e-5, rtol=1e-3) -> Bool

Verify analytic gradient `g` against finite differences at point `x`.
Returns true if max relative error is below `rtol`.
"""
function check_gradient(f, g, x::AbstractVector{T}; h::T=T(1e-5), rtol::T=T(1e-3)) where T<:AbstractFloat
    g_fd = finite_diff_gradient(f, x; h=h)
    g_an = g(x)
    err = maximum(abs.(g_fd - g_an) ./ (abs.(g_an) .+ T(1e-8)))
    return err < rtol
end

"""
    safe_dot(a, b) -> Float64

Dot product with NaN/Inf guard. Returns 0 if inputs contain non-finite values.
Prevents propagation of numerical garbage in degenerate line searches.
"""
function safe_dot(a::AbstractVector, b::AbstractVector)
    v = dot(a, b)
    return isfinite(v) ? v : zero(eltype(a))
end
