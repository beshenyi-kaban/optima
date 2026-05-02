"""
Gradient descent variants: vanilla GD, momentum (Polyak/Nesterov), AdaGrad, Adam.
"""

"""
    gradient_descent(f, g, x0; options) -> OptimizationResult

Vanilla steepest-descent with backtracking Armijo line search.

Each iteration performs:
    x_{k+1} = x_k - α_k ∇f(x_k)

where α_k is chosen by Armijo backtracking.
"""
function gradient_descent(
    f, g,
    x0::AbstractVector{T};
    options::OptimizerOptions = OptimizerOptions(),
) where T<:AbstractFloat

    x     = copy(x0)
    f_old = f(x)
    grad  = g(x)
    iters = 0

    for k in 1:options.max_iter
        iters = k
        gnorm = norm(grad)

        if options.verbose
            @printf("  GD iter %4d: f=%.6e  ‖g‖=%.2e\n", k, f_old, gnorm)
        end

        # Convergence: gradient norm below tolerance
        if gnorm^2 < options.gtol
            return OptimizationResult{T}(x, f_old, iters, true, gnorm,
                                         "gradient norm below tolerance")
        end

        d  = -grad
        ls = backtracking_armijo(f, g, x, d, f_old, grad)

        if !ls.success && ls.alpha < T(1e-14)
            return OptimizationResult{T}(x, f_old, iters, false, gnorm,
                                         "line search failed: step too small")
        end

        x_new  = x + ls.alpha .* d
        f_new  = ls.f_new
        g_new  = ls.grad_new

        # Function-value convergence
        if abs(f_new - f_old) < options.ftol * (one(T) + abs(f_old))
            return OptimizationResult{T}(x_new, f_new, iters, true, norm(g_new),
                                         "function value change below tolerance")
        end

        x     = x_new
        f_old = f_new
        grad  = g_new
    end

    return OptimizationResult{T}(x, f_old, iters, false, norm(grad),
                                 "maximum iterations reached")
end

"""
    heavy_ball(f, g, x0; beta, options) -> OptimizationResult

Polyak's heavy-ball method. Adds momentum to gradient descent:

    x_{k+1} = x_k - α ∇f(x_k) + β (x_k - x_{k-1})

Momentum parameter `beta ∈ [0, 1)` (default 0.9).
Fixed step size `alpha` (default 1e-3); no line search.
"""
function heavy_ball(
    f, g,
    x0::AbstractVector{T};
    beta::T   = T(0.9),
    alpha::T  = T(1e-3),
    options::OptimizerOptions = OptimizerOptions(),
) where T<:AbstractFloat

    x      = copy(x0)
    x_prev = copy(x0)
    f_cur  = f(x)
    iters  = 0

    for k in 1:options.max_iter
        iters = k
        grad  = g(x)
        gnorm = norm(grad)

        if options.verbose
            @printf("  HB  iter %4d: f=%.6e  ‖g‖=%.2e\n", k, f_cur, gnorm)
        end

        if gnorm^2 < options.gtol
            return OptimizationResult{T}(x, f_cur, iters, true, gnorm,
                                         "gradient norm below tolerance")
        end

        # Polyak momentum update
        momentum_term = beta .* (x .- x_prev)
        x_prev = x                                  # save current before overwrite
        x      = x .- alpha .* grad .+ momentum_term

        f_cur = f(x)
    end

    grad = g(x)
    return OptimizationResult{T}(x, f_cur, iters, false, norm(grad),
                                 "maximum iterations reached")
end

"""
    nesterov_gd(f, g, x0; beta, alpha, options) -> OptimizationResult

Nesterov accelerated gradient descent.

Performs the lookahead step:
    y_k    = x_k + β (x_k - x_{k-1})
    x_{k+1} = y_k - α ∇f(y_k)

`beta ∈ [0, 1)` controls acceleration (default `(sqrt(5)-1)/2 ≈ 0.618`).
Fixed step size `alpha`; no line search.
"""
function nesterov_gd(
    f, g,
    x0::AbstractVector{T};
    beta::T  = T((sqrt(5.0)-1)/2),
    alpha::T = T(1e-3),
    options::OptimizerOptions = OptimizerOptions(),
) where T<:AbstractFloat

    x      = copy(x0)
    x_prev = copy(x0)
    f_cur  = f(x)
    iters  = 0

    for k in 1:options.max_iter
        iters = k
        grad  = g(x)
        gnorm = norm(grad)

        if options.verbose
            @printf("  NAG iter %4d: f=%.6e  ‖g‖=%.2e\n", k, f_cur, gnorm)
        end

        if gnorm^2 < options.gtol
            return OptimizationResult{T}(x, f_cur, iters, true, gnorm,
                                         "gradient norm below tolerance")
        end

        # Lookahead point
        y = x .+ beta .* (x_prev .- x)   # extrapolation toward previous iterate

        grad_y = g(y)
        x_prev = x
        x      = y .- alpha .* grad_y
        f_cur  = f(x)
    end

    grad = g(x)
    return OptimizationResult{T}(x, f_cur, iters, false, norm(grad),
                                 "maximum iterations reached")
end

"""
    adam(f, g, x0; lr, beta1, beta2, epsilon, options) -> OptimizationResult

Adam optimizer (Kingma & Ba, 2014).

Update rule:
    m_k = β₁ m_{k-1} + (1 - β₁) ∇f(x_k)          (first moment)
    v_k = β₂ v_{k-1} + (1 - β₂) ∇f(x_k)²          (second moment)
    m̂_k = m_k / (1 - β₁ᵏ)                           (bias correction)
    v̂_k = v_k / (1 - β₂ᵏ)
    x_{k+1} = x_k - lr * m̂_k / (√v̂_k + ε)

Default hyper-parameters: `lr=1e-3`, `beta1=0.9`, `beta2=0.999`, `epsilon=1e-8`.
"""
function adam(
    f, g,
    x0::AbstractVector{T};
    lr::T      = T(1e-3),
    beta1::T   = T(0.9),
    beta2::T   = T(0.999),
    epsilon::T = T(1e-8),
    options::OptimizerOptions = OptimizerOptions(),
) where T<:AbstractFloat

    x      = copy(x0)
    m      = zeros(T, length(x))   # first moment
    v      = zeros(T, length(x))   # second moment
    f_cur  = f(x)
    iters  = 0

    for k in 1:options.max_iter
        iters  = k
        grad   = g(x)
        gnorm  = norm(grad)

        if options.verbose
            @printf("  Adam iter %4d: f=%.6e  ‖g‖=%.2e\n", k, f_cur, gnorm)
        end

        if gnorm < options.gtol
            return OptimizationResult{T}(x, f_cur, iters, true, gnorm,
                                         "gradient norm below tolerance")
        end

        # Moment updates
        m .= beta1 .* m .+ (one(T) - beta1) .* grad
        v .= beta2 .* v .+ (one(T) - beta2) .* grad .^ 2

        # Bias correction
        beta1_k = beta1^k
        beta2_k = beta2^k
        m_hat = m ./ (one(T) - beta1_k)
        v_hat = v ./ (one(T) - beta2_k)

        x    .-= lr .* m_hat ./ (sqrt.(v_hat) .+ epsilon)
        f_cur  = f(x)
    end

    grad = g(x)
    return OptimizationResult{T}(x, f_cur, iters, false, norm(grad),
                                 "maximum iterations reached")
end
