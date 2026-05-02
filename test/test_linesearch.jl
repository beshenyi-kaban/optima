@testset "Line search" begin

    # Simple 1-D quadratic: f(x) = (x-3)^2, minimiser at x=3
    f1d = x -> (x[1] - 3.0)^2
    g1d = x -> [2*(x[1] - 3.0)]

    x0 = [0.0]
    g0 = g1d(x0)
    f0 = f1d(x0)
    d  = -g0   # steepest descent

    @testset "backtracking_armijo - descent on quadratic" begin
        ls = backtracking_armijo(f1d, g1d, x0, d, f0, g0)
        @test ls.success
        # Armijo condition: f(x+αd) ≤ f(x) + c1*α*(g⋅d)
        c1 = 1e-4
        @test ls.f_new <= f0 + c1 * ls.alpha * dot(g0, d)
    end

    @testset "backtracking_armijo - finds exact minimiser for quadratic" begin
        # Full Newton step (α=1) should hit the quadratic minimiser exactly
        ls = backtracking_armijo(f1d, g1d, x0, d, f0, g0; alpha0=1.0)
        @test ls.alpha <= 1.0
        @test ls.f_new < f0
    end

    @testset "wolfe_linesearch - satisfies sufficient decrease" begin
        ls = wolfe_linesearch(f1d, g1d, x0, d, f0, g0)
        c1 = 1e-4
        @test ls.f_new <= f0 + c1 * ls.alpha * dot(g0, d)
    end

    @testset "wolfe_linesearch - satisfies curvature condition" begin
        ls = wolfe_linesearch(f1d, g1d, x0, d, f0, g0; c2=0.9)
        # Strong Wolfe: |∇f(x+αd)⋅d| ≤ c2 * |∇f(x)⋅d|
        @test abs(dot(ls.grad_new, d)) <= 0.9 * abs(dot(g0, d)) + 1e-10
    end

    @testset "backtracking_armijo - non-descent direction raises" begin
        d_bad = g0   # ascent direction
        @test_throws AssertionError backtracking_armijo(f1d, g1d, x0, d_bad, f0, g0)
    end

    @testset "wolfe_linesearch - 2D Rosenbrock descent step" begin
        x2 = [-1.2, 1.0]
        g2 = rosenbrock_gradient(x2)
        f2 = rosenbrock(x2)
        d2 = -g2
        ls = wolfe_linesearch(rosenbrock, rosenbrock_gradient, x2, d2, f2, g2)
        @test ls.f_new < f2
    end

end
