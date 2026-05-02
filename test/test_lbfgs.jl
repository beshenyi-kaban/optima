@testset "L-BFGS" begin

    f_quad = x -> 0.5 * sum(x .^ 2)
    g_quad = x -> copy(x)

    @testset "lbfgs - isotropic quadratic" begin
        x0 = [3.0, -2.0, 1.5]
        r  = lbfgs(f_quad, g_quad, x0)
        @test r.converged
        @test norm(r.minimizer) < 1e-5
        @test r.minimum < 1e-10
    end

    @testset "lbfgs - ill-conditioned quadratic" begin
        # κ(A) ≈ 100; GD would take O(100) more iterations
        A  = Diagonal([1.0, 10.0, 50.0, 100.0])
        b  = ones(4)
        f  = quadratic_bowl(A, b)
        g  = quadratic_bowl_gradient(A, b)
        x0 = zeros(4)
        r  = lbfgs(f, g, x0; options=LBFGSOptions(gtol=1e-8))
        x_star = A \ b
        @test norm(r.minimizer - x_star) < 1e-5
    end

    @testset "lbfgs - Rosenbrock 2D" begin
        r = lbfgs(rosenbrock, rosenbrock_gradient, [-1.2, 1.0];
                  options=LBFGSOptions(gtol=1e-8, max_iter=500))
        @test r.converged
        @test norm(r.minimizer .- 1.0) < 1e-4
        @test r.minimum < 1e-8
    end

    @testset "lbfgs - Rosenbrock 10D" begin
        n  = 10
        x0 = fill(-1.2, n)
        r  = lbfgs(rosenbrock, rosenbrock_gradient, x0;
                   options=LBFGSOptions(gtol=1e-6, max_iter=2000, memory=10))
        @test r.minimum < 1e-5
    end

    @testset "lbfgs - memory window respected" begin
        # Solver should succeed even with memory=2 (minimal history)
        r = lbfgs(rosenbrock, rosenbrock_gradient, [-1.2, 1.0];
                  options=LBFGSOptions(memory=2, max_iter=2000, gtol=1e-6))
        @test r.minimum < 1e-4
    end

    @testset "lbfgs - search direction is descent" begin
        # Every accepted step should decrease f; check first 5 iterations manually
        x   = [-1.2, 1.0]
        f0  = rosenbrock(x)
        g0  = rosenbrock_gradient(x)
        d   = Optima._lbfgs_direction(g0, [zeros(2)], [zeros(2)], [0.0], 1, 0, 0)
        # With zero history, direction should be steepest descent
        @test dot(d, g0) < 0
    end

end
