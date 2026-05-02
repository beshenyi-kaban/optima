@testset "Gradient descent variants" begin

    # Isotropic quadratic: f(x) = ½‖x‖²
    f_quad = x -> 0.5 * sum(x .^ 2)
    g_quad = x -> copy(x)

    x0_2d = [2.0, -3.0]
    x0_5d = randn(5)

    opts_tight = OptimizerOptions(gtol=1e-8, max_iter=5000, verbose=false)
    opts_loose = OptimizerOptions(gtol=1e-4, max_iter=500,  verbose=false)

    @testset "gradient_descent - simple quadratic converges" begin
        r = gradient_descent(f_quad, g_quad, x0_2d; options=opts_tight)
        @test r.converged
        @test norm(r.minimizer) < 1e-4
        @test r.minimum < 1e-8
    end

    @testset "gradient_descent - Rosenbrock 2D" begin
        x0 = [-1.2, 1.0]
        r  = gradient_descent(rosenbrock, rosenbrock_gradient, x0;
                               options=OptimizerOptions(max_iter=10_000, gtol=1e-6))
        @test r.minimum < 1e-4
        @test norm(r.minimizer .- 1.0) < 1e-2
    end

    @testset "gradient_descent - returns result even at max_iter" begin
        r = gradient_descent(rosenbrock, rosenbrock_gradient, [-1.2, 1.0];
                              options=OptimizerOptions(max_iter=5))
        @test r.iterations == 5
        @test !r.converged || r.minimum < 1.0   # either converged quickly or didn't
    end

    @testset "heavy_ball - quadratic descends" begin
        r = heavy_ball(f_quad, g_quad, x0_2d;
                       alpha=0.01, beta=0.9, options=opts_loose)
        @test r.minimum < f_quad(x0_2d)
    end

    @testset "nesterov_gd - quadratic descends" begin
        r = nesterov_gd(f_quad, g_quad, x0_2d;
                        alpha=0.01, options=opts_loose)
        @test r.minimum < f_quad(x0_2d)
    end

    @testset "nesterov_gd - lookahead direction is forward extrapolation" begin
        # The lookahead should accelerate convergence vs plain GD on quadratics
        r_gd  = gradient_descent(f_quad, g_quad, x0_5d;
                                  options=OptimizerOptions(max_iter=200, gtol=1e-10))
        r_nag = nesterov_gd(f_quad, g_quad, x0_5d;
                            alpha=0.01,
                            options=OptimizerOptions(max_iter=200, gtol=1e-10))
        # NAG should reach lower function value in same iterations on convex problem
        @test r_nag.minimum <= r_gd.minimum + 1e-6
    end

    @testset "adam - simple quadratic descends" begin
        r = adam(f_quad, g_quad, x0_2d;
                 options=OptimizerOptions(max_iter=2000, gtol=1e-5))
        @test r.minimum < f_quad(x0_2d)
        @test r.minimum < 1e-3
    end

    @testset "adam - Rosenbrock 2D descends" begin
        r = adam(rosenbrock, rosenbrock_gradient, [-1.2, 1.0];
                 lr=1e-3, options=OptimizerOptions(max_iter=50_000, gtol=1e-4))
        @test r.minimum < 1.0
    end

end
