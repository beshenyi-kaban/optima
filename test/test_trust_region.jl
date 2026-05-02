@testset "Trust region" begin

    f_quad = x -> 0.5 * sum(x .^ 2)
    g_quad = x -> copy(x)
    H_quad = x -> Matrix{Float64}(I, length(x), length(x))

    @testset "trust_region - simple quadratic with exact Hessian" begin
        x0 = [3.0, -2.0]
        r  = trust_region(f_quad, g_quad, x0;
                           hess=H_quad,
                           options=TrustRegionOptions(gtol=1e-8))
        @test r.converged
        @test norm(r.minimizer) < 1e-6
    end

    @testset "trust_region - Rosenbrock 2D with FD Hessian" begin
        x0 = [-1.2, 1.0]
        r  = trust_region(rosenbrock, rosenbrock_gradient, x0;
                           options=TrustRegionOptions(gtol=1e-5, max_iter=200))
        @test r.minimum < 1e-4
        @test norm(r.minimizer .- 1.0) < 1e-2
    end

    @testset "trust_region - radius grows on good steps" begin
        # On a pure quadratic, model should be exact so rho ≈ 1 and radius should grow
        x0 = [5.0, 5.0]
        opts = TrustRegionOptions(delta_init=0.1, delta_max=1e6, gtol=1e-8, verbose=false)
        r = trust_region(f_quad, g_quad, x0; hess=H_quad, options=opts)
        @test r.converged
    end

    @testset "dogleg - returns Newton step when inside radius" begin
        g = [1.0, 0.0]
        B = [2.0 0.0; 0.0 2.0]
        p = Optima._dogleg(g, B, 10.0)   # large radius, Newton step ‖p_N‖=0.5 fits
        @test norm(p - [-0.5, 0.0]) < 1e-10
    end

    @testset "dogleg - clips to boundary when Newton step exceeds radius" begin
        g = [1.0, 0.0]
        B = [2.0 0.0; 0.0 2.0]
        p = Optima._dogleg(g, B, 0.1)    # tiny radius
        @test norm(p) <= 0.1 + 1e-10
    end

    @testset "cg_steihaug - reduces to CG on positive definite problem" begin
        n  = 4
        A  = Diagonal(fill(2.0, n))
        g  = ones(n)
        Bv! = (out, v) -> (out .= A * v)
        p  = cg_steihaug(g, Bv!, 1e6)   # large radius = unconstrained
        p_exact = -(A \ g)
        @test norm(p - p_exact) < 1e-5
    end

    @testset "cg_steihaug - respects trust region boundary" begin
        n  = 3
        A  = I(n) * 0.01   # very flat quadratic => unconstrained step is huge
        g  = ones(n)
        Bv! = (out, v) -> (out .= A * v)
        delta = 1.0
        p  = cg_steihaug(g, Bv!, delta)
        @test norm(p) <= delta + 1e-8
    end

end
