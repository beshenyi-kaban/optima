@testset "Utilities" begin

    @testset "finite_diff_gradient" begin
        f = x -> sum(x .^ 2)
        x = [1.0, 2.0, -1.5]
        g_fd  = finite_diff_gradient(f, x)
        g_exact = 2 .* x
        # central differences should be accurate to ~1e-9 for smooth functions
        @test norm(g_fd - g_exact) < 1e-4
    end

    @testset "finite_diff_hessian" begin
        A  = [4.0 1.0; 1.0 3.0]
        b  = [1.0, 2.0]
        f  = quadratic_bowl(A, b)
        x  = [0.5, -0.3]
        H  = finite_diff_hessian(f, x)
        @test norm(H - A) < 1e-4
    end

    @testset "check_gradient - correct gradient passes" begin
        f = rosenbrock
        g = rosenbrock_gradient
        x = [-1.2, 1.0]
        @test check_gradient(f, g, x)
    end

    @testset "check_gradient - wrong gradient fails" begin
        f  = rosenbrock
        g_wrong = x -> zeros(length(x))
        x  = [-1.2, 1.0]
        @test !check_gradient(f, g_wrong, x)
    end

    @testset "rosenbrock minimum" begin
        n = 4
        x_star = ones(Float64, n)
        @test rosenbrock(x_star) ≈ 0.0 atol=1e-12
        @test norm(rosenbrock_gradient(x_star)) < 1e-12
    end

    @testset "project_box!" begin
        x  = [3.0, -1.0, 0.5]
        lb = [0.0,  0.0, 0.0]
        ub = [2.0,  2.0, 2.0]
        project_box!(x, lb, ub)
        @test x == [2.0, 0.0, 0.5]
    end

end
