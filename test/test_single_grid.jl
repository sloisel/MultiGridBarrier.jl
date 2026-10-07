# single_grid: the one-level MultiGrid must be exactly the fine level of amg, and both
# solvers must accept it.
using Test, MultiGridBarrier, LinearAlgebra

@testset "single_grid" begin
    geoms = [
        fem1d(; nodes = collect(range(-1.0, 1.0, length = 17))),
        fem1d(; k = 3, nodes = collect(range(-1.0, 1.0, length = 9))),
        subdivide(fem2d(; k = 1), 3),
        subdivide(fem2d(; k = 2), 3),
        subdivide(fem3d(; k = 2), 2),
        subdivide(fem2d_P1(), 3),
        subdivide(fem2d_P2(), 3),
        subdivide(fem2d_P2(; bubble = false), 3),
        spectral1d(; n = 12),
        spectral2d(; n = 6),
    ]
    @testset "fine level of amg ($(nameof(typeof(g.discretization))))" for g in geoms
        a = amg(g); s = single_grid(g)
        @test s.geometry === g
        @test keys(s.R) == keys(a.R)
        @test all(length(s.R[X]) == 1 for X in keys(s.R))
        @test all(Matrix(s.R[X][1]) == Matrix(a.R[X][end]) for X in keys(s.R))
    end

    @testset "custom dirichlet_nodes" begin
        g = subdivide(fem2d(; k = 2), 3); b = find_boundary(g)
        dn = Dict(:north => b[1:end÷2], :none => Tuple{Int,Int}[])
        a = amg(g; dirichlet_nodes = dn); s = single_grid(g; dirichlet_nodes = dn)
        @test keys(s.R) == keys(a.R)
        @test all(Matrix(s.R[X][1]) == Matrix(a.R[X][end]) for X in keys(s.R))
        @test_throws ArgumentError single_grid(g; dirichlet_nodes = Dict(:full => b))
    end

    @testset "solvers" begin
        g = subdivide(fem2d(; k = 2), 3)
        # pd_solve uses the levels only for its initial centering: one level here, all of them
        # with amg, and the two certified solutions agree
        pa = assemble(amg(g); p = 1.5)
        sa = pd_solve(pa; verbose = false).SOL_main
        ss = pd_solve(assemble(single_grid(g); p = 1.5); verbose = false).SOL_main
        @test sa.certified && ss.certified
        @test length(sa.centering_levels) == length(pa.M[1].R_fine)
        @test length(ss.centering_levels) == 1
        @test abs(sa.objective - ss.objective) <= 1e-7 * max(1, abs(ss.objective))
        # mgb_solve runs the single-grid barrier method on it
        @test maximum(abs.(mgb_solve(assemble(single_grid(g); p = 1.5); verbose = false).z .-
                           mgb_solve(assemble(amg(g); p = 1.5); verbose = false).z)) < 1e-6
    end
end
