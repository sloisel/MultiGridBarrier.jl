# Diagnostic CUDA driver for pd_solve: solves each problem on CPUDevice and on CUDADevice,
# reports the agreement of the two solutions (objective, max|Δz|, iterations, factorizations)
# and the wall-clock time of both, with a full stacktrace per failing case, and never aborts
# the whole run on the first failure. The cases cover every device code path of pd_solve:
# FEM (CuSparse Newton matrix, cuDSS), the AMG start (level matrices assembled from the level
# bases), spectral (dense Newton matrix, CUSOLVER), barrier nodes that are not all nodes (pure
# P2), the infeasible start (per-node phase I on the host), singular constraint maps (Norton–
# Hoff) and order = 1. Run with:
#   julia --project=tools/cudatest tools/cudatest/pd_run.jl          # all cases
#   julia --project=tools/cudatest tools/cudatest/pd_run.jl 3 5      # a subset (1-based)
# Times: a warm-up solve, then the BenchmarkTools minimum over 5 samples for sub-second
# solves, one timed call otherwise; set PD_RUN_TIMING=0 to skip the timing.
ENV["MPLBACKEND"] = "Agg"
using MultiGridBarrier
using CUDA
using CUDSS_jll
using BenchmarkTools
using Printf

if CUDA.functional()
    dev = CUDA.device()
    println("device: ", CUDA.name(dev), ", capability ", CUDA.capability(dev),
            ", runtime ", CUDA.runtime_version(), ", driver ", CUDA.driver_version())
else
    error("CUDA not functional; aborting")
end
const Zoo = MultiGridBarrier.Zoo
const TIMING = get(ENV, "PD_RUN_TIMING", "1") != "0"

line(n) = collect(range(-1.0, 1.0, length = n))
cases = [
    ("fem1d single_grid p=1.5",         () -> assemble(single_grid(fem1d(; nodes = line(129))); p = 1.5), (;)),
    ("fem1d amg p=3",                   () -> assemble(amg(fem1d(; nodes = line(129))); p = 3.0), (;)),
    ("fem1d single_grid order=1",       () -> assemble(single_grid(fem1d(; nodes = line(65))); p = 1.5), (; order = 1)),
    ("fem2d_P1 single_grid p=1.5",      () -> assemble(single_grid(subdivide(fem2d_P1(), 4)); p = 1.5), (;)),
    ("fem2d_P2 amg p=3",                () -> assemble(amg(subdivide(fem2d_P2(), 3)); p = 3.0), (;)),
    ("pure P2 single_grid p=1.5",       () -> assemble(single_grid(subdivide(fem2d_P2(; bubble = false), 3)); p = 1.5), (;)),
    ("fem3d k=2 single_grid p=1.5",     () -> assemble(single_grid(subdivide(fem3d(; k = 2), 2)); p = 1.5), (;)),
    ("spectral1d single_grid p=1.5",    () -> assemble(single_grid(spectral1d(; n = 16)); p = 1.5), (;)),
    ("spectral2d amg p=1.5",            () -> assemble(amg(spectral2d(; n = 8)); p = 1.5), (;)),
    ("Zoo.two_sided_obstacle (infeasible start)",
        () -> Zoo.two_sided_obstacle(amg(subdivide(fem2d_P1(), 3)); ψ_lower = x -> 0.2 - x[1]^2 - x[2]^2), (;)),
    ("Zoo.norton_hoff single_grid",     () -> Zoo.norton_hoff(single_grid(subdivide(fem2d_P1(), 3))), (;)),
    ("Zoo.minimal_surface single_grid", () -> Zoo.minimal_surface(single_grid(subdivide(fem2d_P1(), 3))), (;)),
    ("Zoo.rof single_grid",             () -> Zoo.rof(single_grid(subdivide(fem2d_P1(), 3))), (;)),
    # larger problems, for the timing
    ("fem2d_P2 single_grid L=6 p=1.5",  () -> assemble(single_grid(subdivide(fem2d_P2(), 6)); p = 1.5), (;)),
    ("fem3d k=2 single_grid L=4 p=1.5", () -> assemble(single_grid(subdivide(fem3d(; k = 2), 4)); p = 1.5), (;)),
]

function timeit(f)
    TIMING || return NaN
    t = (@timed f()).time                       # warm-up (compilation, assembly plans)
    t < 1 ? minimum(@benchmark($f(), samples = 5, evals = 1, seconds = 1e4)).time / 1e9 :
            (@timed f()).time                   # longer solves: one timed call after the warm-up
end

sel = isempty(ARGS) ? (1:length(cases)) : parse.(Int, ARGS)
results = []
for i in sel
    name, build, kw = cases[i]
    println("\n", "="^78, "\nCASE $i: $name")
    status, row = :unknown, nothing
    try
        prob = build()
        c = pd_solve(prob; device = CPUDevice, verbose = false, kw...)
        g = pd_solve(prob; device = CUDADevice, verbose = false, kw...)
        mc, mg = c.SOL_main, g.SOL_main
        dobj = abs(mc.objective - mg.objective) / max(1, abs(mc.objective))
        dz = maximum(abs.(c.z .- g.z))
        ok = mg.status === :converged && mg.certified == mc.certified && dobj <= 1e-8 &&
             dz <= 1e-6 && g.z isa Matrix{Float64} && occursin("pd_solve: device = CUDADevice", g.log)
        status = ok ? :pass : :MISMATCH
        tc = timeit(() -> pd_solve(prob; device = CPUDevice, verbose = false, kw...))
        tg = timeit(() -> pd_solve(prob; device = CUDADevice, verbose = false, kw...))
        row = (; dobj, dz, itc = mc.iterations, itg = mg.iterations, fc = mc.factorizations,
                 fg = mg.factorizations, certified = mg.certified, tc, tg)
        @printf("    rel Δobjective %.2e  max|Δz| %.2e  iterations %d/%d  factorizations %d/%d  certified %s\n",
                dobj, dz, row.itc, row.itg, row.fc, row.fg, row.certified)
        @printf("    time CPU %.4f s  CUDA %.4f s   ->  %s\n", tc, tg, status)
        println("    CUDA timings by phase: ", mg.timings)
    catch e
        status = :ERROR
        println("CASE $i threw:")
        showerror(stdout, e, catch_backtrace())
        println()
    end
    push!(results, (i, name, status, row))
end

println("\n", "#"^78, "\nSUMMARY (CPU iterations/factorizations vs CUDA; times in seconds)")
for (i, name, status, row) in results
    if row === nothing
        @printf("  [%2d] %-44s %-9s\n", i, name, String(status))
    else
        @printf("  [%2d] %-44s %-9s Δobj=%.1e Δz=%.1e it %d/%d fact %d/%d  CPU %.3f  CUDA %.3f\n",
                i, name, String(status), row.dobj, row.dz, row.itc, row.itg, row.fc, row.fg, row.tc, row.tg)
    end
end
@printf("\n%d/%d passed\n", count(r -> r[3] === :pass, results), length(results))
println("PD_RUN_DONE")
