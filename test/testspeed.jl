using LinearAlgebra, Random
using BenchmarkTools
using DataFrames
using Plots
using QRLite


Random.seed!(1)

############################################################
# Benchmark configuration
############################################################

sizes = [10, 20, 50, 100, 200]
kvals = [1, 5, 20]  # RHS sizes (1 = vector case)

results = DataFrame(
    n = Int[],
    k = Int[],
    solver = String[],
    time = Float64[]
)

############################################################
# Benchmark loop
############################################################

for n in sizes
    for k in kvals

        #A needs to be non-square, otherwise \ will use LU
        A = rand(2n,n)
        B = k == 1 ? rand(2n) : rand(2n,k)

        Anew = rand(2n,n)
        Bnew = k == 1 ? rand(2n) : rand(2n,k)

        # Initialize cached solver
        linsolve = CachedQR(A,B)

        ####################################################
        # Cached solver
        ####################################################
        bench_cached = @benchmark updateQR!($linsolve, $Anew, $Bnew)

        t_cached = median(bench_cached).time * 1e-9  # ns → seconds

        push!(results, (n, k, "CachedQR", t_cached))

        ####################################################
        # Julia native solver
        ####################################################
        bench_native = @benchmark $Anew \ $Bnew

        t_native = median(bench_native).time * 1e-9

        push!(results, (n, k, "Julia native", t_native))

        ####################################################
        # Correctness check
        ####################################################
        x1 = solution(linsolve)
        x2 = Anew \ Bnew

        @assert x1 ≈ x2
    end
end

println(results)


############################################################
# Plot results
############################################################

default(marker=:circle, lw=2)

for k in kvals

    df = results[results.k .== k, :]

    p = plot(
        title = k == 1 ? "Vector RHS (B::Vector)" : "Matrix RHS (B::$k columns)",
        xlabel = "Matrix size (2n × n)",
        ylabel = "Median Time (seconds)",
        xscale = :log10,
        yscale = :log10,
        legend = :topleft
    )

    for solver in unique(df.solver)
        sub = df[df.solver .== solver, :]
        plot!(p, sub.n, sub.time, label=solver)
    end

    display(p)
    savefig("test/B_$k.png")
end
