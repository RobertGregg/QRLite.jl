using Revise
using QRLite
using Test
using Random

Random.seed!(1)

@testset "B is a vector" begin
    
    n = 5

    A = rand(n,n)
    b = rand(n)
    
    linsolve = CachedQR(A,b)
    x = solution(linsolve)

    @test x ≈ A \ b
end



@testset "B is a matrix" begin

    n = 50

    A = rand(n,n)
    B = rand(n,2)
    
    linsolve = CachedQR(A,B)
    x = solution(linsolve)

    @test x ≈ A \ B
end


@testset "Update A and B" begin
    
    n = 50

    A = rand(n,n)
    B = rand(n,2)
    
    linsolve = CachedQR(A,B)
    x = solution(linsolve)

    @test x ≈ A \ B

    Anew = rand(n,n)
    Bnew = rand(n,2)

    updateQR!(linsolve, Anew, Bnew)

    @test solution(linsolve) ≈ Anew \ Bnew
end