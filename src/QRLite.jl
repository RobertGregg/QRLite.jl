module QRLite

using LinearAlgebra, FastLapackInterface


"""
    CachedQR(A::AbtractMatrix, B::AbtractMatrix)

Stores space to solve Ax=B.

The QR factorization is stored in a compact form:

QRCompact = [ r11  r12  r13;     ← Upper triangle = R matrix
              v21  r22  r23;     
              v31  v32  r33;      
              v41  v42  v43 ]    ← Lower triangle = Householder vectors

This is the default output from qr() and is the desired form for LAPACK functions. Additionally, workspaces are stored using the FastLapackInterface to avoid additional allocations from repreated factorizations.
"""
struct CachedQR{M1, M2, M3, W1, W2}

    x::M1

    QRCompact::M2
    QᵀB::M3

    workspaceQR::W1
    workspaceQᵀB::W2
end



function CachedQR(A,B)

    #Create cache spaces 
    QRCompact = copy(A)
    QᵀB = copy(B)

    #solution cache
    x = similar(A, size(A,2), size(B,2))
    
    #Create additional workspaces so A or B can be updated
    workspaceQR = QRPivotedWs(QRCompact)
    workspaceQᵀB =  QROrmWs(workspaceQR, 'L', 'T', A, A) #Multiply on the 'L'eft and 'T'ranspose Q
    
   #Create an instance of CachedQR
    linsolve = CachedQR(
        x,
        QRCompact,
        QᵀB,
        workspaceQR,
        workspaceQᵀB
        )

    #Get the solution
    solve!(linsolve)

    return linsolve
end


function Base.show(io::IO, linsolve::CachedQR)
    
    n,k = size(linsolve.QRCompact)
    print(io, " ")
    println(io,"$n×$k CachedQR for $(typeof(linsolve.QRCompact))")
end


#Uses pivoted QR to solve
function solve!(linsolve::CachedQR)
    
    #Get the number of columns in A (for code readability)
    numAcol = axes(linsolve.QRCompact,2)

    #Compute the QR factorization and store into QRCompact, overwriting QRCompact
    # QRPivoted(LAPACK.geqp3!(linsolve.workspaceQR, linsolve.QRCompact)...)
    decompose!(linsolve.workspaceQR,  linsolve.QRCompact; resize=false)
    
    #Use QRCompact to get Qᵀ and multiply by B, overwriting QᵀB
    # LAPACK.ormqr!(linsolve.workspaceQᵀB, 'L', 'T', linsolve.QRCompact, linsolve.QᵀB)
    decompose!(linsolve.workspaceQᵀB, 'L', 'T', linsolve.QRCompact, linsolve.QᵀB)
    
    #Extract the R matrix from the QRCompact
    #R is stored in the UpperTriangular, Householder vectors in the LowerTriangular
    R = UpperTriangular(view(linsolve.QRCompact, numAcol, numAcol))
    
    #The solution is size(A,2) × size(B,2)
    z = view(linsolve.QᵀB, numAcol, :)
    
    #Compute z = QᵀB \ R
    ldiv!(R, z)

    #Invert the permutation matrix: x = P \ z
    x = linsolve.x
    p = linsolve.workspaceQR.jpvt

    @inbounds for j in axes(z,2), i in numAcol
        x[p[i],j] = z[i,j]
    end

    return nothing
end


"""
    solution(linsolve::CachedQR, Ai, Bi)

Return x for the problem A*x = B. Assumes `solve!` has already been called.
"""
# solution(linsolve::CachedQR) = view(linsolve.QᵀB, axes(linsolve.QRCompact, 2), :)
solution(linsolve::CachedQR) = linsolve.x
    


"""
    updateQR!(linsolve::CachedQR, Anew, Bnew)

Return x for the problem Anew*x = Bnew, where Anew and Bnew are the same size as the previously cached A and B 
"""
function updateQR!(linsolve::CachedQR, A, B)

    copyto!(linsolve.QRCompact, A)
    copyto!(linsolve.QᵀB, B)

    return solve!(linsolve)
end

export 
    CachedQR,
    solve!,
    solution,
    updateQR!

end
