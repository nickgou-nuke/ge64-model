# SPDX-License-Identifier: Apache-2.0
# Soloviev Quasiparticle-Phonon Nuclear Model (QPNM) secular matrix assembly
# using real Ozaki-II CRT GEMM backends (Ozaki2SMMLA / Ozaki2).

module OzakiSolovievQPNM

using LinearAlgebra
using ..Ozaki2
using ..Ozaki2SMMLA

export build_qpnm_secular_matrix_ozaki, solve_soloviev_phonons

function _ozaki_gemm(A::Matrix{Float64}, B::Matrix{Float64}; backend::Symbol=:smmla)::Matrix{Float64}
    if backend === :smmla && Ozaki2SMMLA.smmla_available()
        return Ozaki2SMMLA.ozaki2_smmla_gemm(A, B)
    elseif backend === :cpu_crt
        C = zeros(Float64, size(A, 1), size(B, 2))
        Ozaki2.crt_dgemm!(Ozaki2.CPUBackend(), C, A, B)
        return C
    elseif backend === :gpu_ozaki2 && Ozaki2.gpu_available()
        C = zeros(Float64, size(A, 1), size(B, 2))
        Ozaki2.crt_dgemm!(Ozaki2.GPUBackend(), C, A, B)
        return C
    else
        # Fallback to Ozaki-II CPU CRT if requested hardware backend is unavailable
        C = zeros(Float64, size(A, 1), size(B, 2))
        Ozaki2.crt_dgemm!(Ozaki2.CPUBackend(), C, A, B)
        return C
    end
end

"""
    build_qpnm_secular_matrix_ozaki(qp_energies, phonon_omega, Gamma_coupling, X_amp, Y_amp; backend=:smmla)

Constructs the symmetric Soloviev QPNM secular matrix coupling 1-quasiparticle states
to 1-quasiparticle ⊗ 1-phonon states via true `j`-dependent contraction:
`H_inter[i, (j - 1) * N_ph + q] = sum_p Gamma_coupling[i, p] * (X_amp[p, j, q] + Y_amp[p, j, q])`
executed in a single Ozaki-II CRT GEMM (`:smmla`, `:cpu_crt`, or `:gpu_ozaki2`).
"""
function build_qpnm_secular_matrix_ozaki(
    qp_energies::AbstractVector{Float64},
    phonon_omega::AbstractVector{Float64},
    Gamma_coupling::Matrix{Float64},
    X_amp::Array{Float64, 3},
    Y_amp::Array{Float64, 3};
    backend::Symbol=:smmla,
)
    N_qp = length(qp_energies)
    N_ph = length(phonon_omega)
    @assert size(Gamma_coupling) == (N_qp, N_qp)
    @assert size(X_amp) == (N_qp, N_qp, N_ph)
    @assert size(Y_amp) == (N_qp, N_qp, N_ph)

    N_block = N_qp * N_ph
    # Reshape (p, j, q) -> (p, (q-1)*N_qp + j) or permute to (p, (j-1)*N_ph + q)
    # Permute (p, j, q) -> (p, q, j) so column-major reshape gives col = (j-1)*N_ph + q
    W_3d = permutedims(X_amp .+ Y_amp, (1, 3, 2))
    W_ph = reshape(W_3d, N_qp, N_block)

    H_inter = _ozaki_gemm(Gamma_coupling, W_ph; backend=backend)

    H_secular = zeros(Float64, N_qp + N_block, N_qp + N_block)
    @inbounds for i in 1:N_qp
        H_secular[i, i] = qp_energies[i]
    end
    @inbounds for col in 1:N_block, i in 1:N_qp
        val = H_inter[i, col]
        H_secular[i, N_qp + col] = val
        H_secular[N_qp + col, i] = val
    end
    @inbounds for j in 1:N_qp, q in 1:N_ph
        idx = N_qp + (j - 1) * N_ph + q
        H_secular[idx, idx] = qp_energies[j] + phonon_omega[q]
    end
    return H_secular
end

function solve_soloviev_phonons(H_secular::Matrix{Float64})
    F = eigen(Symmetric(H_secular))
    return F.values, F.vectors
end

end # module OzakiSolovievQPNM
