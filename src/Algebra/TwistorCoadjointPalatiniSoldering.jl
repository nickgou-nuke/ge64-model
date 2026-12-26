"""
TwistorCoadjointPalatiniSoldering

Self-contained Julia implementation of the three dual roles of twistor lines in `SU(2, 2)`
geometry (matching `TwistorCoadjointPalatiniSolderingBridge.lean`, Option 1):

1. `𝒥`-dual twistor row & helicity pairing: `Z̄_β := (Z' * J)_β = 𝒥_{β γ̇} Z̄^{γ̇}`,
   so `s(Z) = Z · Z̄ = (Z' * J * Z)[1] ∈ ℝ`.
2. 1-twistor coadjoint moment map (`m = 0`): `A₁^α_β(Z) = Z^α Z̄_β - (s(Z)/4) δ^α_β ∈ su(2,2)^*`
   (traceless, `J`-Hermitian, `SU(2,2)`-equivariant, rank-1 massless momentum block
   `(-im) * π * π'`, exact Souriau translation pairing).
3. 2-twistor (bitwistor) coadjoint moment map (`m > 0`): `A2(Z1, Z2) = A1(Z1) + A1(Z2)`
   (internal `SU(2)` Wigner invariance, exact `det(im * A2[3:4, 1:2]) == |<π1, π2>|²`).
4. Palatini–Cartan connection (Option 1 — no extra `im` factor):
   `C = [ωL e; f ωR]`, which lies in `su(2,2)` iff `ωR == -ωL'`, `e' == e`, `f' == f`,
   plus exact curvature/torsion bracket split and flat Bruhat Maurer–Cartan form.
5. Ambitwistor rank-1 operator `M(Z, W) = Z * transpose(W)` (traceless & square-zero
   whenever `transpose(W) * Z == 0`). In the chiral supertwistor extension, both
   incidence equations share the primed spinor index `π_{A'}`:
   `ω^A = i x^{AA'} π_{A'}` and `η^I = θ^{IA'} π_{A'}`.
"""
module TwistorCoadjointPalatiniSoldering

using LinearAlgebra

export twistor_metric4_exact,
       twistor_dual_row,
       twistor_helicity_pairing,
       coadjoint_moment1,
       coadjoint_moment2,
       souriau_translation_pairing,
       palatini_cartan_conn,
       palatini_curvature_bracket,
       ambitwistor_op

function twistor_metric4_exact(::Type{T}=ComplexF64) where {T<:Complex}
    Z = zeros(T, 2, 2)
    I2 = Matrix{T}(I, 2, 2)
    im_unit = T(0, 1)
    return [Z  im_unit .* I2; (-im_unit) .* I2  Z]
end

twistor_dual_row(Z::AbstractVector{T}) where {T<:Complex} =
    adjoint(Z) * twistor_metric4_exact(T)

twistor_helicity_pairing(Z::AbstractVector{T}) where {T<:Complex} =
    (twistor_dual_row(Z) * Z)[1]

function coadjoint_moment1(Z::AbstractVector{T}) where {T<:Complex}
    Zbar = twistor_dual_row(Z)
    s = (Zbar * Z)[1]
    four = real(T) <: Rational ? T(4 // 1) : T(4)
    return (Z * Zbar) - (s / four) .* Matrix{T}(I, 4, 4)
end

coadjoint_moment2(Z1::AbstractVector, Z2::AbstractVector) =
    coadjoint_moment1(Z1) + coadjoint_moment1(Z2)

function souriau_translation_pairing(X::AbstractMatrix{T}, Z::AbstractVector{T}) where {T<:Complex}
    Z2 = zeros(T, 2, 2)
    PX = [Z2 X; Z2 Z2]
    return tr(PX * coadjoint_moment1(Z))
end

palatini_cartan_conn(ωL::AbstractMatrix, e::AbstractMatrix,
                     f::AbstractMatrix, ωR::AbstractMatrix) =
    [ωL e; f ωR]

palatini_curvature_bracket(A1::AbstractMatrix, A2::AbstractMatrix) =
    A1 * A2 - A2 * A1

ambitwistor_op(Z::AbstractVector, W::AbstractVector) =
    Z * transpose(W)

end # module TwistorCoadjointPalatiniSoldering
