module HypercomplexKreinAndSMHypercharge

using LinearAlgebra

export split_oct_mul,
       split_oct_norm,
       left_mul_operator,
       verify_hypercomplex_associator_involutions,
       verify_cl43_spinor_gamma7,
       sm_even_bitwords,
       sm_hypercharge,
       verify_sm_anomaly_cancellations,
       cartan_pfaffian4_vector,
       verify_cl55_pure_spinor_color_weak_branching

@inline function _quat_mul(a::AbstractVector{Int}, b::AbstractVector{Int})
    return Int[
        a[1]*b[1] - a[2]*b[2] - a[3]*b[3] - a[4]*b[4],
        a[1]*b[2] + a[2]*b[1] + a[3]*b[4] - a[4]*b[3],
        a[1]*b[3] - a[2]*b[4] + a[3]*b[1] + a[4]*b[2],
        a[1]*b[4] + a[2]*b[3] - a[3]*b[2] + a[4]*b[1],
    ]
end

@inline _quat_conj(a::AbstractVector{Int}) = Int[a[1], -a[2], -a[3], -a[4]]

"""
    split_oct_mul(x, y)

Exact integer Cayley-Dickson multiplication on split octonions `O' = H ⊕ Hℓ` (`ℓ² = +1`).
"""
function split_oct_mul(x::AbstractVector{Int}, y::AbstractVector{Int})::Vector{Int}
    a, b = @view(x[1:4]), @view(x[5:8])
    c, d = @view(y[1:4]), @view(y[5:8])
    return vcat(
        _quat_mul(a, c) .+ _quat_mul(_quat_conj(d), b),
        _quat_mul(d, a) .+ _quat_mul(b, _quat_conj(c)),
    )
end

"""
    left_mul_operator(i::Int)

Exact `8 × 8` integer matrix of left multiplication `L_{e_{i-1}}` on `O'` (`i ∈ 1:8`).
"""
function left_mul_operator(i::Int)::Matrix{Int}
    @assert 1 <= i <= 8
    ei = zeros(Int, 8)
    ei[i] = 1
    M = zeros(Int, 8, 8)
    for j in 1:8
        ej = zeros(Int, 8)
        ej[j] = 1
        M[:, j] .= split_oct_mul(ei, ej)
    end
    return M
end

function split_oct_norm(x::AbstractVector{Int})::Int
    return sum(x[1:4].^2) - sum(x[5:8].^2)
end

"""
    verify_cl43_spinor_gamma7()

Verifies on exact `8 × 8` integer matrices from `split_oct_mul`:
1. All 21 pairs `{L_{e_i}, L_{e_j}} = 2 η_{ij} I_8` (`Cl(4,3)` Clifford algebra),
2. Central volume element `Γ₇ = L_{e_1} L_{e_2} L_{e_3} L_{e_4} L_{e_5} L_{e_6} L_{e_7} == -I_8`,
3. Multiplicative split 8-square composition `N(x * y) == N(x) * N(y)`,
4. Explicit non-associativity `(e₁ · e₅) · e₆ ≠ e₁ · (e₅ · e₆)`.
"""
function verify_cl43_spinor_gamma7()
    I8 = Matrix{Int}(I, 8, 8)
    Ls = [left_mul_operator(i) for i in 2:8]
    signs = Int[-1, -1, -1, 1, 1, 1, 1]

    clifford_ok = true
    for i in 1:7, j in 1:7
        expected = (i == j) ? (2 * signs[i]) .* I8 : zeros(Int, 8, 8)
        if Ls[i] * Ls[j] + Ls[j] * Ls[i] != expected
            clifford_ok = false
        end
    end

    gamma7 = prod(Ls)
    gamma7_ok = (gamma7 == -I8)

    # Non-associativity witness
    e1 = zeros(Int, 8); e1[2] = 1
    e5 = zeros(Int, 8); e5[6] = 1
    e6 = zeros(Int, 8); e6[7] = 1
    nonassoc_ok = split_oct_mul(split_oct_mul(e1, e5), e6) !=
                  split_oct_mul(e1, split_oct_mul(e5, e6))

    # Composition law on integer samples
    x = Int[2, -1, 3, 0, 1, -2, 4, -1]
    y = Int[-3, 1, 2, -2, 0, 3, -1, 2]
    comp_ok = split_oct_norm(split_oct_mul(x, y)) == split_oct_norm(x) * split_oct_norm(y)

    return (
        clifford_ok = clifford_ok,
        gamma7_ok = gamma7_ok,
        nonassoc_ok = nonassoc_ok,
        comp_ok = comp_ok,
    )
end

"""
    verify_hypercomplex_associator_involutions()

Verifies on exact `8 × 8` integer matrices from `split_oct_mul`:
1. Para-Kähler base `J = L_{e4}` (`J² = +I`, `Jᵀ η J = -η`)
2. Para-hypercomplex triple `(I = L_{e1}, J = L_{e4}, K = I*J)` and
   associator involution `Γ_{H'} = L_{e1} * L_{e4} * L_{e5}`
3. Compact hypercomplex triple `(I1 = L_{e1}, I2 = L_{e2}, I3 = I1*I2)` and
   associator involution `Γ_H = -L_{e1} * L_{e2} * L_{e3} == η_{4,4}`
"""
function verify_hypercomplex_associator_involutions()
    I8 = Matrix{Int}(I, 8, 8)
    eta44 = Diagonal(Int[1, 1, 1, 1, -1, -1, -1, -1]) |> Matrix

    L1 = left_mul_operator(2) # e1
    L2 = left_mul_operator(3) # e2
    L3 = left_mul_operator(4) # e3
    L4 = left_mul_operator(5) # e4
    L5 = left_mul_operator(6) # e5

    # 1. Para-Kähler base J = L4
    J = L4
    para_kahler_ok = (J * J == I8) && (transpose(J) * eta44 * J == -eta44)

    # 2. Para-hypercomplex (I, J, K) and Γ_{H'}
    I_op = L1
    K_op = I_op * J
    Gamma_Hp = L1 * L4 * L5
    para_hyper_ok = (I_op * I_op == -I8) &&
                    (K_op * K_op == I8) &&
                    (I_op * J == -J * I_op) &&
                    (Gamma_Hp * Gamma_Hp == I8) &&
                    (Gamma_Hp * I_op == I_op * Gamma_Hp) &&
                    (Gamma_Hp * J == J * Gamma_Hp) &&
                    (Gamma_Hp * K_op == K_op * Gamma_Hp)

    # 3. Compact hypercomplex (I1, I2, I3) and Γ_H == η_{4,4}
    I1 = L1
    I2 = L2
    I3 = I1 * I2
    Gamma_H = -(L1 * L2 * L3)
    compact_hyper_ok = (I1 * I1 == -I8) &&
                       (I2 * I2 == -I8) &&
                       (I3 * I3 == -I8) &&
                       (I1 * I2 * I3 == -I8) &&
                       (Gamma_H == eta44)

    return (
        para_kahler_ok = para_kahler_ok,
        para_hyper_ok = para_hyper_ok,
        compact_hyper_ok = compact_hyper_ok,
    )
end

"""
    sm_even_bitwords()

Returns all 16 even-parity 5-bit occupation words `(c1, c2, c3, w1, w2) ∈ {0,1}⁵`
spanning `Λ^{even}(ℂ³ ⊕ ℂ²) ≅ 16` of `Spin(10)`.
"""
function sm_even_bitwords()::Vector{NTuple{5, Int}}
    words = NTuple{5, Int}[]
    for c1 in 0:1, c2 in 0:1, c3 in 0:1, w1 in 0:1, w2 in 0:1
        if iseven(c1 + c2 + c3 + w1 + w2)
            push!(words, (c1, c2, c3, w1, w2))
        end
    end
    return words
end

"""
    sm_hypercharge(s::NTuple{5, Int})::Rational{Int}

Exact Standard Model weak hypercharge `Y = -1/3 (c1+c2+c3) + 1/2 (w1+w2)`.
"""
function sm_hypercharge(s::NTuple{5, Int})::Rational{Int}
    nc = s[1] + s[2] + s[3]
    nw = s[4] + s[5]
    return (-nc // 3) + (nw // 2)
end

"""
    verify_sm_anomaly_cancellations()

Verifies all 5 one-generation Standard Model gauge/gravitational anomaly
cancellations over `Λ^{even}(ℂ⁵)` using exact `Rational{Int}` arithmetic.
"""
function verify_sm_anomaly_cancellations()
    words = sm_even_bitwords()
    @assert length(words) == 16

    ys = [sm_hypercharge(s) for s in words]
    sum_Y = sum(ys)
    sum_Y3 = sum(y^3 for y in ys)

    # SU(3)_C^2 U(1)_Y: sum of Y over states transforming in 3 (nc=1) or 3bar (nc=2)
    # Note: Dynkin index T(3) = T(3bar) = 1/2; here we sum Y with color multiplicity 1 per component
    # (each color component in 3 or 3bar has nc ∈ {1, 2}, wait: 3 copies of SU(2) states;
    #  sum over c1 != c2, i.e., states charged under a fixed SU(3) Cartan/root, or equivalently
    #  sum over all nc=1 and nc=2 states divided by 3):
    su3_sq_u1 = sum(sm_hypercharge(s) for s in words if (s[1] + s[2] + s[3]) in (1, 2))

    # SU(2)_L^2 U(1)_Y: sum of Y over SU(2)_L doublets (nw == 1)
    su2_sq_u1 = sum(sm_hypercharge(s) for s in words if (s[4] + s[5]) == 1)

    # SU(3)_C^3: number of color triplets (nc == 1) minus anti-triplets (nc == 2), divided by 3
    n_3 = count(s -> (s[1] + s[2] + s[3]) == 1, words) ÷ 3
    n_3bar = count(s -> (s[1] + s[2] + s[3]) == 2, words) ÷ 3
    su3_cubic = n_3 - n_3bar

    return (
        dim_16 = length(words) == 16,
        grav_Y_zero = (sum_Y == 0 // 1),
        u1_cubic_zero = (sum_Y3 == 0 // 1),
        su3_sq_u1_zero = (su3_sq_u1 == 0 // 1),
        su2_sq_u1_zero = (su2_sq_u1 == 0 // 1),
        su3_cubic_zero = (su3_cubic == 0),
    )
end

"""
    cartan_pfaffian4_vector(B::AbstractMatrix{T}) where {T<:Number}

For a 5×5 skew-symmetric matrix `B`, compute `v_k = (-1)^(k-1) Pf(B_{\\hat k})`.
Satisfies `B * v == 0` identically (the 5 Cartan pure-spinor contraction equations).
"""
function cartan_pfaffian4_vector(B::AbstractMatrix{T}) where {T<:Number}
    size(B) == (5, 5) || throw(DimensionMismatch("B must be 5×5"))
    b01, b02, b03, b04 = B[1,2], B[1,3], B[1,4], B[1,5]
    b12, b13, b14 = B[2,3], B[2,4], B[2,5]
    b23, b24 = B[3,4], B[3,5]
    b34 = B[4,5]
    return T[
         (b12 * b34 - b13 * b24 + b14 * b23),
        -(b02 * b34 - b03 * b24 + b04 * b23),
         (b01 * b34 - b03 * b14 + b04 * b13),
        -(b01 * b24 - b02 * b14 + b04 * b12),
         (b01 * b23 - b02 * b13 + b03 * b12),
    ]
end

"""
    verify_cl55_pure_spinor_color_weak_branching()

Verifies the `W = W_c ⊕ W_w` (`3 + 2`) pure-spinor `16_+ = Λ^0 ⊕ Λ^2 ⊕ Λ^4`
6-multiplet partition (`1 + 3 + 6 + 1 + 2 + 3 = 16`), `C_2 ∈ {0, 4//3}` (`4 + 12 = 16`),
and the Cartan pure-spinor contraction `B * v == 0` over `Rational{Int}`.
"""
function verify_cl55_pure_spinor_color_weak_branching()
    words = sm_even_bitwords()
    m_counts = Dict{Tuple{Int,Int}, Int}()
    m_y = Dict{Tuple{Int,Int}, Set{Rational{Int}}}()
    c2_singlets = 0
    c2_triplets = 0
    for s in words
        nc = s[1] + s[2] + s[3]
        nw = s[4] + s[5]
        key = (nc, nw)
        m_counts[key] = get(m_counts, key, 0) + 1
        push!(get!(m_y, key, Set{Rational{Int}}()), sm_hypercharge(s))
        if nc in (1, 2)
            c2_triplets += 1
        else
            c2_singlets += 1
        end
    end
    B = Rational{Int}[
         0  2 -3  5 -7;
        -2  0 11 -13 17;
         3 -11 0 19 -23;
        -5 13 -19 0 29;
         7 -17 23 -29 0
    ]
    v = cartan_pfaffian4_vector(B)
    contraction_ok = all(x -> x == 0 // 1, B * v) && any(x -> x != 0 // 1, v)
    return (
        multiplet_dims_ok = (
            m_counts[(0,0)] == 1 && m_counts[(2,0)] == 3 &&
            m_counts[(1,1)] == 6 && m_counts[(0,2)] == 1 &&
            m_counts[(3,1)] == 2 && m_counts[(2,2)] == 3
        ),
        hypercharges_ok = (
            m_y[(0,0)] == Set([0//1]) && m_y[(2,0)] == Set([-2//3]) &&
            m_y[(1,1)] == Set([1//6]) && m_y[(0,2)] == Set([1//1]) &&
            m_y[(3,1)] == Set([-1//2]) && m_y[(2,2)] == Set([1//3])
        ),
        casimir_counts_ok = (c2_singlets == 4 && c2_triplets == 12),
        contraction_ok = contraction_ok,
    )
end

end # module HypercomplexKreinAndSMHypercharge
