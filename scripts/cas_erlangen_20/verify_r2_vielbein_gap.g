# R2 CAS Verification (GAP 4.15.1):
# 1. sl(2) & sl(3) root spaces, Cartan kernel singularity of ad_beta,
#    invertibility of ad_beta|_{n_+}, and exact Cartan-root Koszul metric on n_+.
# 2. Sym^+(2) & Sym^+(3) quadratic representation P_beta, BKM metric,
#    and Riemann curvature R(U,V)W = -(1/4)[T_U, T_V]W + sec_curv < 0.

VerifyLieNilradical := function(rank_n, beta_coords)
  local L, R, pos, csa, B, dimL, dimN, h_vecs, e_vecs, ad_beta,
        ad_beta_np, E_cartan, g_cartan, i, j, k, v, col, inv_np,
        tr_euler, det_g, diag_vals;

  L := SimpleLieAlgebra("A", rank_n, Rationals);
  R := RootSystem(L);
  pos := PositiveRoots(R);
  csa := CartanSubalgebra(L);
  dimL := Dimension(L);
  dimN := Length(pos);
  h_vecs := BasisVectors(Basis(csa));
  e_vecs := PositiveRootVectors(R);
  if Length(e_vecs) <> dimN then
    Error("Positive root vector count mismatch");
  fi;

  # Build beta in Cartan subalgebra
  v := Zero(L);
  for i in [1..rank_n] do
    v := v + beta_coords[i] * h_vecs[i];
  od;

  # Full adjoint matrix ad_beta on L has rank dimL - rank_n (singular!)
  ad_beta := AdjointMatrix(Basis(L), v);
  if RankMat(ad_beta) <> dimL - rank_n then
    Error("Expected ad_beta rank = dimL - rank");
  fi;
  if DeterminantMat(ad_beta) <> 0 then
    Error("Expected ad_beta to be singular on full Lie algebra");
  fi;

  # Restricted action ad_beta|_{n_+} in basis e_vecs
  ad_beta_np := [];
  for i in [1..dimN] do
    col := Coefficients(Basis(Subspace(L, e_vecs), e_vecs), v * e_vecs[i]);
    Add(ad_beta_np, col);
  od;
  ad_beta_np := TransposedMat(ad_beta_np);
  if DeterminantMat(ad_beta_np) = 0 then
    Error("Expected ad_beta|_{n_+} to be invertible for regular beta");
  fi;
  inv_np := Inverse(ad_beta_np);

  # Cartan vielbeins E_i^+ = (ad_beta|_{n_+})^{-1} (ad_{h_i}|_{n_+})
  E_cartan := [];
  for i in [1..rank_n] do
    col := [];
    for j in [1..dimN] do
      Add(col, Coefficients(Basis(Subspace(L, e_vecs), e_vecs), h_vecs[i] * e_vecs[j]));
    od;
    Add(E_cartan, inv_np * TransposedMat(col));
  od;

  # Euler trace: sum beta_i Tr(E_i^+) = dim(n_+)
  tr_euler := 0;
  for i in [1..rank_n] do
    tr_euler := tr_euler + beta_coords[i] * TraceMat(E_cartan[i]);
  od;
  if tr_euler <> dimN then
    Error("Euler trace identity failed on n_+");
  fi;

  # Cartan-root Koszul metric g_{ij} = Tr(E_i^+ E_j^+)
  g_cartan := List([1..rank_n], i -> List([1..rank_n], j -> TraceMat(E_cartan[i] * E_cartan[j])));
  det_g := DeterminantMat(g_cartan);
  if det_g <= 0 or g_cartan[1][1] <= 0 then
    Error("Expected strictly positive-definite Cartan-root Koszul metric on n_+");
  fi;
  Print("[GAP] sl(", rank_n + 1, "): dim=", dimL, ", dim(n_+)=", dimN,
        ", rank(ad_beta)=", RankMat(ad_beta), ", det(g_cartan)=", det_g, " > 0 PASS\n");
end;

VerifySymConeCurvature := function(n, X, U, V, W)
  local Y, T_op, Gamma, dU_Y, dV_Y, dU_G, dV_G, R_frechet,
        R_comm, tw_UV, R_triple, bianchi, sec, basis, i, j, m,
        M, g_bkm, dets, k, subM;

  Y := Inverse(X);

  # Build symmetric basis
  basis := [];
  for i in [1..n] do
    M := NullMat(n, n, Rationals);
    M[i][i] := 1;
    Add(basis, M);
  od;
  for i in [1..n] do
    for j in [i+1..n] do
      M := NullMat(n, n, Rationals);
      M[i][j] := 1; M[j][i] := 1;
      Add(basis, M);
    od;
  od;
  m := Length(basis);

  # BKM / Dikin metric g_{ab} = Tr(Y U_a Y U_b) = Tr((Y U_a)(Y U_b))
  g_bkm := List([1..m], a -> List([1..m], b -> TraceMat(Y * basis[a] * Y * basis[b])));
  for k in [1..m] do
    subM := List([1..k], r -> List([1..k], c -> g_bkm[r][c]));
    if DeterminantMat(subM) <= 0 then
      Error("Expected BKM metric to be strictly positive definite");
    fi;
  od;

  T_op := function(Ymat, A, B)
    return A * Ymat * B + B * Ymat * A;
  end;
  Gamma := function(Ymat, A, B)
    return (-1/2) * T_op(Ymat, A, B);
  end;

  dU_Y := -Y * U * Y;
  dV_Y := -Y * V * Y;
  dU_G := Gamma(dU_Y, V, W);
  dV_G := Gamma(dV_Y, U, W);
  R_frechet := dU_G - dV_G + Gamma(Y, U, Gamma(Y, V, W)) - Gamma(Y, V, Gamma(Y, U, W));
  R_comm := (-1/4) * (T_op(Y, U, T_op(Y, V, W)) - T_op(Y, V, T_op(Y, U, W)));
  tw_UV := U * Y * V - V * Y * U;
  R_triple := (-1/4) * (tw_UV * Y * W - W * Y * tw_UV);

  if R_frechet <> R_comm or R_frechet <> R_triple then
    Error("Riemann curvature Shima-Koszul identity failed");
  fi;

  # Sectional curvature <R(U,V)V, U>_X = Tr(Y * R(U,V)V * Y * U) < 0
  sec := TraceMat(Y * ((-1/4) * (tw_UV * Y * V - V * Y * tw_UV)) * Y * U);
  if sec >= 0 then
    Error("Expected strictly negative sectional curvature for non-commuting pair");
  fi;
  Print("[GAP] Sym^+(", n, "): BKM PD (m=", m, "), R=-(1/4)[T_U,T_V], sec_curv=", sec, " < 0 PASS\n");
end;

VerifyLieNilradical(1, [2]);
VerifyLieNilradical(2, [3, 2]);
VerifySymConeCurvature(2, [[3, 1], [1, 2]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[2, 1], [1, 1]]);
VerifySymConeCurvature(3, [[4, 1, 0], [1, 3, 1], [0, 1, 2]],
                          [[1, 0, 1], [0, -1, 0], [1, 0, 0]],
                          [[0, 1, 0], [1, 0, -1], [0, -1, 2]],
                          [[2, -1, 1], [-1, 1, 0], [1, 0, 3]]);
Print("R2_VIELBEIN_GAP_ALL_PASS\n");
QUIT;
