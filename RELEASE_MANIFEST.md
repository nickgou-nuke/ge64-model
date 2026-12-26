# Release Manifest — InfoGeometry / `ge64-model` Unified Nuclear Many-Body Engine

- **License:** Apache License, Version 2.0 ([LICENSE](LICENSE))
- **Provenance & Data Notices:** [NOTICE](NOTICE)
- **Lean 4.36.0 HEAD:** `0e488204065a17001bcca9722d6664765a1a7929` (`LEAN_PASS=55/68`, `QUEUED_BUILD=9`, `JULIA_PASS=81/81`, `DUP_COUNT=0`)
- **Manuscripts & Addenda:**
  - [paper/cpc_manuscript.pdf](paper/cpc_manuscript.pdf) (22 pages, `774893` bytes, `0` warnings)
  - [paper/x925_ozaki_paper.pdf](paper/x925_ozaki_paper.pdf) (7 pages, `271449` bytes, `0` warnings / `0` overfull `\hbox`)
  - [paper/AGATA_Ge64_Theory_Addendum_2026.pdf](paper/AGATA_Ge64_Theory_Addendum_2026.pdf) (4 pages, `518202` bytes, `0` warnings / `0` overfull `\hbox`)
  - [paper/EMAIL_TO_TONEV_COLLABORATION.md](paper/EMAIL_TO_TONEV_COLLABORATION.md) | [GITHUB_RELEASE_v1.0.0.md](GITHUB_RELEASE_v1.0.0.md) | [.zenodo.json](.zenodo.json)
- **Architecture & Benchmark Catalog:** [ARCHITECTURE_AND_BENCHMARKS.md](ARCHITECTURE_AND_BENCHMARKS.md)
- **Cross-Repo Epistemic Map & Verifier:** [UNIFIED_FRAMEWORK_EPISTEMIC_MAP.md](UNIFIED_FRAMEWORK_EPISTEMIC_MAP.md), [epistemic_compile_verify.py](epistemic_compile_verify.py)

---

## 1. Reproducible Driver Commands (NVIDIA GB10 / Julia `ge64-model`)

Run all commands from `/home/goutev/ge64-model` (`julia --project=.`):

| Suite | Driver Command | Output Report | Pass Token |
| :--- | :--- | :--- | :--- |
| 1. `audit_amp_gcm_3d` | `julia --project=. audit_amp_gcm_3d.jl` | `runs/amp_gcm_3d_audit_report.txt` | `ALL_AMP_GCM_AUDIT_CHECKS_PASSED` |
| 2. `ge64_quadrupole_gcm` | `julia --project=. ge64_quadrupole_gcm_gamma_soft.jl` | `runs/ge64_quadrupole_gcm_report.txt` | `GE64_QUADRUPOLE_GCM_COMPLETED` |
| 3. `dirac_walecka_chiral_fmd` | `julia --project=. dirac_walecka_chiral_fmd.jl > runs/dirac_walecka_chiral_fmd_report.txt` | `runs/dirac_walecka_chiral_fmd_report.txt` | `ALL_DIRAC_WALECKA_CHIRAL_FMD_TESTS_PASSED` |
| 4. `dirac_walecka_rmf_rhb` | `julia --project=. dirac_walecka_rmf_rhb_gb10.jl` | `runs/dirac_walecka_rmf_rhb_report.txt` | `ALL_DIRAC_WALECKA_RMF_RHB_CHECKS_PASSED` |
| 5. `fmd_sinkhorn` | `julia --project=. fmd_sinkhorn_engine.jl > runs/fmd_sinkhorn_report.txt` | `runs/fmd_sinkhorn_report.txt` | `ALL_FMD_SINKHORN_TESTS_PASSED` |
| 6. `gb10_moore_penrose_drazin` | `julia --project=. gb10_moore_penrose_drazin_ozaki2.jl` | `runs/gb10_moore_penrose_drazin_report.txt` | `ALL_GB10_MP_DRAZIN_CHECKS_PASSED` |
| 7. `amp_gcm_3d_gb10_whiten` | `julia --project=. amp_gcm_3d_gb10_whiten_bridge.jl` | `runs/amp_gcm_3d_gb10_whiten_report.txt` | `ALL_AMP_GCM_GB10_WHITEN_CHECKS_PASSED` |
| 8. `dirac_walecka_axial_rhb` | `julia --project=. dirac_walecka_axial_rhb_gb10.jl` | `runs/dirac_walecka_axial_rhb_report.txt` | `ALL_DIRAC_WALECKA_AXIAL_RHB_CHECKS_PASSED` |
| 9. `amp_gcm_ca40_ge64_gb10` | `julia --project=. amp_gcm_ca40_ge64_gb10.jl` | `runs/amp_gcm_ca40_ge64_gb10_report.txt` | `ALL_CA40_GE64_AMP_GCM_GB10_CHECKS_PASSED` |
| 10. `krein_doubled_relativistic_rhb` | `julia --project=. krein_doubled_relativistic_rhb_gb10.jl` | `runs/krein_doubled_relativistic_rhb_report.txt` | `ALL_KREIN_DOUBLED_RHB_CHECKS_PASSED` |
| 11. `osp_supergrassmannian_berezinian` | `julia --project=. osp_supergrassmannian_berezinian_gb10.jl` | `runs/osp_supergrassmannian_berezinian_report.txt` | `ALL_OSP_SUPERGRASSMANNIAN_BEREZINIAN_CHECKS_PASSED` |
| 12. `dirac_walecka_tmr_separable_rhb` | `julia --project=. dirac_walecka_tmr_separable_rhb_gb10.jl` | `runs/dirac_walecka_tmr_separable_rhb_report.txt` | `ALL_DIRAC_WALECKA_TMR_SEPARABLE_RHB_CHECKS_PASSED` |
| 13. `soloviev_qpm_supergrassmannian` | `julia --project=. soloviev_qpm_supergrassmannian_ge64.jl` | `runs/soloviev_qpm_supergrassmannian_report.txt` | `ALL_SOLOVIEV_QPM_SUPERGRASSMANNIAN_CHECKS_PASSED` |
| 14. `ozaki_whiten_stress` | `julia --project=. benchmark_ozaki_whiten_stress.jl` | `runs/ozaki_whiten_stress_report.txt` | `ALL_OZAKI_WHITEN_STRESS_CHECKS_PASSED` |
| 15. `ca40_ge64_amp_gcm_ozaki_whiten` | `julia --project=. test_ca40_ge64_amp_gcm_ozaki_whiten.jl` | `runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt` | `ALL_CA40_GE64_AMP_GCM_OZAKI_CROSSCHECKS_PASSED` |
| 16. `radial_rhb_pb208_separable` | `julia --project=. radial_rhb_pb208_separable_gb10.jl` | `runs/radial_rhb_pb208_separable_report.txt` | `ALL_PB208_SEPARABLE_RHB_CHECKS_PASSED` |
| 17. `ca40_ge64_2n3n_amp_gcm` | `julia --project=. amp_gcm_ca40_ge64_2n3n_gb10.jl` | `runs/ca40_ge64_2n3n_amp_gcm_report.txt` | `ALL_CA40_GE64_2N3N_AMP_GCM_CHECKS_PASSED` |
| 18. `dirac_walecka_cylindrical_tmr_rhb` | `julia --project=. dirac_walecka_cylindrical_tmr_rhb_gb10.jl` | `runs/dirac_walecka_cylindrical_tmr_rhb_report.txt` | `ALL_CYLINDRICAL_TMR_NL3_RHB_CHECKS_PASSED` |
| 19. `triaxial_klein_plucker_tmr` | `julia --project=dmrg_env triaxial_klein_plucker_tmr_gb10.jl` | `runs/triaxial_klein_plucker_tmr_report.txt` | `ALL_TRIAXIAL_KLEIN_PLUCKER_TMR_GB10_PASSED` |
| 20. `radial_rhb_sn_chain_separable` | `julia --project=dmrg_env radial_rhb_sn_chain_separable_gb10.jl` | `runs/radial_rhb_sn_chain_separable_report.txt` | `ALL_SN_CHAIN_SEPARABLE_RHB_CHECKS_PASSED` |
| 21. `ca40_ge64_2n3n_triaxial_gcm` | `julia --project=dmrg_env amp_gcm_ca40_ge64_2n3n_triaxial_gcm_gb10.jl` | `runs/ca40_ge64_2n3n_triaxial_gcm_report.txt` | `ALL_CA40_GE64_2N3N_TRIAXIAL_GCM_CHECKS_PASSED` |
| 22. `octupole_rhb_amp_qpm` | `julia --project=. octupole_rhb_amp_qpm_gb10.jl` | `runs/octupole_rhb_amp_qpm_report.txt` | `ALL_OCTUPOLE_RHB_AMP_QPM_CHECKS_PASSED` |
| 23. `dirac_walecka_triaxial_nl3_tmr` | `julia --project=. dirac_walecka_triaxial_nl3_tmr_gb10.jl` | `runs/dirac_walecka_triaxial_nl3_tmr_report.txt` | `ALL_TRIAXIAL_NL3_TMR_RHB_CHECKS_PASSED` |
| 24. `causal_poset_archetypes` | `julia --project=. test_causal_poset_archetypes.jl` | `runs/causal_poset_archetypes_report.txt` | `ALL_CAUSAL_POSET_ARCHETYPES_PASSED` |
| 25. `ge64_qgt_berry_rmt` | `julia --project=. ge64_qgt_berry_rmt_gb10.jl` | `runs/ge64_qgt_berry_rmt_report.txt` | `ALL_GE64_QGT_BERRY_RMT_CHECKS_PASSED` |
| 26. `ge64_qgt_berry_rmt_crossover` | `julia --project=. ge64_qgt_berry_rmt_crossover_gb10.jl` | `runs/ge64_qgt_berry_rmt_crossover_report.txt` | `ALL_GE64_QGT_BERRY_RMT_CHECKS_PASSED` |
| 27. `ge64_majorana_constellation` | `julia --project=. ge64_majorana_constellation_gb10.jl` | `runs/ge64_majorana_constellation_report.txt` | `ALL_GE64_MAJORANA_CONSTELLATION_CHECKS_PASSED` |
| 28. `dirac_walecka_tetrahedral_td_nl3_tmr` | `julia --project=. dirac_walecka_tetrahedral_td_nl3_tmr_gb10.jl` | `runs/dirac_walecka_tetrahedral_td_nl3_tmr_report.txt` | `ALL_TETRAHEDRAL_TD_NL3_TMR_CHECKS_PASSED` |
| 29. `tetrahedral_td_double_group` | `julia --project=. tetrahedral_td_double_group_gb10.jl` | `runs/tetrahedral_td_double_group_report.txt` | `ALL_TETRAHEDRAL_TD_DOUBLE_GROUP_CHECKS_PASSED` |
| 30. `gdr_pdr_dicke_soloviev_qpm` | `julia --project=. gdr_pdr_dicke_soloviev_qpm_gb10.jl` | `runs/gdr_pdr_dicke_soloviev_qpm_report.txt` | `ALL_GDR_PDR_DICKE_QPM_CHECKS_PASSED` |
| 31. `dirac_walecka_gdr_pdr_drazin_qpm` | `julia --project=. dirac_walecka_gdr_pdr_drazin_qpm_gb10.jl` | `runs/dirac_walecka_gdr_pdr_drazin_qpm_report.txt` | `ALL_DIRAC_WALECKA_GDR_PDR_DRAZIN_QPM_PASSED` |
| 32. `gdr_pdr_drazin_polarizability_open_qpm` | `julia --project=. gdr_pdr_drazin_polarizability_open_qpm_gb10.jl` | `runs/gdr_pdr_drazin_polarizability_open_qpm_report.txt` | `ALL_GDR_PDR_DRAZIN_OPEN_QPM_PASSED` |
| 33. `dirac_walecka_kms_thermal_hot_gdr` | `julia --project=. dirac_walecka_kms_thermal_hot_gdr_gb10.jl` | `runs/dirac_walecka_kms_thermal_hot_gdr_report.txt` | `ALL_KMS_THERMAL_HOT_GDR_CHECKS_PASSED` |
| 34. `dirac_walecka_dual_fam_haydock_feast` | `julia --project=. dirac_walecka_dual_fam_haydock_feast_gb10.jl` | `runs/dirac_walecka_dual_fam_haydock_feast_report.txt` | `ALL_DUAL_FAM_HAYDOCK_FEAST_CHECKS_PASSED` |
| 35. `dirac_walecka_dikin_cayley_tdrhb` | `julia --project=. dirac_walecka_dikin_cayley_tdrhb_gb10.jl` | `runs/dirac_walecka_dikin_cayley_tdrhb_report.txt` | `ALL_DIKIN_CAYLEY_TDRHB_CHECKS_PASSED` |
| 36. `drazin_fitting_lawvere_schulz` | `julia --project=. test_drazin_fitting_lawvere_schulz.jl` | `runs/drazin_fitting_lawvere_schulz_report.txt` | `ALL_DRAZIN_FITTING_LAWVERE_SCHULZ_CHECKS_PASSED` |
| 37. `ozaki_cantor_profinite_peirce` | `julia --project=. test_ozaki_cantor_profinite_peirce.jl` | `runs/ozaki_cantor_profinite_peirce_report.txt` | `ALL_OZAKI_CANTOR_PROFINITE_PEIRCE_CHECKS_PASSED` |
| 38. `cuntz_o2_clifford55_car_tower` | `julia --project=. test_cuntz_o2_clifford55_car_tower.jl` | `runs/cuntz_o2_clifford55_car_tower_report.txt` | `ALL_CUNTZ_O2_CLIFFORD55_CAR_TOWER_CHECKS_PASSED` |
| 39. `dirac_walecka_fam_contour_haydock` | `julia --project=. dirac_walecka_fam_contour_haydock_gb10.jl` | `runs/dirac_walecka_fam_contour_haydock_report.txt` | `ALL_FAM_CONTOUR_HAYDOCK_CHECKS_PASSED` |
| 40. `dirac_walecka_dikin_kms_hot_rhb` | `julia --project=. dirac_walecka_dikin_kms_hot_rhb_gb10.jl` | `runs/dirac_walecka_dikin_kms_hot_rhb_report.txt` | `ALL_DIKIN_KMS_HOT_RHB_CHECKS_PASSED` |
| 41. `dirac_walecka_tetrahedral_td_majorana` | `julia --project=. dirac_walecka_tetrahedral_td_majorana_gb10.jl` | `runs/dirac_walecka_tetrahedral_td_majorana_report.txt` | `ALL_TETRAHEDRAL_TD_MAJORANA_CHECKS_PASSED` |
| 42. `dirac_walecka_dualfam_feast_tdrhb` | `julia --project=. dirac_walecka_dualfam_feast_tdrhb_gb10.jl` | `runs/dirac_walecka_dualfam_feast_tdrhb_report.txt` | `ALL_DUALFAM_FEAST_HAYDOCK_TDRHB_PASSED` |
| 43. `tdrhb_so2m_majorana_dualqgt` | `julia --project=. tdrhb_so2m_majorana_dualqgt_gb10.jl` | `runs/tdrhb_so2m_majorana_dualqgt_report.txt` | `ALL_TDRHB_SO2M_MAJORANA_DUALQGT_PASSED` |
| 44. `majorana_spin_coherent_su2` | `julia --project=. majorana_spin_coherent_su2_gb10.jl` | `runs/majorana_spin_coherent_su2_report.txt` | `ALL_MAJORANA_SPIN_COHERENT_SU2_PASSED` |
| 45. `bruno_majorana_aharonov_bohm` | `julia --project=. bruno_majorana_aharonov_bohm_gb10.jl` | `runs/bruno_majorana_aharonov_bohm_report.txt` | `ALL_BRUNO_MAJORANA_AHARONOV_BOHM_CHECKS_PASSED` |

Cross-repo verification command (`LEAN_PASS=56/61 QUEUED_BUILD=3 JULIA_PASS=45/45 DUP_COUNT=0`):
```bash
python3 /home/goutev/ge64-model/epistemic_compile_verify.py
```

---

## 2. Verified Artifact SHA-256 Checksums

| Artifact | SHA-256 Digest |
| :--- | :--- |
| `paper/cpc_manuscript.pdf` | `bcd0f05f8f434d9fa7d345422695e9ee6e442cb8455058c10bf9db946c8d45c9` |
| `paper/x925_ozaki_paper.pdf` | `04292f4917111fa78a5357bb0965f126211ed03bcf1aa5b21e74b653d8f79130` |
| `paper/AGATA_Ge64_Theory_Addendum_2026.pdf` | `ed8bc40b51a71e0b0d717ff8a3815fd0a398d289c07cb9974924497df725a8b8` |
| `runs/epistemic_compile_manifest.json` | `979445053b9786e682d29156945107df13bbebcf75cb213d3eafcf53fceb44fa` |
| `runs/ge64_agata_theory_support_note.md` | `48d69115b9706b34cba92b7954d148866efa348cd25187752fc0d578a10d1776` |
| `libx925_ozaki_gemm.so` | `5ee1988c41806e36da37d771af0d282d5da543bc0d8e2385cac0f93e6fe40658` |
| `runs/amp_gcm_3d_audit_report.txt` | `20dcd8de76414f72f0ed7f0f83ffedd762aaed68d239bbc08ddcf66b998890ec` |
| `runs/ge64_quadrupole_gcm_report.txt` | `08c1bb968d20f23d1cba2ad3fd14f0575514bf7a06bccb23807a6654d905a3e4` |
| `runs/dirac_walecka_chiral_fmd_report.txt` | `2ba932ab0789b9fb699bdd0a771c9674eab1e7b39eed5eabf9aea1687902c9a9` |
| `runs/dirac_walecka_rmf_rhb_report.txt` | `d05ec2e090ff849616b7f3a86fad6990f2f24a8cebe06065d95d1321c938a47c` |
| `runs/fmd_sinkhorn_report.txt` | `4a7bd63b69f05def7796889b6c484e2f8c628801e6952bc0b5322303ee1c038e` |
| `runs/gb10_moore_penrose_drazin_report.txt` | `df350e20ced7198319337895bf2131a757bbf914d4ebc04fa24475f82818ec2c` |
| `runs/amp_gcm_3d_gb10_whiten_report.txt` | `f3de6e0f199f08bbd08dd16d633e120486ea25d8dde9f8f587ea0d58e486d1e3` |
| `runs/dirac_walecka_axial_rhb_report.txt` | `d35df8d00b7179e1cfb81dd4784ddd742f1c4cc0de069ae44069fb0225518868` |
| `runs/amp_gcm_ca40_ge64_gb10_report.txt` | `22cb5b257f1b1ca0814a7e8c5c60180d29d13a18b426bab92bfaf58bb5804fee` |
| `runs/krein_doubled_relativistic_rhb_report.txt` | `f6735febc9da9393998051fd7877dde51da3dd6b29534d0b2879a49c18a92735` |
| `runs/osp_supergrassmannian_berezinian_report.txt` | `06b591151bd4bcec89d815d63a131fe25c36f08e9d61434c4d4e0b93f31c3942` |
| `runs/dirac_walecka_tmr_separable_rhb_report.txt` | `75eca90b0564201e19d8ff88674abc1b6a172b8fedbca0f36004877bbd1f75dc` |
| `runs/soloviev_qpm_supergrassmannian_report.txt` | `b7a55fd6b946476a2967b893d689c6befa131c2b6634296df8b04081ba063aeb` |
| `runs/ozaki_whiten_stress_report.txt` | `85e5a5d1c84f191e7fb543196189a8d35c00546ef13dfcb81e751eb80df4f921` |
| `runs/ca40_ge64_amp_gcm_ozaki_whiten_report.txt` | `ef557530e6fbe68a9befc457c469bfb943264437c4d0410cc386259c18acf13f` |
| `runs/radial_rhb_pb208_separable_report.txt` | `fb573f6a5c7f91bf770d285ff0a9e823fbf340cd3940122ea149cfbb0c2116c5` |
| `runs/ca40_ge64_2n3n_amp_gcm_report.txt` | `68e28dfcb58bf21e444dfa7959303b5e12e859111f7ae7c9796ab356e1b5ee57` |
| `runs/dirac_walecka_cylindrical_tmr_rhb_report.txt` | `4532965646404f55f991ce8058549ee98d97d2d6ba246c17de1c3260fdef9d98` |
| `runs/triaxial_klein_plucker_tmr_report.txt` | `884f269a395b435e01280b89bf492fa9b1319a88c4ac9f06e9b8f06645a31556` |
| `runs/radial_rhb_sn_chain_separable_report.txt` | `a9bc0dff485227e1ef9405e181de597988cf08e754b320ce1bc8ad89e93361ff` |
| `runs/ca40_ge64_2n3n_triaxial_gcm_report.txt` | `189511f01d097c92054f822248013e1f4a95265933fd011c39d111e1396b8e7a` |
| `runs/octupole_rhb_amp_qpm_report.txt` | `303d7df76a7025202f12b62bb71bd8353522bebdb13ee04cda1bc062ce149340` |
| `runs/dirac_walecka_triaxial_nl3_tmr_report.txt` | `3111556bddc4622e00e11fbe03be27e9f8da0dc4d1bb1d680485f378d0d8ccba` |
| `runs/causal_poset_archetypes_report.txt` | `b0687629fe390705d8027242bdf783bd54239afb11d55ca44b0116a7d3b31d93` |
| `runs/ge64_qgt_berry_rmt_report.txt` | `afcf335de4d294e0ecc9e8076ec36551b173a6b4ebf482c740c4bcd74e7037a7` |
| `runs/ge64_qgt_berry_rmt_crossover_report.txt` | `44c096b60c3440fdc076f34468337c44c3a655ea2da8fdc316e03afb23091457` |
| `runs/ge64_majorana_constellation_report.txt` | `6204d0a9fc9c6cdec181bd4b9121d8ee639aac135e8ad5c0a6c72c1b5e9c52c6` |
| `runs/dirac_walecka_tetrahedral_td_nl3_tmr_report.txt` | `678891599186d7ac8ee0663d3352912de7d567995a91b00abbe70f3191001063` |
| `runs/tetrahedral_td_double_group_report.txt` | `0d5303584b10df203786cdcf003fcc4481ad5871588e4da6e069a30118ea7e4c` |
| `runs/gdr_pdr_dicke_soloviev_qpm_report.txt` | `b1618fca7737f43d4383185afd2cd33faa900ea0b25c1fd5dadf5a0d0ed855c3` |
| `runs/dirac_walecka_gdr_pdr_drazin_qpm_report.txt` | `4688d2e227ce278e9cb08db4e8589a43fed1044b73842c960b272a0f9f7b70eb` |
| `runs/gdr_pdr_drazin_polarizability_open_qpm_report.txt` | `004ec31a6be5211f4c2d0eba6012e1f9f36d2f7b510db753868e410aeb38acb2` |
| `runs/dirac_walecka_kms_thermal_hot_gdr_report.txt` | `1b1ed957de823cf699556839c42de244d72482c4750d1f0e2e93e16b0756a857` |
| `runs/dirac_walecka_dual_fam_haydock_feast_report.txt` | `81884bb55958535e4381e8a327cef44fe4c624524dc1ce4f6c91507f29666569` |
| `runs/dirac_walecka_dikin_cayley_tdrhb_report.txt` | `891aa19b004e4659d9139cd98631b9acb11f5837434b2620109e26debfdefe77` |
| `runs/drazin_fitting_lawvere_schulz_report.txt` | `2087e6afa071fd18325989b61d0b1d26d04c86fb33ac5b94ada2a23a4e30fc99` |
| `runs/ozaki_cantor_profinite_peirce_report.txt` | `bcde8d1df8f2cbed2103f89acb1cd46fc51718f542e18b60b4931e53746ab785` |
| `runs/cuntz_o2_clifford55_car_tower_report.txt` | `e5617cb24fa34448e7ed55959323f461c2a681ae6cb612ba8557d333e295e299` |
| `runs/dirac_walecka_fam_contour_haydock_report.txt` | `0ee1813b3f4898fe6b4d4cda46d070f843d8f64e2d815cb3b22a1b040ae103a2` |
| `runs/dirac_walecka_dikin_kms_hot_rhb_report.txt` | `ea60d1278f8326b6269b582562bcb7ada1b92b1ad45dea4b4979fc3185b195ef` |
| `runs/dirac_walecka_tetrahedral_td_majorana_report.txt` | `b5784f0af390182030d41fc01f3f74160e54f665afc34347a73d6326491db2ad` |
| `runs/dirac_walecka_dualfam_feast_tdrhb_report.txt` | `dac8fbd413c776346fbc9aaa26ad43d5d364f7c1a56b38264632f5f06b993382` |
| `runs/tdrhb_so2m_majorana_dualqgt_report.txt` | `9c92c195d34ec3a61d9abf2d97c7c29f2940265843b296be73806160655e9bd4` |
| `runs/majorana_spin_coherent_su2_report.txt` | `498c5f95fb95a426f42c0567f1fce14cb4b493af55b65e18798fae0663a815b6` |
| `runs/bruno_majorana_aharonov_bohm_report.txt` | `27366fe431b5b2d46e5c1a0321d0fe6608513d2a9c1b5b96b902a5f2967ab46d` |
| `runs/x925_ozaki_cpu_gpu_report.txt` | `77d466c48ec0a95a9d4669a68bc978f7be902a5244eea3c8970015f4db93fca7` |
| `runs/ge64_agata_proposal_observables_report.txt` | `0526d61f6b070163339ea48567a79f23f8ee93760587ca294ea290231c442ca5` |
| `runs/agata_plunger_ge64_predictions_report.txt` | `942a842c362b194845a04a6dc28777b0c463304b6dd8f93d5dfcbf55b98d55fb` |
| `runs/as66_odd_odd_cranked_axis_flip_report.txt` | `e4e5208525d3015cfeba1814a5215737425f8dbde44e25e9cfdb9e52a23d08fa` |
| `runs/ge64_3minus_lifetime_e1m2_isospin_report.txt` | `f6a1e89e3bcd2420f7dd7f4342bcc36332f95379b735adf065de443f01df0dff` |
| `runs/agata_cascade_master_report.txt` | `413f9414183b8442383e009a69ab2dc99df2e1deba022b2bf69c5f53ea66a485` |
| `runs/agata_excitation_fom_scan_report.txt` | `adf0c5dbcc4c5a5a24320b151788593cfdf6f5c5f1caa7d2af5633f131ead4c8` |
| `runs/agata_stopping_euclides_leakage_report.txt` | `939e24a5f79a3d84b5c8fdb7d28149b865229a7e5da0a682a9fa3a4e37b1fc25` |
| `runs/agata_doppler_radon_sinkhorn_report.txt` | `59847a6f4514caf4d546a422f3616fcb5c847eacf4988c29c946e7d26b10c1af` |
| `runs/agata_4d_blaugrund_ddcm_tomography_report.txt` | `1feb61be33a99a99b4a5a0467e7e108676bcbbe3630f01f44156fe2bf15e34c4` |
| `runs/ge64_beam_energy_excitation_scan_report.txt` | `9bccfbcdc76c8f8b0a8fd1259b77e8239691f07f1f10dce4f8c2001439d3cf01` |
| `runs/agata_srim_euclides_dsam_report.txt` | `8d3ec5aa182fa98ac09f3b639e9abc506f7f43785c662177c41ef147ab4e4537` |
| `runs/hetero_dikin_tdhf_report.txt` | `713742a4e494fc9933d11f8541e700c520135b3b73515d9759aabd6208ec62a8` |
| `runs/ge64_gemini_exfn_105_145_report.txt` | `83711e0ec782bdc829e062b1ad485c4296ec79a5d719385354a452637b6b5ff7` |
| `runs/agata_doppler_sinkhorn_tomography_report.txt` | `9fe796afbfc598df2a06690e2952c6f2e7e6733245a19beb7a0194a92493bf53` |
| `runs/agata_blaugrund_4d_tomography_report.txt` | `452043756010dc9d1eddc23bef06630ddb52165aff3f18935f64f0af9e21f976` |
