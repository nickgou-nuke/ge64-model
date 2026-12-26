#!/bin/sh
# export OMP_STACKSIZE=1g
export GFORTRAN_UNBUFFERED_PRECONNECTED=y
# ulimit -s unlimited

# ---------- Ge64 KSHELL J-projected states ----------
echo "start running log_Ge64_0p.txt ..."
cat > Ge64_0p.input <<EOF
&input
  beta_cm = 0.0
  eff_charge = 1.5, 0.5, 
  fn_int = "Ge64_Ni56core_fpg92.snt"
  fn_ptn = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_save_wave = "Ge64_0p.wav"
  gl = 1.0, 0.0, 
  gs = 3.91, -2.678, 
  hw_type = 1
  is_double_j = .true.
  max_lanc_vec = 200
  maxiter = 300
  mode_lv_hdd = 0
  mtot = 0
  n_block = 0
  n_eigen = 4
  n_restart_vec = 15
&end
EOF
nice ./kshell.exe Ge64_0p.input > log_Ge64_0p.txt 2>&1

rm -f tmp_snapshot_Ge64_Ge64_Ni56core_fpg92_p.ptn_0_* tmp_lv_Ge64_Ge64_Ni56core_fpg92_p.ptn_0_* Ge64_0p.input

echo "start running log_Ge64_2p.txt ..."
cat > Ge64_2p.input <<EOF
&input
  beta_cm = 0.0
  eff_charge = 1.5, 0.5, 
  fn_int = "Ge64_Ni56core_fpg92.snt"
  fn_ptn = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_save_wave = "Ge64_2p.wav"
  gl = 1.0, 0.0, 
  gs = 3.91, -2.678, 
  hw_type = 1
  is_double_j = .true.
  max_lanc_vec = 200
  maxiter = 300
  mode_lv_hdd = 0
  mtot = 4
  n_block = 0
  n_eigen = 4
  n_restart_vec = 15
&end
EOF
nice ./kshell.exe Ge64_2p.input > log_Ge64_2p.txt 2>&1

rm -f tmp_snapshot_Ge64_Ge64_Ni56core_fpg92_p.ptn_4_* tmp_lv_Ge64_Ge64_Ni56core_fpg92_p.ptn_4_* Ge64_2p.input

echo "start running log_Ge64_4p.txt ..."
cat > Ge64_4p.input <<EOF
&input
  beta_cm = 0.0
  eff_charge = 1.5, 0.5, 
  fn_int = "Ge64_Ni56core_fpg92.snt"
  fn_ptn = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_save_wave = "Ge64_4p.wav"
  gl = 1.0, 0.0, 
  gs = 3.91, -2.678, 
  hw_type = 1
  is_double_j = .true.
  max_lanc_vec = 200
  maxiter = 300
  mode_lv_hdd = 0
  mtot = 8
  n_block = 0
  n_eigen = 4
  n_restart_vec = 15
&end
EOF
nice ./kshell.exe Ge64_4p.input > log_Ge64_4p.txt 2>&1

rm -f tmp_snapshot_Ge64_Ge64_Ni56core_fpg92_p.ptn_8_* tmp_lv_Ge64_Ge64_Ni56core_fpg92_p.ptn_8_* Ge64_4p.input

echo "start running log_Ge64_6p.txt ..."
cat > Ge64_6p.input <<EOF
&input
  beta_cm = 0.0
  eff_charge = 1.5, 0.5, 
  fn_int = "Ge64_Ni56core_fpg92.snt"
  fn_ptn = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_save_wave = "Ge64_6p.wav"
  gl = 1.0, 0.0, 
  gs = 3.91, -2.678, 
  hw_type = 1
  is_double_j = .true.
  max_lanc_vec = 200
  maxiter = 300
  mode_lv_hdd = 0
  mtot = 12
  n_block = 0
  n_eigen = 2
  n_restart_vec = 15
&end
EOF
nice ./kshell.exe Ge64_6p.input > log_Ge64_6p.txt 2>&1

rm -f tmp_snapshot_Ge64_Ge64_Ni56core_fpg92_p.ptn_12_* tmp_lv_Ge64_Ge64_Ni56core_fpg92_p.ptn_12_* Ge64_6p.input

echo "start running log_Ge64_8p.txt ..."
cat > Ge64_8p.input <<EOF
&input
  beta_cm = 0.0
  eff_charge = 1.5, 0.5, 
  fn_int = "Ge64_Ni56core_fpg92.snt"
  fn_ptn = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_save_wave = "Ge64_8p.wav"
  gl = 1.0, 0.0, 
  gs = 3.91, -2.678, 
  hw_type = 1
  is_double_j = .true.
  max_lanc_vec = 200
  maxiter = 300
  mode_lv_hdd = 0
  mtot = 16
  n_block = 0
  n_eigen = 2
  n_restart_vec = 15
&end
EOF
nice ./kshell.exe Ge64_8p.input > log_Ge64_8p.txt 2>&1

rm -f tmp_snapshot_Ge64_Ge64_Ni56core_fpg92_p.ptn_16_* tmp_lv_Ge64_Ge64_Ni56core_fpg92_p.ptn_16_* Ge64_8p.input

echo "start running log_Ge64_3m.txt ..."
cat > Ge64_3m.input <<EOF
&input
  beta_cm = 0.0
  eff_charge = 1.5, 0.5, 
  fn_int = "Ge64_Ni56core_fpg92.snt"
  fn_ptn = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_save_wave = "Ge64_3m.wav"
  gl = 1.0, 0.0, 
  gs = 3.91, -2.678, 
  hw_type = 1
  is_double_j = .true.
  max_lanc_vec = 200
  maxiter = 300
  mode_lv_hdd = 0
  mtot = 6
  n_block = 0
  n_eigen = 3
  n_restart_vec = 15
&end
EOF
nice ./kshell.exe Ge64_3m.input > log_Ge64_3m.txt 2>&1

rm -f tmp_snapshot_Ge64_Ge64_Ni56core_fpg92_n.ptn_6_* tmp_lv_Ge64_Ge64_Ni56core_fpg92_n.ptn_6_* Ge64_3m.input

echo "start running log_Ge64_5m.txt ..."
cat > Ge64_5m.input <<EOF
&input
  beta_cm = 0.0
  eff_charge = 1.5, 0.5, 
  fn_int = "Ge64_Ni56core_fpg92.snt"
  fn_ptn = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_save_wave = "Ge64_5m.wav"
  gl = 1.0, 0.0, 
  gs = 3.91, -2.678, 
  hw_type = 1
  is_double_j = .true.
  max_lanc_vec = 200
  maxiter = 300
  mode_lv_hdd = 0
  mtot = 10
  n_block = 0
  n_eigen = 3
  n_restart_vec = 15
&end
EOF
nice ./kshell.exe Ge64_5m.input > log_Ge64_5m.txt 2>&1

rm -f tmp_snapshot_Ge64_Ge64_Ni56core_fpg92_n.ptn_10_* tmp_lv_Ge64_Ge64_Ni56core_fpg92_n.ptn_10_* Ge64_5m.input

echo "start running log_Ge64_7m.txt ..."
cat > Ge64_7m.input <<EOF
&input
  beta_cm = 0.0
  eff_charge = 1.5, 0.5, 
  fn_int = "Ge64_Ni56core_fpg92.snt"
  fn_ptn = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_save_wave = "Ge64_7m.wav"
  gl = 1.0, 0.0, 
  gs = 3.91, -2.678, 
  hw_type = 1
  is_double_j = .true.
  max_lanc_vec = 200
  maxiter = 300
  mode_lv_hdd = 0
  mtot = 14
  n_block = 0
  n_eigen = 2
  n_restart_vec = 15
&end
EOF
nice ./kshell.exe Ge64_7m.input > log_Ge64_7m.txt 2>&1

rm -f tmp_snapshot_Ge64_Ge64_Ni56core_fpg92_n.ptn_14_* tmp_lv_Ge64_Ge64_Ni56core_fpg92_n.ptn_14_* Ge64_7m.input

echo "start running log_Ge64_9m.txt ..."
cat > Ge64_9m.input <<EOF
&input
  beta_cm = 0.0
  eff_charge = 1.5, 0.5, 
  fn_int = "Ge64_Ni56core_fpg92.snt"
  fn_ptn = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_save_wave = "Ge64_9m.wav"
  gl = 1.0, 0.0, 
  gs = 3.91, -2.678, 
  hw_type = 1
  is_double_j = .true.
  max_lanc_vec = 200
  maxiter = 300
  mode_lv_hdd = 0
  mtot = 18
  n_block = 0
  n_eigen = 2
  n_restart_vec = 15
&end
EOF
nice ./kshell.exe Ge64_9m.input > log_Ge64_9m.txt 2>&1

rm -f tmp_snapshot_Ge64_Ge64_Ni56core_fpg92_n.ptn_18_* tmp_lv_Ge64_Ge64_Ni56core_fpg92_n.ptn_18_* Ge64_9m.input

echo "start running log_Ge64_tr_0p_2p.txt ..."
cat > Ge64_tr_0p_2p.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_load_wave_l = "Ge64_0p.wav"
  fn_load_wave_r = "Ge64_2p.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_0p_2p.input > log_Ge64_tr_0p_2p.txt 2>&1

rm -f Ge64_tr_0p_2p.input

echo "start running log_Ge64_tr_2p_4p.txt ..."
cat > Ge64_tr_2p_4p.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_load_wave_l = "Ge64_2p.wav"
  fn_load_wave_r = "Ge64_4p.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_2p_4p.input > log_Ge64_tr_2p_4p.txt 2>&1

rm -f Ge64_tr_2p_4p.input

echo "start running log_Ge64_tr_4p_6p.txt ..."
cat > Ge64_tr_4p_6p.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_load_wave_l = "Ge64_4p.wav"
  fn_load_wave_r = "Ge64_6p.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_4p_6p.input > log_Ge64_tr_4p_6p.txt 2>&1

rm -f Ge64_tr_4p_6p.input

echo "start running log_Ge64_tr_6p_8p.txt ..."
cat > Ge64_tr_6p_8p.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_load_wave_l = "Ge64_6p.wav"
  fn_load_wave_r = "Ge64_8p.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_6p_8p.input > log_Ge64_tr_6p_8p.txt 2>&1

rm -f Ge64_tr_6p_8p.input

echo "start running log_Ge64_tr_3m_5m.txt ..."
cat > Ge64_tr_3m_5m.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_load_wave_l = "Ge64_3m.wav"
  fn_load_wave_r = "Ge64_5m.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_3m_5m.input > log_Ge64_tr_3m_5m.txt 2>&1

rm -f Ge64_tr_3m_5m.input

echo "start running log_Ge64_tr_5m_7m.txt ..."
cat > Ge64_tr_5m_7m.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_load_wave_l = "Ge64_5m.wav"
  fn_load_wave_r = "Ge64_7m.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_5m_7m.input > log_Ge64_tr_5m_7m.txt 2>&1

rm -f Ge64_tr_5m_7m.input

echo "start running log_Ge64_tr_7m_9m.txt ..."
cat > Ge64_tr_7m_9m.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_load_wave_l = "Ge64_7m.wav"
  fn_load_wave_r = "Ge64_9m.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_7m_9m.input > log_Ge64_tr_7m_9m.txt 2>&1

rm -f Ge64_tr_7m_9m.input

echo "start running log_Ge64_tr_3m_2p.txt ..."
cat > Ge64_tr_3m_2p.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_load_wave_l = "Ge64_3m.wav"
  fn_load_wave_r = "Ge64_2p.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_3m_2p.input > log_Ge64_tr_3m_2p.txt 2>&1

rm -f Ge64_tr_3m_2p.input

echo "start running log_Ge64_tr_5m_4p.txt ..."
cat > Ge64_tr_5m_4p.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_load_wave_l = "Ge64_5m.wav"
  fn_load_wave_r = "Ge64_4p.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_5m_4p.input > log_Ge64_tr_5m_4p.txt 2>&1

rm -f Ge64_tr_5m_4p.input

echo "start running log_Ge64_tr_7m_6p.txt ..."
cat > Ge64_tr_7m_6p.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_load_wave_l = "Ge64_7m.wav"
  fn_load_wave_r = "Ge64_6p.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_7m_6p.input > log_Ge64_tr_7m_6p.txt 2>&1

rm -f Ge64_tr_7m_6p.input

echo "start running log_Ge64_tr_9m_8p.txt ..."
cat > Ge64_tr_9m_8p.input <<EOF
&input
  fn_int   = "Ge64_Ni56core_fpg92.snt"
  fn_ptn_l = "Ge64_Ge64_Ni56core_fpg92_n.ptn"
  fn_ptn_r = "Ge64_Ge64_Ni56core_fpg92_p.ptn"
  fn_load_wave_l = "Ge64_9m.wav"
  fn_load_wave_r = "Ge64_8p.wav"
  hw_type = 1
  eff_charge = 1.5, 0.5
  gl = 1.0, 0.0
  gs = 3.91, -2.678
&end
EOF
nice /home/goutev/kshell/bin/transit.exe Ge64_tr_9m_8p.input > log_Ge64_tr_9m_8p.txt 2>&1

rm -f Ge64_tr_9m_8p.input

echo "Finished computing Ge64"
echo
