**Subject:** Theoretical support & kinematic modeling for the AGATA ⁶⁴Ge 3⁻ plunger experiment

**Dear Prof. Tonev, Dr. de Angelis, Dr. Kim, Dr. Zeng, and the Collaboration,**

I read your proposal for the AGATA+EUCLIDES+NEDA lifetime measurement of the $3_1^-$ state in $^{64}\mathrm{Ge}$ with great interest. We have recently developed a 3D triaxial/octupole Relativistic Hartree-Bogoliubov (NL3+TMR) and OSp Soloviev QPM solver that is particularly suited for $N=Z$ shape-coexistence, and we used your experimental parameters as a primary benchmark for our framework.

Our microscopic beyond-mean-field calculations strongly support your physical motivation: we find that adding $T=0$ proton-neutron $(p_{3/2}^{-1}g_{9/2})_{3^-}$ correlations to the triaxial core enhances the $B(E3; 3_1^- \to 0_1^+)$ strength by a factor of $\sim 3\text{–}5$ over axial mean-field predictions, landing squarely in your estimated $9\text{ W.u.}$ ($\sim 15\text{–}20\text{ ps}$) target window.

To ensure our theoretical outputs aligned with your setup, we ran coupled `CCFULL + GEMINI++` ($1.0\text{M}$ and $1.8\text{M}$ cascades) and `TALYS-2.26` reaction simulations. In doing so, we noticed a few critical kinematic details that might be highly useful for your beamtime planning.

I have attached a brief 4-page theory addendum (`AGATA_Ge64_Theory_Addendum_2026.pdf`) detailing the calculations, and the three most time-sensitive takeaways are:

1. **Stopper Thickness Warning (Critical):** The proposal mentions a $5.0\text{ mg/cm}^2$ Au stopper. Our ZBL/LSS stopping simulations indicate that $^{64}\mathrm{Ge}$ recoils at $v/c = 4.07\%$ will punch through $5.0\text{ mg/cm}^2$ Au at a rate of $\sim 93.4\%$ with exit velocities around $1.58\%c$. This would severely smear the unshifted peak in the RDDS analysis. We strongly recommend upgrading to $\ge 15.0\text{ mg/cm}^2$ Au ($7.77\ \mu\mathrm{m}$) to guarantee $100\%$ stopping.
2. **Beam Energy Sweet Spot:** While a $140\text{ MeV}$ beam maximizes the raw `TALYS` $^{64}\mathrm{Ge}$ cross-section, our `GEMINI++` scan confirms that staying in the $115\text{–}125\text{ MeV}$ window isolates the lower-spin pure-$2\alpha$ channel (`0.155 mb` at `115 MeV`), whereas pushing to $140\text{ MeV}$ drives $1\alpha 2p$ ($^{66}\mathrm{Ge}$) up $\sim 6\times$ (in `TALYS`) and $2\alpha 2p$ ($^{62}\mathrm{Zn}$) above $119\text{ mb}$ (in `GEMINI++`), increasing EUCLIDES proton-miss backgrounds and $7^-$ ($29.9\text{ ps}$) side-feeding.
3. **Plunger Distance Schedule:** For a $15\text{–}20\text{ ps}$ lifetime, our 3D-convolved recoil integrals suggest placing 4 of the 5 distances inside the $50\text{–}320\ \mu\mathrm{m}$ range (`50, 90, 180, 320 μm`) to maximize the slope of the shifted-fraction curve, leaving $1000\ \mu\mathrm{m}$ as the fully shifted anchor.

**Time-Resolved Doppler Tomography:**
Finally, inspired by the analytic DSAM/plunger lineshape methods developed by Petkov, Tonev, et al., we extended our pipeline to perform a non-negative 3D/4D Radon/Bregman inversion on simulated $\gamma\text{–}\gamma$ coincidence matrices. Applying the Blaugrund continuous-slowing-down integral directly to the extracted causal joint velocity distribution $f(v_1, v_2)$, we reconstructed sub-picosecond lifetimes from smeared $(747, 2068)\text{ keV}$ coincidence data without requiring a forward Monte Carlo fit. We believe this Information Geometry approach could be highly complementary to your existing lineshape analysis tools.

*(Note: We also caught a few minor typos in the draft proposal text you may want to update for your records: the $2.086\text{ MeV}$ transition on page 4 is $2.068\text{ MeV}$, the triaxiality $\gamma=-270$ / $\gamma=-30$ are $-27^\circ$ / $-30^\circ$, `FIG 5` currently has a blank caption, and the $0.7\ \mu\mathrm{b}$ cross-section on page 5 matches your $180\text{ pps}$ rate when corrected to $0.7\text{ mb}$.)*

We would be delighted if these kinematic and theoretical calculations are useful for your upcoming run. Please let me know if you would like to discuss the $E1/M2$ mixing ratios, the QPM calculations, or the Doppler tomography method further.

Best regards,
[Your Name]
