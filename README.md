# SYK review: numerical scripts

Python scripts behind the figures and numerical checks of my review of the Sachdev–Ye–Kitaev model and its relatives.
The review itself (PDF) is on my homepage: https://lyfstefan.github.io/notes/

Every number quoted in the review as a numerical result comes from one of these scripts.
The table below is the script index of the review's appendix; the review's "Summary of numerical checks" says which comparison each script supports.

## Running

```bash
pip install -r requirements.txt
cd code
python sd_solver.py
```

Scripts are run from `code/`. Data files are written to `../figures/` (create it first: `mkdir -p figures`), and the figure scripts read them from there, so run the computation script of a chapter before its `*_figs.py`.
The data and figure files themselves (about 200 MB) are not in the repository. `publication_style.py` sets the figure style.
Run times in parentheses are for a laptop; the large exact-diagonalization runs (N ≥ 26) were done on a cluster.

## Scripts

| script | purpose |
| :--- | :--- |
| `sd_solver.py` | Euclidean Schwinger–Dyson solver, energy and free energy (seconds) |
| `realfreq_solver.py` | real-frequency solver, spectral functions (seconds to a minute) |
| `thermo_largeN.py`, `thermo_multi_q.py` | entropy by thermodynamic integration, $q=4,6,8$ (minutes) |
| `ed_syk.py`, `run_ed.py` | exact diagonalization, entropy, spacing ratios, form factor (minutes) |
| `lyapunov.py`, `lyapunov_q.py`, `lyapunov_inf.py`, `lyap_nobroad.py` | retarded-kernel Lyapunov exponents at finite coupling (with and without spectral broadening) and at $\beta=0$ (minutes) |
| `krylov_largeN.py`, `krylov_q.py`, `krylov_ed.py` | exact Lanczos coefficients and their finite-$N$ counterparts (seconds to minutes) |
| `largeq_check.py` | comparison of finite $q$ with the large-$q$ solution (minutes) |
| `dssyk_check.py` | chord moments, $q$-Hermite density, ED comparison (minutes) |
| `run_sff.py`, `sff_beta.py` | unfolded and unnormalized spectral form factors (minutes) |
| `chaos_integrable.py`, `syk24_thermo.py` | SYK$_4$+SYK$_2$ spacing ratios and thermodynamics (minutes) |
| `run_eth.py`, `eth_kms.py` | eigenstate thermalization tests (minutes) |
| `spec_inf.py`, `spec_T.py` | finite-$N$ spectral functions versus large $N$ (minutes) |
| `gtau_T0.py`, `g_half_ed.py`, `gtau_profile.py` | finite-$N$ propagators versus the exact Schwarzian (minutes) |
| `schwarzian_corr.py` | exact Schwarzian two-point function (seconds to minutes) |
| `ed_size.py` | operator size from exact diagonalization (minutes) |
| `brownian_size.py` | operator-size master equation of Brownian SYK (seconds) |
| `kb_quench.py`, `kb_equil.py` | Kadanoff–Baym thermalization from a product state (minutes) |
| `mq_solver.py`, `mq_free.py` | Maldacena–Qi model: gap, hysteresis, free energies (minutes) |
| `susy_ed.py`, `susy_sd.py` | supersymmetric SYK: exact diagonalization and large $N$ (minutes) |
| `csyk_solver.py`, `csyk_maxwell.py`, `csyk_phase.py` | complex SYK: Luttinger relation, Maxwell relation, first-order transition (minutes) |
| `lattice_transport.py` | resistivity of SYK lattices (minutes) |
| `ysyk_solver.py`, `ysyk_pairing.py` | Yukawa–SYK normal state and linearized gap equation (minutes) |
| `flavor_sd.py`, `flavor_free.py` | two-flavor SYK dimensions and free energies (minutes) |
| `derivation_checks.py` | checks of the derivations appendix: $k_c$, $k_R$, JT genus expansion and Airy edge, sine kernel (seconds) |
| `jt_checks.py`, `liouville_checks.py` | symbolic and numerical checks of the JT-gravity chapter and the Liouville section (seconds) |
| `thermo_highT.py`, `page_check.py` | high-temperature series; Page value vs. random states and SYK eigenstates (minutes) |
| `kondo_largeN.py` | large-$N$ overscreened Kondo impurity, exponent $2\Delta_f=1/(1+\gamma)$ (minutes) |
| `sparse_scan.py`, `nonherm_scan.py`, `nonherm_refs.py` | sparse and non-Hermitian SYK level statistics (tens of minutes) |
| `sy_local.py` | local spin dynamics of the Sachdev–Ye magnet (minutes) |
| `csyk_sector.py`, `csyk_fixedQ_ed.py` | complex SYK in fixed-charge sectors, normal-ordered and antisymmetrized (15 min on 8 cores) |
| `csyk_largeN_K.py`, `csyk_largeN_T.py`, `csyk_finiteN_analysis.py` | compressibility $K(T)$, $(\partial s/\partial\mathcal Q)_T$, comparison with ED (minutes) |
| `lindblad_syk.py`, `lindblad_runs.py` | Lindbladian SYK on operator space: $C(t)$ and Liouvillian spectra (50 min on 16 cores) |
| `lindblad_analysis.py`, `lindblad_poles.py` | damped Volterra equation and its Laplace-transform poles (minutes) |
| `chain_vb.py`, `chain_vb_analysis.py` | retarded kernel at finite $\beta J$, chaos front of the SYK chain (minutes, 7 cores) |
| `ysyk_realfreq.py`, `ysyk_realfreq_runs.py`, `ysyk_rf_analysis.py` | real-frequency Yukawa–SYK normal state, $\omega/T$ scaling (1 h) |
| `ysyk_sc_realfreq.py`, `ysyk_sc_runs.py` | real-axis Nambu–Eliashberg solution, gap function and density of states (30 min) |
| `strange_metal.py` | thermal mass, decay rate and resistivity of the random-coupling Yukawa model (minutes) |
| `tensor_ed.py` | exact diagonalization of the $O(N)^3$ tensor model, $N=2,3$, with Casimirs (10 min) |
| `csyk_largeq.py`, `csyk_largeq_mu.py` | complex SYK at $q=8,16,32$ and finite charge versus the large-$q$ solution (10 min) |
| `csyk_gamma.py` | fixed-charge energy and specific-heat coefficient of complex SYK, Richardson-extrapolated in the grid (30 min) |
| `c_ysyk2d_*.py` (4 scripts) | Two-dimensional Yukawa–SYK model: thermal mass, self-energies, resistivity, optical conductivity, specific heat (minutes) |
| `c_dot_*.py` (6 scripts) | SYK quantum dots: tunneling conductance, coherence crossover, Coulomb blockade, thermopower (minutes) |
| `c_gamma_*.py` (8 scripts) | Gamma model of quantum-critical pairing: critical $N$, $T_c$, first-Matsubara rule, nonlinear gap (minutes) |
| `c_magneto_*.py` (9 scripts) | Magnetotransport in SYK lattices: Kubo–Bastin Hall conductivity, magnetoresistance, effective-medium theory, Nernst response (minutes) |
| `c_ysth_*.py` (6 scripts) | Yukawa–SYK thermodynamics: free-energy functional, residual entropy, first-order pairing transition (25 min) |
| `c_scsyk_*.py` (11 scripts) | Spinful SYK with attraction: pairing ensembles, Cooper logarithm, first-order transition, spectra, Josephson coupling (minutes) |
| `c_krylovT_*.py` (6 scripts) | Finite-temperature Lanczos coefficients and Krylov complexity: broadening-free real-frequency solver, Stieltjes procedure, ED check (minutes) |
| `c_tj_*.py` (5 scripts) | Random t–J model: slave-particle saddle point, scaling exponents, Luttinger relations, small-cluster ED (minutes) |
| `c_bath_*.py` (6 scripts) | SYK coupled to a bath: energy current, conformal cooling law, Kadanoff–Baym runs, evaporation analogy (20 min) |
| `c_q2_*.py` (8 scripts) | The q=2 model at finite N: exact spectra, Poisson statistics, exact spectral form factor, dynamics, Gaussian-state entanglement (minutes) |
| `c_fock_*.py` (5 scripts) | Chaos-to-integrability crossover of SYK4 + kappa SYK2 in the Fock basis: level statistics, IPR, Thouless time (20 min) |
| `c_glass_*.py` (6 scripts) | Glassiness in SYK-type models: annealed bound, replica stability criterion, ED of Majorana and Pauli-string models (30 min) |
| `c_kondolat_*.py` (8 scripts) | SYK Kondo lattice: Read–Newns saddle with SY spinons, Luttinger counts, Kondo breakdown, multichannel limit (30 min) |
| `c_ysyksc_*.py` (6 scripts) | Superconducting 2d Yukawa–SYK model: Eliashberg $T_c$ with the random coupling as glue or pair breaker, gap, superfluid stiffness, BKT (30 min) |
| `c_eph_*.py` (5 scripts) | Electron–phonon SYK model: phonon self-tuning bound, $T_c$ from weak to strong coupling, gap (10 min) |
| `c_4pt_*.py` (3 scripts) | Four-point function in detail: exact spectral formula, conformal kernel eigenvalues, OPE coefficients, finite-coupling ladder sum (minutes) |
| `c_jtmm_*.py` (3 scripts) | JT gravity beyond the disk: Mirzakhani recursion, topological recursion, tau-scaled form factor, matrix sampling (minutes) |
| `c_bulk_*.py` (9 scripts) | Bulk dual of SYK: exchange decomposition, three-point coefficients, AdS2 cubic couplings, ED thermodynamics near extremality (minutes) |
| `c_sffsyk_*.py` (8 scripts) | SFF of SYK: exact diagonalization to $N=26$, Thouless time from collective modes, double-cone ramp, half-wormholes, sparse SYK |
| `lindblad_dephasing.py` | complex SYK with dephasing: vectorized Liouvillian for $n\le8$ (20 min) |
| `susy_n2_sector.py`, `susy_gap.py` | $\mathcal N=2$ SYK in charge sectors: BPS counts and gap, $n\le15$ (1 h, $<3$ GB per process) |
| `renyi_largeN.py`, `renyi_scan.py`, `renyi_ed.py` | two-replica saddle (Newton–Krylov) and ED for the subsystem Rényi entropy (20 min) |
| `csyk_transport.py`, `spectroscopy.py` | doped incoherent metal: Kelvin formula, Lorenz ratio, optical conductivity, tunneling (seconds) |
| `ysyk_eliashberg.py` | nonlinear Eliashberg equations of the 0d Yukawa–SYK model (minutes) |
| `*_par.py`, `parallel_utils.py` | parallel versions of the scans above (one task per core, single-threaded BLAS per process); e.g. the sparse-SYK scan takes $40$ s on 16 cores |
| `make_figures.py` | all figures, `python make_figures.py fig_name` for a single one |

The remaining scripts are helpers and batch runners called by the ones above: `ct_late.py`, `dssyk_2pt.py`, `dssyk_ed24.py`, `dssyk_otoc.py`, `dssyk_otoc_runs.py`, `ed_entropy_check.py`, `edge_dos.py`, `kondo_largeN_par.py`, `mq_cont.py`, `mq_ed.py`, `mq_small.py`, `nonherm_scan_par.py`, `run_kb.py`, `run_ysyk.py`, `sparse_nonherm.py`, `sparse_scan_par.py`, `susy_thermo.py`, `sy_local_par.py`, `ysyk_eliashberg_par.py`, `ysyk_mats_ref.py`, `ysyk_pairing_par.py`.
