# Comparison with the related dopamine / NQO1 repositories

Compared on 2026-12-27 against the public repositories below (commit in brackets). Nothing in those repositories was changed.
All energies in kcal/mol. Rows are only comparable where the "matched?" column says so; elsewhere the differences in method, geometry,
microstate and reference state are listed and no agreement or disagreement is claimed beyond what is stated.

| Repository | Engine and level | Geometry | Temperature |
|---|---|---|---|
| this one (`da-detox-qc`) | PySCF / GPU4PySCF; PBE0-D3BJ and ωB97X-D3BJ, def2-SVPD / def2-TZVPD, SMD water | PBE0-D3BJ/def2-SVPD/SMD (barriers), GFN2-xTB/ALPB (network) | 298.15 K |
| [cga-dopamine-semiquinone-hat](https://github.com/InquilineKea/cga-dopamine-semiquinone-hat) [a8898fb] | ORCA 6.1.1; r²SCAN-3c, ωB97M-V, exchange ladder, CASSCF/NEVPT2 | r²SCAN-3c | electronic only |
| [dopamine-redox-chemistry](https://github.com/InquilineKea/dopamine-redox-chemistry) [b0bb936] | ORCA 6.1.1; r²SCAN-3c, ωB97M-V, DLPNO-CCSD(T) | r²SCAN-3c | electronic only (benchmarks) |
| [melatonin-quinone-dft](https://github.com/InquilineKea/melatonin-quinone-dft) [ad3dc66] | M06-2X/def2-SVPD/SMD single points | GFN2-xTB/ALPB | 310.15 K |

## 1. Matched cross-engine check (new calculations, `scripts/orca_xcheck.py`)

Chlorogenate → dopamine-semiquinone H transfer, 64 atoms, charge 0, doublet. Single points with GPU4PySCF on the unchanged ORCA
geometries (`data/hybrid_checks/smd/{reactant,ts}.xyz` of the ORCA repository). Electronic barrier from the reactant complex.

| Level | ORCA 6.1.1 | GPU4PySCF 1.9.3 (this work) | matched? |
|---|---|---|---|
| ωB97M-V/def2-SVP, gas: ΔE‡ | 14.81 | 14.79 | yes (same functional, basis, geometry; ORCA RIJCOSX/DefGrid3 vs density fitting with a (75,302) grid) |
| same: ⟨S²⟩ reactant / saddle | 0.781 / 0.795 | 0.781 / 0.795 | yes |
| same: spin on chlorogenate / dopamine at the saddle | 0.94 / 0.07 (Hirshfeld) | 0.93 / 0.07 (Mulliken) | population scheme differs |
| same: absolute energies | −1811.692450 / −1811.668848 Eh | −1811.691458 / −1811.667896 Eh | both about 1.0 mEh higher here (integral approximation), cancels in the barrier |
| ωB97M-V/def2-SVP, SMD water: ΔE‡ (saddle with spin on chlorogenate) | 15.05 (spin 0.98 / 0.02, ⟨S²⟩ 0.791) | 15.02 (spin 0.98 / 0.03, ⟨S²⟩ 0.791), SCF started from the gas-phase density | yes; SMD implementations differ, absolute energies 0.4–0.7 mEh higher here |
| same: ΔE reactant → product complex | +1.57 | +1.59 | yes |
| same, saddle SCF from the default starting density | — | 21.15 (spin 0.49 / 0.52, ⟨S²⟩ 0.772): a higher, delocalised SCF solution, not a barrier | — |
| PBE0/def2-SVP: ΔE‡ | 11.67 (CPCM water, no dispersion) | 8.22 (gas, no dispersion) | no: solvent differs |
| PBE0: spin chlorogenate / dopamine at the saddle | 0.48 / 0.52 | 0.61 / 0.39 | no: solvent differs |

Result: the two engines agree to 0.02 kcal/mol on the hybrid barrier and give the same spin state. The disagreement between semilocal
and hybrid functionals found in the ORCA campaign is therefore not an engine artefact. PBE0, the working functional of this repository,
gives the delocalised (about half-half) spin distribution at this saddle point like r²SCAN, not the localised one of ωB97M-V, and a
barrier 3–7 below ωB97M-V. PBE0 barriers for H transfer in this repository must be read as lower bounds.

## 2. Working-level calibration against the DLPNO-CCSD(T) references (`scripts/orca_xcheck_small.py`)

H transfer in the catechol complex of `dopamine-redox-chemistry` (27 atoms, doublet), fixed ORCA geometries, def2-TZVP, continuum water
(ORCA CPCM vs PySCF C-PCM: cavities are not identical). Electronic barrier from the reactant complex.

| Method | ΔE‡ | Source |
|---|---|---|
| DLPNO-CCSD(T)/def2-TZVP, TightPNO | 14.88 | ORCA, dopamine-redox-chemistry |
| ωB97M-V/def2-TZVP | 14.33 | ORCA, dopamine-redox-chemistry |
| r²SCAN-3c, self-consistent | 5.47 | ORCA, dopamine-redox-chemistry |
| PBE0-D3BJ/def2-TZVP | 11.11 | this work |
| ωB97X-D3BJ/def2-TZVP, lowest SCF solution (spin localised on one ring) | 14.85 | this work |
| ωB97X-D3BJ/def2-TZVP, SCF solution reached from the default or UHF starting density (spin half on each ring) | 24.32 | this work; 9.5 above the lowest solution at the saddle |
| ωB97M-V/def2-TZVP, PySCF (ORCA: 14.33) | 14.35 | this work: second matched cross-engine point, 0.02 apart |
| Stacked-phenol pair, PBE0-D3BJ/def2-TZVP (DLPNO-CCSD(T) NormalPNO: 20.14; r²SCAN-3c: 8.11) | 10.61 | this work; ωB97X-D3BJ and ωB97M-V running (`results/orca_xcheck_small.json`) |

ωB97X-D3BJ, the validation functional of this repository, reproduces the coupled-cluster barrier to 0.03, but only when the saddle-point
SCF is started from the reactant-complex density. From the default starting density it converges to a spin-delocalised solution that is
9.5 higher (same geometry, same functional). Every range-separated single point on an H-transfer saddle in this repository therefore has
to be run from at least two starting densities and the lowest solution reported (the closed-shell cyclisation, thiolate and amine saddle
points are not affected).

PBE0-D3BJ is 3.8 below the coupled-cluster reference for catechol and 9.5 below for the stacked phenol pair (r²SCAN-3c: 9.4 and 12.0 below). This is the same direction and size as the PBE0 →
ωB97X-D shifts found in this repository for cyclisation (+6), thiolate addition (+2) and amine addition (+4 to +5).

## 3. Results on the same chemistry at different levels (not matched)

| Quantity | This repository | Other repository | What differs |
|---|---|---|---|
| Dopamine-quinone cyclisation, neutral amine, ΔG‡ | 9.8 (PBE0/SVPD); 15.9 (ωB97X-D/TZVPD on the same geometries); one imaginary mode, IRC to both ends | 12.3 (M06-2X/def2-SVPD/SMD, melatonin-quinone-dft); stationary point has a second imaginary mode (71i) | functional, temperature (298 vs 310 K), saddle quality |
| Same, forming N–C distance at the saddle | 2.14 Å | 2.13 Å | — |
| Implied rate at pH 7.4 vs experiment (0.15 s⁻¹, ΔG‡ 18.6) | 15.9 + amine deprotonation (pKa 9.6 assumed) ≈ 18.9 | 12.3 + deprotonation (pKa 9.8–10.6) ≈ 16–17 | both rely on an assumed or computed amine pKa |
| Methanethiolate + dopamine quinone, barrier from the contact complex | C5: 4.2 (PBE0) / 5.8 (ωB97X-D/TZVPD), ΔG‡, validated saddle + IRC; C2: 1.7 / 4.0; C6: no barrier (scan) | 3.9 (electronic scan maximum, M06-2X on constrained xTB geometries, protonated-amine quinone); 0.6 at xTB level, DFT Hessian failed for memory | saddle point vs scan; neutral vs protonated amine; ring-position labels differ between the two repositories |
| Neutral methanethiol + quinone → thioether catechol, ΔG | −23.6 | −30.9 | functional; protonation state of the amine |
| Semiquinone + O₂ (dopamine) | +13.3 (→ quinone + HO₂•, pH 7.4) | +14.2 (radical anion → quinone + O₂•⁻) | proton bookkeeping |
| Semiquinone + O₂ (aminochrome) | +7.4 (neutral semiquinone → HO₂•) | −0.7 (radical anion → O₂•⁻) | different microstate: the anion route is the thermoneutral one, so redox cycling of aminochrome is open in the other repository and closed only for the neutral radical here |
| Ascorbate repairs the dopamine / catechol semiquinone, ΔG | −0.6 (dopamine semiquinone, pH 7.4, mean of two functionals) | −13.4 computed, −8.4 from converted potentials (o-benzosemiquinone, CPCM; dopamine-redox-chemistry) | different acceptor and reference convention; the other repository's own residual is 5 |
| Chlorogenate H transfer to the dopamine semiquinone: reaction energy | −0.1 (ΔG, separated species, pH 7.4) | +1.6 (ΔE, pre-associated complexes, ωB97M-V/def2-SVP/SMD) | separated vs complexed; ΔG vs ΔE |
| Chlorogenate H transfer: barrier | not obtained: PBE0 saddle search for the 64-atom complex is queued; full DFT Hessian exceeds GPU memory | 6.8 (r²SCAN-3c), 15.0–15.7 (ωB97M-V), 9.9 (minimal CASSCF/NEVPT2) | — |
| Caffeate / catechol-type donors pass oxidation into the dopamine system | caffeate / chlorogenate + dopamine quinone → their quinones: +1.8 / +3.3 (reversible) | caffeate-type quinones reoxidise leukoaminochrome: −19.7 to −24.5 | different acceptor (dopamine quinone vs leukoaminochrome); both flag catechol protectants as redox-exchange partners |

## 4. Conclusions that hold across the projects

- Hybrid, range-separated barriers are consistently higher than semilocal or global-hybrid ones for these reactions; the ORCA and PySCF
  stacks reproduce each other when the settings are matched.
- Cyclisation and thiolate addition are low-barrier in every treatment; thiolate addition from contact is faster than cyclisation.
- Aminochrome is the redox-cycling risk (thermoneutral electron transfer from its radical anion to O₂); the dopamine semiquinone is not.
- Ascorbate and catechol-type donors (caffeate, chlorogenate) can repair the dopamine semiquinone thermodynamically; thiols cannot.
  Whether chlorogenate does so fast enough depends on a barrier that is 7 with semilocal DFT and 15 with hybrids.

## 5. Not comparable / open

- Position labels: this repository numbers the quinone ring C2/C5/C6; `melatonin-quinone-dft` uses positions 4 and 9 of its own scheme.
  A structure-by-structure mapping was not made.
- Ascorbate → dopamine-semiquinone H transfer (41 atoms, PBE0-D3BJ/def2-SVPD/SMD, this repository): stationary point with O–H 1.10 / 1.32 Å,
  electronic barrier 3.3 from the optimised reactant complex, ΔE −7.0 to the product complex, ⟨S²⟩ 0.757–0.770. Only a partial
  finite-difference Hessian (transferring H and its two oxygens) was possible: one negative eigenvalue (795i cm⁻¹ in that block), which
  cannot exclude a second imaginary mode elsewhere. No thermal correction, no path following, and the endpoints are optimised xTB path
  ends. Spin at the saddle is spread over both fragments, so by sections 1–2 this PBE0 value is a lower bound; the ωB97X-D check is pending.
- Ascorbate, range-separated check on the same three geometries (SMD water, each structure converged from three starting densities):
  ωB97X-D3BJ/def2-SVPD gives ΔE‡ 8.8 and ΔE −8.6 (default and product-density starts agree; spin 0.21 on dopamine, 0.79 on ascorbate,
  ⟨S²⟩ 0.761; the start from the reactant density did not converge in 150 iterations and is discarded). PBE0-D3BJ/def2-SVPD gives one
  solution from all three starts (3.3; spin 0.47 / 0.53). The PBE0 barrier is therefore 5.5 too low on its own geometry, as for the catechol benchmark. def2-TZVPD is running.
- Caffeate → dopamine-semiquinone (42 atoms, same level): reactant and product complexes optimised, ΔE −6.6. The saddle search failed: the
  energy stayed flat while the gradient stayed large and the SCF finally did not converge, which points to the same two-solution problem
  (`calc/gpu_opt/pbe0-d3bj_def2-svpd/HATCA_TS/failure_note.txt`). No caffeate barrier is reported.
- Chlorogenate (64 atoms): at PBE0-D3BJ/def2-SVPD/SMD the SCF converges but the analytic gradient exceeds the 15 GB GPU, for all three
  structures. Not pursued here; the ORCA stationary points of `cga-dopamine-semiquinone-hat` are the reference for this system (section 1).
- NQO1 pocket mapping, reaction-diffusion modelling and the P187S viewer in the other repositories have no counterpart here.
