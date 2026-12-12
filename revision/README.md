# Code and data added for the revised version

Scripts and data added for the revised version of the manuscript. Each script runs on its own
(`python3 <script>`; arguments are given in the docstring where needed) and writes a `.json` file with its results.
`./run_all.sh` runs them all in order with the right arguments (about 3 min); `./run_all.sh --with-bd` also re-runs the
Brownian-dynamics replicas (`bd_replicas.py`, about 5-6 core-hours; uses all cores, or `BD_PROCS`).

| Script | What it does | Where the result appears |
|---|---|---|
| `transient_counterexample.py` | A model with the steady states of the Giesekus model in every flow (diagonal part multiplied by 1 + kappa tr D_perp^2) for which the rate-controlled protocol fails: steady equality to 1e-15, transient error up to 2% (rate 0.4) and 60% (rate 1). | Sec. III C |
| `structural_form_check.py` | Giesekus plus off-diagonal double-commutator terms (inside Eq. 16, outside Eq. 9): the protocol stays exact (1e-10) although the shear stress changes by up to 41% (steady state at rate 0.4; 39% within the first 8 tau); the model can follow the protocol (sigma_12 > 0) only up to rate 0.43. | Sec. III C |
| `solver_check_ucm.py` | Steady solver against the closed-form UCM solutions in shear and planar extension (within 2e-12). | SM Sec. S7 |
| `solver_check_giesekus.py` | Steady solver against the closed-form Giesekus (1982) shear solution (within 1e-15). | SM Sec. S7 |
| `bd_replicas.py` | Independent replicas (different seeds) of the FENE Brownian-dynamics pipeline with 0.5 lambda_H blocks, and runs with halved time steps at Wi = 1, 2, 100. Several hours on 2 cores. Output: `bd_replicas.json`. | Table V |
| `bd_uncertainty.py` | Flyvbjerg-Petersen blocking analysis of each run and standard errors over the replicas. | Sec. VI, Table V, SM Sec. S7 |
| `ldpe_laun.py` | Sensitivity of the composite function for the LDPE melt of Zatloukal (2016) to the exponent of the modified Laun rule (l = 0.7 vs 2.23); spectral breadth of that melt. | Sec. IX B, Table IV |
| `spectral_breadth.py` | Viscosity-weighted moments of the Doi-Edwards, Rouse and Zimm spectra; polydisperse reptation with linear mixing (closed form checked by quadrature). | Sec. V C, Table IV, Eq. 37 |
| `lm_breadth.py` | Spectral breadth of the Likhtman-McLeish (2002) relaxation modulus (contour-length fluctuations, no constraint release). | Table IV |
| `double_reptation.py` | Polydisperse reptation with double reptation (des Cloizeaux 1988) against linear mixing. | Sec. V C, Table IV |
| `zimm_more.py` | The Zimm spectrum of More et al. (2024) for the polyisobutylene solution: moments, leading correction, and misfit to the moduli of King (2026). Needs `../figure_code/data/fig7.json`. | Sec. VIII |
| `fig2_rates.py` | Shear strain required by the protocol for the linear PTT model at five rates. | Fig. 2(b), Sec. IV |

Figure code changed in this revision (`../figure_code`): `fig2_protocol.py` (rates in the legend of panel b, two added curves),
`fig3_spectra.py` (line styles), `fig4_outside.py` (axis 0-2, legend outside, line styles and symbols; the K-BKZ curve with
a = 0.2 is no longer drawn), `fig6_nemd.py` (legend below the panels), `fig7_pib.py` (larger panels, line styles). After the independent re-check below, the
legends of Figs. 3, 5, 6 and 7 read "composite function", and the checks of `fig5_fene.py` and `fig7_pib.py` were updated
(tabulated BD ratios at Wi = 0.5 and 1; 4 eta0 = 15.2 Pa s and the 9-25% range, with tolerances set by the printed precision).

Numbering in the revised manuscript: a new Table IV (spectral breadth) and a new Table VIII (summary) were added, so the
former Tables IV-VI are now Tables V-VII; the former Appendices A and B are now Secs. S3 and S4 of the Supplementary Material.

## Checks against the manuscript

The numbers that are new in the revision were also compared with the revised LaTeX source, and every change was
traced to the revised files, by author-side scripts that read the manuscript. Those scripts are not distributed
here, because the manuscript is not part of this repository.

The 125 numbers quoted from Figs. 1-7 are re-checked by `../figure_code/run_all.py --plot` (`CHECKS.md`).

## Independent re-check (`recheck/`)

The derivations and the principal numbers of the paper were checked a second time with code written
independently of every script above and of `../figure_code` (no code is shared). `recheck/run_all.sh` runs all of it
(about 30-40 min on 2 cores) and writes `recheck/recheck_log.txt`; several scripts also write a `.json` file.

| Script | What it recomputes |
|---|---|
| `check_spectra_and_closed_forms.py` | Maxwell pair (5.33, 12.55), two-mode limit 0.77, Rouse/Zimm breadths and divergences, Rouse 8.35/5.53 and protocol limits 0.96/0.66, Doi-Edwards pi^2/10 and 84/85, discrete Rouse tau_1/taubar, White-Metzner 1.13/2.23, PTT plateau factor 0.890, Eq. (34). |
| `check_double_reptation.py` | Double reptation (des Cloizeaux 1988), monodisperse and log-normal polydisperse (Table IV). |
| `check_likhtman_mcleish.py` | Contour-length fluctuations, Likhtman-McLeish (2002) Eqs. (12)-(14) (Table IV). |
| `check_ldpe_laun.py` | LDPE composite function for l = 0.7 and 2.23; breadth and <tau> of the LDPE spectrum (Sec. IX B). |
| `check_lemma_and_protocol_strains.py` | Realizability lemma (W'_12 = 0.34, 1.13, 3.40) and protocol strains of Fig. 2(b). |
| `check_fenep_and_ptt_startup.py` | FENE-P protocol strain, FENE-P vs BD N1 (31-53%), linear-PTT start-up (0.97, 51%). |
| `check_protocol_maxwell.py` | Short-time error of the protocol, Eq. (21); two-mode and Rouse-chain protocol values (Sec. IV A). |
| `check_protocol_power_law.py` | Power-law coefficients of Eq. (25) (8/135 and 2/9). |
| `check_protocol_high_rates.py` | Exactness of the protocol for UCM, linear PTT, Giesekus and FENE-P at 0.6 <= eps_0 tau <= 20 (Table VIII). |
| `check_proposition2_examples.py` | The two examples after Proposition 2 (2%, 60%; exact with 41% shear-stress change). |
| `check_proposition2_rate_limit.py` | Highest rate at which the off-diagonal model can follow the protocol (between 0.4 and 0.45). |
| `check_kbkz.py` | K-BKZ: eps^4 coefficient of Eq. (37) by quadrature (two damping functions), single-mode 384 a, and the 76% overshoot. |
| `check_ptt_unequal_eps.py` | Linear-PTT pair with unequal eps (59%; 60% with the rounded parameters of the Fig. 4 caption). |
| `check_bd_statistics.py` | Brownian-dynamics means, standard errors and the derived statements (at most 0.25% for Wi >= 2; about 0.8% deficit at Wi = 1 relative to the Hookean check); Table V arithmetic. |

The re-check confirmed all derivations and all values, apart from four small corrections that were made in the revised
manuscript: 4 eta0 = 15.2 (not 15.3) Pa s and 9-25% (not 10-25%) for the polyisobutylene solution, "three to six" (not
"four to six") times for the molecular-dynamics melts (N = 20 gives 0.34), the relative standard errors of the BD ratios
at Wi >= 2 (at most 0.25%, not 0.2%), and the shear-stress change of the second example after Proposition 2 (41% in the
steady state).

## Brownian-dynamics records regenerated with the released code (16 Nov 2026)

A complete re-run on a separate workstation (Python 3.12, numpy 2.5.5, scipy 1.18.1, 32 cores) reproduced all 33
replica runs and 9 of the 14 runs in `figure_code/data/fene_bd_records.json` bit for bit. The stored records of the
other five runs (the tabulated runs at Wi = 1, 3, 10, 30 and 100) came from an earlier version of `fene_bd.py`; they
have been replaced by the output of the released code. Their planar viscosities changed by at most 0.3% (0.5 to 1.6
standard errors of the difference, corrected for correlations), and Table V, Sec. VI, SM Sec. S7 and Fig. 5 of the
revised manuscript use the new values. `tables/manuscript/bd_table_revised.tex` holds the revised single-run values in the
submitted layout (`make_tables.py` compares Table 5 with it).

## Material moved to the supplementary material (16 Nov 2026)

To shorten the main text, three blocks were moved to the supplementary material: the exact
identity and the three properties behind the lower bound (former Eqs. 24-26, now in Sec. S4), the numerical examples
for the converse results (Sec. S6), and the numerical methods and Brownian-dynamics statistics (Sec. S7; Appendix A
now contains only the error measures, Eqs. A1 and A2). In the revised manuscript Eqs. (27)-(36) of the earlier
numbering are now Eqs. (24)-(33), and later numbers are lower by three.

## Corrections of December 2026

The repository was checked again in December 2026. No result changed; the following corrections
were made, and they supersede the corresponding statements above (in particular the "9-25%" range).

- `figure_code/fig7_pib.py`: one cutoff for Psi1 (above 0.28 1/s) in the fits and in the composite function, which is
  now 13-25% above 4 eta0 at low rates; the mode parameters of the multimode fits follow the power law without clipping
  (linear PTT: 34 and 41 Pa s at 1 and 5 1/s); the single-mode Rolie-Poly model includes the solvent in every flow (rms 0.20).
- `derivations/oq_bound.py`: exact start-up state as initial condition (largest ratio - 1 over 200 spectra: 1.5e-14).
- `derivations/th2_2.py` now writes `theory2_2.json`.
- `tables/make_tables.py`: the NEMD coefficients of Table VII are printed to the precision of the source.
- Figures 1-4, 6 and 7: one colour and symbol per model in all figures; the axis of Fig. 1 extends to 300.
- `zimm_more.py`: the Zimm spectrum of More et al. (2024) used for the same solution by King et al. (arXiv:2611.10780),
  compared with the spectra of Fig. 7(a).

## Version 1.1.1 (December 2026)

Small corrections to code, checks and documentation, and the highlight image of the revised version. No figure, table or
number quoted in the manuscript changes, and the files of Figs. 1-7 are those of v1.1.0.

- `figure_code/common.py`: `giesekus_shear` is written without differences of nearly equal numbers, so it stays accurate
  at very small Weissenberg numbers and for alpha -> 0 (it agrees with a 60-digit evaluation to 2e-14). In
  `figure_code/data/fig7.json` the fitted parameters and curves of the multimode Giesekus model change by at most 0.04%.
- `figure_code/data/fig5.json` was regenerated with the released code: five entries of the FENE-P against FENE comparison
  changed by up to 0.005 (absolute).
- `figure_code/fig5_fene.py`: the check of "below 5% for eps lambda_H >= 1.3" now includes the run at Wi = 10
  (rate 1.288); the largest difference is 4.5%.
- `figure_code/fig6_nemd.py`: the labels of two checks follow the wording "three to six".
- `figure_code/fig7_pib.py`: the docstring states that the chain-like spectrum is truncated at P = 200 modes.
- `figure_code/run_all.py`: all scripts are started in the same way.
- `requirements.txt`: numpy >= 2.0 (`np.trapezoid`) and Pillow.
- `derivations/th2_2.py`: an unused import was removed.
- `figure_code/highlight_image.py` and `figure_code/figures/highlight_image.tif`: the highlight image submitted with the
  revised version. Same calculations and data as before (UCM fluid at Wi = 1, Fig. 1(a) data); the title now states the
  scope ("for a broad class of single-tensor models, not for all fluids"), the planar-extension streamlines are drawn
  exactly, and the conformation ellipse is drawn once per panel and translucent, as a tensor glyph. With matplotlib 3.10.9
  the script reproduces the submitted file byte for byte; other versions differ slightly in text rendering.
- `figure_code/fig1_collapse.py` (docstring) and `figure_code/README.md`: the four planar flows are named as in the revised
  text: simple shear, an extension-dominated mixed flow (alpha = 0.3), a rotation-dominated or elliptic flow
  (alpha = -0.3) and planar extension.
- This file: the deficit at Wi = 1 relative to the Hookean check is 0.76% ("about 0.8%"); `zimm_more.py` added to the table.
