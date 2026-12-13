# Modifications to Simglucose (UVA/Padova Model)

This document tracks all modifications made to the base UVA/Padova Type 1 Diabetes simulator in this fork.

## Base Model

**Upstream**: [jxx123/simglucose](https://github.com/jxx123/simglucose) (MIT License)

**UVA/Padova 2008 Model**:
- 13-state ordinary differential equation (ODE) system
- 30 virtual patients (10 adolescent, 10 adult, 10 child)
- Each patient: 62 calibrated parameters from clinical data
- FDA-accepted for preclinical trials (2008)

**Reference**: Dalla Man C, et al. (2014). "The UVA/PADOVA Type 1 Diabetes Simulator." *J Diabetes Sci Technol* 8(1):26-34. DOI: [10.1177/1932296813514502](https://doi.org/10.1177/1932296813514502)

---

## Modification 1: Exercise Model (heuristic, inspired by Breton 2008 / Dalla Man 2009)

> **Audit 2026-12-11: this model is NOT the model of the cited paper.** The equations below
> are a simplified heuristic. Its structure, inputs, parameter values and units differ from
> Dalla Man, Breton & Cobelli (2009) Model C and from Breton (2008). The parameter values
> (`alpha_GE`, `alpha_SI`, the three time constants) come from neither paper and have no
> clinical validation. See "Deviations from the source" below. A faithful implementation of
> Dalla Man 2009 Model C is tracked as ROADMAP item C4 (blocked: the paper's printed Table 1
> does not reproduce its own reported results, see ROADMAP 2026-12-11).
>
> **Fix applied 2026-12-11 (C5):** the insulin-sensitivity effect now acts on the absolute
> insulin action, `Vmx·alpha_SI·W·(X + Ib)`, as in Dalla Man 2009 eq. 6, instead of
> `Vmx·alpha_SI·W·X`. `alpha_SI` was re-scaled accordingly (default 5.0, see below).

### Extension Summary
Added 3 new ODE states (total: 16 states) to model exercise effects on glucose-insulin dynamics.

### Sources the heuristic is loosely based on
- Dalla Man C, Breton MD, Cobelli C (2009). "Physical Activity into the Meal Glucose-Insulin Model of Type 1 Diabetes: In Silico Studies." *J Diabetes Sci Technol* 3(1):56-67. DOI: [10.1177/193229680900300107](https://doi.org/10.1177/193229680900300107), PMC2769836.
- Breton MD (2008). "Physical Activity — The Major Unaccounted Impediment to Closed Loop Control." *J Diabetes Sci Technol* 2(1):169-174. DOI: [10.1177/193229680800200127](https://doi.org/10.1177/193229680800200127), PMC2769710.

### State Variables (as implemented)

**x[13]: Y(t)** - `dY/dt = (PVO2 - Y) / tau_GE_on`, `tau_GE_on` = 15 min, dimensionless.

**x[14]: Z(t)** - `dZ/dt = (PVO2 - Z) / tau_SI_on`, `tau_SI_on` = 15 min, dimensionless.

**x[15]: W(t)** - `dW/dt = (Z - W) / tau_SI_off`, `tau_SI_off` = 120 min, dimensionless.
With 120 min the post-exercise effect has decayed after roughly 6-8 h.

### Driving Input (as implemented)

**PVO2** = `(HR - HRrest) / (HRmax - HRrest)`, heart-rate-reserve fraction 0..1
(numpy path: lower bound only; torch path: clamped to [0, 1]). Neither source uses HRmax
or a VO2 fraction; both use `HR - HRb` in bpm.

### Modified ODE Terms (as implemented)

```python
Uiit = Fsnc * (1.0 + alpha_GE * Y)                                   # insulin-independent uptake
Vmt  = Vm0 + Vmx * X * SI_other + Vmx * alpha_SI * W * (X + Ib)      # insulin-dependent uptake
```
`X = x[6]`; `SI_other` = circadian · menstrual · daily multipliers (unchanged, still act on `X`).
Before the fix the last term was `Vmx * X * alpha_SI * W`.

Defaults `alpha_GE = 0.80` (heuristic) and `alpha_SI = 5.0` (torch backend; the `PhysioState`
consumer supplies its own). **`alpha_SI = 5.0` is not a published value.** It was chosen so
that, fasting, 30 min at HR = 2·HRb lowers plasma glucose by about 28 mg/dl and 15 min at
1.5·HRb by about 9 mg/dl (30-patient population, torch backend), matching the nadirs read off
Fig. 7 (top) of Dalla Man 2009 (about 28 and 6 mg/dl). The area under the curve stays 2.5-3x
below the paper's because this heuristic's after-effect (`tau_SI_off` = 120 min) is shorter
than the paper's (`T_ex` = 600 min). The earlier values (`alpha_SI = 1.20`, and the
"validated ranges" 0.66-0.97 / 0.81-1.55) do not appear in either source. Consumers that pass
their own `alpha_SI` through `PhysioState` must rescale it: the old default of 1.2 now gives
roughly a quarter of the calibrated effect.

### Deviations from the source (Dalla Man 2009, Model C)

| Element | Source | Implemented |
|---|---|---|
| Input | `HR - HRb` in bpm, HRb = 70 | PVO2, HR-reserve fraction, needs HRmax |
| Y | `dY/dt = -(1/T_HR)(Y - (HR - HRb))`, T_HR = 5 min, bpm | linear lag on PVO2, 15 min |
| Z | `dZ/dt = -(f(Y)/T_in + 1/T_ex) Z + f(Y)`, Hill switch f (a = 0.1, n = 4), T_in = 1 min, T_ex = 600 min | linear lag on PVO2, 15 min |
| W | integral of `HR - HRb` (bpm·min), reset after 3·T_ex | second lag on Z, 120 min |
| Effect of Y | `Vm0 (1 + beta Y)` inside the saturating U_id term, beta = 0.01 /bpm | `Fsnc (1 + alpha_GE Y)`, constant, independent of glucose |
| Effect of Z | `Vmx (1 + alpha Z)(X + Ib) - Vmx Ib` | `Vmx X + Vmx alpha_SI W (X + Ib)` (since 2026-12-11; before: `Vmx X (1 + alpha_SI W)`) |
| Km | `Km [1 - gamma Z W (X + Ib)]`, gamma = 1e-7 | unchanged |

Equations and Table 1 were checked against the paper PDF (2026-12-11). Note: the paper
gives HRb = 70 bpm in the text but draws 60 bpm in Fig. 3 (90 / 120 bpm for 1.5x / 2x HRb).
A literal implementation of Model C with the printed Table 1 (alpha = 3e-4, beta = 0.01,
gamma = 1e-7, a = 0.1, n = 4, T_HR = 5, T_in = 1, T_ex = 600 min) gives, for 30 patients
over 1500 min, exercise-only glucose-suppression AUCs of 719 / 1404 / 1397 / 2730 mg/dl·min
(mild15 / mild30 / mod15 / mod30) against the paper's 10,428 / 20,050 / 19,937 / 36,299,
i.e. about 14x too small, and no simple decade shift of alpha or gamma fits all four.
Breton 2008 (PMC2769710) uses a minimal-model structure (alpha = 0.974, beta = 3.39e-4)
that does not transfer to UVA/Padova: alpha = 0.974 in Model C overshoots (~50 mg/dl drop,
no intensity dependence). Scripts and the unmerged literal implementation:
`/mnt/project-files/exercise-model-c/` of the Glucose Technologies project.

**Consequence (critical for RL transfer; fixed 2026-12-11, ROADMAP C5).** Until the fix the
implemented SI effect multiplied only `X` (the deviation of remote insulin action from
basal): exercise had no insulin-sensitivity effect at exactly basal insulin, and the sign
inverted when insulin was below basal (`X < 0`): exercise then *raised* glucose. In the
source the term `alpha Z Vmx (X + Ib)` is non-negative for any physiological insulin level.
Tests: `tests/test_exercise_behaviour.py` (fails on the old code, passes now).
**Still open:** the insulin-independent term keeps removing glucose at a fixed rate in
hypoglycaemia, whereas the source term scales with `Gt / (Km + Gt)`; and circadian /
menstrual / daily multipliers still act on `X` only (separate owner decision).

### Exercise Inputs

The 62 calibrated parameters are not touched. Exercise inputs reach the ODE in one of two ways:

- **`PhysioState` (preferred, used by AID_Simulation_Suite)** — `phys.heart_rate`, `phys.resting_hr`, `phys.max_hr` (PVO2 is derived from these inside `model()`), `phys.tau_GE`, `phys.tau_SI_on`, `phys.tau_SI_off`, and the precomputed multipliers `phys.exercise_GE = 1 + alpha_GE·Y`, `phys.exercise_SI = 1 + alpha_SI·W`. See Modification 3.
- **Legacy (`phys=None`)** — attributes read with `getattr` from the patient params: `alpha_GE`, `alpha_SI`, `tau_GE_on`, `tau_SI_on`, `tau_SI_off`, `resting_heart_rate`, `max_heart_rate`, `current_heart_rate`. Without them the exercise states stay at zero. Kept only for backward compatibility.

Defaults: `alpha_GE = 0.80`, `alpha_SI = 1.20`, `tau_GE = tau_SI_on = 15 min`, `tau_SI_off = 120 min`, HR 70 / 70 / 185 bpm.

### Validation

**None for the implemented model.** What the sources actually cover:
- Dalla Man 2009 is an in-silico study only; the authors state that "the current lack of
  experimental data precludes the possibility to definitively assess model validity".
  Simulated: clamp, exercise alone, and exercise 3 h after an 85 g CHO meal; 15 or 30 min
  at HR = 1.5·HRb (mild) or 2·HRb (moderate).
- Breton 2008 fitted its minimal-model extension to 21 people with T1D during a
  euglycaemic hyperinsulinaemic clamp with one 15-min bout at 50 % VO2max.

The earlier claim "clinical validation scope: 50-70 % VO2max, 15-30 min, postprandial" was
not supported by either source and has been removed. Outside 15-30 min of mild-to-moderate
aerobic exercise there is not even in-silico support (HIIT, resistance, prolonged or fasted
exercise).

### Files Modified

- `simglucose/patient/t1dpatient.py`: state vector padded from 13 to 16 in `reset()`; exercise terms in `model()` (glucose effectiveness, insulin-dependent uptake, `dxdt[13..15]`).
- `simglucose/patient/t1dpatient_torch.py`: the same equations in the batched RK4 backend (Modification 4).

### Impact on Base Model

**Backward compatibility**: If exercise parameters are not set, exercise states remain at zero and the model behaves identically to base UVA/Padova (exercise factors = 1.0).

**Steady state**: Exercise states are initialized to zero. At rest (HR = HRrest), PVO2 = 0, and all exercise effects are off.

---

## Modification 2: Public Accessors and Basal Override

**Location**: `simglucose/patient/t1dpatient.py` (`T1DPatient`).

**What it does**: Read-only properties `body_weight` (BW, kg), `glucose_volume` (Vg, dL/kg) and `insulin_volume` (Vi, L/kg), plus `set_basal_rate_multiplier(factor)`, which scales `u2ss` (steady-state basal insulin) before the simulation starts. Consumers use these instead of reaching into `patient._params`.

**Safe because**: The properties are reads. `u2ss` enters the ODE only through the basal infusion `basal = u2ss · BW / 6000` (U/min); scaling it is the in-silico equivalent of changing a pump's basal setting and does not alter any physiological parameter.

Initial-glucose overrides and CGM sensor noise are implemented in the consumer (`AID_Simulation_Suite`), not in this fork.

---

## Modification 3: PhysioState Interface

**Location**: `simglucose/patient/t1dpatient.py` (the `model()` ODE function, `phys` keyword argument) + `simglucose/patient/t1dpatient_torch.py` (GPU-batched ODE counterpart).

**Status**: Implemented. Multiplier interface added in `3229ecd`; exercise HR + time constants read from `PhysioState` since PR #13 (`872c66b`). A parallel variant from `claude/develop` (`fac004a`, fields `exercise_PVO2`/`exercise_tau_*`) was discarded during the 2026-11 consolidation because the consumer only uses the HR-triple variant.

**What it does**: A unified value-object carrying dimensionless multipliers for circadian, menstrual, daily-SI-drift, and exercise modulations of the calibrated UVA/Padova ODE. The ODE's `model()` accepts an optional `phys` keyword: when `phys is None`, the ODE reduces bit-for-bit to the calibrated UVA/Padova baseline (every `phys` use sits inside an `if phys is not None` branch; `tests/test_sim_engine.py::test_results_consistency` checks a 2-day `phys=None` simulation against upstream-generated reference data within `atol=1e-4`); when `phys` is supplied, each multiplier scales its target ODE term. The 62 calibrated parameters in `params/vpatient_params.csv` are NEVER modified — the multipliers act as time-varying gains on existing terms.

**Fields**: The following dimensionless multipliers (or minute-valued time constants) are carried on `PhysioState`:

- `circadian_SI` (dimensionless): Insulin sensitivity multiplier for the dawn phenomenon; less than 1.0 during early morning hours when cortisol-driven insulin resistance peaks, approximately 1.0 at all other times.
- `circadian_EGP` (dimensionless): Endogenous glucose production multiplier for cortisol-driven EGP rise during dawn; greater than 1.0 at dawn, approximately 1.0 elsewhere.
- `menstrual_SI` (dimensionless): Insulin sensitivity multiplier for the menstrual cycle phase; less than 1.0 during the luteal phase (progesterone-driven insulin resistance) and greater than 1.0 during the follicular phase.
- `menstrual_kabs` (dimensionless): Gastric absorption rate multiplier for luteal-phase progesterone-driven gastric emptying slowdown; less than 1.0 during the luteal phase, 1.0 elsewhere.
- `daily_SI` (dimensionless): Day-to-day insulin sensitivity drift multiplier drawn from a LogNormal distribution around 1.0; captures inter-day variability in insulin requirements.
- `exercise_GE` (dimensionless): Glucose effectiveness multiplier during exercise, computed from the heuristic (Modification 1) Y state variable (non-insulin-dependent glucose uptake increase).
- `exercise_SI` (dimensionless): Exercise-driven insulin sensitivity multiplier computed from the heuristic (Modification 1) W state variable (post-exercise insulin sensitivity persistence).
- `heart_rate`, `resting_hr`, `max_hr` (bpm): Heart-rate triple from which the ODE computes the heuristic (Modification 1) exercise intensity `PVO2 = clip((heart_rate - resting_hr) / (max_hr - resting_hr), 0, 1)`. Defaults 70 / 70 / 185 (PVO2 = 0, exercise states inert).
- `tau_GE` (minutes): Time constant of the Y state (glucose-effectiveness response to PVO2). Default 15.
- `tau_SI_on` (minutes): Time constant of the Z state (rapid insulin-sensitivity activation). Default 15.
- `tau_SI_off` (minutes): Time constant of the W state (slow post-exercise insulin-sensitivity decay). Default 120.

`PhysioState` itself is defined by the consumer (`aid_simulation_suite/src/glucose_rl/physio_modulations.py`); the ODE reads these attributes via `getattr` with the defaults above, so any object exposing them works. When `phys is None` the legacy path reads `current_heart_rate`, `resting_heart_rate`, `max_heart_rate`, `tau_GE_on`, `tau_SI_on`, `tau_SI_off` from the patient params (backward compatibility only).

The ODE also exposes two computed properties that aggregate the above fields: `composite_SI` (product of `circadian_SI`, `menstrual_SI`, `daily_SI`, and `exercise_SI`), applied to the absolute insulin action in the insulin-dependent glucose uptake, `Vm0 + Vmx * x[6] + Vmx * (composite_SI - 1) * (x[6] + Ib)` (= `Vm0 + Vmx * (composite_SI * (X + Ib) - Ib)`, the form of Dalla Man 2009 eq. 6); and `composite_kabs` (currently equal to `menstrual_kabs`), applied to the gastric absorption rate.

**SI multipliers act on X + Ib (sim-R10, 2026-12-13, owner-approved).** Until then `circadian_SI`, `menstrual_SI` and `daily_SI` multiplied only X, the deviation of insulin action from basal. AID validation sim-R2 (AID PR #85) measured the consequence: zero effect at basal insulin (max |ΔBG| 6e-10 mg/dL over 30 patients) and the wrong sign below basal (SI × 2 at zero insulin raised BG by 144 mg/dL in 12 h), the same error class as the exercise sign bug fixed in PR #20. Now every SI multiplier scales X + Ib, as exercise already did.
- *Citation*: form of the insulin-action term from Dalla Man C, Breton MD, Cobelli C (2009), eq. 6, DOI 10.1177/193229680900300107; insulin sensitivity as a gain on total insulin action is the standard minimal-model definition (Bergman 1979, DOI 10.1152/ajpendo.1979.236.6.E667).
- *Validation envelope*: multipliers 0.5–2 (sampler clips drift to [0.5, 2]); the effect magnitude at basal now depends on `Vmx * Ib`, i.e. on the patient's basal insulin uptake. Consumer-side magnitudes (`dawn_magnitude`, `menstrual_si_magnitude`, drift σ) were chosen when the factors were inert at basal and need re-checking against the clinical effect sizes (dawn now acts through SI and EGP together).
- *Backward compatibility*: `SI_total == 1` adds nothing, so `phys=None` and a neutral `PhysioState` reduce exactly to base UVA/Padova (`tests/test_sim_engine.py`, `tests/test_si_modulators.py`).
- *Tests*: `tests/test_si_modulators.py` (monotone in SI at 0, 0.5, 1, 1.5 × basal; effect at basal; neutral = legacy).
- *Torch*: `t1dpatient_torch.py` has no circadian/menstrual/daily inputs, so nothing changes there; its exercise term already used X + Ib.

**Citations**:

- **Circadian / dawn SI reduction**: Carroll MF, Schade DS (2005). "The dawn phenomenon revisited: implications for diabetes therapy." *Endocr Pract* 11(1):55-64. DOI: [10.4158/EP.11.1.55](https://doi.org/10.4158/EP.11.1.55)
- **Menstrual-cycle SI swing**: Brown SA, et al. (2015). "Fluctuations of hyperglycemia and insulin sensitivity are linked to menstrual cycle phases in women with T1D." *J Diabetes Sci Technol* 9(6):1192-1199. DOI: [10.1177/1932296815608400](https://doi.org/10.1177/1932296815608400)
- **Day-to-day SI drift (LogNormal model)**: Kovatchev BP, Breton M, Dalla Man C, Cobelli C (2009). "In silico preclinical trials: a proof of concept in closed-loop control of type 1 diabetes." *J Diabetes Sci Technol* 3(1):44-55. DOI: [10.1177/193229680900300106](https://doi.org/10.1177/193229680900300106)
- **Exercise dynamics (PVO2 + Y/Z/W ODE extension)**: heuristic, not the cited model; see Modification 1 above.

**Safe because**: When `phys=None`, the ODE is byte-for-byte equivalent to the pre-PhysioState UVA/Padova baseline — no code path inside `model()` changes when `phys` is absent. Numerical stability at extreme multipliers is covered on the consumer side by `tests/test_joint_physio_sanity.py` (all 16 extreme corners give a finite, positive `composite_SI` < 100; a 24 h episode with every multiplier pinned to an extreme and PVO2 = 1 stays NaN-free and in bounds). The 62 calibrated parameters in `params/vpatient_params.csv` are preserved unchanged. The PhysioState pattern is the only scientifically valid extension mechanism: it adds time-varying gains on existing ODE terms without altering any calibrated constant.

**Use case**: On the AID side, `src/glucose_rl/physio_modulations.py` builds a `PhysioState` instance at each one-minute ODE inner step using the current simulation clock, menstrual-cycle day, per-day SI multiplier, and heart-rate sensor reading. `src/glucose_rl/env.py` calls `compute_phys_state()` once per ODE inner step and passes the result to `T1DPatient.step()`, which forwards it to `model()`. `BatchedBloodGlucoseEnv` performs the equivalent GPU-side computation, constructing exercise and heart-rate modulation tensors and passing them through the PyTorch RK4 ODE solver in `simglucose/patient/t1dpatient_torch.py`.

**Related**: The exercise fields in `PhysioState` (`heart_rate`, `resting_hr`, `max_hr`, `tau_GE`, `tau_SI_on`, `tau_SI_off`, `exercise_GE`, `exercise_SI`) feed the heuristic exercise extension documented in Modification 1 above (not the Breton 2009 model, see the audit note there); `PhysioState` generalises the HR-driven mechanism to also carry circadian, menstrual, and daily-SI factors in a single unified value-object.

---

## Modification 4: GPU-Batched ODE (PyTorch)

**Location**: `simglucose/patient/t1dpatient_torch.py`, `simglucose/envs/batched_env.py`.

**What it does**: The same 16-state ODE for B patients in parallel, integrated with fixed-step RK4, on CPU or CUDA; differentiable w.r.t. insulin input. Optional dependency (`torch` is not in the package requirements).

**Safe because**: No new equations; `tests/test_torch_patient.py` asserts max |ΔBG| < 0.01 mg/dL against the scipy dopri5 reference over 24 h for `adolescent#001`, the same bound over 6 h with a 30-min exercise bout (`TestExerciseEquivalence`), plus batch-vs-single equality. The torch exercise defaults (`_EXERCISE_DEFAULTS`) equal the defaults in Modification 1 (until 2026-11 `alpha_GE`/`alpha_SI` were 0.01 there, i.e. ~100× weaker than documented, for direct users of `BatchedT1DEnv`). The test is skipped (visibly) when torch is not installed.

---

## Non-Modifications (What We Don't Change)

### Base 13-State ODE Equations

The core UVA/Padova equations remain **unchanged**:
- Gastric emptying (states 0-2)
- Glucose kinetics (states 3-4)
- Insulin kinetics (states 5-11)
- Subcutaneous glucose (state 12)

**Why**: These equations are clinically validated. Modifying them would invalidate the FDA acceptance and require re-validation.

### 62-Parameter Patient Calibrations

Each virtual patient's 62 parameters (Vg, Vi, kabs, Vmx, etc.) remain as calibrated in `vpatient_params.csv`.

**Why**: Parameters are interdependent. Changing one breaks steady-state balance and clinical realism. For example:
- Insulin sensitivity emerges from: Vmx, Km0, kp2, kp3, m1-m4 (10+ params)
- Carb absorption emerges from: kabs, kmax, kmin, b, d, f (6+ params)

Changing individual parameters without re-fitting the entire system produces unrealistic dynamics.

---

## Not Implemented (ideas only)

- **Temporary insulin resistance (illness/stress)** — would be one more multiplier on `composite_SI`; no code, no citation yet.
- **Dual-hormone (glucagon)** — needs 3–5 new ODE states, a new action space and clinical validation; effectively a new simulator. Out of scope.

---

## Testing & Validation

Fork-side tests (`pytest tests/`):

- `tests/test_vpatient_params_schema.py` — column set, dtypes, 30 patients (10/10/10), `adult#001` steady-state sentinel.
- `tests/test_torch_patient.py` — RK4 vs. dopri5 equivalence (see Modification 4).
- `tests/test_sim_engine.py::test_results_consistency` — 2-day simulation (`phys=None`, exercise states inert) against `tests/sim_results.csv`, generated by upstream before any fork change; `atol=1e-4` (measured max deviation 6e-5). This is the backward-compatibility test.
- `tests/test_report.py` — Kovatchev LBGI/HBGI/risk index reference values; `tests/test_reset.py` — gym env reset determinism.

Behavioural tests of the exercise and PhysioState paths (glucose drops with exercise, circadian dawn rise, extreme-multiplier stability) live in the consumer repository, which drives the ODE through realistic inputs.

**Not yet tested anywhere**: equivalence of the legacy-params and `PhysioState` exercise paths under identical inputs (ROADMAP C1).

---

## How to Verify You Are Using This Fork

```python
from simglucose.patient.t1dpatient import T1DPatient

patient = T1DPatient.withName("adult#001")
print(len(patient.state))                       # 16 here, 13 upstream
print(hasattr(patient, "set_basal_rate_multiplier"))  # True here
```

---

## Changelog

- **2024-Q4**: Added exercise model (3 new states), labelled "Breton 2009"; 2026-12-11 audit: heuristic, not the cited model
- **2025-02-15**: Documented all modifications
- **2026-02-28**: GPU-batched PyTorch backend (PR #3)
- **2026-03-01**: PhysioState interface (`3229ecd`); hatchling build
- **2026-06-09**: Exercise HR + time constants read from PhysioState (PR #13)
- **2026-11-28**: Consolidated `claude/develop` into the master line (accessors, schema test, test fixes); this file re-verified against code
- **2026-12-13**: sim-R10: circadian, menstrual and daily SI multipliers act on X + Ib like exercise (Modification 3)
