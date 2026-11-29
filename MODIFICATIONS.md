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

## Modification 1: Exercise Model (Breton 2009)

### Extension Summary
Added 3 new ODE states (total: 16 states) to model exercise effects on glucose-insulin dynamics.

### Scientific Basis
Dalla Man C, Breton MD, Cobelli C (2009). "Physical Activity into the Meal Glucose-Insulin Model of Type 1 Diabetes: In Silico Studies." *J Diabetes Sci Technol* 3(1):56-67. DOI: [10.1177/193229680900300107](https://doi.org/10.1177/193229680900300107)

### New State Variables

**x[13]: Y(t)** - Glucose effectiveness modulation
- Equation: `dY/dt = (PVO2 - Y) / tau_GE_on`
- Effect: Increases non-insulin-dependent glucose uptake during exercise
- Time constant: `tau_GE_on` ≈ 15 min (rapid on/off)

**x[14]: Z(t)** - Insulin sensitivity rapid component
- Equation: `dZ/dt = (PVO2 - Z) / tau_SI_on`
- Effect: Rapid increase in insulin action during exercise
- Time constant: `tau_SI_on` ≈ 15 min (rapid on)

**x[15]: W(t)** - Insulin sensitivity slow component
- Equation: `dW/dt = (Z - W) / tau_SI_off`
- Effect: Post-exercise insulin sensitivity persistence (2-48 hours)
- Time constant: `tau_SI_off` ≈ 120 min (slow off)

### Driving Input

**PVO2** - Normalized exercise intensity (0-1)
- Computed from heart rate reserve: `PVO2 = (HR - HRrest) / (HRmax - HRrest)`
- Approximates fraction of VO2max based on heart rate
- Physiological range: 0 (rest) to 1.0 (maximal exertion)

### Modified ODE Terms

**Glucose effectiveness** (`t1dpatient.py`, `model()`):
```python
GE_exercise_factor = 1.0 + alpha_GE * Y
Uiit = Fsnc * GE_exercise_factor  # Non-insulin glucose uptake
```
- `alpha_GE` ≈ 0.80 (80% increase during moderate exercise)
- Validated range: 0.66-0.97 (Breton 2009)

**Insulin sensitivity** (`t1dpatient.py`, `model()`):
```python
SI_exercise_factor = 1.0 + alpha_SI * W
Vmt = Vm0 + Vmx * x[6] * SI_exercise_factor  # Insulin-dependent uptake
```
- `alpha_SI` ≈ 1.20 (120% increase during/after exercise)
- Validated range: 0.81-1.55 (Breton 2009)

### Exercise Inputs

The 62 calibrated parameters are not touched. Exercise inputs reach the ODE in one of two ways:

- **`PhysioState` (preferred, used by AID_Simulation_Suite)** — `phys.heart_rate`, `phys.resting_hr`, `phys.max_hr` (PVO2 is derived from these inside `model()`), `phys.tau_GE`, `phys.tau_SI_on`, `phys.tau_SI_off`, and the precomputed multipliers `phys.exercise_GE = 1 + alpha_GE·Y`, `phys.exercise_SI = 1 + alpha_SI·W`. See Modification 3.
- **Legacy (`phys=None`)** — attributes read with `getattr` from the patient params: `alpha_GE`, `alpha_SI`, `tau_GE_on`, `tau_SI_on`, `tau_SI_off`, `resting_heart_rate`, `max_heart_rate`, `current_heart_rate`. Without them the exercise states stay at zero. Kept only for backward compatibility.

Defaults: `alpha_GE = 0.80`, `alpha_SI = 1.20`, `tau_GE = tau_SI_on = 15 min`, `tau_SI_off = 120 min`, HR 70 / 70 / 185 bpm.

### Validation

**Clinical validation scope** (from Breton 2009 paper):
- Moderate-intensity aerobic exercise (50-70% VO2max)
- Duration: 15-30 minutes
- Timing: Postprandial (2-3 hours after meals)

**Not validated for**:
- High-intensity interval training (HIIT)
- Resistance training (anaerobic)
- Prolonged exercise (>60 min)
- Fasted exercise (may trigger counter-regulatory hormones not modeled)

### Files Modified

- `simglucose/patient/t1dpatient.py`: state vector padded from 13 to 16 in `reset()`; exercise terms in `model()` (glucose effectiveness, insulin-dependent uptake, `dxdt[13..15]`).
- `simglucose/patient/t1dpatient_torch.py`: the same equations in the batched RK4 backend (Modification 5).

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
- `exercise_GE` (dimensionless): Glucose effectiveness multiplier during exercise, computed from the Breton 2009 Y state variable (non-insulin-dependent glucose uptake increase).
- `exercise_SI` (dimensionless): Exercise-driven insulin sensitivity multiplier computed from the Breton 2009 W state variable (post-exercise insulin sensitivity persistence).
- `heart_rate`, `resting_hr`, `max_hr` (bpm): Heart-rate triple from which the ODE computes the Breton 2009 exercise intensity `PVO2 = clip((heart_rate - resting_hr) / (max_hr - resting_hr), 0, 1)`. Defaults 70 / 70 / 185 (PVO2 = 0, exercise states inert).
- `tau_GE` (minutes): Time constant of the Y state (glucose-effectiveness response to PVO2). Default 15.
- `tau_SI_on` (minutes): Time constant of the Z state (rapid insulin-sensitivity activation). Default 15.
- `tau_SI_off` (minutes): Time constant of the W state (slow post-exercise insulin-sensitivity decay). Default 120.

`PhysioState` itself is defined by the consumer (`aid_simulation_suite/src/glucose_rl/physio_modulations.py`); the ODE reads these attributes via `getattr` with the defaults above, so any object exposing them works. When `phys is None` the legacy path reads `current_heart_rate`, `resting_heart_rate`, `max_heart_rate`, `tau_GE_on`, `tau_SI_on`, `tau_SI_off` from the patient params (backward compatibility only).

The ODE also exposes two computed properties that aggregate the above fields: `composite_SI` (product of `circadian_SI`, `menstrual_SI`, `daily_SI`, and `exercise_SI`), applied to the insulin-dependent glucose uptake term `Vm0 + Vmx * x[6]`; and `composite_kabs` (currently equal to `menstrual_kabs`), applied to the gastric absorption rate.

**Citations**:

- **Circadian / dawn SI reduction**: Carroll MF, Schade DS (2005). "The dawn phenomenon revisited: implications for diabetes therapy." *Endocr Pract* 11(1):55-64. DOI: [10.4158/EP.11.1.55](https://doi.org/10.4158/EP.11.1.55)
- **Menstrual-cycle SI swing**: Brown SA, et al. (2015). "Fluctuations of hyperglycemia and insulin sensitivity are linked to menstrual cycle phases in women with T1D." *J Diabetes Sci Technol* 9(6):1192-1199. DOI: [10.1177/1932296815608400](https://doi.org/10.1177/1932296815608400)
- **Day-to-day SI drift (LogNormal model)**: Kovatchev BP, Breton M, Dalla Man C, Cobelli C (2009). "In silico preclinical trials: a proof of concept in closed-loop control of type 1 diabetes." *J Diabetes Sci Technol* 3(1):44-55. DOI: [10.1177/193229680900300106](https://doi.org/10.1177/193229680900300106)
- **Exercise dynamics (PVO2 + Y/Z/W ODE extension)**: See Modification 1 above (Dalla Man C, Breton MD, Cobelli C (2009). DOI: [10.1177/193229680900300107](https://doi.org/10.1177/193229680900300107)).

**Safe because**: When `phys=None`, the ODE is byte-for-byte equivalent to the pre-PhysioState UVA/Padova baseline — no code path inside `model()` changes when `phys` is absent. Numerical stability at extreme multipliers is covered on the consumer side by `tests/test_joint_physio_sanity.py` (all 16 extreme corners give a finite, positive `composite_SI` < 100; a 24 h episode with every multiplier pinned to an extreme and PVO2 = 1 stays NaN-free and in bounds). The 62 calibrated parameters in `params/vpatient_params.csv` are preserved unchanged. The PhysioState pattern is the only scientifically valid extension mechanism: it adds time-varying gains on existing ODE terms without altering any calibrated constant.

**Use case**: On the AID side, `src/glucose_rl/physio_modulations.py` builds a `PhysioState` instance at each one-minute ODE inner step using the current simulation clock, menstrual-cycle day, per-day SI multiplier, and heart-rate sensor reading. `src/glucose_rl/env.py` calls `compute_phys_state()` once per ODE inner step and passes the result to `T1DPatient.step()`, which forwards it to `model()`. `BatchedBloodGlucoseEnv` performs the equivalent GPU-side computation, constructing exercise and heart-rate modulation tensors and passing them through the PyTorch RK4 ODE solver in `simglucose/patient/t1dpatient_torch.py`.

**Related**: The exercise fields in `PhysioState` (`heart_rate`, `resting_hr`, `max_hr`, `tau_GE`, `tau_SI_on`, `tau_SI_off`, `exercise_GE`, `exercise_SI`) feed the Breton 2009 exercise extension documented in Modification 1 above; `PhysioState` generalises the 2009 paper's HR-driven mechanism to also carry circadian, menstrual, and daily-SI factors in a single unified value-object.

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

- **2024-Q4**: Added Breton 2009 exercise model (3 new states)
- **2025-02-15**: Documented all modifications
- **2026-02-28**: GPU-batched PyTorch backend (PR #3)
- **2026-03-01**: PhysioState interface (`3229ecd`); hatchling build
- **2026-06-09**: Exercise HR + time constants read from PhysioState (PR #13)
- **2026-11-28**: Consolidated `claude/develop` into the master line (accessors, schema test, test fixes); this file re-verified against code
