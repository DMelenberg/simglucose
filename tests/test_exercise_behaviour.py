"""Behavioural tests of the exercise extension (ROADMAP C1, C5).

Reference: Dalla Man C, Breton MD, Cobelli C (2009), DOI 10.1177/193229680900300107. The
tests assert direction and rough size, not internal state values.
"""
from types import SimpleNamespace

import pytest

from simglucose.patient.t1dpatient import Action, T1DPatient

HRB, HR_EX = 70.0, 140.0  # bpm; HR_EX = 2 * HRb ("moderate" in the paper)


def _make(name, alpha_GE, alpha_SI):
    p = T1DPatient.withName(name)
    params = p._params.copy()
    params["alpha_GE"] = alpha_GE
    params["alpha_SI"] = alpha_SI
    params["resting_heart_rate"] = HRB
    params["max_heart_rate"] = 185.0
    p._params = params
    return p


def _phys(p, hr):
    """Minimal PhysioState stand-in: the consumer derives exercise_SI from W each step."""
    ex_SI = 1.0 + float(p._params.alpha_SI) * float(p.state[15])
    ex_GE = 1.0 + float(p._params.alpha_GE) * float(p.state[13])
    return SimpleNamespace(
        heart_rate=hr, resting_hr=HRB, max_hr=185.0,
        tau_GE=15.0, tau_SI_on=15.0, tau_SI_off=120.0,
        exercise_GE=ex_GE, exercise_SI=ex_SI, composite_SI=ex_SI,
        composite_kabs=1.0, circadian_EGP=1.0,
    )


def _run(name, minutes, insulin_factor, exercise, alpha_GE=0.8, alpha_SI=5.0, use_phys=False):
    """Glucose trace [mg/dl]; 30 min of exercise starting at t = 30 min if requested."""
    p = _make(name, alpha_GE, alpha_SI)
    basal = float(p._params.u2ss * p._params.BW / 6000.0)
    trace = []
    for t in range(minutes):
        hr = HR_EX if (exercise and 30 <= t < 60) else HRB
        trace.append(p.observation.Gsub)
        if use_phys:
            p.step(Action(CHO=0.0, insulin=basal * insulin_factor), phys=_phys(p, hr))
        else:
            p._params["current_heart_rate"] = hr
            p.step(Action(CHO=0.0, insulin=basal * insulin_factor))
    return trace


@pytest.mark.parametrize("use_phys", [False, True], ids=["legacy_params", "physio_state"])
def test_exercise_lowers_glucose_at_basal_insulin(use_phys):
    ctrl = _run("adult#001", 300, 1.0, False, use_phys=use_phys)
    ex = _run("adult#001", 300, 1.0, True, use_phys=use_phys)
    drop = max(c - e for c, e in zip(ctrl, ex))
    assert drop > 10.0, f"moderate exercise lowered glucose by only {drop:.1f} mg/dl"
    assert drop < 60.0, f"implausibly large exercise effect: {drop:.1f} mg/dl"


@pytest.mark.parametrize("use_phys", [False, True], ids=["legacy_params", "physio_state"])
def test_insulin_sensitivity_effect_does_not_invert_below_basal(use_phys):
    """C5: with insulin below basal, exercise must not raise glucose (SI term only)."""
    ctrl = _run("adult#001", 360, 0.5, False, alpha_GE=0.0, use_phys=use_phys)
    ex = _run("adult#001", 360, 0.5, True, alpha_GE=0.0, use_phys=use_phys)
    assert min(c - e for c, e in zip(ctrl, ex)) > -0.01
    assert ctrl[-1] - ex[-1] > 1.0, "exercise should lower glucose even with reduced insulin"


def test_legacy_and_physio_state_paths_agree():
    """C1: identical exercise inputs through both code paths give (nearly) the same glucose.

    Not bit-identical by design: through PhysioState the caller derives exercise_GE/SI from
    the states once per 1-min step (zero-order hold); the legacy path evaluates them inside
    the ODE continuously. Observed difference ~0.1 mg/dl.
    """
    legacy = _run("adolescent#001", 240, 1.0, True, use_phys=False)
    phys = _run("adolescent#001", 240, 1.0, True, use_phys=True)
    assert max(abs(a - b) for a, b in zip(legacy, phys)) < 0.5


def test_rest_is_inert():
    rest = _run("adult#001", 240, 1.0, False)
    assert max(abs(g - rest[0]) for g in rest) < 0.5, "no exercise: glucose must stay at steady state"
