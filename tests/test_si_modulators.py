"""Behavioural tests of the non-exercise SI multipliers (sim-R10).

circadian, menstrual and daily SI factors reach the ODE as ``phys.composite_SI``. They
must scale the absolute insulin action X + Ib (form of Dalla Man 2009 eq. 6, DOI
10.1177/193229680900300107), so that (1) they act at basal insulin and (2) a higher
sensitivity never raises glucose, also below basal. Control-run design: same patient,
same insulin, one factor changed.
"""
from types import SimpleNamespace

import pytest

from simglucose.patient.t1dpatient import Action, T1DPatient


def _phys(si):
    """Neutral PhysioState stand-in with only the SI multiplier changed."""
    return SimpleNamespace(
        heart_rate=70.0, resting_hr=70.0, max_hr=185.0,
        tau_GE=15.0, tau_SI_on=15.0, tau_SI_off=120.0,
        exercise_GE=1.0, exercise_SI=1.0, composite_SI=si,
        composite_kabs=1.0, circadian_EGP=1.0,
    )


def _bg_end(insulin_factor, si, minutes=360, name="adult#001"):
    p = T1DPatient.withName(name)
    basal = p.body_weight * float(p._params.u2ss) / 6000.0
    ph = _phys(si) if si is not None else None
    for _ in range(minutes):
        p.step(Action(CHO=0.0, insulin=basal * insulin_factor), phys=ph)
    return float(p.observation.Gsub)


def test_neutral_physio_state_equals_legacy_path():
    assert _bg_end(1.0, 1.0, minutes=120) == _bg_end(1.0, None, minutes=120)


@pytest.mark.parametrize("insulin_factor", [0.0, 0.5, 1.0, 1.5])
def test_higher_si_never_raises_glucose(insulin_factor):
    lo, mid, hi = (_bg_end(insulin_factor, s) for s in (0.7, 1.0, 1.3))
    assert lo >= mid >= hi, f"not monotone at {insulin_factor}x basal: {lo}, {mid}, {hi}"


def test_si_change_acts_at_basal_insulin():
    ctrl = _bg_end(1.0, 1.0)
    assert _bg_end(1.0, 0.7) - ctrl > 5.0  # 30 % less sensitive -> glucose rises
    assert ctrl - _bg_end(1.0, 1.3) > 5.0  # 30 % more sensitive -> glucose falls
