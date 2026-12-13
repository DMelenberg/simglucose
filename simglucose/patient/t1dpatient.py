from .base import Patient
import numpy as np
from scipy.integrate import ode
import pandas as pd
from collections import namedtuple
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

Action = namedtuple("patient_action", ["CHO", "insulin"])
Observation = namedtuple("observation", ["Gsub"])

# Use pathlib instead of pkg_resources for Python 3.9+ compatibility
PATIENT_PARA_FILE = str(Path(__file__).parent.parent / "params" / "vpatient_params.csv")


class T1DPatient(Patient):
    SAMPLE_TIME = 1  # min
    EAT_RATE = 5  # g/min CHO

    def __init__(self, params, init_state=None, random_init_bg=False, seed=None, t0=0):
        """
        T1DPatient constructor.
        Inputs:
            - params: a pandas sequence
            - init_state: customized initial state.
              If not specified, load the default initial state in
              params.iloc[2:15]
            - t0: simulation start time, it is 0 by default
        """
        self._params = params
        self._init_state = init_state
        self.random_init_bg = random_init_bg
        self._seed = seed
        self.t0 = t0
        self.reset()

    @classmethod
    def withID(cls, patient_id, **kwargs):
        """
        Construct patient by patient_id
        id are integers from 1 to 30.
        1  - 10: adolescent#001 - adolescent#010
        11 - 20: adult#001 - adult#001
        21 - 30: child#001 - child#010
        """
        patient_params = pd.read_csv(PATIENT_PARA_FILE)
        params = patient_params.iloc[patient_id - 1, :]
        return cls(params, **kwargs)

    @classmethod
    def withName(cls, name, **kwargs):
        """
        Construct patient by name.
        Names can be
            adolescent#001 - adolescent#010
            adult#001 - adult#001
            child#001 - child#010
        """
        patient_params = pd.read_csv(PATIENT_PARA_FILE)
        params = patient_params.loc[patient_params.Name == name].squeeze()
        return cls(params, **kwargs)

    @property
    def state(self):
        return self._odesolver.y

    @property
    def t(self):
        return self._odesolver.t

    @property
    def sample_time(self):
        return self.SAMPLE_TIME

    @property
    def body_weight(self) -> float:
        """Patient body weight in kg (calibrated UVA/Padova parameter)."""
        return float(self._params.BW)

    @property
    def glucose_volume(self) -> float:
        """Glucose distribution volume in dL/kg (calibrated UVA/Padova parameter)."""
        return float(self._params.Vg)

    @property
    def insulin_volume(self) -> float:
        """Insulin distribution volume in L/kg (calibrated UVA/Padova parameter)."""
        return float(self._params.Vi)

    def set_basal_rate_multiplier(self, factor: float) -> None:
        """Scale u2ss (steady-state basal infusion rate) by factor. Call before simulation starts."""
        self._params.u2ss = self._params.u2ss * factor

    def step(self, action, phys=None):
        """
        Advance the ODE by one sample_time step.

        Args:
            action: patient_action namedtuple with CHO (g/min) and insulin (U/min).
            phys:   Optional PhysioState with time-varying modulation factors.
                    None = legacy mode (exercise effects via hasattr(params, ...)).
                    Provided = unified modulation path (circadian + menstrual + exercise).
        """
        # Convert announcing meal to the meal amount to eat at the moment
        to_eat = self._announce_meal(action.CHO)
        action = action._replace(CHO=to_eat)

        # Detect eating or not and update last digestion amount
        if action.CHO > 0 and self._last_action.CHO <= 0:
            logger.info("t = {}, patient starts eating ...".format(self.t))
            self._last_Qsto = self.state[0] + self.state[1]  # unit: mg
            self._last_foodtaken = 0  # unit: g
            self.is_eating = True

        if to_eat > 0:
            logger.debug("t = {}, patient eats {} g".format(self.t, action.CHO))

        if self.is_eating:
            self._last_foodtaken += action.CHO  # g

        # Detect eating ended
        if action.CHO <= 0 and self._last_action.CHO > 0:
            logger.info("t = {}, Patient finishes eating!".format(self.t))
            self.is_eating = False

        # Update last input
        self._last_action = action

        # ODE solver — pass phys as extra arg (None = legacy fallback)
        self._odesolver.set_f_params(
            action, self._params, self._last_Qsto, self._last_foodtaken, phys
        )
        if self._odesolver.successful():
            self._odesolver.integrate(self._odesolver.t + self.sample_time)
        else:
            logger.error("ODE solver failed!!")
            raise

    @staticmethod
    def model(t, x, action, params, last_Qsto, last_foodtaken, phys=None):
        """
        UVA/Padova T1D ODE — 16 states (13 base + 3 Breton 2009 exercise).

        State vector x[0:16]:
            x[0]  Qsto_solid  — gastric solid compartment (mg)
            x[1]  Qsto_liquid — gastric liquid compartment (mg)
            x[2]  Qgut        — intestinal glucose (mg)
            x[3]  Gp          — plasma glucose (mg/kg)
            x[4]  Gt          — tissue glucose (mg/kg)
            x[5]  Ip          — plasma insulin (pmol/kg)
            x[6]  Id          — insulin action on glucose utilisation
            x[7]  Ih1         — insulin action on EGP (integrator 1)
            x[8]  Ih2         — insulin action on EGP (integrator 2)
            x[9]  Iliver      — hepatic insulin (pmol/kg)
            x[10] Isc1        — subcutaneous insulin depot 1
            x[11] Isc2        — subcutaneous insulin depot 2
            x[12] Gsub        — subcutaneous glucose (mg/kg, CGM reading)
            x[13] Y           — Breton: glucose effectiveness state
            x[14] Z           — Breton: SI rapid component
            x[15] W           — Breton: SI slow component (post-exercise)

        Args:
            t:             Current simulation time (min).
            x:             State vector (len 16).
            action:        patient_action(CHO g/min, insulin U/min).
            params:        Patient parameters (pandas Series, 62 calibrated values).
            last_Qsto:     Previous gastric content (mg).
            last_foodtaken: Cumulative food intake in current meal (g).
            phys:          PhysioState — time-varying modulation factors.
                           None = legacy mode (exercise only via hasattr pattern).
        """
        # Extended from 13 to 16 states to include exercise (Breton 2008 model)
        # x[13]: Y - Glucose effectiveness modulation
        # x[14]: Z - Insulin sensitivity rapid component
        # x[15]: W - Insulin sensitivity slow component
        dxdt = np.zeros(16)
        d = action.CHO * 1000  # g -> mg
        insulin = action.insulin * 6000 / params.BW  # U/min -> pmol/kg/min
        basal = params.u2ss * params.BW / 6000  # U/min

        # --- Resolve physiological modulation factors ---
        # PhysioState path: unified circadian + menstrual + daily + exercise
        # Legacy path: exercise only via hasattr(params, ...) for backward compat
        if phys is not None:
            GE_total = phys.exercise_GE          # 1 + alpha_GE * Y
            # Exercise SI (1 + alpha_SI * W) acts on the ABSOLUTE insulin action, see
            # Vmt below; circadian * menstrual * daily keep acting on X as before.
            SI_exercise = getattr(phys, 'exercise_SI', 1.0)
            SI_total = phys.composite_SI / SI_exercise
            kabs_factor = phys.composite_kabs    # menstrual gastric slowing
            EGP_factor = phys.circadian_EGP      # dawn cortisol-driven EGP increase
        else:
            # Legacy: exercise effects from params (backward compatible)
            GE_total = 1.0
            if hasattr(params, 'alpha_GE') and len(x) > 13:
                GE_total = 1.0 + params.alpha_GE * x[13]
            SI_total = 1.0
            SI_exercise = 1.0
            if hasattr(params, 'alpha_SI') and len(x) > 15:
                SI_exercise = 1.0 + params.alpha_SI * x[15]
            kabs_factor = 1.0
            EGP_factor = 1.0

        # Glucose in the stomach
        qsto = x[0] + x[1]
        # NOTE: Dbar is in unit mg, hence last_foodtaken needs to be converted
        # from mg to g. See https://github.com/jxx123/simglucose/issues/41 for
        # details.
        Dbar = last_Qsto + last_foodtaken * 1000  # unit: mg

        # Stomach solid
        dxdt[0] = -params.kmax * x[0] + d

        if Dbar > 0:
            aa = 5 / (2 * Dbar * (1 - params.b))
            cc = 5 / (2 * Dbar * params.d)
            kgut = params.kmin + (params.kmax - params.kmin) / 2 * (
                np.tanh(aa * (qsto - params.b * Dbar))
                - np.tanh(cc * (qsto - params.d * Dbar))
                + 2
            )
        else:
            kgut = params.kmax

        # stomach liquid
        dxdt[1] = params.kmax * x[0] - x[1] * kgut

        # intestine — kabs_factor < 1 during luteal phase (progesterone slows emptying)
        kabs_eff = params.kabs * kabs_factor
        dxdt[2] = kgut * x[1] - kabs_eff * x[2]

        # Rate of appearance — uses effective kabs
        Rat = params.f * kabs_eff * x[2] / params.BW

        # Glucose Production — EGP_factor > 1 at dawn (cortisol-driven EGP rise)
        EGPt = params.kp1 * EGP_factor - params.kp2 * x[3] - params.kp3 * x[8]

        # Glucose Utilization (insulin-independent, enhanced by exercise GE)
        Uiit = params.Fsnc * GE_total

        # renal excretion
        if x[3] > params.ke2:
            Et = params.ke1 * (x[3] - params.ke2)
        else:
            Et = 0

        # glucose kinetics
        # plus dextrose IV injection input u[2] if needed
        dxdt[3] = max(EGPt, 0) + Rat - Uiit - Et - params.k1 * x[3] + params.k2 * x[4]
        dxdt[3] = (x[3] >= 0) * dxdt[3]

        # Insulin-dependent glucose utilization
        # SI_total combines circadian + menstrual + daily drift (acts on X).
        # Exercise follows Dalla Man 2009 eq. 6: Vmx*(1 + alpha*Z)*(X + Ib) - Vmx*Ib, i.e.
        # the extra uptake scales with the absolute insulin action (X + Ib), not only with
        # its deviation X from basal. Otherwise exercise has no effect at basal insulin
        # and raises glucose when insulin is below basal.
        Vmt = params.Vm0 + params.Vmx * x[6] * SI_total
        if SI_exercise != 1.0:
            Vmt = Vmt + params.Vmx * (SI_exercise - 1.0) * (x[6] + params.Ib)
        Kmt = params.Km0
        Uidt = Vmt * x[4] / (Kmt + x[4])
        dxdt[4] = -Uidt + params.k1 * x[3] - params.k2 * x[4]
        dxdt[4] = (x[4] >= 0) * dxdt[4]

        # insulin kinetics
        dxdt[5] = (
            -(params.m2 + params.m4) * x[5]
            + params.m1 * x[9]
            + params.ka1 * x[10]
            + params.ka2 * x[11]
        )  # plus insulin IV injection u[3] if needed
        It = x[5] / params.Vi
        dxdt[5] = (x[5] >= 0) * dxdt[5]

        # insulin action on glucose utilization
        dxdt[6] = -params.p2u * x[6] + params.p2u * (It - params.Ib)

        # insulin action on production
        dxdt[7] = -params.ki * (x[7] - It)

        dxdt[8] = -params.ki * (x[8] - x[7])

        # insulin in the liver (pmol/kg)
        dxdt[9] = -(params.m1 + params.m30) * x[9] + params.m2 * x[5]
        dxdt[9] = (x[9] >= 0) * dxdt[9]

        # subcutaneous insulin kinetics
        dxdt[10] = insulin - (params.ka1 + params.kd) * x[10]
        dxdt[10] = (x[10] >= 0) * dxdt[10]

        dxdt[11] = params.kd * x[10] - params.ka2 * x[11]
        dxdt[11] = (x[11] >= 0) * dxdt[11]

        # subcutaneous glucose
        dxdt[12] = -params.ksc * x[12] + params.ksc * x[3]
        dxdt[12] = (x[12] >= 0) * dxdt[12]

        # Exercise dynamics (Breton 2008 model - 3 additional states)
        # The 3 exercise states always exist (reset() pads to 16); they stay inert
        # while PVO2 == 0 (heart rate at rest).
        if len(x) > 13:
            # Heart rate + time constants come from PhysioState (preferred) so the
            # calibrated params are never mutated. Legacy path reads params via
            # getattr for backward compatibility when phys is None.
            if phys is not None:
                HR = getattr(phys, 'heart_rate', 70.0)
                HRrest = getattr(phys, 'resting_hr', 70.0)
                HRmax = getattr(phys, 'max_hr', 185.0)
                tau_GE = getattr(phys, 'tau_GE', 15.0)
                tau_SI_on = getattr(phys, 'tau_SI_on', 15.0)
                tau_SI_off = getattr(phys, 'tau_SI_off', 120.0)
            else:
                HR = getattr(params, 'current_heart_rate', getattr(params, 'resting_heart_rate', 70.0))
                HRrest = getattr(params, 'resting_heart_rate', 70.0)
                HRmax = getattr(params, 'max_heart_rate', 185.0)
                tau_GE = getattr(params, 'tau_GE_on', 15.0)
                tau_SI_on = getattr(params, 'tau_SI_on', 15.0)
                tau_SI_off = getattr(params, 'tau_SI_off', 120.0)

            # Normalized exercise intensity (0-1 range)
            # PVO2 ~ fraction of VO2max based on heart rate reserve
            PVO2 = max(0.0, (HR - HRrest) / (HRmax - HRrest))
            PVO2 = min(1.0, PVO2)  # Clip to [0, 1]

            # x[13]: Y - Glucose effectiveness (rapid on/off)
            dxdt[13] = (PVO2 - x[13]) / tau_GE

            # x[14]: Z - Insulin sensitivity rapid component (rapid on)
            dxdt[14] = (PVO2 - x[14]) / tau_SI_on

            # x[15]: W - Insulin sensitivity slow component (slow off)
            # Creates post-exercise insulin sensitivity persistence
            dxdt[15] = (x[14] - x[15]) / tau_SI_off

            # Debug logging for exercise
            if PVO2 > 0.1:
                logger.debug("t = {}, exercise active: HR={:.1f}, PVO2={:.2f}, Y={:.2f}, W={:.2f}".format(
                    t, HR, PVO2, x[13], x[15]))

        if action.insulin > basal:
            logger.debug("t = {}, injecting insulin: {}".format(t, action.insulin))

        return dxdt

    @property
    def observation(self):
        """
        return the observation from patient
        for now, only the subcutaneous glucose level is returned
        TODO: add heart rate as an observation
        """
        GM = self.state[12]  # subcutaneous glucose (mg/kg)
        Gsub = GM / self._params.Vg
        observation = Observation(Gsub=Gsub)
        return observation

    def _announce_meal(self, meal):
        """
        patient announces meal.
        The announced meal will be added to self.planned_meal
        The meal is consumed in self.EAT_RATE
        The function will return the amount to eat at current time
        """
        self.planned_meal += meal
        if self.planned_meal > 0:
            to_eat = min(self.EAT_RATE, self.planned_meal)
            self.planned_meal -= to_eat
            self.planned_meal = max(0, self.planned_meal)
        else:
            to_eat = 0
        return to_eat

    @property
    def seed(self):
        return self._seed

    @seed.setter
    def seed(self, seed):
        self._seed = seed
        self.reset()

    def reset(self):
        """
        Reset the patient state to default initial state
        """
        if self._init_state is None:
            # Load base 13 states from patient parameter file
            base_state = np.copy(self._params.iloc[2:15].values)
            # Append 3 exercise states (initialized to 0)
            # x[13] = Y (glucose effectiveness) = 0
            # x[14] = Z (insulin sensitivity rapid) = 0
            # x[15] = W (insulin sensitivity slow) = 0
            self.init_state = np.concatenate([base_state, np.zeros(3)])
        else:
            self.init_state = self._init_state
            # Ensure exercise states exist
            if len(self.init_state) < 16:
                self.init_state = np.concatenate([self.init_state, np.zeros(16 - len(self.init_state))])

        self.random_state = np.random.RandomState(self.seed)
        if self.random_init_bg:
            # Only randomize glucose related states, x4, x5, and x13
            mean = [
                1.0 * self.init_state[3],
                1.0 * self.init_state[4],
                1.0 * self.init_state[12],
            ]
            cov = np.diag(
                [
                    0.1 * self.init_state[3],
                    0.1 * self.init_state[4],
                    0.1 * self.init_state[12],
                ]
            )
            bg_init = self.random_state.multivariate_normal(mean, cov)
            self.init_state[3] = 1.0 * bg_init[0]
            self.init_state[4] = 1.0 * bg_init[1]
            self.init_state[12] = 1.0 * bg_init[2]

        self._last_Qsto = self.init_state[0] + self.init_state[1]
        self._last_foodtaken = 0
        self.name = self._params.Name

        self._odesolver = ode(self.model).set_integrator("dopri5")
        self._odesolver.set_initial_value(self.init_state, self.t0)

        self._last_action = Action(CHO=0, insulin=0)
        self.is_eating = False
        self.planned_meal = 0


if __name__ == "__main__":
    logger.setLevel(logging.INFO)
    # create console handler and set level to debug
    ch = logging.StreamHandler()
    # ch.setLevel(logging.DEBUG)
    ch.setLevel(logging.INFO)
    # create formatter
    formatter = logging.Formatter("%(name)s: %(levelname)s: %(message)s")
    # add formatter to ch
    ch.setFormatter(formatter)
    # add ch to logger
    logger.addHandler(ch)

    p = T1DPatient.withName("adolescent#001")
    basal = p._params.u2ss * p._params.BW / 6000  # U/min
    t = []
    CHO = []
    insulin = []
    BG = []
    while p.t < 1000:
        ins = basal
        carb = 0
        if p.t == 100:
            carb = 80
            ins = 80.0 / 6.0 + basal
        # if p.t == 150:
        #     ins = 80.0 / 12.0 + basal
        act = Action(insulin=ins, CHO=carb)
        t.append(p.t)
        CHO.append(act.CHO)
        insulin.append(act.insulin)
        BG.append(p.observation.Gsub)
        p.step(act)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, sharex=True)
    ax[0].plot(t, BG)
    ax[1].plot(t, CHO)
    ax[2].plot(t, insulin)
    plt.show()
