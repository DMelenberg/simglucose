import unittest
from pandas.testing import assert_frame_equal
import pandas as pd
from simglucose.simulation.env import T1DSimEnv
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.sensor.cgm import CGMSensor
from simglucose.actuator.pump import InsulinPump
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.simulation.scenario_gen import RandomScenario
from simglucose.simulation.scenario import CustomScenario
from simglucose.simulation.sim_engine import SimObj, sim, batch_sim
from datetime import timedelta
from datetime import datetime
import os
import logging
import shutil

logger = logging.getLogger(__name__)

TESTDATA_FILENAME = os.path.join(os.path.dirname(__file__), "sim_results.csv")
save_folder = os.path.join(os.path.dirname(__file__), "results")


class TestSimEngine(unittest.TestCase):
    def test_results_consistency(self):
        # Test data
        results_exp = pd.read_csv(TESTDATA_FILENAME, index_col=0)
        results_exp.index = pd.to_datetime(results_exp.index)

        # specify start_time as the beginning of today
        start_time = datetime(2018, 1, 1, 0, 0, 0)

        # --------- Create Random Scenario --------------
        # Create a simulation environment
        patient = T1DPatient.withName("adolescent#001")
        sensor = CGMSensor.withName("Dexcom", seed=1)
        pump = InsulinPump.withName("Insulet")
        scenario = RandomScenario(start_time=start_time, seed=1)
        env = T1DSimEnv(patient, sensor, pump, scenario)

        # Create a controller
        controller = BBController()

        # Put them together to create a simulation object
        s = SimObj(env, controller, timedelta(days=2), animate=False, path=save_folder)
        results = sim(s)
        # atol=1e-4 absorbs scipy/numpy float64 drift in the near-zero risk columns (LBGI/HBGI/Risk); measured max |delta| across all columns is 6.2e-5, far below clinical significance — see T-020.
        assert_frame_equal(results, results_exp, rtol=1e-5, atol=1e-4)

    def tearDown(self):
        shutil.rmtree(os.path.join(os.path.dirname(__file__), "results"))


