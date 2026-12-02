import sys
from pathlib import Path
import unittest


MODELS_DIR = Path(__file__).resolve().parents[1] / "src" / "models"
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from citizen_fraud_risk import evaluate_citizen_risk  # noqa: E402
from realtime_csv_trainer import train_supervised_csv  # noqa: E402
from realtime_district_forecast import score_district_forecast  # noqa: E402


SAMPLE_INDIA_CSV = """state_ut,incidents_reported,amount_reported_lakh,lien_amount_lakh,refunded_amount_lakh
Maharashtra,142000,48200,5900,95
Uttar Pradesh,198000,39100,4200,62
Karnataka,135000,41500,5100,88
Tamil Nadu,98000,26400,3400,51
Telangana,112000,31200,3900,57
Gujarat,89000,24800,3100,48
Delhi,104000,29500,3600,54
Rajasthan,76000,19200,2200,33
West Bengal,81000,21400,2500,39
Kerala,64000,16800,2100,34
Madhya Pradesh,58000,14100,1650,24
Haryana,72000,18600,2350,36
Bihar,52000,11900,1320,18
Andhra Pradesh,61000,15200,1890,29
Odisha,43000,9800,1120,16
Punjab,49000,12400,1480,22
Total (All India),1430000,379900,45710,706
"""


class TestRealtimePythonModels(unittest.TestCase):
    def test_citizen_fraud_risk_python_high_and_low_cases(self):
        high = evaluate_citizen_risk(
            {
                "mode": "already_sent",
                "state": "Maharashtra",
                "amountInr": 150000,
                "channel": "UPI / QR",
                "scamPattern": "Digital Arrest / Police Threat",
                "timeOfDay": "evening",
                "minutesSinceTransfer": 15,
                "redFlags": ["urgent_threat", "shared_otp_pin"],
            }
        )
        self.assertIn("Python", high["engine"])
        self.assertGreaterEqual(high["riskProbability"], 0.75)
        self.assertEqual(high["riskTier"], "Critical Fraud Risk")
        self.assertEqual(high["goldenHour"]["urgencyLevel"], "Critical")

        low = evaluate_citizen_risk(
            {
                "mode": "before_payment",
                "state": "Tamil Nadu",
                "amountInr": 1500,
                "channel": "UPI / QR",
                "scamPattern": "Normal Personal / Merchant Transfer",
                "timeOfDay": "morning",
                "redFlags": [],
            }
        )
        self.assertLess(low["riskProbability"], 0.28)
        self.assertEqual(low["riskTier"], "Low Risk")
        self.assertIsNone(low["goldenHour"])

    def test_realtime_district_forecast_python(self):
        out = score_district_forecast(
            {
                "state": "Maharashtra",
                "amountInr": 55000,
                "bankName": "SBI",
                "channel": "ATM",
                "fraudType": "UPI / QR Fraud",
                "timeOfDay": "evening",
                "incidentDate": "2026-01-01",
            }
        )
        self.assertIn("Python", out["engine"])
        self.assertEqual(out["primaryResult"]["state"], "Maharashtra")
        self.assertGreaterEqual(len(out["topLocations"]), 1)
        self.assertGreater(out["primaryResult"]["expected7dCount"], 0)

    def test_realtime_csv_trainer_regression_and_classification(self):
        reg = train_supervised_csv(
            {
                "csvText": SAMPLE_INDIA_CSV,
                "fileName": "sample_india.csv",
                "targetColumn": "lien_amount_lakh",
                "featureColumns": ["incidents_reported", "amount_reported_lakh"],
                "taskType": "regression",
                "splitStrategy": "shuffled",
            }
        )
        self.assertIn("Python", reg["engine"])
        self.assertEqual(reg["totalValidRows"], 16)
        self.assertEqual(len(reg["regressionModels"]), 3)
        baseline = next(m for m in reg["regressionModels"] if m["modelType"] == "Baseline")
        best = reg["regressionModels"][0]
        self.assertLess(best["testMae"], baseline["testMae"] * 0.5)
        self.assertGreater(best["testR2"], baseline["testR2"])

        reg_clean = train_supervised_csv(
            {
                "csvText": SAMPLE_INDIA_CSV,
                "fileName": "sample_india.csv",
                "targetColumn": "lien_amount_lakh",
                "featureColumns": ["amount_reported_lakh"],
                "taskType": "regression",
                "splitStrategy": "shuffled",
            }
        )
        self.assertGreater(reg_clean["regressionModels"][0]["testR2"], 0.85)

        cls = train_supervised_csv(
            {
                "csvText": SAMPLE_INDIA_CSV,
                "fileName": "sample_india.csv",
                "targetColumn": "amount_reported_lakh",
                "featureColumns": ["incidents_reported", "lien_amount_lakh"],
                "taskType": "classification",
                "splitStrategy": "shuffled",
            }
        )
        self.assertEqual(len(cls["classificationModels"]), 3)
        self.assertGreaterEqual(cls["classificationModels"][0]["rocAuc"], 0.5)


if __name__ == "__main__":
    unittest.main()
