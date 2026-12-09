import pandas as pd

from churn_portfolio.data import clean_churn_df, feature_target_split


def test_clean_churn_coerces_total_charges_and_binary_target():
    raw = pd.DataFrame(
        {
            "customerID": ["a", "b"],
            "TotalCharges": ["100.5", " "],
            "Churn": ["Yes", "No"],
            "tenure": [1, 2],
            "MonthlyCharges": [50.0, 60.0],
            "SeniorCitizen": [0, 1],
            "gender": ["Male", "Female"],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "Yes"],
            "PhoneService": ["Yes", "Yes"],
            "MultipleLines": ["No", "No"],
            "InternetService": ["DSL", "Fiber"],
            "OnlineSecurity": ["No", "Yes"],
            "OnlineBackup": ["No", "No"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "No"],
            "StreamingMovies": ["No", "No"],
            "Contract": ["Month-to-month", "One year"],
            "PaperlessBilling": ["Yes", "Yes"],
            "PaymentMethod": ["Electronic check", "Mailed check"],
        }
    )
    cleaned = clean_churn_df(raw)
    assert len(cleaned) == 1
    assert cleaned["Churn"].iloc[0] == 1


def test_feature_target_split_drops_ids():
    df = pd.DataFrame({"customerID": ["x"], "Churn": [0], "tenure": [5]})
    X, y = feature_target_split(df)
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert y.iloc[0] == 0