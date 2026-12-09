from churn_portfolio.ab_test import analyze_ab_test, retention_sample_size, simulate_retention_experiment


def test_sample_size_positive_integer():
    n = retention_sample_size(p_control=0.7, mde_relative=0.05, power=0.8)
    assert isinstance(n, int)
    assert n > 100


def test_simulate_and_analyze_structure():
    df = simulate_retention_experiment(200, 200, 0.7, 0.05, random_state=1)
    result = analyze_ab_test(df)
    assert "p_value_statsmodels" in result
    assert "interpretation" in result
    assert result["n_control"] == 200