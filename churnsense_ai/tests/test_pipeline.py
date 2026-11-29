from src.data import synthetic, clean
from src.features import engineer
def test_clean_and_features():
    df = engineer(clean(synthetic(300)))
    assert df["Churn"].isin([0,1]).all()
    assert {"n_services","charge_drift","is_new"} <= set(df.columns)
    assert df.isna().sum().sum() == 0
