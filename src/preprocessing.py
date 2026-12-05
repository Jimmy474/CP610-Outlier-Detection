"""Data checks, train/test splitting, and train-only feature scaling."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def audit_dataframe(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }

def split_features(X, seed: int, test_size: float = 0.30):
    return train_test_split(X, test_size=test_size, random_state=seed)

def scale_train_test(X_train, X_test, method: str):
    """Fit scaler on training data only; transform both partitions."""
    if method == "none":
        return X_train.copy(), X_test.copy(), None
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    train_scaled = scaler.fit_transform(X_train)
    test_scaled = scaler.transform(X_test)
    return train_scaled, test_scaled, scaler
