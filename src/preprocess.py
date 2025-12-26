from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

def preprocess_data(df):
    df = df.drop(columns=["Patient_ID"])

    X = df.drop("Readmission", axis=1)
    y = df["Readmission"].map({"No": 0, "Yes": 1})

    categorical_cols = ["Gender", "Condition"]
    numeric_cols = ["Age", "Cost", "Length_of_Stay"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ]
    )

    X_processed = preprocessor.fit_transform(X)

    return X_processed, y, preprocessor
