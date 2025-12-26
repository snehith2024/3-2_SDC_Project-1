import pandas as pd
import joblib
from src.config import MODEL_PATH

def predict_readmission(input_data):
    model, preprocessor = joblib.load(MODEL_PATH)

    df = pd.DataFrame([input_data])
    X_processed = preprocessor.transform(df)

    prediction = model.predict(X_processed)[0]
    return "Yes" if prediction == 1 else "No"
