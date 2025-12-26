from sklearn.metrics import classification_report, accuracy_score
import joblib

from src.config import MODEL_PATH
from src.data_loader import load_data
from src.preprocess import preprocess_data

def evaluate_model():
    df = load_data()
    X, y, _ = preprocess_data(df)

    model, _ = joblib.load(MODEL_PATH)

    predictions = model.predict(X)

    print("\n📊 Model Evaluation Report")
    print(classification_report(y, predictions))
    print("🎯 Overall Accuracy:", accuracy_score(y, predictions))
