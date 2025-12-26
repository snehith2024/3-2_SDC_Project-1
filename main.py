from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import predict_readmission

if __name__ == "__main__":
    print("🔹 Loading data and training model...")
    train_model()

    print("\n🔹 Evaluating model...")
    evaluate_model()

    print("\n🔹 Sample Prediction")
    sample_input = {
        "Age": 60,
        "Gender": "Male",
        "Condition": "Diabetes",
        "Cost": 2000,
        "Length_of_Stay": 3
    }

    result = predict_readmission(sample_input)
    print("🔮 Readmission Prediction:", result)
