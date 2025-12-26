from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
import joblib

from src.config import TEST_SIZE, RANDOM_STATE, MODEL_PATH
from src.data_loader import load_data
from src.preprocess import preprocess_data

def train_model():
    df = load_data()
    X, y, preprocessor = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=RANDOM_STATE
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump((model, preprocessor), MODEL_PATH)

    print("✅ Improved model trained")
    print(f"🎯 Improved Accuracy: {accuracy * 100:.2f}%")

    return model
