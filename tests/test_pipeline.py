from src.train import train_model
from src.evaluate import evaluate_model

def test_full_pipeline():
    train_model()
    evaluate_model()
