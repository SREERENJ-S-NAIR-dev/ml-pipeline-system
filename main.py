from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.train import train_models
from src.evaluate import evaluate_model

DATA_PATH = "data/raw/credit_risk.csv"

def main():
    df = load_data(DATA_PATH)
    X, y = preprocess_data(df)

    best_model, X_test, y_test = train_models(X, y)

    evaluate_model(best_model, X_test, y_test)

if __name__ == "__main__":
    main()