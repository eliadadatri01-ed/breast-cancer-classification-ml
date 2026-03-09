import pickle
from src.data_loader import load_data
from src.training import train_random_forest
from src.evaluation import evaluate

def main():
    X, y = load_data("Breast Cancer Classification/data/data.csv")

    model, X_train, X_test, y_train, y_test = train_random_forest(X, y)

    acc, cm, report = evaluate(model, X_test, y_test)

    print("Accuracy:", acc)
    print("Confusion Matrix:\n", cm)
    print("Report:\n", report)

    with open("Breast Cancer Classification/models/best_model_random_forest.pkl", "wb") as f:
        pickle.dump(model, f)

if __name__ == "__main__":
    main()