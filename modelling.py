import mlflow
import joblib

from sklearn.ensemble import RandomForestRegressor

def main():
    mlflow.autolog()

    X_train = joblib.load("amazon_preprocessing/X_train.pkl")
    X_test = joblib.load("amazon_preprocessing/X_test.pkl")
    y_train = joblib.load("amazon_preprocessing/y_train.pkl")
    y_test = joblib.load("amazon_preprocessing/y_test.pkl")

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    model.predict(X_test)

if __name__ == "__main__":
    main()
