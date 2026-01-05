import mlflow
import mlflow.sklearn
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# === Load Data ===
X_train = joblib.load("C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_preprocessing/X_train.pkl")
X_test = joblib.load("C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_preprocessing/X_test.pkl")
y_train = joblib.load("C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_preprocessing/y_train.pkl")
y_test = joblib.load("C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_preprocessing/y_test.pkl")

# === MLflow Setup ===
mlflow.set_experiment("Amazon Rating Baseline")


with mlflow.start_run():
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # === Metrics ===
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)

    # === Artefak tambahan ===
    plt.figure()
    plt.scatter(y_test, y_pred, alpha=0.3)
    plt.xlabel("Actual Rating")
    plt.ylabel("Predicted Rating")
    plt.title("Prediction vs Actual")
    plt.savefig("prediction_plot.png")

    mlflow.log_artifact("prediction_plot.png")

    mlflow.sklearn.log_model(model, "model")