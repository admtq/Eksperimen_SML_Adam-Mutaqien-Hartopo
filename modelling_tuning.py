import dagshub
import mlflow
import mlflow.sklearn
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import ParameterGrid


# === INIT DAGSHUB (ONLINE MLFLOW) ===
dagshub.init(
    repo_owner="admtq",
    repo_name="amazon-rating-mlflow",
    mlflow=True
)

mlflow.set_experiment("Amazon Rating Tuning (DagsHub)")


# === Load Data ===
X_train = joblib.load("C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_preprocessing/X_train.pkl")
X_test  = joblib.load("C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_preprocessing/X_test.pkl")
y_train = joblib.load("C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_preprocessing/y_train.pkl")
y_test  = joblib.load("C:/Users/pvetq/Downloads/SMSML_Adam Mutaqien Hartopo/Membangun Model/amazon_preprocessing/y_test.pkl")
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20]
}

for params in ParameterGrid(param_grid):
    with mlflow.start_run():
        model = RandomForestRegressor(
            random_state=42,
            **params
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # === Manual Logging ===
        mlflow.log_params(params)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        # === Artefak Tambahan (≥2) ===
        plt.figure()
        plt.scatter(y_test, y_pred, alpha=0.3)
        plt.xlabel("Actual Rating")
        plt.ylabel("Predicted Rating")
        plt.title(f"Pred vs Actual {params}")
        plot_name = "prediction_plot.png"
        plt.savefig(plot_name)
        plt.close()

        mlflow.log_artifact(plot_name)
        mlflow.sklearn.log_model(model, "model")