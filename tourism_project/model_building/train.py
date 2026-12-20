import os
import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("Tourism_Package_MLOps_Experiment")

data_dir = "tourism_project/data" if os.path.exists("tourism_project/data/Xtrain.csv") else "."
Xtrain = pd.read_csv(os.path.join(data_dir, "Xtrain.csv"))
Xtest = pd.read_csv(os.path.join(data_dir, "Xtest.csv"))
ytrain = pd.read_csv(os.path.join(data_dir, "ytrain.csv")).squeeze()
ytest = pd.read_csv(os.path.join(data_dir, "ytest.csv")).squeeze()

numeric_features = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips",
    "Passport", "PitchSatisfactionScore", "OwnCar",
    "NumberOfChildrenVisiting", "MonthlyIncome",
]

categorical_features = [
    "TypeofContact", "Occupation", "Gender",
    "ProductPitched", "MaritalStatus", "Designation",
]

preprocessor = make_column_transformer(
    (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_features),
    (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), categorical_features),
)

neg_count = (ytrain == 0).sum()
pos_count = (ytrain == 1).sum()
exact_ratio = round(float(neg_count / pos_count), 2)
moderate_ratio = round(float((neg_count / pos_count) ** 0.5), 2)

xgb_model = xgb.XGBClassifier(random_state=42, n_jobs=-1, eval_metric="logloss")

param_grid = {
    "xgbclassifier__n_estimators": list((50, 75)),
    "xgbclassifier__max_depth": list((2, 3)),
    "xgbclassifier__learning_rate": list((0.05, 0.1)),
    "xgbclassifier__subsample": list((0.8,)),
    "xgbclassifier__colsample_bytree": list((0.8,)),
    "xgbclassifier__scale_pos_weight": list((1.0, moderate_ratio, exact_ratio)),
}

model_pipeline = make_pipeline(preprocessor, xgb_model)

with mlflow.start_run():
    grid_search = GridSearchCV(model_pipeline, param_grid, cv=3, n_jobs=-1, scoring="f1")
    grid_search.fit(Xtrain, ytrain)

    results = grid_search.cv_results_
    for i in range(len(results["params"])):
        with mlflow.start_run(nested=True):
            mlflow.log_params(results["params"][i])
            mlflow.log_metric("mean_cv_f1", results["mean_test_score"][i])

    mlflow.log_params(grid_search.best_params_)
    best_model = grid_search.best_estimator_
    print("Best params:", grid_search.best_params_)

    y_pred_train = best_model.predict(Xtrain)
    y_pred_test = best_model.predict(Xtest)
    y_prob_test = best_model.predict_proba(Xtest)[:, 1]

    mlflow.log_metrics({
        "train_accuracy": accuracy_score(ytrain, y_pred_train),
        "test_accuracy": accuracy_score(ytest, y_pred_test),
        "train_f1": f1_score(ytrain, y_pred_train),
        "test_f1": f1_score(ytest, y_pred_test),
        "test_precision": precision_score(ytest, y_pred_test),
        "test_recall": recall_score(ytest, y_pred_test),
        "test_roc_auc": roc_auc_score(ytest, y_prob_test),
    })

    os.makedirs("tourism_project/deployment", exist_ok=True)
    model_path = "tourism_project/deployment/best_tourism_model_v1.joblib"
    joblib.dump(best_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"Model saved to {model_path}")
