#!/usr/bin/env python
# coding: utf-8
import os
os.environ["MLFLOW_LOCK_MODEL_DEPENDENCIES"] = "true"
from pathlib import Path
import numpy as np
import pandas as pd
import pickle
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import root_mean_squared_error
import xgboost as xgb
import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("nyc-taxi-experiment")


models_dir = Path("models")
models_dir.mkdir(exist_ok=True)


def read_dataframe(year, month):
    url = f'https://d37ci6vzurychx.cloudfront.net/trip-data/green_tripdata_{year}-{month:02d}.parquet'
    df = pd.read_parquet(url)

    df["duration"] = df.lpep_dropoff_datetime - df.lpep_pickup_datetime
    df.duration = df.duration.apply(lambda td: td.total_seconds() / 60)
    
    df = df[(df.duration >= 1) & (df.duration <= 60)]
    
    categorical = ["PULocationID", "DOLocationID"]
    df[categorical] = df[categorical].astype(str)
    
    df["PU_DO"] = df["PULocationID"] + "_" + df["DOLocationID"]
    
    return df


df_train = read_dataframe(year=2021, month=1)
df_val = read_dataframe(year=2021, month=2)

def create_X(df, dv=None):
    categorical = ["PU_DO"]
    numerical = ["trip_distance"]
    dicts = df[categorical + numerical].to_dict(orient="records")
    
    if dv is None:
        dv = DictVectorizer(sparse=True)
        X_train = dv.fit_transform(dicts)
    
    else:
        X_train = dv.transform(dicts)
    return X_train, dv

X_train, dv = create_X(df_train)
X_val, _ = create_X(df_val, dv=dv)
   

target="duration"
y_train = df_train[target].values
y_val = df_val[target].values


# ### Training


def train_model(X_train, y_train, X_val, y_val, dv):
    train = xgb.DMatrix(X_train, label=y_train)
    val = xgb.DMatrix(X_val, label=y_val)
    params = {'learning_rate': 0.06068680375643433, 
                        'max_depth': 9, 
                        'subsample': 0.5412918062283357, 
                        'colsample_bytree': 0.8211540464157829, 
                        'min_child_weight': 1
                        }




    with mlflow.start_run() as run:   
        
        mlflow.log_params(params)

        booster = xgb.train(
            params=params,
            dtrain=train,
            num_boost_round=1000,
            evals=[(val, 'validation')],
            early_stopping_rounds=50
        )

        y_pred = booster.predict(val)
        rmse = root_mean_squared_error(y_val, y_pred)
        print(f"Root Mean Squared Error: {rmse:.2f}")
        mlflow.log_metric("rmse", rmse)

        with open("models/preprocessor.b", "wb") as f_out:
            pickle.dump(dv, f_out)

        mlflow.log_artifact("models/preprocessor.b", artifact_path="preprocessor")

        mlflow.xgboost.log_model(
            booster,
            "xgboost-model"
        )
        
    # return run_id from mlflow
    return run.info.run_id


def run(year, month):
    df_train = read_dataframe(year, month)
    
    
    next_month = month + 1 if month < 12 else 1
    next_year = year if month < 12 else year + 1

    df_val = read_dataframe(next_year, next_month)

    X_train, dv = create_X(df_train)
    X_val, _ = create_X(df_val, dv=dv)

    target = "duration"
    y_train = df_train[target].values
    y_val = df_val[target].values

    run_id = train_model(X_train, y_train, X_val, y_val, dv)
    print(f"Model run_id: {run_id}")
    return run_id
    
    
if __name__ == "__main__":
    # use argparse to take year and month as arguments
    import argparse
    parser = argparse.ArgumentParser(description="Train a model to predict duration of taxi rides within a user selected month and year")
    parser.add_argument("--year", type=int, required=True, help="Year of the data to be used for training")
    parser.add_argument("--month", type=int, required=True, help="Month of the data to be used for training")
    args = parser.parse_args()
    
    run_id = run(year=args.year, month=args.month)
    
    # save run_id to a file
    with open("models/run_id.txt", "w") as f_out:
        f_out.write(run_id)

