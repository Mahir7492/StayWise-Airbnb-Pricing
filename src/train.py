"""Train and compare regression models, track runs, and register the winner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.data import load_data
from src.preprocess import clean_rows, make_pipeline, RAW_FEATURES

SEED = 42
EXPERIMENT = "StayWise-Airbnb-Price-Prediction"
REGISTRY_NAME = "StayWiseAirbnbPrice"


def metrics(y, pred):
    return {"mae": float(mean_absolute_error(y, pred)),
            "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred))}


def diagnostic_plot(y, pred, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    limit = float(np.quantile(y, .99))
    ax[0].scatter(y, pred, s=7, alpha=.25, color="#2563eb")
    ax[0].plot([0, limit], [0, limit], "--", color="black")
    ax[0].set(xlim=(0, limit), ylim=(0, limit), xlabel="Actual USD/night",
              ylabel="Predicted USD/night", title="Actual vs predicted (99th-percentile view)")
    ax[1].hist(y-pred, bins=60, range=(-limit, limit), color="#0f766e")
    ax[1].set(xlabel="Actual minus predicted (USD)", ylabel="Listings",
              title="Residual distribution (central range)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(args):
    reports = Path(args.output)
    reports.mkdir(parents=True, exist_ok=True)
    raw = load_data(args.source)
    fingerprint = hashlib.sha256(pd.util.hash_pandas_object(raw, index=False).values.tobytes()).hexdigest()
    raw_profile = {"shape": list(raw.shape), "missing_values": raw.isna().sum().to_dict(),
                   "price_summary": raw["price"].describe(percentiles=[.95,.99]).to_dict()}
    clean, audit = clean_rows(raw)
    train, rest = train_test_split(clean, test_size=.4, random_state=SEED)
    val, test = train_test_split(rest, test_size=.5, random_state=SEED)
    # The cutoff is estimated using training labels only. Validation/test retain
    # all valid prices, including expensive properties, for honest evaluation.
    cap = float(train["price"].quantile(.99))
    fit_data = train.loc[train["price"] <= cap]
    audit.update({"train_rows_before_outlier_filter":len(train), "train_rows_used":len(fit_data),
                  "training_outliers_removed":len(train)-len(fit_data),
                  "training_price_p99":cap,"validation_rows":len(val),"test_rows":len(test),
                  "dataset_fingerprint":fingerprint})
    for name, data in [("data_audit.json",audit), ("raw_profile.json",raw_profile)]:
        (reports/name).write_text(json.dumps(data, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(1,2,figsize=(10,4))
    clean.loc[clean.price <= clean.price.quantile(.99),"price"].hist(bins=45,ax=ax[0],color="#2563eb")
    ax[0].set(title="Price distribution (central 99%)",xlabel="USD/night",ylabel="Listings")
    clean.groupby("room_type")["price"].median().sort_values().plot.barh(ax=ax[1],color="#0f766e")
    ax[1].set(title="Median price by room type",xlabel="USD/night",ylabel="")
    fig.tight_layout(); fig.savefig(reports/"dataset_overview.png",dpi=140); plt.close(fig)

    tracking = not args.no_mlflow
    if tracking:
        import mlflow
        import mlflow.sklearn
        from mlflow.models import infer_signature
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
    models = {
        "Median baseline": (DummyRegressor(strategy="median"), False),
        "Ridge regression": (Ridge(alpha=10.0, solver="lsqr"), False),
        "Random forest": (RandomForestRegressor(n_estimators=80,max_depth=18,min_samples_leaf=4,
                                               max_features=.65,random_state=SEED,n_jobs=2),False),
        "Histogram gradient boosting": (HistGradientBoostingRegressor(max_iter=160,learning_rate=.08,
                                              max_leaf_nodes=31,l2_regularization=2,random_state=SEED),True)
    }
    X_fit, y_fit = fit_data[RAW_FEATURES], fit_data.price
    X_val, y_val = val[RAW_FEATURES], val.price
    results, pipelines, run_ids, model_uris = [], {}, {}, {}
    for label, (estimator, dense) in models.items():
        print(f"Training {label}...",flush=True)
        pipe = make_pipeline(estimator, dense)
        start = time.perf_counter()
        pipe.fit(X_fit,y_fit)
        elapsed = time.perf_counter()-start
        pred = pipe.predict(X_val)
        score = metrics(y_val,pred)
        typical = y_val <= cap
        score["mae_under_train_p99"] = float(mean_absolute_error(y_val[typical],pred[typical]))
        slug = label.lower().replace(" ","_")
        plot = reports/f"{slug}_validation.png"
        diagnostic_plot(y_val,pred,plot,label+" — validation")
        row = {"model":label, **{f"val_{k}":v for k,v in score.items()}, "fit_seconds":elapsed}
        if tracking:
            with mlflow.start_run(run_name=label) as run:
                mlflow.log_params({"model":label,"random_seed":SEED,"data_source":args.source,
                                   "training_price_p99":cap,"train_rows":len(fit_data),
                                   "validation_rows":len(val),"split":"60/20/20",
                                   "target_outlier_policy":"trim train only",
                                   **{f"model__{k}":str(v) for k,v in estimator.get_params().items()}})
                mlflow.log_metrics({k:v for k,v in row.items() if k!="model"})
                mlflow.set_tag("dataset_fingerprint",fingerprint)
                mlflow.log_artifact(str(plot),"diagnostics")
                mlflow.log_artifact(str(reports/"data_audit.json"),"data")
                mlflow.log_artifact(str(reports/"raw_profile.json"),"data")
                mlflow.log_artifact(str(reports/"dataset_overview.png"),"data")
                example = X_val.head(3).copy()
                example["last_review"] = example["last_review"].fillna("")
                info = mlflow.sklearn.log_model(pipe,name="model",signature=infer_signature(example,pipe.predict(example)),
                                               input_example=example,code_paths=["src"])
                run_ids[label],model_uris[label] = run.info.run_id,info.model_uri
        pipelines[label] = pipe
        results.append(row)
        print(row,flush=True)
    table = pd.DataFrame(results).sort_values("val_mae").reset_index(drop=True)
    table.to_csv(reports/"model_comparison.csv",index=False)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.barh(table.model[::-1],table.val_mae[::-1],color="#2563eb")
    ax.set(xlabel="Validation MAE (USD/night; lower is better)",title="Regression model comparison")
    fig.tight_layout();fig.savefig(reports/"model_comparison.png",dpi=140);plt.close(fig)

    winner = table.iloc[0]["model"]
    predictions = pipelines[winner].predict(test[RAW_FEATURES])
    test_scores = metrics(test.price,predictions)
    typical = test.price<=cap
    test_scores["mae_under_train_p99"] = float(mean_absolute_error(test.price[typical],predictions[typical]))
    diagnostic_plot(test.price,predictions,reports/"best_model_test.png",winner+" — held-out test")
    summary = {"selected_model":winner,"selection_metric":"validation MAE (all positive prices)",
               "test_metrics":test_scores,"tracking_enabled":tracking,
               "data_access":"S3" if args.source.startswith("s3://") else "local CSV"}
    if tracking:
        with mlflow.start_run(run_id=run_ids[winner]):
            mlflow.log_metrics({f"test_{k}":v for k,v in test_scores.items()})
            mlflow.log_artifact(str(reports/"best_model_test.png"),"diagnostics")
            mlflow.log_artifact(str(reports/"model_comparison.csv"),"comparison")
            mlflow.log_artifact(str(reports/"model_comparison.png"),"comparison")
            mlflow.set_tag("selected_best_model","true")
        version = mlflow.register_model(model_uris[winner],REGISTRY_NAME)
        client = MlflowClient()
        client.set_registered_model_alias(REGISTRY_NAME,"champion",version.version)
        summary.update({"registered_model":REGISTRY_NAME,"version":str(version.version),
                        "run_id":run_ids[winner],"alias":"champion"})
        loaded = mlflow.sklearn.load_model(f"models:/{REGISTRY_NAME}@champion")
        np.testing.assert_allclose(loaded.predict(test[RAW_FEATURES].head(5)),predictions[:5])
        summary["registry_reload_verified"]=True
    (reports/"test_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=os.getenv("AIRBNB_DATA_URI"),required=not os.getenv("AIRBNB_DATA_URI"))
    parser.add_argument("--tracking-uri",default=os.getenv("MLFLOW_TRACKING_URI","sqlite:///mlflow.db"))
    parser.add_argument("--output",default="reports")
    parser.add_argument("--no-mlflow",action="store_true",help="Local diagnostic only; not sufficient for final assignment")
    main(parser.parse_args())
