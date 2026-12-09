from __future__ import annotations

import json
import math
import time
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, fbeta_score,
    mean_absolute_error, mean_squared_error, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.database.connection import get_engine

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

OUTPUT = ROOT / "reports" / "original_olist_benchmarks"
SEED = 42
HORIZON_DAYS = 90

REPEAT_CAT = [
    "customer_state", "seller_state", "purchase_month",
    "purchase_day_of_week", "purchase_time_of_day",
    "dominant_category", "primary_payment_type",
]
REPEAT_NUM = [
    "product_revenue", "freight_value", "total_order_value",
    "freight_to_product_ratio", "freight_share_of_total",
    "item_count", "unique_product_count", "unique_category_count",
    "seller_count", "average_item_price", "maximum_item_price",
    "average_product_weight_g", "average_product_volume_cm3",
    "average_product_photos", "average_product_name_length",
    "average_product_description_length", "same_state_seller_share",
    "high_freight_item_share", "payment_method_count",
    "maximum_installments", "uses_multiple_payments", "uses_installments",
    "approval_hours", "carrier_handoff_days", "delivery_days",
    "carrier_to_customer_days", "estimated_delivery_days",
    "delivery_variance_days", "is_late_delivery", "is_weekend_purchase",
]
LATE_CAT = [
    "customer_state", "seller_state", "purchase_month",
    "purchase_day_of_week", "purchase_time_of_day",
    "dominant_category", "primary_payment_type",
]
LATE_NUM = [
    "product_revenue", "freight_value", "total_order_value",
    "freight_to_product_ratio", "freight_share_of_total",
    "item_count", "unique_product_count", "unique_category_count",
    "seller_count", "average_item_price", "maximum_item_price",
    "average_product_weight_g", "average_product_volume_cm3",
    "average_product_photos", "average_product_name_length",
    "average_product_description_length", "same_state_seller_share",
    "high_freight_item_share", "payment_method_count",
    "maximum_installments", "uses_multiple_payments", "uses_installments",
    "estimated_delivery_days", "seller_customer_distance_km",
    "is_weekend_purchase",
]

SOURCE_COUNTS_SQL = """
SELECT
 (SELECT COUNT(*) FROM public.olist_orders) AS orders,
 (SELECT COUNT(DISTINCT customer_unique_id) FROM public.olist_customers) AS unique_customers,
 (SELECT COUNT(*) FROM public.olist_orders WHERE order_status='delivered') AS delivered_orders,
 (SELECT COUNT(*) FROM public.olist_orders
   WHERE order_status NOT IN ('canceled','unavailable')) AS valid_commercial_orders,
 (SELECT COUNT(*) FROM public.olist_order_items) AS item_rows,
 (SELECT COUNT(*) FROM public.olist_order_payments) AS payment_rows,
 (SELECT COUNT(*) FROM public.olist_order_reviews) AS review_rows,
 (SELECT MIN(order_purchase_timestamp) FROM public.olist_orders) AS first_purchase,
 (SELECT MAX(order_purchase_timestamp) FROM public.olist_orders) AS last_purchase
"""

SOURCE_FEATURE_SQL = """
WITH zip_geo AS (
 SELECT geolocation_zip_code_prefix AS zip_code,
        AVG(geolocation_lat) AS latitude,
        AVG(geolocation_lng) AS longitude
 FROM public.olist_geolocation
 WHERE geolocation_lat BETWEEN -90 AND 90
   AND geolocation_lng BETWEEN -180 AND 180
 GROUP BY geolocation_zip_code_prefix
),
item_enriched AS (
 SELECT oi.order_id, oi.product_id, oi.seller_id,
        oi.price::double precision AS price,
        oi.freight_value::double precision AS freight_value,
        p.product_category_name, p.product_name_lenght,
        p.product_description_lenght, p.product_photos_qty,
        p.product_weight_g,
        p.product_length_cm, p.product_height_cm, p.product_width_cm,
        s.seller_state, sg.latitude AS seller_latitude,
        sg.longitude AS seller_longitude, c.customer_state
 FROM public.olist_order_items oi
 JOIN public.olist_orders o ON o.order_id=oi.order_id
 JOIN public.olist_customers c ON c.customer_id=o.customer_id
 LEFT JOIN public.olist_products p ON p.product_id=oi.product_id
 LEFT JOIN public.olist_sellers s ON s.seller_id=oi.seller_id
 LEFT JOIN zip_geo sg ON sg.zip_code=s.seller_zip_code_prefix
),
item_agg AS (
 SELECT order_id,
        SUM(price) AS product_revenue,
        SUM(freight_value) AS freight_value,
        COUNT(*) AS item_count,
        COUNT(DISTINCT product_id) AS unique_product_count,
        COUNT(DISTINCT product_category_name) AS unique_category_count,
        COUNT(DISTINCT seller_id) AS seller_count,
        AVG(price) AS average_item_price,
        MAX(price) AS maximum_item_price,
        AVG(product_weight_g) AS average_product_weight_g,
        AVG(product_length_cm*product_height_cm*product_width_cm) AS average_product_volume_cm3,
        AVG(product_photos_qty) AS average_product_photos,
        AVG(product_name_lenght) AS average_product_name_length,
        AVG(product_description_lenght) AS average_product_description_length,
        AVG((freight_value > price*0.5)::int)::double precision AS high_freight_item_share,
        MODE() WITHIN GROUP (ORDER BY product_category_name) AS dominant_category,
        MODE() WITHIN GROUP (ORDER BY seller_state) AS seller_state,
        AVG(seller_latitude) AS seller_latitude,
        AVG(seller_longitude) AS seller_longitude,
        AVG((seller_state=customer_state)::int)::double precision AS same_state_seller_share
 FROM item_enriched
 GROUP BY order_id
),
payment_agg AS (
 SELECT order_id,
        COUNT(DISTINCT payment_type) AS payment_method_count,
        MAX(payment_installments) AS maximum_installments,
        (COUNT(*)>1)::int AS uses_multiple_payments,
        MAX((payment_installments>1)::int) AS uses_installments
 FROM public.olist_order_payments
 GROUP BY order_id
),
payment_primary AS (
 SELECT DISTINCT ON (order_id) order_id, payment_type AS primary_payment_type
 FROM public.olist_order_payments
 ORDER BY order_id, payment_value DESC, payment_sequential
)
SELECT
 o.order_id, c.customer_unique_id, o.order_status,
 o.order_purchase_timestamp, o.order_approved_at,
 o.order_delivered_carrier_date, o.order_delivered_customer_date,
 o.order_estimated_delivery_date,
 c.customer_state, c.customer_zip_code_prefix,
 cg.latitude AS customer_latitude, cg.longitude AS customer_longitude,
 COALESCE(i.product_revenue,0) AS product_revenue,
 COALESCE(i.freight_value,0) AS freight_value,
 COALESCE(i.item_count,0) AS item_count,
 COALESCE(i.unique_product_count,0) AS unique_product_count,
 COALESCE(i.unique_category_count,0) AS unique_category_count,
 COALESCE(i.seller_count,0) AS seller_count,
 i.average_item_price, i.maximum_item_price,
 i.average_product_weight_g, i.average_product_volume_cm3,
 i.average_product_photos, i.average_product_name_length,
 i.average_product_description_length, i.high_freight_item_share,
 COALESCE(i.dominant_category,'unknown') AS dominant_category,
 COALESCE(i.seller_state,'unknown') AS seller_state,
 i.seller_latitude, i.seller_longitude,
 COALESCE(i.same_state_seller_share,0) AS same_state_seller_share,
 COALESCE(p.payment_method_count,0) AS payment_method_count,
 COALESCE(p.maximum_installments,0) AS maximum_installments,
 COALESCE(p.uses_multiple_payments,0) AS uses_multiple_payments,
 COALESCE(p.uses_installments,0) AS uses_installments,
 COALESCE(pp.primary_payment_type,'unknown') AS primary_payment_type
FROM public.olist_orders o
JOIN public.olist_customers c ON c.customer_id=o.customer_id
LEFT JOIN item_agg i ON i.order_id=o.order_id
LEFT JOIN payment_agg p ON p.order_id=o.order_id
LEFT JOIN payment_primary pp ON pp.order_id=o.order_id
LEFT JOIN zip_geo cg ON cg.zip_code=c.customer_zip_code_prefix
ORDER BY o.order_purchase_timestamp,o.order_id
"""


def safe_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def haversine_km(frame: pd.DataFrame) -> pd.Series:
    lat1 = np.radians(pd.to_numeric(frame["customer_latitude"], errors="coerce"))
    lon1 = np.radians(pd.to_numeric(frame["customer_longitude"], errors="coerce"))
    lat2 = np.radians(pd.to_numeric(frame["seller_latitude"], errors="coerce"))
    lon2 = np.radians(pd.to_numeric(frame["seller_longitude"], errors="coerce"))
    a = (
        np.sin((lat2-lat1)/2)**2
        + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    )
    return pd.Series(6371.0088*2*np.arcsin(np.sqrt(np.clip(a,0,1))), index=frame.index)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    d = frame.copy()
    t = d["order_purchase_timestamp"]
    d["purchase_month"] = t.dt.month.astype("string")
    d["purchase_day_of_week"] = t.dt.dayofweek.astype("string")
    d["purchase_hour"] = t.dt.hour.astype("Int64")
    d["purchase_time_of_day"] = pd.cut(
        t.dt.hour, bins=[-1,5,11,17,23],
        labels=["night","morning","afternoon","evening"],
    ).astype("string")
    d["is_weekend_purchase"] = t.dt.dayofweek.isin([5,6]).astype(int)
    d["total_order_value"] = d["product_revenue"]+d["freight_value"]
    d["freight_to_product_ratio"] = (
        d["freight_value"]/d["product_revenue"].replace(0,np.nan)
    )
    d["freight_share_of_total"] = (
        d["freight_value"]/d["total_order_value"].replace(0,np.nan)
    )
    d["estimated_delivery_days"] = (
        d["order_estimated_delivery_date"]-t
    ).dt.total_seconds()/86400
    d["approval_hours"] = (
        d["order_approved_at"]-t
    ).dt.total_seconds()/3600
    d["carrier_handoff_days"] = (
        d["order_delivered_carrier_date"]-t
    ).dt.total_seconds()/86400
    d["delivery_days"] = (
        d["order_delivered_customer_date"]-t
    ).dt.total_seconds()/86400
    d["carrier_to_customer_days"] = (
        d["order_delivered_customer_date"]-d["order_delivered_carrier_date"]
    ).dt.total_seconds()/86400
    d["delivery_variance_days"] = (
        d["order_delivered_customer_date"]-d["order_estimated_delivery_date"]
    ).dt.total_seconds()/86400
    d["is_late_delivery"] = (
        d["order_delivered_customer_date"]>d["order_estimated_delivery_date"]
    ).astype("Int64")
    d["seller_customer_distance_km"] = haversine_km(d)
    return d


def load_source() -> tuple[pd.DataFrame, dict[str, Any]]:
    engine = get_engine()
    with engine.connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        counts = pd.read_sql_query(text(SOURCE_COUNTS_SQL), conn).iloc[0].to_dict()
        orders = pd.read_sql_query(text(SOURCE_FEATURE_SQL), conn)
    for col in [
        "order_purchase_timestamp","order_approved_at",
        "order_delivered_carrier_date","order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        orders[col] = pd.to_datetime(orders[col], errors="coerce")
    if len(orders) != int(counts["orders"]) or orders["order_id"].duplicated().any():
        raise RuntimeError("Raw feature extraction changed the one-row-per-order source grain.")
    if orders[["customer_unique_id","order_purchase_timestamp"]].isna().any().any():
        raise RuntimeError("Missing customer or purchase timestamp in Olist source.")
    orders = add_features(orders).sort_values(
        ["order_purchase_timestamp","order_id"]
    ).reset_index(drop=True)
    counts["order_feature_rows"] = len(orders)
    counts["unique_customers_on_orders"] = int(orders["customer_unique_id"].nunique())
    counts["source"] = "Supabase public Olist raw tables, read-only transaction"
    counts["raw_data_exported"] = False
    return orders, safe_json(counts)


def build_repeat_dataset(orders: pd.DataFrame) -> pd.DataFrame:
    delivered = orders.loc[
        orders["order_status"].eq("delivered")
        & orders["order_delivered_customer_date"].notna()
    ].copy()
    first = delivered.sort_values(
        ["customer_unique_id","order_purchase_timestamp","order_id"]
    ).drop_duplicates("customer_unique_id").copy()
    first = first.rename(columns={
        "order_purchase_timestamp":"first_purchase_timestamp",
        "order_delivered_customer_date":"prediction_timestamp",
    })
    source_end = orders["order_purchase_timestamp"].max()
    first = first.loc[
        first["prediction_timestamp"] <= source_end-pd.Timedelta(days=HORIZON_DAYS)
    ].copy()
    valid = orders.loc[
        ~orders["order_status"].isin(["canceled","unavailable"]),
        ["customer_unique_id","order_purchase_timestamp"],
    ].dropna().sort_values("order_purchase_timestamp")
    left = first[["customer_unique_id","prediction_timestamp"]].sort_values("prediction_timestamp")
    nxt = pd.merge_asof(
        left, valid,
        left_on="prediction_timestamp", right_on="order_purchase_timestamp",
        by="customer_unique_id", direction="forward",
        allow_exact_matches=False, tolerance=pd.Timedelta(days=HORIZON_DAYS),
    )
    first = first.sort_values("prediction_timestamp").reset_index(drop=True)
    nxt = nxt.sort_values("prediction_timestamp").reset_index(drop=True)
    if not first["customer_unique_id"].equals(nxt["customer_unique_id"]):
        raise RuntimeError("Forward-label rows do not align with first-order features.")
    first["repeat_target"] = nxt["order_purchase_timestamp"].notna().astype(int).to_numpy()
    if first["customer_unique_id"].duplicated().any():
        raise RuntimeError("Repeat task must contain one row per unique customer.")
    if (first["prediction_timestamp"]+pd.Timedelta(days=HORIZON_DAYS)>source_end).any():
        raise RuntimeError("Incomplete 90-day target window was retained.")
    return first.sort_values(["prediction_timestamp","customer_unique_id"]).reset_index(drop=True)


def purged_split(data: pd.DataFrame, time_col: str) -> tuple[np.ndarray,np.ndarray,np.ndarray,dict[str,Any]]:
    dates = pd.to_datetime(data[time_col], errors="coerce")
    unique = pd.DatetimeIndex(sorted(dates.dropna().unique()))
    if len(unique)<20:
        raise ValueError("At least 20 unique dates are required.")
    vstart = unique[int(np.floor(len(unique)*0.70))]
    tstart = unique[int(np.floor(len(unique)*0.85))]
    h = pd.Timedelta(days=HORIZON_DAYS)
    train_mask = dates+h <= vstart
    val_mask = dates.ge(vstart)&(dates+h<=tstart)
    test_mask = dates.ge(tstart)
    train = np.flatnonzero(train_mask.to_numpy())
    val = np.flatnonzero(val_mask.to_numpy())
    test = np.flatnonzero(test_mask.to_numpy())
    if min(len(train),len(val),len(test))==0:
        raise ValueError("Purged chronological split is empty.")
    if dates.iloc[train].max()+h>dates.iloc[val].min():
        raise RuntimeError("Train labels cross validation boundary.")
    if dates.iloc[val].max()+h>dates.iloc[test].min():
        raise RuntimeError("Validation labels cross test boundary.")
    periods = {
        "train_start":str(dates.iloc[train].min()),
        "train_end":str(dates.iloc[train].max()),
        "validation_start":str(dates.iloc[val].min()),
        "validation_end":str(dates.iloc[val].max()),
        "test_start":str(dates.iloc[test].min()),
        "test_end":str(dates.iloc[test].max()),
        "embargo_days":HORIZON_DAYS,
        "train_rows":len(train),"validation_rows":len(val),"test_rows":len(test),
        "embargo_rows":len(data)-len(train)-len(val)-len(test),
    }
    return train,val,test,periods


def preprocessor(cat: list[str], num: list[str], scale: bool) -> ColumnTransformer:
    num_steps = [("imputer",SimpleImputer(strategy="median",add_indicator=True))]
    if scale:
        num_steps.append(("scaler",StandardScaler()))
    cat_pipe = Pipeline([
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=10)),
    ])
    return ColumnTransformer([
        ("num",Pipeline(num_steps),num),
        ("cat",cat_pipe,cat),
    ])


def make_models(cat: list[str], num: list[str], pos_rate: float, repeat: bool) -> dict[str,Pipeline]:
    models = {
        "published_logistic_regression":Pipeline([
            ("prep",preprocessor(cat,num,True)),
            ("model",LogisticRegression(
                C=0.001 if repeat else 0.1,
                max_iter=4000,class_weight="balanced",
                solver="liblinear",random_state=SEED,
            )),
        ]),
        "published_random_forest":Pipeline([
            ("prep",preprocessor(cat,num,False)),
            ("model",RandomForestClassifier(
                n_estimators=300,max_depth=12,min_samples_leaf=20,
                max_features="sqrt",class_weight="balanced_subsample",
                n_jobs=2,random_state=SEED,
            )),
        ]),
    }
    if XGBClassifier is not None:
        models["published_xgboost"] = Pipeline([
            ("prep",preprocessor(cat,num,False)),
            ("model",XGBClassifier(
                objective="binary:logistic",eval_metric="aucpr" if repeat else "auc",
                n_estimators=400,max_depth=4,learning_rate=0.05,
                min_child_weight=3,subsample=0.85,colsample_bytree=0.85,
                reg_lambda=5.0,scale_pos_weight=max(1.0,(1-pos_rate)/max(pos_rate,1e-8)),
                tree_method="hist",n_jobs=2,random_state=SEED,
            )),
        ])
    if LGBMClassifier is not None:
        models["our_regularized_lightgbm"] = Pipeline([
            ("prep",preprocessor(cat,num,False)),
            ("model",LGBMClassifier(
                objective="binary",n_estimators=700 if repeat else 500,
                learning_rate=0.025,num_leaves=7,max_depth=3,
                min_child_samples=100,reg_alpha=1.0,reg_lambda=10.0,
                colsample_bytree=0.85,subsample=0.85,subsample_freq=1,
                class_weight="balanced",n_jobs=2,verbosity=-1,random_state=SEED,
            )),
        ])
    return models


def top_k(y: np.ndarray, scores: np.ndarray) -> list[dict[str,Any]]:
    order=np.argsort(-scores,kind="mergesort")
    sy=np.asarray(y,dtype=int)[order]
    prevalence=float(np.mean(y))
    total=int(np.sum(y))
    rows=[]
    for frac in (0.01,0.05,0.10,0.20,0.30):
        k=max(1,int(math.ceil(len(y)*frac)))
        hits=int(sy[:k].sum())
        precision=hits/k
        rows.append({
            "fraction":frac,"selected":k,"events_captured":hits,
            "precision":precision,
            "recall":hits/total if total else None,
            "lift":precision/prevalence if prevalence else None,
            "random_expected_events":k*prevalence,
        })
    return rows


def metrics(y: np.ndarray,scores: np.ndarray) -> dict[str,Any]:
    y=np.asarray(y,dtype=int); scores=np.asarray(scores,dtype=float)
    if len(np.unique(y))!=2 or not np.isfinite(scores).all():
        raise ValueError("Metrics require both target classes and finite scores.")
    return {
        "rows":len(y),"events":int(y.sum()),"prevalence":float(y.mean()),
        "pr_auc":float(average_precision_score(y,scores)),
        "roc_auc":float(roc_auc_score(y,scores)),
        "brier_score":float(brier_score_loss(y,np.clip(scores,0,1))),
        "top_k":top_k(y,scores),
    }


def bootstrap_ci(y: np.ndarray,scores: np.ndarray,ids: np.ndarray,n: int=200) -> dict[str,Any]:
    ids=np.asarray(ids).astype(str)
    unique=np.unique(ids)
    buckets={i:np.flatnonzero(ids==i) for i in unique}
    rng=np.random.default_rng(SEED)
    aps=[]; rocs=[]
    for _ in range(n):
        picked=rng.choice(unique,size=len(unique),replace=True)
        idx=np.concatenate([buckets[k] for k in picked])
        if len(np.unique(y[idx]))<2: continue
        aps.append(average_precision_score(y[idx],scores[idx]))
        rocs.append(roc_auc_score(y[idx],scores[idx]))
    if not aps:
        return {"valid_replicates":0,"pr_auc_ci95":None,"roc_auc_ci95":None}
    return {
        "valid_replicates":len(aps),
        "pr_auc_ci95":[float(x) for x in np.quantile(aps,[.025,.975])],
        "roc_auc_ci95":[float(x) for x in np.quantile(rocs,[.025,.975])],
    }


def run_model_task(data: pd.DataFrame,target: str,time_col: str,cat: list[str],num: list[str],selection_metric: str) -> dict[str,Any]:
    train_idx,val_idx,test_idx,periods=purged_split(data,time_col)
    train=data.iloc[train_idx]; val=data.iloc[val_idx]; test=data.iloc[test_idx]
    ytr=train[target].astype(int).to_numpy()
    yv=val[target].astype(int).to_numpy()
    yt=test[target].astype(int).to_numpy()
    if min(int(ytr.sum()),int(yv.sum()),int(yt.sum()))<2:
        raise ValueError("A temporal split contains too few positive events.")
    cols=cat+num
    candidates=make_models(cat,num,float(ytr.mean()),repeat=(target=="repeat_target"))
    validation=[]
    fitted={}
    for name,est in candidates.items():
        tic=time.perf_counter()
        model=est
        model.fit(train[cols],ytr)
        pred=model.predict_proba(val[cols])[:,1]
        m=metrics(yv,pred)
        validation.append({
            "model":name,"fit_seconds":time.perf_counter()-tic,
            "pr_auc":m["pr_auc"],"roc_auc":m["roc_auc"],
            "brier_score":m["brier_score"],
            "precision_at_10pct":m["top_k"][2]["precision"],
            "recall_at_10pct":m["top_k"][2]["recall"],
            "lift_at_10pct":m["top_k"][2]["lift"],
        })
        fitted[name]=model
    table=pd.DataFrame(validation).sort_values([selection_metric,"lift_at_10pct"],ascending=False)
    selected=str(table.iloc[0]["model"])
    val_scores=fitted[selected].predict_proba(val[cols])[:,1]
    final=candidates[selected]
    dev=pd.concat([train,val],ignore_index=True)
    final.fit(dev[cols],dev[target].astype(int).to_numpy())
    test_scores=final.predict_proba(test[cols])[:,1]
    result={
        "selected_model":selected,"selection_metric":selection_metric,
        "validation_comparison":table.to_dict(orient="records"),
        "validation_selected_metrics":metrics(yv,val_scores),
        "test_metrics":metrics(yt,test_scores),
        "test_confidence_intervals":bootstrap_ci(yt,test_scores,test["customer_unique_id"].astype(str).to_numpy()),
        "split":periods,
        "split_events":{"train":int(ytr.sum()),"validation":int(yv.sum()),"test":int(yt.sum())},
        "features":cols,
        "feature_count":len(cols),
        "threshold_f2":None,
    }
    return safe_json(result)


def run_repeat(orders: pd.DataFrame) -> dict[str,Any]:
    d=build_repeat_dataset(orders)
    result=run_model_task(d,"repeat_target","prediction_timestamp",REPEAT_CAT,REPEAT_NUM,"pr_auc")
    result["task_definition"]=(
        "At first delivered order delivery timestamp predict a subsequent valid "
        "commercial order purchased in the next 90 days; one row per customer."
    )
    result["reference"]={
        "repository":"bori-dori/olist-retention-prediction",
        "test_pr_auc":0.01913473961305269,
        "test_roc_auc":0.6074971323327464,
        "test_prevalence":0.012297676100913283,
        "top10_lift":1.544,
        "qualification":"Published chronological split does not document a 90-day forward-label embargo; our split includes one.",
    }
    return result


def run_late(orders: pd.DataFrame) -> dict[str,Any]:
    d=orders.loc[
        orders["order_status"].eq("delivered")
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
    ].copy()
    d["late_target"]=(d["order_delivered_customer_date"]>d["order_estimated_delivery_date"]).astype(int)

    # Predict at checkout only. Actual delivery/carrier/review columns never enter X.
    train=d.loc[
        (d["order_purchase_timestamp"]<pd.Timestamp("2018-01-01"))
        & (d["order_delivered_customer_date"]<pd.Timestamp("2018-01-01"))
    ].copy()
    val=d.loc[
        (d["order_purchase_timestamp"]>=pd.Timestamp("2018-01-01"))
        & (d["order_purchase_timestamp"]<pd.Timestamp("2018-04-01"))
        & (d["order_delivered_customer_date"]<pd.Timestamp("2018-04-01"))
    ].copy()
    test=d.loc[
        (d["order_purchase_timestamp"]>=pd.Timestamp("2018-04-01"))
        & (d["order_purchase_timestamp"]<pd.Timestamp("2018-09-01"))
    ].copy()
    cat=LATE_CAT; num=LATE_NUM; cols=cat+num
    ytr=train["late_target"].to_numpy(dtype=int)
    yv=val["late_target"].to_numpy(dtype=int)
    yt=test["late_target"].to_numpy(dtype=int)
    if min(int(ytr.sum()),int(yv.sum()),int(yt.sum()))<2:
        raise ValueError("Late-delivery split lacks positive events.")
    candidates=make_models(cat,num,float(ytr.mean()),repeat=False)
    validation=[]; fitted={}
    for name,est in candidates.items():
        tic=time.perf_counter()
        est.fit(train[cols],ytr)
        pred=est.predict_proba(val[cols])[:,1]
        m=metrics(yv,pred)
        validation.append({
            "model":name,"fit_seconds":time.perf_counter()-tic,
            "pr_auc":m["pr_auc"],"roc_auc":m["roc_auc"],
            "brier_score":m["brier_score"],
            "precision_at_10pct":m["top_k"][2]["precision"],
            "recall_at_10pct":m["top_k"][2]["recall"],
            "lift_at_10pct":m["top_k"][2]["lift"],
        })
        fitted[name]=est
    table=pd.DataFrame(validation).sort_values(["roc_auc","pr_auc"],ascending=False)
    selected=str(table.iloc[0]["model"])
    dev=pd.concat([train,val],ignore_index=True)
    final=candidates[selected]
    final.fit(dev[cols],dev["late_target"].to_numpy(dtype=int))
    scores=final.predict_proba(test[cols])[:,1]
    result={
        "selected_model":selected,
        "selection_metric":"validation ROC-AUC (PR-AUC secondary)",
        "validation_comparison":table.to_dict(orient="records"),
        "train":{"rows":len(train),"events":int(ytr.sum()),"prevalence":float(ytr.mean())},
        "validation":{"rows":len(val),"events":int(yv.sum()),"prevalence":float(yv.mean())},
        "test":{"start":str(test["order_purchase_timestamp"].min()),"end":str(test["order_purchase_timestamp"].max()),"rows":len(test),"events":int(yt.sum()),"prevalence":float(yt.mean())},
        "test_metrics":metrics(yt,scores),
        "test_confidence_intervals":bootstrap_ci(yt,scores,test["customer_unique_id"].astype(str).to_numpy()),
        "predictors":cols,
        "explicitly_excluded":["order_delivered_customer_date","order_delivered_carrier_date","delivery_days","carrier_to_customer_days","delivery_variance_days","is_late_delivery","review_score","review_answer_timestamp"],
        "reference":{
            "repository":"eQuaEnoo/olist-ecommerce-analysis",
            "test_roc_auc":0.704,"test_roc_auc_ci95":[0.692,0.717],
            "test_pr_auc":0.091,"published_prevalence":0.044,
            "top10_late_capture":0.232,"top10_lift":2.3,
            "qualification":"Public project notes exploratory feature/split choices used full history including test period; our selection uses only pre-test validation.",
        },
    }
    return safe_json(result)


def forecast_metrics(actual: np.ndarray,pred: np.ndarray,scale: float) -> dict[str,float]:
    err=pred-actual
    denom=np.abs(actual)+np.abs(pred)
    smape=np.mean(np.divide(2*np.abs(err),denom,out=np.zeros_like(denom),where=denom>0))*100
    return {
        "mae":float(mean_absolute_error(actual,pred)),
        "rmse":float(np.sqrt(mean_squared_error(actual,pred))),
        "wape_pct":float(np.abs(err).sum()/max(np.abs(actual).sum(),1e-12)*100),
        "smape_pct":float(smape),
        "mase":float(mean_absolute_error(actual,pred)/max(scale,1e-12)),
    }


def one_step_forecast(method: str,history: np.ndarray,next_month: pd.Timestamp) -> float:
    if method=="naive_last": return max(0.0,float(history[-1]))
    if method=="seasonal_naive_12":
        return max(0.0,float(history[-12]))
    if method=="holt_damped_log":
        fitted=ExponentialSmoothing(
            np.log1p(history),trend="add",damped_trend=True,
            seasonal=None,initialization_method="estimated"
        ).fit(optimized=True)
        return max(0.0,float(np.expm1(np.asarray(fitted.forecast(1))[0])))
    if method=="fourier_ridge_log":
        t=np.arange(len(history),dtype=float)
        m=np.arange(len(history))%12
        x=np.column_stack([t/12,np.sin(2*np.pi*m/12),np.cos(2*np.pi*m/12),np.sin(4*np.pi*m/12),np.cos(4*np.pi*m/12)])
        nm=(next_month.month-1)%12
        xn=np.asarray([[len(history)/12,np.sin(2*np.pi*nm/12),np.cos(2*np.pi*nm/12),np.sin(4*np.pi*nm/12),np.cos(4*np.pi*nm/12)]])
        model=Ridge(alpha=8.0).fit(x,np.log1p(history))
        return max(0.0,float(np.expm1(model.predict(xn)[0])))
    raise ValueError(method)


def run_forecast(orders: pd.DataFrame) -> dict[str,Any]:
    d=orders.loc[
        orders["order_status"].eq("delivered")
        & orders["order_delivered_customer_date"].notna()
    ].copy()
    d["month"]=d["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    m=d.loc[
        d["month"].between(pd.Timestamp("2017-01-01"),pd.Timestamp("2018-08-01"))
    ].groupby("month").agg(
        orders=("order_id","nunique"),
        product_revenue=("product_revenue","sum"),
    ).reset_index().sort_values("month")
    expected=pd.date_range("2017-01-01","2018-08-01",freq="MS")
    if not m["month"].reset_index(drop=True).equals(pd.Series(expected)):
        raise ValueError("Expected 20 continuous complete months from raw Olist.")
    methods=["naive_last","seasonal_naive_12","holt_damped_log","fourier_ridge_log"]
    report={}; all_rows=[]
    for target in ["orders","product_revenue"]:
        values=m[target].to_numpy(dtype=float)
        actual=[]; forecasts={name:[] for name in methods}; months=[]
        for i in range(12,len(values)):
            nxt=m.iloc[i]["month"]; actual.append(values[i]); months.append(nxt)
            for name in methods:
                forecasts[name].append(one_step_forecast(name,values[:i],nxt))
        y=np.asarray(actual,dtype=float)
        scale=float(np.mean(np.abs(np.diff(values[:12]))))
        by_method={}
        for name in methods:
            metric=forecast_metrics(y,np.asarray(forecasts[name]),scale)
            by_method[name]=metric
            all_rows.append({"target":target,"method":name,**metric})
        winner=min(methods,key=lambda name:by_method[name]["wape_pct"])
        report[target]={
            "observations":len(values),"history_start":str(m.iloc[0]["month"].date()),
            "history_end":str(m.iloc[-1]["month"].date()),
            "backtest_start":str(months[0].date()),"backtest_end":str(months[-1].date()),
            "test_origins":len(months),"metrics":by_method,"winner_by_wape":winner,
        }
    pd.DataFrame(all_rows).to_csv(OUTPUT/"raw_monthly_forecast_metrics.csv",index=False)
    return {
        "source":"aggregated directly from raw delivered Olist order/item rows",
        "history":"20 complete monthly observations Jan 2017-Aug 2018",
        "backtest":"8 expanding-window one-step test origins; initial 12 months are training",
        "targets":report,
        "caveat":"Only eight forecast origins are available; use as a baseline diagnostic, not robust long-horizon forecasting.",
    }


def main() -> None:
    OUTPUT.mkdir(parents=True,exist_ok=True)
    orders,profile=load_source()
    repeat=run_repeat(orders)
    late=run_late(orders)
    forecast=run_forecast(orders)
    report={
        "experiment":"original Olist raw-source published reference benchmarks and our independent candidates",
        "created_utc":pd.Timestamp.now(tz="UTC").isoformat(),
        "source_profile":profile,
        "repeat_purchase":repeat,
        "late_delivery":late,
        "monthly_forecast":forecast,
        "database":{"read_only":True,"tables_created_or_modified":False,"raw_rows_exported":False},
    }
    (OUTPUT/"original_olist_benchmark_report.json").write_text(
        json.dumps(safe_json(report),indent=2),encoding="utf-8"
    )
    print(json.dumps(safe_json(report),indent=2))
    print("Reports saved to",OUTPUT)


if __name__=="__main__":
    main()
