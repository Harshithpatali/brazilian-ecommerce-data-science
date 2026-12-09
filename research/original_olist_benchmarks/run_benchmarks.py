from __future__ import annotations

import json
import math
import time
import sys
import joblib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.metrics import (
    average_precision_score, brier_score_loss, f1_score, fbeta_score,
    mean_absolute_error, mean_squared_error, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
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
HORIZON = pd.Timedelta(HORIZON_DAYS, unit="D")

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
        percentile_cont(0.5) WITHIN GROUP (ORDER BY geolocation_lat) AS latitude,
        percentile_cont(0.5) WITHIN GROUP (ORDER BY geolocation_lng) AS longitude
 FROM public.olist_geolocation
 WHERE geolocation_lat BETWEEN -90 AND 90
   AND geolocation_lng BETWEEN -180 AND 180
 GROUP BY geolocation_zip_code_prefix
),
item_enriched AS (
 SELECT oi.order_id, oi.order_item_id, oi.product_id, oi.seller_id,
        oi.price::double precision AS price,
        oi.freight_value::double precision AS freight_value,
        p.product_category_name, tr.product_category_name_english,
        p.product_name_lenght, p.product_description_lenght,
        p.product_photos_qty, p.product_weight_g,
        p.product_length_cm, p.product_height_cm, p.product_width_cm,
        s.seller_state, sg.latitude AS seller_latitude,
        sg.longitude AS seller_longitude, c.customer_state,
        cg.latitude AS customer_latitude, cg.longitude AS customer_longitude,
        CASE
          WHEN sg.latitude IS NULL OR sg.longitude IS NULL
            OR cg.latitude IS NULL OR cg.longitude IS NULL THEN NULL
          ELSE 6371.0 * 2 * ASIN(SQRT(LEAST(1.0, GREATEST(0.0,
            POWER(SIN(RADIANS(sg.latitude-cg.latitude)/2),2)
            + COS(RADIANS(cg.latitude))*COS(RADIANS(sg.latitude))
              * POWER(SIN(RADIANS(sg.longitude-cg.longitude)/2),2)
          ))))
        END AS distance_km
 FROM public.olist_order_items oi
 JOIN public.olist_orders o ON o.order_id=oi.order_id
 JOIN public.olist_customers c ON c.customer_id=o.customer_id
 LEFT JOIN public.olist_products p ON p.product_id=oi.product_id
 LEFT JOIN public.product_category_name_translation tr
   ON tr.product_category_name=p.product_category_name
 LEFT JOIN public.olist_sellers s ON s.seller_id=oi.seller_id
 LEFT JOIN zip_geo sg ON sg.zip_code=s.seller_zip_code_prefix
 LEFT JOIN zip_geo cg ON cg.zip_code=c.customer_zip_code_prefix
),
item_agg AS (
 SELECT order_id,
        SUM(price) AS product_revenue,
        SUM(price) AS total_price,
        SUM(freight_value) AS freight_value,
        SUM(freight_value) AS total_freight,
        COUNT(*) AS item_count,
        COUNT(DISTINCT product_id) AS unique_product_count,
        COUNT(DISTINCT product_id) AS distinct_product_count,
        COUNT(DISTINCT product_category_name) AS unique_category_count,
        COUNT(DISTINCT seller_id) AS seller_count,
        AVG(price) AS average_item_price,
        MAX(price) AS maximum_item_price,
        AVG(product_weight_g) AS average_product_weight_g,
        AVG(product_weight_g) AS mean_product_weight_g,
        MAX(product_weight_g) AS max_product_weight_g,
        SUM(product_length_cm*product_height_cm*product_width_cm) AS total_product_volume_cm3,
        AVG(product_length_cm*product_height_cm*product_width_cm) AS average_product_volume_cm3,
        AVG(product_photos_qty) AS average_product_photos,
        AVG(product_name_lenght) AS average_product_name_length,
        AVG(product_description_lenght) AS average_product_description_length,
        AVG((freight_value > price*0.5)::int)::double precision AS high_freight_item_share,
        MODE() WITHIN GROUP (ORDER BY product_category_name) AS dominant_category,
        MODE() WITHIN GROUP (ORDER BY product_category_name_english) AS primary_product_category,
        MODE() WITHIN GROUP (ORDER BY seller_state) AS seller_state,
        MODE() WITHIN GROUP (ORDER BY seller_state) AS any_seller_state,
        AVG(seller_latitude) AS seller_latitude,
        AVG(seller_longitude) AS seller_longitude,
        AVG(distance_km) AS mean_distance_km,
        MAX(distance_km) AS max_distance_km,
        AVG((seller_state=customer_state)::int)::double precision AS same_state_seller_share,
        AVG((seller_state=customer_state)::int)::double precision AS same_state_item_share
 FROM item_enriched
 GROUP BY order_id
),
primary_category AS (
 SELECT DISTINCT ON (order_id) order_id,
        product_category_name_english AS primary_product_category
 FROM item_enriched
 ORDER BY order_id, price DESC NULLS LAST, order_item_id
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
 COALESCE(i.total_price,0) AS total_price,
 COALESCE(i.freight_value,0) AS freight_value,
 COALESCE(i.total_freight,0) AS total_freight,
 COALESCE(i.item_count,0) AS item_count,
 COALESCE(i.unique_product_count,0) AS unique_product_count,
 COALESCE(i.distinct_product_count,0) AS distinct_product_count,
 COALESCE(i.unique_category_count,0) AS unique_category_count,
 COALESCE(i.seller_count,0) AS seller_count,
 i.average_item_price, i.maximum_item_price,
 i.average_product_weight_g, i.mean_product_weight_g, i.max_product_weight_g,
 i.average_product_volume_cm3, i.total_product_volume_cm3,
 i.average_product_photos, i.average_product_name_length,
 i.average_product_description_length, i.high_freight_item_share,
 COALESCE(i.dominant_category,'unknown') AS dominant_category,
 COALESCE(i.seller_state,'unknown') AS seller_state,
 COALESCE(i.any_seller_state,'unknown') AS any_seller_state,
 COALESCE(pc.primary_product_category,i.primary_product_category,'unknown') AS primary_product_category,
 i.seller_latitude, i.seller_longitude,
 i.mean_distance_km, i.max_distance_km,
 COALESCE(i.same_state_seller_share,0) AS same_state_seller_share,
 COALESCE(i.same_state_item_share,0) AS same_state_item_share,
 COALESCE(p.payment_method_count,0) AS payment_method_count,
 COALESCE(p.maximum_installments,0) AS maximum_installments,
 COALESCE(p.uses_multiple_payments,0) AS uses_multiple_payments,
 COALESCE(p.uses_installments,0) AS uses_installments,
 COALESCE(pp.primary_payment_type,'unknown') AS primary_payment_type
FROM public.olist_orders o
JOIN public.olist_customers c ON c.customer_id=o.customer_id
LEFT JOIN item_agg i ON i.order_id=o.order_id
LEFT JOIN primary_category pc ON pc.order_id=o.order_id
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
    d["purchase_month"] = t.dt.month.astype("Int64")
    d["purchase_weekday"] = t.dt.dayofweek.astype("Int64")
    d["purchase_hour"] = t.dt.hour.astype("Int64")
    d["purchase_day_of_week"] = t.dt.dayofweek.astype("string")
    d["purchase_time_of_day"] = pd.cut(
        t.dt.hour, bins=[-1,5,11,17,23],
        labels=["night","morning","afternoon","evening"],
    ).astype("string")
    d["is_weekend_purchase"] = t.dt.dayofweek.isin([5,6]).astype(int)
    d["total_order_value"] = d["product_revenue"]+d["freight_value"]
    d["freight_to_product_ratio"] = (
        d["freight_value"]/d["product_revenue"].replace(0,np.nan)
    )
    d["freight_to_price_ratio"] = (
        d["total_freight"]/d["total_price"].replace(0,np.nan)
    )
    d["freight_share_of_total"] = (
        d["freight_value"]/d["total_order_value"].replace(0,np.nan)
    )
    d["estimated_delivery_days"] = (
        d["order_estimated_delivery_date"]-t
    ).dt.total_seconds()/86400
    d["promised_days_from_approval"] = (
        d["order_estimated_delivery_date"]-d["order_approved_at"]
    ).dt.total_seconds()/86400
    d["approval_lag_hours"] = (
        d["order_approved_at"]-t
    ).dt.total_seconds()/3600
    d["approval_hours"] = d["approval_lag_hours"]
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
        d["order_delivered_customer_date"].dt.normalize()
        > d["order_estimated_delivery_date"].dt.normalize()
    ).astype("Int64")
    d["seller_customer_distance_km"] = haversine_km(d)
    d["mean_distance_was_missing"] = d["mean_distance_km"].isna().astype(int)
    d["max_distance_was_missing"] = d["max_distance_km"].isna().astype(int)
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
        first["prediction_timestamp"] <= source_end-HORIZON
    ].copy()
    valid = orders.loc[
        ~orders["order_status"].isin(["canceled","unavailable"]),
        ["customer_unique_id","order_purchase_timestamp"],
    ].dropna().sort_values("order_purchase_timestamp")
    # Give each first-order feature row a stable identity before the as-of join.
    # Multiple customers can share an identical delivery timestamp, so timestamp
    # alone is not a safe key for restoring the feature/label row alignment.
    first = first.sort_values(
        ["prediction_timestamp", "customer_unique_id"], kind="mergesort"
    ).reset_index(drop=True)
    left = first[["customer_unique_id", "prediction_timestamp"]].copy()
    left["_row_id"] = np.arange(len(left))
    left = left.sort_values(
        ["prediction_timestamp", "customer_unique_id"], kind="mergesort"
    )
    nxt = pd.merge_asof(
        left, valid,
        left_on="prediction_timestamp", right_on="order_purchase_timestamp",
        by="customer_unique_id", direction="forward",
        allow_exact_matches=False, tolerance=HORIZON,
    )
    nxt = nxt.sort_values("_row_id", kind="mergesort").reset_index(drop=True)
    if not first["customer_unique_id"].equals(nxt["customer_unique_id"]):
        raise RuntimeError("Forward-label rows do not align with first-order features.")
    first["repeat_target"] = nxt["order_purchase_timestamp"].notna().astype(int).to_numpy()
    if first["customer_unique_id"].duplicated().any():
        raise RuntimeError("Repeat task must contain one row per unique customer.")
    if (first["prediction_timestamp"]+HORIZON>source_end).any():
        raise RuntimeError("Incomplete 90-day target window was retained.")
    return first.sort_values(["prediction_timestamp","customer_unique_id"]).reset_index(drop=True)


def purged_split(data: pd.DataFrame, time_col: str) -> tuple[np.ndarray,np.ndarray,np.ndarray,dict[str,Any]]:
    dates = pd.to_datetime(data[time_col], errors="coerce")
    unique = pd.DatetimeIndex(sorted(dates.dropna().unique()))
    if len(unique)<20:
        raise ValueError("At least 20 unique dates are required.")
    # The eligible repeat-purchase population already ends 90 days before
    # the raw source cutoff. A 70/85 split leaves less than 90 days between
    # validation and test boundaries on this shortened timeline, so the
    # embargo can remove the entire validation partition. Use wider holdout
    # windows while preserving a strictly forward, purged evaluation.
    vstart = unique[int(np.floor(len(unique)*0.50))]
    tstart = unique[int(np.floor(len(unique)*0.80))]
    train_mask = dates+HORIZON <= vstart
    val_mask = dates.ge(vstart)&(dates+HORIZON<=tstart)
    test_mask = dates.ge(tstart)
    train = np.flatnonzero(train_mask.to_numpy())
    val = np.flatnonzero(val_mask.to_numpy())
    test = np.flatnonzero(test_mask.to_numpy())
    if min(len(train),len(val),len(test))==0:
        raise ValueError("Purged chronological split is empty.")
    if dates.iloc[train].max()+HORIZON>dates.iloc[val].min():
        raise RuntimeError("Train labels cross validation boundary.")
    if dates.iloc[val].max()+HORIZON>dates.iloc[test].min():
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
                alpha=1.0/(0.001 if repeat else 0.1),
                l1_ratio=0.0,
                max_iter=4000,class_weight="balanced",
                solver="auto",random_state=SEED,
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


LATE_CAT = ["customer_state","any_seller_state","primary_product_category"]
LATE_LOG_NUM = [
    "total_price","seller_count","total_freight","item_count",
    "distinct_product_count","total_product_volume_cm3","approval_lag_hours",
    "freight_to_price_ratio","mean_product_weight_g","max_product_weight_g",
    "mean_distance_km","max_distance_km","promised_days_from_approval",
]
LATE_OTHER_NUM = [
    "purchase_weekday","purchase_hour","same_state_item_share",
    "mean_distance_was_missing","max_distance_was_missing",
]


def add_late_target(frame: pd.DataFrame) -> pd.Series:
    actual_day = pd.to_datetime(frame["order_delivered_customer_date"]).dt.normalize()
    promised_day = pd.to_datetime(frame["order_estimated_delivery_date"]).dt.normalize()
    return (actual_day > promised_day).astype(int)


def late_preprocessor(min_frequency: int = 20) -> ColumnTransformer:
    log_pipe = Pipeline([
        ("imputer",SimpleImputer(strategy="median",add_indicator=True)),
        ("log",FunctionTransformer(np.log1p,feature_names_out="one-to-one")),
        ("scale",StandardScaler()),
    ])
    other_pipe = Pipeline([
        ("imputer",SimpleImputer(strategy="median")),
        ("scale",StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer",SimpleImputer(strategy="constant",fill_value="unknown")),
        ("onehot",OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_frequency,
        )),
    ])
    return ColumnTransformer([
        ("log_num",log_pipe,LATE_LOG_NUM),
        ("other_num",other_pipe,LATE_OTHER_NUM),
        ("categorical",cat_pipe,LATE_CAT),
    ],sparse_threshold=0.0)


def recall_at_budget(y_true: np.ndarray,scores: np.ndarray,budget: float) -> float:
    y=np.asarray(y_true,dtype=int); p=np.asarray(scores,dtype=float)
    total=int(y.sum())
    if total==0: return 0.0
    k=max(1,int(math.ceil(budget*len(y))))
    selected=np.argsort(-p,kind="stable")[:k]
    return float(y[selected].sum()/total)


def _logit_scores(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)


def fit_platt_calibrator(y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Fit sigmoid calibration on a temporally later, disjoint calibration partition."""
    y = np.asarray(y, dtype=int)
    if len(y) != len(scores) or len(y) == 0 or len(np.unique(y)) != 2:
        raise ValueError("Platt calibration requires aligned rows and both target classes.")
    calibrator = LogisticRegression(alpha=1e-6, l1_ratio=0.0, solver="auto", max_iter=2000)
    calibrator.fit(_logit_scores(scores), y)
    return {
        "method": "Platt scaling on base-model log-odds",
        "intercept": float(calibrator.intercept_[0]),
        "slope": float(calibrator.coef_[0, 0]),
        "fit_rows": int(len(y)),
        "fit_events": int(y.sum()),
    }


def apply_platt_calibrator(scores: np.ndarray, parameters: dict[str, Any]) -> np.ndarray:
    log_odds = _logit_scores(scores).ravel()
    linear = np.clip(
        float(parameters["intercept"]) + float(parameters["slope"]) * log_odds,
        -35.0, 35.0,
    )
    return 1.0 / (1.0 + np.exp(-linear))


def validate_external_late_frame(
    frame: pd.DataFrame,
    minimum_purchase_timestamp: str = "2018-09-01",
) -> pd.DataFrame:
    """Reject same-era data; external evaluation must be strictly later than Olist."""
    required = set(LATE_CAT + LATE_LOG_NUM + LATE_OTHER_NUM) | {
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"External dataset is missing required fields: {missing}")
    checked = frame.copy()
    checked["order_purchase_timestamp"] = pd.to_datetime(
        checked["order_purchase_timestamp"], errors="coerce"
    )
    for column in ("order_delivered_customer_date", "order_estimated_delivery_date"):
        checked[column] = pd.to_datetime(checked[column], errors="coerce")
    date_fields = [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    if checked[date_fields].isna().any().any():
        raise ValueError("External evaluation rows contain missing timestamps.")
    if "order_status" in checked and not checked["order_status"].eq("delivered").all():
        raise ValueError("External evaluation accepts delivered orders only.")
    cutoff = pd.Timestamp(minimum_purchase_timestamp)
    if checked["order_purchase_timestamp"].min() < cutoff:
        raise ValueError(
            f"External evaluation must start on or after {cutoff.date()}; "
            "the original Olist benchmark ends in August 2018."
        )
    if (checked["order_delivered_customer_date"] < checked["order_purchase_timestamp"]).any():
        raise ValueError("External dataset contains delivery before purchase.")
    return checked


def calibration_diagnostics(
    y: np.ndarray, scores: np.ndarray, n_bins: int = 10
) -> dict[str, Any]:
    """Summarize probability reliability on a held-out evaluation partition."""
    y = np.asarray(y, dtype=int)
    scores = np.clip(np.asarray(scores, dtype=float), 0.0, 1.0)
    if len(y) != len(scores) or len(y) == 0:
        raise ValueError("Calibration inputs must be non-empty and aligned.")
    slope_model = LogisticRegression(alpha=1e-6, l1_ratio=0.0, solver="auto", max_iter=2000)
    slope_model.fit(_logit_scores(scores), y)
    frame = pd.DataFrame({"observed": y, "predicted": scores})
    frame["bin"] = pd.qcut(
        frame["predicted"], q=min(n_bins, len(frame)), duplicates="drop"
    )
    grouped = frame.groupby("bin", observed=True).agg(
        rows=("observed", "size"),
        mean_prediction=("predicted", "mean"),
        observed_rate=("observed", "mean"),
    )
    bins = [
        {
            "rows": int(row.rows),
            "mean_prediction": float(row.mean_prediction),
            "observed_rate": float(row.observed_rate),
        }
        for row in grouped.itertuples()
    ]
    ece = sum(
        item["rows"] / len(frame)
        * abs(item["mean_prediction"] - item["observed_rate"])
        for item in bins
    )
    prevalence = float(y.mean())
    reference_brier = brier_score_loss(y, np.full(len(y), prevalence))
    model_brier = brier_score_loss(y, scores)
    return {
        "expected_calibration_error": float(ece),
        "calibration_intercept": float(slope_model.intercept_[0]),
        "calibration_slope": float(slope_model.coef_[0, 0]),
        "brier_score": float(model_brier),
        "prevalence_reference_brier_score": float(reference_brier),
        "brier_skill_vs_prevalence": (
            float(1.0 - model_brier / reference_brier)
            if reference_brier > 0 else None
        ),
        "equal_frequency_bins": bins,
    }


def paired_bootstrap_vs_baseline(
    y: np.ndarray,model_scores: np.ndarray,baseline_scores: np.ndarray,n_boot: int=1000
) -> dict[str,Any]:
    rng=np.random.default_rng(SEED)
    ap_gap=[]; recall_gap=[]
    y=np.asarray(y,dtype=int)
    for _ in range(n_boot):
        idx=rng.integers(0,len(y),size=len(y))
        if len(np.unique(y[idx]))<2: continue
        ap_gap.append(
            average_precision_score(y[idx],model_scores[idx])
            - average_precision_score(y[idx],baseline_scores[idx])
        )
        recall_gap.append(
            recall_at_budget(y[idx],model_scores[idx],0.10)
            - recall_at_budget(y[idx],baseline_scores[idx],0.10)
        )
    def summary(values: list[float]) -> dict[str,float]:
        return {
            "point_estimate":float(np.mean(values)) if values else float("nan"),
            "ci95_lower":float(np.quantile(values,.025)) if values else float("nan"),
            "ci95_upper":float(np.quantile(values,.975)) if values else float("nan"),
            "share_positive":float(np.mean(np.asarray(values)>0)) if values else float("nan"),
        }
    return {
        "pr_auc_gain_over_promised_days_state_baseline":summary(ap_gap),
        "recall_at_10pct_gain_over_promised_days_state_baseline":summary(recall_gap),
        "valid_replicates":len(ap_gap),
    }


def run_late(orders: pd.DataFrame) -> dict[str,Any]:
    # Match the published project's right-censoring and outcome definition.
    d=orders.loc[
        orders["order_status"].eq("delivered")
        & orders["order_approved_at"].notna()
        & orders["order_delivered_customer_date"].notna()
        & orders["order_estimated_delivery_date"].notna()
        & orders["order_delivered_customer_date"].ge(orders["order_purchase_timestamp"])
        & orders["order_purchase_timestamp"].ge(pd.Timestamp("2017-01-01"))
        & orders["order_estimated_delivery_date"].le(pd.Timestamp("2018-08-01"))
    ].copy()
    d["late_target"]=add_late_target(d)
    d=d.sort_values(["order_purchase_timestamp","order_id"]).reset_index(drop=True)
    train=d.loc[d["order_purchase_timestamp"]<pd.Timestamp("2018-04-01")].copy()
    test=d.loc[d["order_purchase_timestamp"]>=pd.Timestamp("2018-04-01")].copy()

    # Public model selection: five expanding time folds with a 2,000-order label-availability gap.
    # Three disjoint chronological blocks: model fitting, calibration, and the
    # locked test. Keep a 2,000-order embargo before calibration and before test.
    calibration_pool = train.iloc[:-2000].copy()
    calibration_start = int(len(calibration_pool) * 0.80)
    fit_end = calibration_start - 2000
    if fit_end <= 0 or calibration_start >= len(calibration_pool):
        raise ValueError("Insufficient pre-test rows for disjoint fit/calibration periods.")
    model_train = calibration_pool.iloc[:fit_end].copy()
    calibration_set = calibration_pool.iloc[calibration_start:].copy()
    X_train=model_train[LATE_CAT+LATE_LOG_NUM+LATE_OTHER_NUM].copy()
    y_train=model_train["late_target"].to_numpy(dtype=int)
    X_calibration=calibration_set[LATE_CAT+LATE_LOG_NUM+LATE_OTHER_NUM].copy()
    y_calibration=calibration_set["late_target"].to_numpy(dtype=int)
    X_test=test[LATE_CAT+LATE_LOG_NUM+LATE_OTHER_NUM].copy()
    y_test=test["late_target"].to_numpy(dtype=int)
    if min(int(y_train.sum()),int(y_test.sum()))<2:
        raise ValueError("Late-delivery task has too few positive events.")
    cv=TimeSeriesSplit(n_splits=5,gap=2000)

    def recall10_scorer(estimator: Any,X: pd.DataFrame,y: np.ndarray) -> float:
        pred=estimator.predict_proba(X)[:,1]
        return recall_at_budget(y,pred,.10)

    common_pre=late_preprocessor(min_frequency=20)
    candidates={
        "published_logistic_regression":Pipeline([
            ("pre",common_pre),
            ("clf",LogisticRegression(
                alpha=1.0/0.15728326259078687,l1_ratio=1.0,
                class_weight=None,solver="auto",max_iter=3000,
                random_state=SEED,
            )),
        ]),
        "published_random_forest":Pipeline([
            ("pre",late_preprocessor(min_frequency=100)),
            ("clf",RandomForestClassifier(
                n_estimators=300,max_depth=12,min_samples_leaf=18,
                max_features="sqrt",class_weight="balanced_subsample",
                n_jobs=2,random_state=SEED,
            )),
        ]),
        "published_hist_gradient_boosting":Pipeline([
            ("pre",late_preprocessor(min_frequency=100)),
            ("clf",HistGradientBoostingClassifier(
                learning_rate=0.01351182947645082,
                max_iter=395,max_leaf_nodes=27,min_samples_leaf=227,
                l2_regularization=4.86964094152089,max_features=0.4371880036934016,
                early_stopping=False,random_state=SEED,
            )),
        ]),
    }
    if LGBMClassifier is not None:
        candidates["our_regularized_lightgbm"]=Pipeline([
            ("pre",late_preprocessor(min_frequency=100)),
            ("clf",LGBMClassifier(
                objective="binary",n_estimators=500,learning_rate=0.025,
                num_leaves=7,max_depth=3,min_child_samples=100,
                reg_alpha=1.0,reg_lambda=10.0,
                colsample_bytree=0.85,subsample=0.85,subsample_freq=1,
                class_weight=None,n_jobs=2,verbosity=-1,random_state=SEED,
            )),
        ])

    cv_rows=[]
    fold_scores={}
    for name,model in candidates.items():
        cv_result=cross_validate(
            model,X_train,y_train,cv=cv,n_jobs=1,
            scoring={
                "pr_auc":"average_precision",
                "roc_auc":"roc_auc",
                "recall_at_10pct":recall10_scorer,
                "precision_at_10pct":lambda estimator, X, y: (
                    0.0 if not np.any(y) else
                    float(np.asarray(y)[np.argsort(
                        -estimator.predict_proba(X)[:,1], kind="stable"
                    )[:max(1,int(math.ceil(.10*len(y))))]].mean())
                ),
            },
            return_train_score=False,error_score="raise",
        )
        fold_scores[name]=np.asarray(cv_result["test_pr_auc"],dtype=float)
        cv_rows.append({
            "model":name,
            "cv_pr_auc_mean":float(np.mean(cv_result["test_pr_auc"])),
            "cv_pr_auc_std":float(np.std(cv_result["test_pr_auc"])),
            "cv_roc_auc_mean":float(np.mean(cv_result["test_roc_auc"])),
            "cv_roc_auc_std":float(np.std(cv_result["test_roc_auc"])),
            "cv_recall_at_10pct_mean":float(np.mean(cv_result["test_recall_at_10pct"])),
            "cv_recall_at_10pct_std":float(np.std(cv_result["test_recall_at_10pct"])),
            "cv_precision_at_10pct_mean":float(np.mean(cv_result["test_precision_at_10pct"])),
            "cv_precision_at_10pct_std":float(np.std(cv_result["test_precision_at_10pct"])),
            "fold_pr_auc":fold_scores[name].tolist(),
            "fold_roc_auc":np.asarray(cv_result["test_roc_auc"],dtype=float).tolist(),
            "fold_recall_at_10pct":np.asarray(cv_result["test_recall_at_10pct"],dtype=float).tolist(),
            "fold_precision_at_10pct":np.asarray(cv_result["test_precision_at_10pct"],dtype=float).tolist(),
        })
    cv_table=pd.DataFrame(cv_rows).sort_values("cv_pr_auc_mean",ascending=False).reset_index(drop=True)

    # Keep the published pre-registered one-standard-error/four-of-five rule.
    lr_name="published_logistic_regression"
    challengers=[]
    for row in cv_rows:
        name=row["model"]
        if name==lr_name: continue
        diff=fold_scores[name]-fold_scores[lr_name]
        se=float(np.std(diff,ddof=1)/np.sqrt(len(diff)))
        passes=bool((diff>0).sum()>=4 and diff.mean()>se)
        if passes: challengers.append((row["cv_pr_auc_mean"],name,float(diff.mean()),se,int((diff>0).sum())))
    selected=lr_name if not challengers else sorted(challengers,reverse=True)[0][1]

    # Fit only on the early development block; calibration labels are never
    # used to fit the base estimator. The final 2,000 pre-test orders stay purged.
    train_fit=model_train
    final_model=candidates[selected]
    final_model.fit(train_fit[LATE_CAT+LATE_LOG_NUM+LATE_OTHER_NUM],train_fit["late_target"].to_numpy(dtype=int))
    calibration_raw_scores = final_model.predict_proba(X_calibration)[:, 1]
    platt_parameters = fit_platt_calibrator(y_calibration, calibration_raw_scores)
    model_scores_raw=final_model.predict_proba(X_test)[:,1]
    model_scores_calibrated=apply_platt_calibrator(model_scores_raw, platt_parameters)
    joblib.dump({
        "model": final_model,
        "platt_parameters": platt_parameters,
        "feature_columns": LATE_CAT + LATE_LOG_NUM + LATE_OTHER_NUM,
        "prediction_time": "order approval",
        "historical_test_end": "2018-07-31",
    }, OUTPUT / "late_delivery_model.joblib")

    # Simple, approval-time baselines isolate the value of the full feature set.
    def fit_baseline(feature_cols: list[str]) -> np.ndarray:
        transformers = []
        numeric_cols = [col for col in feature_cols if col != "customer_state"]
        if numeric_cols:
            transformers.append(("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]), numeric_cols))
        if "customer_state" in feature_cols:
            transformers.append(("state", OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=100
            ), ["customer_state"]))
        baseline_pre = ColumnTransformer(transformers, sparse_threshold=0.0)
        baseline = Pipeline([
            ("pre", baseline_pre),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ])
        baseline.fit(train_fit[feature_cols], train_fit["late_target"].to_numpy(dtype=int))
        return baseline.predict_proba(X_test[feature_cols])[:, 1]

    promise_scores = fit_baseline(["promised_days_from_approval"])
    state_scores = fit_baseline(["customer_state"])
    baseline_scores = fit_baseline([
        "promised_days_from_approval", "customer_state"
    ])
    prevalence = float(y_test.mean())
    prior_scores = np.full(len(y_test), prevalence)
    prior_metrics = metrics(y_test, prior_scores)
    for item in prior_metrics["top_k"]:
        item["precision"] = prevalence
        item["recall"] = item["fraction"]
        item["lift"] = 1.0
        item["events_captured"] = item["selected"] * prevalence
        item["random_expected_events"] = item["selected"] * prevalence

    test_result={
        "selected_model_raw":metrics(y_test,model_scores_raw),
        "selected_model_calibrated":metrics(y_test,model_scores_calibrated),
        "promised_days_only_baseline":metrics(y_test,promise_scores),
        "customer_state_only_baseline":metrics(y_test,state_scores),
        "promised_days_plus_customer_state_baseline":metrics(y_test,baseline_scores),
        "prevalence_only_baseline":prior_metrics,
    }
    pair_ci=paired_bootstrap_vs_baseline(y_test,model_scores_raw,baseline_scores)
    calibration = {
        "calibration_method": platt_parameters,
        "calibration_partition": {
            "rows": int(len(calibration_set)),
            "events": int(y_calibration.sum()),
            "start": str(calibration_set["order_purchase_timestamp"].min()),
            "end": str(calibration_set["order_purchase_timestamp"].max()),
            "gap_after_model_fit_orders": 2000,
            "gap_before_test_orders": 2000,
        },
        "selected_model_raw": calibration_diagnostics(y_test, model_scores_raw),
        "selected_model_calibrated": calibration_diagnostics(y_test, model_scores_calibrated),
        "promised_days_plus_customer_state_baseline": calibration_diagnostics(y_test, baseline_scores),
    }
    monthly_test = []
    test_month_frame = test[["order_purchase_timestamp", "late_target"]].copy()
    test_month_frame["month"] = test_month_frame["order_purchase_timestamp"].dt.to_period("M").astype(str)
    test_month_frame["model_score_raw"] = model_scores_raw
    test_month_frame["model_score_calibrated"] = model_scores_calibrated
    test_month_frame["baseline_score"] = baseline_scores
    for month, group in test_month_frame.groupby("month", sort=True):
        month_y = group["late_target"].to_numpy(dtype=int)
        month_row = {
            "month": month,
            "rows": int(len(group)),
            "late_events": int(month_y.sum()),
            "late_rate": float(month_y.mean()),
        }
        if len(np.unique(month_y)) == 2:
            month_row["selected_model_raw"] = metrics(
                month_y, group["model_score_raw"].to_numpy()
            )
            month_row["selected_model_calibrated"] = metrics(
                month_y, group["model_score_calibrated"].to_numpy()
            )
            month_row["promised_days_plus_customer_state_baseline"] = metrics(
                month_y, group["baseline_score"].to_numpy()
            )
        else:
            month_row["selected_model_raw"] = None
            month_row["selected_model_calibrated"] = None
            month_row["promised_days_plus_customer_state_baseline"] = None
        monthly_test.append(month_row)

    return safe_json({
        "selected_model":selected,
        "selection_rule":"5-fold expanding TimeSeriesSplit, gap=2,000 orders; complex challengers replace Logistic Regression only if they beat it on at least four folds and mean paired gain exceeds one standard error.",
        "feature_population":{
            "source_rows":int(len(orders)),
            "eligible_rows":int(len(d)),
            "late_events":int(d["late_target"].sum()),
            "late_rate":float(d["late_target"].mean()),
            "training_rows_before_gap":int(len(train)),
            "training_late_events":int(train["late_target"].sum()),
            "test_rows":int(len(test)),
            "test_late_events":int(test["late_target"].sum()),
            "test_late_rate":float(test["late_target"].mean()),
            "test_start":str(test["order_purchase_timestamp"].min()),
            "test_end":str(test["order_purchase_timestamp"].max()),
            "censoring_rule":"Estimated delivery date on or before 2018-08-01; this excludes orders whose promised delivery outcome may be right-censored by the Olist extract ending 2018-08-31.",
            "target_rule":"Delivered calendar date is later than promised calendar date; delivery on the promised date counts as on-time.",
        },
        "final_fit":{
            "rows":int(len(train_fit)),
            "last_fit_purchase_timestamp":str(train_fit["order_purchase_timestamp"].max()),
            "calibration_rows":int(len(calibration_set)),
            "calibration_events":int(y_calibration.sum()),
            "calibration_start":str(calibration_set["order_purchase_timestamp"].min()),
            "calibration_end":str(calibration_set["order_purchase_timestamp"].max()),
            "fit_to_calibration_embargo_orders":2000,
            "calibration_to_test_embargo_orders":2000,
            "excluded_order_gap":2000,
            "artifact":"reports/original_olist_benchmarks/late_delivery_model.joblib",
        },
        "validation_cv":cv_table.to_dict(orient="records"),
        "challengers_passing_selection_rule":[
            {"model":x[1],"mean_paired_pr_auc_gain":x[2],"standard_error":x[3],"folds_won":x[4]}
            for x in challengers
        ],
        "test_metrics":test_result,
        "test_calibration":calibration,
        "calibration_protocol":"Platt scaling fitted only on a later, disjoint pre-test calibration block; the base model is fit on an earlier block, with 2,000-order embargoes on both sides. The April-July 2018 test is used only for final evaluation.",
        "test_monthly_stability":monthly_test,
        "paired_bootstrap_vs_baseline":{
            **pair_ci,
            "method":"paired IID row bootstrap; does not account for within-month temporal clustering",
        },
        "feature_columns":LATE_CAT+LATE_LOG_NUM+LATE_OTHER_NUM,
        "prediction_time":"Order approval; all included predictors are available from order contents, customer/seller geography, purchase time, and the promised delivery date at or before approval.",
        "feature_availability_audit":{
            "predictor_columns":LATE_CAT+LATE_LOG_NUM+LATE_OTHER_NUM,
            "excluded_outcome_or_post_outcome_fields":[
                "order_delivered_customer_date","order_delivered_carrier_date",
                "delivery_days","carrier_to_customer_days","delivery_variance_days",
                "is_late_delivery","review_score","review_answer_timestamp",
            ],
            "passed":not bool(set(LATE_CAT+LATE_LOG_NUM+LATE_OTHER_NUM) & {
                "order_delivered_customer_date","order_delivered_carrier_date",
                "delivery_days","carrier_to_customer_days","delivery_variance_days",
                "is_late_delivery","review_score","review_answer_timestamp",
            }),
        },
        "excluded_after_approval_or_unknown_availability":[
            "order_delivered_customer_date","order_delivered_carrier_date",
            "delivery_days","carrier_to_customer_days","delivery_variance_days",
            "is_late_delivery","review_score","review_answer_timestamp",
            "payment_type","payment_installments","payment_value",
        ],
        "public_reference":{
            "repository":"JustJay7/olist-late-delivery",
            "test_pr_auc":0.1260767394450496,
            "test_roc_auc":0.7606430505863395,
            "test_prevalence":0.04106314161158768,
            "recall_at_10pct":0.3607305936073059,
            "precision_at_10pct":0.14807872539831302,
            "baseline_pr_auc":0.10939549535275107,
            "baseline_roc_auc":0.7326947960562339,
            "bootstrap_pr_auc_gain_ci95":[0.006222316586191718,0.026826159008973047],
            "qualification":"Its raw population, censoring rule, date-level target, approval-time features, temporal CV gap, test dates and test labels are reproduced from the published workflow and its stated Olist table counts.",
        },
    })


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
