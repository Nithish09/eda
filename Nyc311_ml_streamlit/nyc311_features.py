"""The 41 filing-time predictors of final_combined_models.ipynb (sections 14b and 14e), rebuilt for the Streamlit app.

The notebook trains XGBoost and LightGBM on 41 predictors. Twenty-one of them count or summarise earlier requests
(workload, building track record, backlog, recent speed), so a prediction needs the request history as of the filing
time. Section 14g exports that history (`request_history.parquet`) and the model bundles; this module rebuilds the
predictors exactly as the notebook does, and section 14g checks that the two agree row for row.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

FEATURE_SET = "nyc311_41"
DAY = 86400
K = 10**10                                   # key = group code * K + seconds since 2020-01-01
START = pd.Timestamp("2020-01-01")
NYC_ZIP = r"1(0[0-4]|1[0-6])\d\d"

TIME_FEATURES = ["Created Year", "Created Month", "Created Hour", "Weekday Num", "Is Weekend", "Heat Season",
                 "Month Sin", "Month Cos", "Hour Sin", "Hour Cos", "Weekday Sin", "Weekday Cos"]
PLACE_NUMERIC = ["Latitude", "Longitude"]
WORKLOAD_FEATURES = ["City Volume So Far Today", "City Volume Prev 24h", "Building Prior 24h", "Building Prior 365d"]
NEW_FEATURES = ["Building Past Closed", "Building Past Mean Log Hours", "Building Past Slow Share",
                "Building Open Now", "Hours Since Building Last",
                "City Recent Log Hours 7d", "Borough Recent Log Hours 7d",
                "City Open Backlog", "Borough Open Backlog", "Zip Prev 24h",
                "Hours To Business Time", "Is Holiday", "Near Holiday"]
CATEGORICAL = ["Borough", "Incident Zip", "Community Board", "Council District", "Police Precinct",
               "Open Data Channel Type", "Problem Detail (formerly Descriptor)", "Additional Details", "BBL", "Street Name"]
NUMERIC = TIME_FEATURES + PLACE_NUMERIC + WORKLOAD_FEATURES + NEW_FEATURES
FEATURES = NUMERIC + CATEGORICAL
HISTORY_FEATURES = WORKLOAD_FEATURES + NEW_FEATURES[:10]   # the ones that need the request history

HOLIDAYS = USFederalHolidayCalendar().holidays("2019-01-01", "2027-12-31")
BUSINESS_DAY = CustomBusinessDay(holidays=HOLIDAYS)


def seconds(values) -> np.ndarray:
    return ((pd.Series(pd.to_datetime(values)) - START).dt.total_seconds()).astype("int64").to_numpy()


def normalise_zip(value) -> str:
    text = "" if pd.isna(value) else str(value).strip()
    return text if pd.Series([text]).str.fullmatch(NYC_ZIP).iloc[0] else "MISSING"


def normalise_bbl(value) -> str:
    text = "" if pd.isna(value) else str(value).strip()
    return text if text.isdigit() and len(text) == 10 and text != "0000000000" else "MISSING"


def building_id(bbl, address, incident_zip) -> str:
    """BBL where it exists, otherwise the normalised address plus zip code (notebook section 7.8)."""
    bbl = normalise_bbl(bbl)
    if bbl != "MISSING":
        return bbl
    text = "" if pd.isna(address) else " ".join(str(address).upper().split())
    if not text:
        return "MISSING"
    zip_code = normalise_zip(incident_zip)
    return f"{text}|{'' if zip_code == 'MISSING' else zip_code}"


def _keyed(codes, secs, values=()):
    keep = codes >= 0
    keys = codes[keep] * K + secs[keep]
    order = np.argsort(keys, kind="stable")
    cums = [np.concatenate([[0.0], np.cumsum(np.asarray(v, dtype=float)[keep][order])]) for v in values]
    return keys[order], cums


def _window(index, codes, lo, hi):
    keys, cums = index
    a = np.searchsorted(keys, codes * K + lo, side="left")
    b = np.searchsorted(keys, codes * K + hi, side="left")
    unknown = codes < 0
    n = np.where(unknown, np.nan, b - a)
    sums = [np.where(unknown, np.nan, c[b] - c[a]) for c in cums]
    return n, sums


def hours_to_business_time(created: pd.Series) -> np.ndarray:
    """Hours from filing until the next weekday 9:00-17:00 (0 inside those hours); federal holidays are skipped."""
    days = created.dt.normalize()
    unique_days = pd.DatetimeIndex(days.unique())
    business = pd.Series(unique_days.isin(pd.bdate_range(unique_days.min(), unique_days.max(), freq=BUSINESS_DAY)), index=unique_days)
    next_business = pd.Series(unique_days + BUSINESS_DAY, index=unique_days)
    is_business = days.map(business).to_numpy(bool)
    hour = (created.dt.hour + created.dt.minute / 60).to_numpy()
    target = (days.map(next_business) + pd.Timedelta(hours=9)).to_numpy()
    before_open = is_business & (hour < 9)
    target[before_open] = (days + pd.Timedelta(hours=9)).to_numpy()[before_open]
    hours = (target - created.to_numpy()) / np.timedelta64(1, "h")
    hours[is_business & (hour >= 9) & (hour < 17)] = 0.0
    return hours


class RequestHistory:
    """Every non-duplicate heating request (open ones included), indexed for fast "before this moment" counts."""

    def __init__(self, events: pd.DataFrame):
        events = events.reset_index(drop=True)
        self.first = events["created"].min()
        self.last = events["created"].max()
        created_s = seconds(events["created"])
        self.city_seconds = np.sort(created_s)

        known = events["building"].notna().to_numpy()
        codes, uniques = pd.factorize(events.loc[known, "building"])
        self.buildings = pd.Index(uniques)
        self.building_keys = np.sort(codes.astype("int64") * K + created_s[known])

        real_close = (events["closed"] >= events["created"]).to_numpy()
        never_closed = events["closed"].isna().to_numpy()
        closed_eff = events["closed"].where(real_close | never_closed, events["created"])
        self.boroughs = pd.Index(sorted(events["borough"].dropna().unique()))
        self.zips = pd.Index(events["zip"].dropna().unique())

        b_code = self.buildings.get_indexer(events["building"]).astype("int64")
        bo_code = self.boroughs.get_indexer(events["borough"]).astype("int64")
        z_code = self.zips.get_indexer(events["zip"]).astype("int64")
        zero = np.zeros(len(events), dtype="int64")
        closed_rows = ~never_closed
        closed_eff_s = seconds(closed_eff[closed_rows])
        real_s = seconds(events.loc[real_close, "closed"])
        real_log = np.log1p((events.loc[real_close, "closed"] - events.loc[real_close, "created"]).dt.total_seconds().to_numpy() / 3600)
        real_slow = (np.expm1(real_log) > 72).astype(float)

        self.filed_building = _keyed(b_code, created_s)
        self.filed_borough = _keyed(bo_code, created_s)
        self.filed_zip = _keyed(z_code, created_s)
        self.filed_city = _keyed(zero, created_s)
        self.left_building = _keyed(b_code[closed_rows], closed_eff_s)
        self.left_borough = _keyed(bo_code[closed_rows], closed_eff_s)
        self.left_city = _keyed(zero[closed_rows], closed_eff_s)
        self.closed_building = _keyed(b_code[real_close], real_s, [real_log, real_slow])
        self.closed_borough = _keyed(bo_code[real_close], real_s, [real_log])
        self.closed_city = _keyed(zero[real_close], real_s, [real_log])

    @classmethod
    def from_parquet(cls, path: str | Path) -> "RequestHistory":
        return cls(pd.read_parquet(path))

    def knows_building(self, building: str) -> bool:
        return self.buildings.get_indexer([building])[0] >= 0

    def features(self, requests: pd.DataFrame) -> pd.DataFrame:
        """The 41 predictors for requests with Created Date, Building ID, Latitude, Longitude and the 10 categorical columns."""
        frame = requests.copy()
        created = pd.to_datetime(frame["Created Date"]).reset_index(drop=True)
        frame = frame.reset_index(drop=True)
        frame[CATEGORICAL] = frame[CATEGORICAL].astype("string").fillna("MISSING").astype(str)
        t = seconds(created)

        # Calendar (14b.3).
        frame["Created Year"] = created.dt.year
        frame["Created Month"] = created.dt.month
        frame["Created Hour"] = created.dt.hour
        frame["Weekday Num"] = created.dt.dayofweek
        frame["Is Weekend"] = (created.dt.dayofweek >= 5).astype(int)
        frame["Heat Season"] = (~created.dt.month.isin([6, 7, 8, 9])).astype(int)
        for name, value, period in [("Month", created.dt.month, 12), ("Hour", created.dt.hour + created.dt.minute / 60, 24),
                                    ("Weekday", created.dt.dayofweek, 7)]:
            frame[f"{name} Sin"] = np.sin(2 * np.pi * value / period)
            frame[f"{name} Cos"] = np.cos(2 * np.pi * value / period)

        # Workload known at filing time (7.10 and 14b.2).
        now = np.searchsorted(self.city_seconds, t, side="left")
        frame["City Volume So Far Today"] = now - np.searchsorted(self.city_seconds, seconds(created.dt.normalize()), side="left")
        frame["City Volume Prev 24h"] = now - np.searchsorted(self.city_seconds, t - DAY, side="left")
        building = self.buildings.get_indexer(frame["Building ID"]).astype("int64")
        keys = building * K + t
        frame["Building Prior 24h"] = np.where(building >= 0, np.searchsorted(self.building_keys, keys) - np.searchsorted(self.building_keys, keys - DAY), np.nan)
        frame["Building Prior 365d"] = np.where(building >= 0, np.searchsorted(self.building_keys, keys) - np.searchsorted(self.building_keys, keys - 365 * DAY), np.nan)

        # The 13 predictors of 14e.
        borough = self.boroughs.get_indexer(frame["Borough"].astype("string").str.upper().str.strip()).astype("int64")
        zip_code = self.zips.get_indexer(frame["Incident Zip"].astype("string").str.strip()).astype("int64")
        city = np.zeros(len(frame), dtype="int64")

        n, (log_sum, slow_sum) = _window(self.closed_building, building, 0, t)
        frame["Building Past Closed"] = n
        with np.errstate(invalid="ignore", divide="ignore"):
            frame["Building Past Mean Log Hours"] = np.where(n > 0, log_sum / n, np.nan)
            frame["Building Past Slow Share"] = np.where(n > 0, slow_sum / n, np.nan)

        filed, _ = _window(self.filed_building, building, 0, t)
        left, _ = _window(self.left_building, building, 0, t)
        frame["Building Open Now"] = filed - left
        filed_keys = self.filed_building[0]
        position = np.searchsorted(filed_keys, building * K + t, side="left") - 1
        previous = filed_keys[np.clip(position, 0, None)]
        same = (position >= 0) & (building >= 0) & (previous // K == building)
        frame["Hours Since Building Last"] = np.where(same, (t - previous % K) / 3600, np.nan)

        with np.errstate(invalid="ignore", divide="ignore"):
            n, (log_sum,) = _window(self.closed_city, city, t - 7 * DAY, t)
            frame["City Recent Log Hours 7d"] = np.where(n > 0, log_sum / n, np.nan)
            n, (log_sum,) = _window(self.closed_borough, borough, t - 7 * DAY, t)
            frame["Borough Recent Log Hours 7d"] = np.where(n > 0, log_sum / n, np.nan)

        frame["City Open Backlog"] = _window(self.filed_city, city, 0, t)[0] - _window(self.left_city, city, 0, t)[0]
        frame["Borough Open Backlog"] = _window(self.filed_borough, borough, 0, t)[0] - _window(self.left_borough, borough, 0, t)[0]
        frame["Zip Prev 24h"] = _window(self.filed_zip, zip_code, t - DAY, t)[0]

        days = created.dt.normalize()
        frame["Hours To Business Time"] = hours_to_business_time(created)
        frame["Is Holiday"] = days.isin(HOLIDAYS).astype(int)
        frame["Near Holiday"] = (days.isin(HOLIDAYS) | (days - pd.Timedelta(days=1)).isin(HOLIDAYS)
                                 | (days + pd.Timedelta(days=1)).isin(HOLIDAYS)).astype(int)
        return frame[FEATURES]


def model_frame(features: pd.DataFrame, levels: dict) -> pd.DataFrame:
    """Numbers as floats, categories pooled to the levels learned at training time (the notebook's to_xgb_frame_new)."""
    out = features[NUMERIC].astype("float32")
    for col in CATEGORICAL:
        out[col] = pd.Categorical(features[col].where(features[col].isin(levels[col][:-1]), "OTHER"), categories=levels[col])
    return out


def is_41_bundle(bundle) -> bool:
    return isinstance(bundle, dict) and bundle.get("feature_set") == FEATURE_SET


def predict_hours(bundle: dict, features: pd.DataFrame) -> np.ndarray:
    log_hours = bundle["estimator"].predict(model_frame(features, bundle["levels"]))
    return np.expm1(np.asarray(log_hours, dtype=float)).clip(min=0)


def contributions(bundle: dict, features: pd.DataFrame) -> pd.DataFrame:
    """Per-predictor SHAP contributions to predicted log-hours, from each library's own TreeSHAP."""
    X = model_frame(features, bundle["levels"])
    estimator = bundle["estimator"]
    if bundle["library"] == "xgboost":
        import xgboost as xgb
        values = estimator.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
    else:
        values = estimator.predict(X, pred_contrib=True)
    return pd.DataFrame(np.asarray(values)[:, :-1], columns=FEATURES)


def fitted_importance(bundle: dict) -> pd.DataFrame:
    estimator = bundle["estimator"]
    method = "XGBoost gain importance" if bundle["library"] == "xgboost" else "LightGBM split-count importance"
    return (pd.DataFrame({"feature": FEATURES, "importance": np.asarray(estimator.feature_importances_, dtype=float), "method": method})
            .sort_values("importance", ascending=False))
