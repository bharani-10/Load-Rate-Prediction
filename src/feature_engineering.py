from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive date and route geometry features from fields present in the data."""
    features = frame.copy()

    if "date" in features.columns:
        dates = pd.to_datetime(features.pop("date"), errors="coerce")
        features["date_month"] = dates.dt.month.astype(float)
        features["date_day_of_week"] = dates.dt.dayofweek.astype(float)
        day_of_year = dates.dt.dayofyear.astype(float)
        angle = 2.0 * np.pi * day_of_year / 365.25
        features["date_year_sin"] = np.sin(angle)
        features["date_year_cos"] = np.cos(angle)

    coordinate_columns = {
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    }
    if coordinate_columns.issubset(features.columns):
        pickup_lat = np.radians(pd.to_numeric(features["pickup_lat"], errors="coerce"))
        pickup_lon = np.radians(pd.to_numeric(features["pickup_lon"], errors="coerce"))
        delivery_lat = np.radians(pd.to_numeric(features["delivery_lat"], errors="coerce"))
        delivery_lon = np.radians(pd.to_numeric(features["delivery_lon"], errors="coerce"))
        delta_lat = delivery_lat - pickup_lat
        delta_lon = delivery_lon - pickup_lon
        haversine = (
            np.sin(delta_lat / 2.0) ** 2
            + np.cos(pickup_lat) * np.cos(delivery_lat) * np.sin(delta_lon / 2.0) ** 2
        )
        features["route_latitude_delta"] = np.degrees(delta_lat)
        features["route_longitude_delta"] = np.degrees(delta_lon)
        features["route_geodesic_distance_km"] = (
            6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))
        )

    return features
