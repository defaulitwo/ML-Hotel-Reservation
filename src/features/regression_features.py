"""Feature engineering and leakage-aware feature selection for ADR regression.

The transformations in this module are taken from the regression notebook.
The target (ADR) and fields that are only known after a booking progresses are
never passed to the estimators.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COLUMN = "ADR"

# These fields describe events/outcomes that happen after the booking is made,
# so they are excluded from the booking-time ADR prediction features.
LEAKAGE_COLUMNS = (
    "IsCanceled",
    "ReservationStatus",
    "ReservationStatusDate",
    "AssignedRoomType",
)

MONTH_TO_NUMBER = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

SEASON_BY_MONTH = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Fall",
    10: "Fall",
    11: "Fall",
}

REQUIRED_DATE_COLUMNS = (
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateDayOfMonth",
)


def engineer_regression_features(bookings: pd.DataFrame) -> pd.DataFrame:
    """Create the same engineered predictors used in ``reg_full.ipynb``.

    Parameters
    ----------
    bookings:
        Raw booking rows. ``ADR`` is optional (it is removed if present), which
        allows this function to be used for both training and inference.

    Returns
    -------
    pandas.DataFrame
        Feature matrix with the target and leakage-prone columns removed.
    """
    if not isinstance(bookings, pd.DataFrame):
        raise TypeError("bookings must be a pandas DataFrame")
    if bookings.empty:
        raise ValueError("bookings contains no rows")

    missing_date_columns = [
        column for column in REQUIRED_DATE_COLUMNS if column not in bookings.columns
    ]
    if missing_date_columns:
        raise ValueError(
            "Missing columns required for arrival-date features: "
            + ", ".join(missing_date_columns)
        )

    frame = bookings.copy()

    frame["Month"] = frame["ArrivalDateMonth"].map(MONTH_TO_NUMBER)
    invalid_months = frame.loc[frame["Month"].isna(), "ArrivalDateMonth"].dropna().unique()
    if len(invalid_months):
        raise ValueError(
            "Unrecognized ArrivalDateMonth values: "
            + ", ".join(map(str, invalid_months[:10]))
        )

    arrival = pd.to_datetime(
        {
            "year": pd.to_numeric(frame["ArrivalDateYear"], errors="coerce"),
            "month": frame["Month"],
            "day": pd.to_numeric(frame["ArrivalDateDayOfMonth"], errors="coerce"),
        },
        errors="coerce",
    )
    frame["DayOfWeek"] = arrival.dt.dayofweek
    frame["IsWeekendArr"] = (frame["DayOfWeek"] >= 4).astype(int)
    frame["Season"] = frame["Month"].map(SEASON_BY_MONTH)

    required_stay_columns = ("StaysInWeekendNights", "StaysInWeekNights")
    required_guest_columns = ("Adults", "Children", "Babies")
    missing_derived_columns = [
        column
        for column in (*required_stay_columns, *required_guest_columns, "LeadTime")
        if column not in frame.columns
    ]
    if missing_derived_columns:
        raise ValueError(
            "Missing columns required for regression feature engineering: "
            + ", ".join(missing_derived_columns)
        )

    frame["TotalNights"] = (
        frame["StaysInWeekendNights"] + frame["StaysInWeekNights"]
    )
    frame["TotalGuests"] = frame["Adults"] + frame["Children"] + frame["Babies"]
    frame["HasKids"] = ((frame["Children"] + frame["Babies"]) > 0).astype(int)
    frame["LogLeadTime"] = np.log1p(frame["LeadTime"])
    frame["MonthSin"] = np.sin(2 * np.pi * frame["Month"] / 12)
    frame["MonthCos"] = np.cos(2 * np.pi * frame["Month"] / 12)

    columns_to_drop = [TARGET_COLUMN, *LEAKAGE_COLUMNS, "ArrivalDateMonth"]
    features = frame.drop(columns=columns_to_drop, errors="ignore")

    if features.empty:
        raise ValueError("No predictor columns remain after leakage removal")

    return features


def get_feature_columns(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numerical and categorical columns in a stable, reproducible order."""
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = features.select_dtypes(exclude=[np.number]).columns.tolist()
    return numeric_columns, categorical_columns
