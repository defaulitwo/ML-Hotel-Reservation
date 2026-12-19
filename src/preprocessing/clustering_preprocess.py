import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler

from src.features.clustering_features import SEASON_MAP, engineer_clustering_features

COLS_TO_DROP = [
    "IsCanceled", "ReservationStatus", "ReservationStatusDate", "AssignedRoomType",
    "BookingChanges", "DaysInWaitingList", "Agent",
    "ArrivalDateYear", "ArrivalDateDayOfMonth", "ArrivalDateWeekNumber", "ArrivalDateMonth",
    "CustomerType", "DepositType", "MarketSegment",
    "PreviousCancellations", "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
    "Adults", "Children", "Babies", "StaysInWeekendNights", "StaysInWeekNights",
]

CAT_COLS = ["Meal", "Country", "DistributionChannel", "ReservedRoomType", "Season"]
BIN_COLS = ["IsRepeatedGuest", "HasCompany"]
NUM_COLS = ["LeadTime", "ADR", "TotalNights", "TotalGuests", "TotalOfSpecialRequests"]


def load_clustering_data(csv_path="data/H2_cleaned.csv"):
    """Load raw H2_cleaned.csv, engineer features, and drop leakage columns."""
    df = pd.read_csv(csv_path)
    df, top_9_countries = engineer_clustering_features(df)
    X = df.drop(columns=COLS_TO_DROP)
    return df, X, top_9_countries


def build_clustering_feature_pipeline(n_components=2):
    """Build reusable preprocessing + PCA pipeline for raw booking inputs."""
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("yeo", PowerTransformer(method="yeo-johnson")),
        ("sc", RobustScaler()),
    ])

    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("enc", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])

    preprocess = ColumnTransformer([
        ("num", num_pipe, NUM_COLS),
        ("cat", cat_pipe, CAT_COLS),
        ("bin", SimpleImputer(strategy="most_frequent"), BIN_COLS),
    ])

    return Pipeline([
        ("preprocess", preprocess),
        ("pca", PCA(n_components=n_components, random_state=42)),
    ])