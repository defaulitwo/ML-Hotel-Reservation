from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "H2_cleaned_no_duplicates.csv"
OUT_DIR = ROOT_DIR / "outputs" / "classification"
ART_DIR = ROOT_DIR / "artifacts" / "classification"

SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5
TARGET = "IsCanceled"

#Excluded for leakage at booking creation:
#ReservationStatus, ReservationStatusDate, BookingChanges,
#RequiredCarParkingSpaces, AssignedRoomType, TotalOfSpecialRequests, ArrivalDateYear
NUM = [
    "LeadTime", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
    "Babies", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "DaysInWaitingList", "ADR",
]
CAT = [
    "ArrivalDateMonth", "Meal", "Country", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "DepositType",
    "CustomerType", "Agent",
]
BINARY = ["IsRepeatedGuest", "HasCompany"]
FEATURES = NUM + CAT + BINARY


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select approved features and clean string/missing values."""
    X = df.reindex(columns=FEATURES).copy()
    for col in CAT:
        X[col] = X[col].astype(str).str.strip()
    X["Agent"] = X["Agent"].str.replace(r"\.0$", "", regex=True)
    X = X.replace({"nan": np.nan, "None": np.nan, "Undefined": np.nan, "NULL": np.nan})
    return X


def load_and_split(data_path: Path = DATA_PATH):
    """Load dataset, clean features, and return stratified train/test splits."""
    df = pd.read_csv(data_path)
    X = clean_features(df)
    y = df[TARGET].astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)