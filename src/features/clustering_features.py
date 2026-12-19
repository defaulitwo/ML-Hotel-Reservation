SEASON_MAP = {
    "December": "Winter", "January": "Winter", "February": "Winter",
    "March": "Spring",    "April": "Spring",   "May": "Spring",
    "June": "Summer",     "July": "Summer",    "August": "Summer",
    "September": "Fall",  "October": "Fall",   "November": "Fall",
}


def engineer_clustering_features(df):
    """Create TotalNights, TotalGuests, Season, and group rare countries into 'Other'."""
    df = df.copy()

    # Combine weekend + week nights and adults + children + babies
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = (
        df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    ).astype(int)

    # Filter outliers & duplicates (same rules used in notebooks)
    df = df[
        (df["ADR"] >= 30) & (df["ADR"] < 235) &
        (df["StaysInWeekNights"] < 9) & (df["TotalNights"] < 14) &
        (df["TotalGuests"] < 5)
    ].drop_duplicates().copy()

    # Map arrival month to Season
    df["Season"] = df["ArrivalDateMonth"].str.strip().map(SEASON_MAP)

    # Keep Top-9 countries and group the rest into 'Other'
    top_9_countries = df["Country"].value_counts().nlargest(9).index.tolist()
    df["Country"] = df["Country"].where(
        df["Country"].isna() | df["Country"].isin(top_9_countries),
        other="Other",
    )

    return df, top_9_countries