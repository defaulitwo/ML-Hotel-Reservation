from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.classification.classification_features import BINARY, CAT, NUM, SEED


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer for numeric, categorical, and binary columns."""
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=30, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM),
        ("cat", cat_pipe, CAT),
        ("bin", "passthrough", BINARY),
    ])


def make_pipeline(model, use_pca: bool = False, use_lda: bool = False, pca_variance: float = 0.90) -> Pipeline:
    """Wrap preprocessing, optional PCA/LDA, and a classifier into one pipeline."""
    steps = [("prep", build_preprocessor())]
    if use_pca:
        steps.append(("pca", PCA(n_components=pca_variance, svd_solver="full", random_state=SEED)))
    if use_lda:
        steps.append(("lda", LinearDiscriminantAnalysis(n_components=1)))
    steps.append(("model", clone(model)))
    return Pipeline(steps)
