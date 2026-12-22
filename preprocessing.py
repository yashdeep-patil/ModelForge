import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def detect_task(y):
    """
    Automatically detect whether the problem is
    Classification or Regression.
    """

    if y.dtype == "object":
        return "classification"

    if y.nunique() <= 10:
        return "classification"

    return "regression"


def preprocess_data(df, target_column):
    """
    Complete preprocessing pipeline using ColumnTransformer and Pipelines.
    Prevents data leakage by fitting transformers strictly on training data.
    """

    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Separate Features and Target
    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Encode Target if categorical
    if y.dtype == "object":
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y)

    # Train Test Split on raw data to prevent leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y if detect_task(pd.Series(y)) == "classification" else None
    )

    task = detect_task(pd.Series(y))

    # Identify feature types from X_train
    numeric_cols = X_train.select_dtypes(include=["number"]).columns
    categorical_cols = X_train.select_dtypes(include=["object"]).columns

    # Define preprocessing pipelines for numeric and categorical data
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )

    # Fit preprocessor strictly on training data
    preprocessor.fit(X_train)

    # Transform both train and test data
    X_train_transformed = preprocessor.transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    # Convert back to DataFrame
    X_train_transformed = pd.DataFrame(X_train_transformed)
    X_test_transformed = pd.DataFrame(X_test_transformed)

    return (
        X_train_transformed,
        X_test_transformed,
        y_train,
        y_test,
        task,
        preprocessor
    )
