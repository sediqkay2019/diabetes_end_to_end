# Import necessary libraries
import warnings
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.feature_selection import RFECV
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer

# Suppress warnings
warnings.filterwarnings("ignore")

# ------------------ FUNCTIONS ------------------


def load_dataset(file_path):
    """Function to load dataset"""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    data = pd.read_csv(file_path)
    if data.empty:
        raise ValueError("Loaded dataset is empty.")
    return data


def replace_values_with_nan(data, replacements):
    """
    Replaces specified values in given columns with NaN.
    """
    for col, values in replacements.items():
        data[col] = data[col].replace(values, np.nan)
    return data


def prepare_train_test_split(df, target_col='diabetes', test_size=0.2, random_state=42):
    """
    Removes duplicates, shuffles the dataset, splits into input and target,
    then performs stratified train-test split.
    """
    cols_to_convert = ['hypertension', 'heart_disease']
    df[cols_to_convert] = df[cols_to_convert].astype(str)

    df = df.drop_duplicates()
    df = shuffle(df, random_state=random_state)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    return X_train, X_test, y_train, y_test


def create_preprocessing_pipeline(num_cols, cat_cols):
    """Creates preprocessing pipeline for numerical and categorical columns."""
    numerical_transformer = Pipeline(steps=[
        ('imputer', IterativeImputer(random_state=42)),
        ('scaler', MinMaxScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first',
         sparse_output=False, handle_unknown='ignore'))
    ])

    preproc_pipe = ColumnTransformer(transformers=[
        ('num', numerical_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)
    ], remainder='passthrough')

    return preproc_pipe


def build_classification_pipeline(preprocessor, feature_selector, model):
    """Builds the complete ML pipeline."""
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('feature_selection', feature_selector),
        ('model', model)
    ])
    return pipeline


# Feature selection using Random Forest
rf_selector = RFECV(
    estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    step=1,
    cv=StratifiedKFold(5),
    scoring='f1',
    min_features_to_select=1,
    n_jobs=-1
)

# Actual model (you can switch this)
final_model = LGBMClassifier(random_state=42,
                             num_leaves=74,
                             learning_rate=0.018767381668532566,
                             n_estimators=130,
                             max_depth=5,
                             subsample=0.560753476137657,
                             reg_alpha=3.185668086083252,
                             reg_lambda=3.6564702608567443)


if __name__ == "__main__":

  # Load data
    data = load_dataset('diabetes_prediction_dataset.csv')

    # Optional: Replace invalid values with NaN (example)
    replacements = {
        'gender': ['Other'],
        'smoking_history': ['No Info']
    }
    data = replace_values_with_nan(data, replacements)

    # Train-test split
    X_train, X_test, y_train, y_test = prepare_train_test_split(data)

    # Identify numeric and categorical columns
    numeric_cols = X_train.select_dtypes(
        include=['int64', 'float64']).columns.tolist()
    categorical_cols = X_train.select_dtypes(
        include=['object']).columns.tolist()

    # Create preprocessing pipeline
    preprocessor = create_preprocessing_pipeline(
        numeric_cols, categorical_cols)

    # Feature selector
    rf_selector = RFECV(
        estimator=RandomForestClassifier(n_estimators=100, random_state=42),
        step=1,
        cv=StratifiedKFold(5),
        scoring='f1',
        min_features_to_select=1,
        n_jobs=-1
    )

    # Model
    final_model = LGBMClassifier(
        random_state=42,
        num_leaves=74,
        learning_rate=0.018767381668532566,
        n_estimators=130,
        max_depth=5,
        subsample=0.560753476137657,
        reg_alpha=3.185668086083252,
        reg_lambda=3.6564702608567443
    )

    # Complete pipeline
    complete_pipeline = build_classification_pipeline(
        preprocessor=preprocessor,
        feature_selector=rf_selector,
        model=final_model
    )

    # Fit model
    print("Training the model...")
    complete_pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = complete_pipeline.predict(X_test)

    # Evaluation
    print("\nModel Evaluation:")
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(precision_score(y_test, y_pred), 4))
    print("Recall:", round(recall_score(y_test, y_pred), 4))
    print("F1 Score:", round(f1_score(y_test, y_pred), 4))
    print("ROC AUC:", round(roc_auc_score(y_test, y_pred), 4))
