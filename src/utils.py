import os
import json
import zipfile
from io import BytesIO
import urllib.request
import pandas as pd
from sklearn.datasets import (
    fetch_california_housing,
    fetch_covtype,
    load_breast_cancer,
    load_diabetes,
    load_digits,
    load_iris,
    load_linnerud,
    load_wine,
)


DATASET_SOURCES = {
    "iris": {
        "source": "sklearn.datasets.load_iris",
        "rows": 150,
        "columns": 5
    },
    "wine": {
        "source": "sklearn.datasets.load_wine",
        "rows": 178,
        "columns": 14
    },
    "heart_disease": {
        "source": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        "rows": 303,
        "columns": 14
    },
    "titanic": {
        "source": "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
        "rows": 891,
        "columns": 12
    },
    "abalone": {
        "source": "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data",
        "rows": 4177,
        "columns": 9
    },
    "breast_cancer": {
        "source": "sklearn.datasets.load_breast_cancer",
        "rows": 569,
        "columns": 31
    },
    "diabetes": {
        "source": "sklearn.datasets.load_diabetes",
        "rows": 442,
        "columns": 11
    },
    "digits": {
        "source": "sklearn.datasets.load_digits",
        "rows": 1797,
        "columns": 65
    },
    "linnerud": {
        "source": "sklearn.datasets.load_linnerud",
        "rows": 20,
        "columns": 6
    },
    "german_credit": {
        "source": "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data",
        "rows": 1000,
        "columns": 21
    },
    "adult_census": {
        "source": "https://huggingface.co/datasets/scikit-learn/adult-census-income/raw/main/adult.csv",
        "rows": 32561,
        "columns": 15
    },
    "air_quality": {
        "source": "https://gist.githubusercontent.com/JulesBelveze/99ecdbea62f81ce647b131e7badbb24a/raw/4dddab4cf29e86891b7486f2619cfeb6b581376d/AirQualityUCI.csv",
        "rows": 9357,
        "columns": 14
    },
    "california_housing": {
        "source": "sklearn.datasets.fetch_california_housing",
        "rows": 20640,
        "columns": 9
    },
    "covertype": {
        "source": "sklearn.datasets.fetch_covtype",
        "rows": 581012,
        "columns": 55
    },
    "bank_marketing": {
        "source": "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip",
        "rows": 41188,
        "columns": 21
    },
    "bike_sharing_hour": {
        "source": "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip",
        "rows": 17379,
        "columns": 17
    },
    "online_shoppers": {
        "source": "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv",
        "rows": 12330,
        "columns": 18
    },
    "mushroom": {
        "source": "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data",
        "rows": 8124,
        "columns": 23
    }
}


def project_dataset_path(name):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    return os.path.join(base_dir, "experiments", "datasets", f"{name}.csv")


def validate_dataset(name, df):
    expected = DATASET_SOURCES[name]
    if df.shape[0] != expected["rows"] or df.shape[1] != expected["columns"]:
        raise ValueError(f"{name} has shape {df.shape}, expected {(expected['rows'], expected['columns'])}")
    return df


def read_cached_dataset(name):
    path = project_dataset_path(name)
    if os.path.exists(path):
        return pd.read_csv(path)
    return None


def sklearn_data_home():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "experiments", "sklearn_data"))


def read_zip_csv(url, member, **kwargs):
    with urllib.request.urlopen(url) as response:
        payload = response.read()
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        with archive.open(member) as file:
            return pd.read_csv(file, **kwargs)


def load_iris_dataset():
    data = load_iris(as_frame=True)
    df = data.frame.copy()
    df.columns = [col.replace(" (cm)", "").replace(" ", "_") for col in df.columns]
    return validate_dataset("iris", df)


def load_wine_dataset():
    data = load_wine(as_frame=True)
    df = data.frame.copy()
    df.columns = [col.replace("/", "_").replace(" ", "_") for col in df.columns]
    return validate_dataset("wine", df)


def load_breast_cancer_dataset():
    data = load_breast_cancer(as_frame=True)
    df = data.frame.copy()
    df.columns = [col.replace(" ", "_") for col in df.columns]
    return validate_dataset("breast_cancer", df)


def load_diabetes_dataset():
    data = load_diabetes(as_frame=True)
    df = data.frame.copy()
    df.columns = [col.replace(" ", "_") for col in df.columns]
    return validate_dataset("diabetes", df)


def load_digits_dataset():
    data = load_digits(as_frame=True)
    df = data.frame.copy()
    df.columns = [str(col).replace(" ", "_") for col in df.columns]
    return validate_dataset("digits", df)


def load_linnerud_dataset():
    data = load_linnerud(as_frame=True)
    df = pd.concat([data.data, data.target], axis=1)
    df.columns = [col.replace(" ", "_") for col in df.columns]
    return validate_dataset("linnerud", df)


def load_titanic_dataset():
    url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
    try:
        df = pd.read_csv(url)
    except Exception:
        df = read_cached_dataset("titanic")
    if df is None:
        raise RuntimeError("Titanic dataset could not be downloaded and no verified cached copy exists")
    return validate_dataset("titanic", df)


def load_abalone_dataset():
    columns = ["sex", "length", "diameter", "height", "whole_weight", "shucked_weight", "viscera_weight", "shell_weight", "rings"]
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/abalone/abalone.data"
    try:
        df = pd.read_csv(url, names=columns)
    except Exception:
        df = read_cached_dataset("abalone")
    if df is None:
        raise RuntimeError("Abalone dataset could not be downloaded and no verified cached copy exists")
    return validate_dataset("abalone", df)


def load_heart_disease_dataset():
    columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    try:
        df = pd.read_csv(url, names=columns, na_values="?")
    except Exception:
        df = read_cached_dataset("heart_disease")
    if df is None:
        raise RuntimeError("Heart Disease dataset could not be downloaded and no verified cached copy exists")
    return validate_dataset("heart_disease", df)


def load_german_credit_dataset():
    columns = [
        "checking_status", "duration", "credit_history", "purpose", "credit_amount",
        "savings_status", "employment", "installment_rate", "personal_status_sex",
        "other_debtors", "residence_since", "property", "age", "other_installment_plans",
        "housing", "existing_credits", "job", "people_liable", "telephone",
        "foreign_worker", "target"
    ]
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
    try:
        df = pd.read_csv(url, sep=r"\s+", names=columns)
    except Exception:
        df = read_cached_dataset("german_credit")
    if df is None:
        raise RuntimeError("German Credit dataset could not be downloaded and no verified cached copy exists")
    return validate_dataset("german_credit", df)


def load_adult_census_dataset():
    columns = [
        "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
        "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
        "hours_per_week", "native_country", "income"
    ]
    url = DATASET_SOURCES["adult_census"]["source"]
    try:
        df = pd.read_csv(url, na_values="?", skipinitialspace=True)
        if list(df.columns) != columns:
            df.columns = columns
    except Exception:
        df = read_cached_dataset("adult_census")
    if df is None:
        raise RuntimeError("Adult Census dataset could not be downloaded and no verified cached copy exists")
    return validate_dataset("adult_census", df)


def load_air_quality_dataset():
    url = DATASET_SOURCES["air_quality"]["source"]
    try:
        df = pd.read_csv(url)
    except Exception:
        df = read_cached_dataset("air_quality")
    if df is None:
        raise RuntimeError("Air Quality dataset could not be downloaded and no verified cached copy exists")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    return validate_dataset("air_quality", df)


def load_california_housing_dataset():
    try:
        data = fetch_california_housing(as_frame=True, data_home=sklearn_data_home())
        df = data.frame.copy()
    except Exception:
        df = read_cached_dataset("california_housing")
    if df is None:
        raise RuntimeError("California Housing dataset could not be downloaded and no verified cached copy exists")
    df.columns = [str(col).replace(" ", "_") for col in df.columns]
    return validate_dataset("california_housing", df)


def load_covertype_dataset():
    try:
        data = fetch_covtype(as_frame=True, data_home=sklearn_data_home())
        df = data.frame.copy()
    except Exception:
        df = read_cached_dataset("covertype")
    if df is None:
        raise RuntimeError("Covertype dataset could not be downloaded and no verified cached copy exists")
    df.columns = [str(col).replace(" ", "_") for col in df.columns]
    return validate_dataset("covertype", df)


def load_bank_marketing_dataset():
    try:
        df = read_zip_csv(DATASET_SOURCES["bank_marketing"]["source"], "bank-additional/bank-additional-full.csv", sep=";")
    except Exception:
        df = read_cached_dataset("bank_marketing")
    if df is None:
        raise RuntimeError("Bank Marketing dataset could not be downloaded and no verified cached copy exists")
    df.columns = [str(col).replace(".", "_").replace(" ", "_") for col in df.columns]
    return validate_dataset("bank_marketing", df)


def load_bike_sharing_hour_dataset():
    try:
        df = read_zip_csv(DATASET_SOURCES["bike_sharing_hour"]["source"], "hour.csv")
    except Exception:
        df = read_cached_dataset("bike_sharing_hour")
    if df is None:
        raise RuntimeError("Bike Sharing Hour dataset could not be downloaded and no verified cached copy exists")
    return validate_dataset("bike_sharing_hour", df)


def load_online_shoppers_dataset():
    try:
        df = pd.read_csv(DATASET_SOURCES["online_shoppers"]["source"])
    except Exception:
        df = read_cached_dataset("online_shoppers")
    if df is None:
        raise RuntimeError("Online Shoppers dataset could not be downloaded and no verified cached copy exists")
    df.columns = [str(col).replace(" ", "_") for col in df.columns]
    return validate_dataset("online_shoppers", df)


def load_mushroom_dataset():
    columns = [
        "class", "cap_shape", "cap_surface", "cap_color", "bruises", "odor",
        "gill_attachment", "gill_spacing", "gill_size", "gill_color",
        "stalk_shape", "stalk_root", "stalk_surface_above_ring",
        "stalk_surface_below_ring", "stalk_color_above_ring",
        "stalk_color_below_ring", "veil_type", "veil_color", "ring_number",
        "ring_type", "spore_print_color", "population", "habitat"
    ]
    try:
        df = pd.read_csv(DATASET_SOURCES["mushroom"]["source"], names=columns)
    except Exception:
        df = read_cached_dataset("mushroom")
    if df is None:
        raise RuntimeError("Mushroom dataset could not be downloaded and no verified cached copy exists")
    return validate_dataset("mushroom", df)


def load_all_datasets():
    return {
        "iris": load_iris_dataset(),
        "wine": load_wine_dataset(),
        "heart_disease": load_heart_disease_dataset(),
        "titanic": load_titanic_dataset(),
        "abalone": load_abalone_dataset(),
        "breast_cancer": load_breast_cancer_dataset(),
        "diabetes": load_diabetes_dataset(),
        "digits": load_digits_dataset(),
        "linnerud": load_linnerud_dataset(),
        "german_credit": load_german_credit_dataset(),
        "adult_census": load_adult_census_dataset(),
        "air_quality": load_air_quality_dataset(),
        "california_housing": load_california_housing_dataset(),
        "covertype": load_covertype_dataset(),
        "bank_marketing": load_bank_marketing_dataset(),
        "bike_sharing_hour": load_bike_sharing_hour_dataset(),
        "online_shoppers": load_online_shoppers_dataset(),
        "mushroom": load_mushroom_dataset()
    }


def save_dataset_files(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    datasets = load_all_datasets()
    provenance = {}
    for name, df in datasets.items():
        path = os.path.join(output_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        provenance[name] = dict(DATASET_SOURCES[name])
        provenance[name]["saved_rows"] = int(df.shape[0])
        provenance[name]["saved_columns"] = int(df.shape[1])
    with open(os.path.join(output_dir, "dataset_provenance.json"), "w", encoding="utf-8") as file:
        json.dump(provenance, file, indent=2)
    return datasets
