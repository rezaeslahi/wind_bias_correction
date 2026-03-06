from pathlib import Path
from src.config import get_config
import pandas as pd
import numpy as np

def run_data_pipeline()->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    """
    This will Run all steps for data analytics and data prep
    """
    config = get_config()
    # TODO
    data_file:Path = Path(config.data_path)
    print(data_file.exists())
    print("run_data_pipeline")
    df:pd.DataFrame = pd.read_csv(data_file)    
    df = run_data_cleaning(df)
    df = run_featre_engineering(df)
    training,test,valiodation = run_data_split(df)
    return training,test,valiodation

def run_eda():
    config = get_config()
    data_file:Path = Path(config.data_path)
    df:pd.DataFrame = pd.read_csv(data_file)    
    print("Shape:", df.shape)
    print("\nInfo:")
    print(df.info())
    print("\nDescribe:")
    print(df.describe(include="all"))
    print("\nHead:")
    print(df.head())
    print("##########")
    numeric_cols = df.select_dtypes(include="number")
    print("Numerical Columns:")
    for col in numeric_cols:
        print(f"({col},{df[col].dtype},{df[col].isna().mean()*100}%)")
        
    cat_col = df.select_dtypes(include=["object","category"])
    print("Category Columns:")
    for col in cat_col:
        print(f"({col},{df[col].dtype},{df[col].isna().mean()*100}%)")
    
    

def run_data_cleaning(df:pd.DataFrame)->pd.DataFrame:
    # data validation
    # data impute
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"],errors="coerce")
    out = out.dropna(subset=["timestamp"])

    out = out.sort_values(by=["timestamp","farm_id"]).reset_index(drop=True)

    invalid_wd = (out["wind_dir_deg"] < 0) | (out["wind_dir_deg"] >= 360)
    out.loc[invalid_wd, "wind_dir_deg"] = np.nan
    # wind_dir: fill missing by farm median (cheap + robust)
    farm_wd_median = out.groupby("farm_id")["wind_dir_deg"].transform("median")
    out["wind_dir_deg"] = out["wind_dir_deg"].fillna(farm_wd_median)

    site_cols = ["lat", "lon", "hub_height", "elevation_m", "distance_to_coast_km", "surface_roughness"]
    for col in site_cols:
        first_valid = out.groupby("farm_id")[col].transform(lambda s : s.dropna().iloc[0] if s.notna().any() else np.nan)
        out[col] = out[col].fillna(value=first_valid)

    # drop rows that still have no target
    out = out.dropna(subset=["ws_obs", "ws_model"])
    out = out.dropna()
    out = out.reset_index(drop=True)
    
    return out
    

def run_featre_engineering(df:pd.DataFrame)->pd.DataFrame:
    # feature selection
    # feature modificatio/ combination
    out = df.copy()
    
    out["month"] = out["timestamp"].dt.month.astype(int)
    # wind direction sin/cos encoding (avoids discontinuity at 0/360)
    radians = np.deg2rad(out["wind_dir_deg"].astype(float))
    out["wind_dir_sin"] = np.sin(radians)
    out["wind_dir_cos"] = np.cos(radians)
    return out
    
def run_data_split(df:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    # split dataset to training, test and validation
    # TODO
    tr_r = 0.70
    val_r = 0.15    
    
    n_tr = int(df.shape[0]*tr_r)
    n_val = int(df.shape[0]*val_r)
        
    training = df.iloc[0:n_tr,:].reset_index(drop=True)
    val = df.iloc[n_tr:n_tr+n_val,:].reset_index(drop=True)
    tst = df.iloc[n_tr+n_val:,:].reset_index(drop=True)

    return training,val,tst

def select_features() -> tuple[list[str], list[str]]:
    """Select a subset of columns for modeling.

    We keep both numeric and categorical features, but DROP farm_id for spatial generalization.
    """
    categorical = ["terrain_type"]
    numeric = [
        "ws_model",
        "lat",
        "lon",
        "hub_height",
        "elevation_m",
        "distance_to_coast_km",
        "surface_roughness",
        "month",
        "wind_dir_sin",
        "wind_dir_cos",
    ]
    return numeric, categorical
    
