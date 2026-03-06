import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import numpy as np
def run_training_pipeline(
        training_data:pd.DataFrame,
        val_data:pd.DataFrame,
        num_feat:list[str],
        cat_feat:list[str],
        target_col:str,
        ):
    # TODO
    
    
    print("run_training_pipeline")
    pipe = create_training_pipeline(num_feat,cat_feat)
    pipe , dic = fit_and_evaluate(training_data,val_data,target_col,pipe)
    print(f"evaluation:{dic}")


def create_training_pipeline(
        num_feat:list[str],
        cat_feat:list[str],
)->Pipeline:
    numeric_steps = [("Imputer",SimpleImputer(strategy="median")),("Scaler",StandardScaler())]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num",Pipeline(steps=numeric_steps),num_feat),
            ("cat",OneHotEncoder(handle_unknown="ignore"),cat_feat)
        ],
        remainder="drop",
        )

    model = HistGradientBoostingRegressor(learning_rate=0.1,max_depth=6,max_iter=300,random_state=42)
    pipe = Pipeline(
        steps=[
            ("pre-processor",preprocessor),
            ("model",model),
        ]
    )
    return pipe
def fit_and_evaluate(
        training_data:pd.DataFrame,
        val_data:pd.DataFrame,
        target_col:str,
        pipe:Pipeline
        )->tuple[Pipeline,dict[str,float]]:
    X_train = training_data.drop(columns=[target_col])
    y_train = training_data[target_col].to_numpy(dtype=float)

    X_val = val_data.drop(columns=[target_col])
    y_val = val_data[target_col].to_numpy(dtype=float)
    pipe.fit(X_train,y_train)

    yh_train = pipe.predict(X_train)
    yh_val = pipe.predict(X_val)
    dic = evaluate_regression(y_val,yh_val)    
    return pipe,dic

def evaluate_regression(y_true:np.ndarray,y_pred:np.ndarray)->dict[str,float]:
    mae = mean_absolute_error(y_true,y_pred)
    mse = mean_squared_error(y_true,y_pred)
    r2 = r2_score(y_true,y_pred)
    dic = {
        "mae":mae,
        "mse":mse,
        "r2":r2,
    }
    return dic

def run_inference(
        test:pd.DataFrame,
        target_col:str,
        pipe:Pipeline
        )->np.ndarray:
    
    
    print("run_inference")
    X = test.drop(columns=[target_col], errors="ignore")
    return pipe.predict(X)