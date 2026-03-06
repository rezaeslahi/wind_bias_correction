import src.data_pipeline as dp
import src.ml_service as mls


def _select_features() -> tuple[list[str], list[str]]:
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

def run():
    is_eda = False
    numeric, categorical = _select_features()
    target_col: str = "ws_obs"
    if is_eda:
        dp.run_eda()
        return
    training , validation, test = dp.run_data_pipeline()
    mls.run_training_pipeline(training , validation,numeric, categorical,target_col)
    mls.run_inference(test)

if __name__ == "__main__":
    run()