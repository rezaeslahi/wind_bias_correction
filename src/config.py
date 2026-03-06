from dataclasses import dataclass
import os

@dataclass(frozen=True)
class ConfigParam():
    data_path:str


_config:ConfigParam|None = None

def create_config():
    global _config
    # TODO
    data_path = os.getenv("data_path","data/wind_bias_data.csv")

    _config = ConfigParam(
        data_path = data_path,
    )
    pass

def get_config()->ConfigParam:
    
    if not _config:
        create_config()
    return _config