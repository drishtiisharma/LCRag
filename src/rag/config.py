"""
Loads and validate our YAML configuration instead of scattering settings throughout the codebase
"""

from pathlib import Path
import yaml
from pydantic import BaseModel, ConfigDict, Field 

class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

class ProjectConfig(StrictConfig):
    name : str
    version : str

class DataConfig(StrictConfig):
    source_repo : str
    docs_commit : str | None = None 

class ChunkingConfig(StrictConfig):
    strategy : str
    max_tokens : int = Field(gt=0)
    overlap : int = Field(ge=0)

class EmbeddingConfig(StrictConfig):
    model : str
    batch_size : int = Field(gt=0)

class RetrievalConfig(StrictConfig):
    top_k : int = Field(gt=0)
    final_k : int = Field(gt=0)
    dense_weight : float = Field(ge=0,le=1)
    sparse_weight : float = Field(ge=0,le=1)

class RerankingConfig(StrictConfig):
    enabled : bool
    model : str


class EvaluationConfig(StrictConfig):
    recall_k: list[int]
    mrr_k: int
    ndcg_k: int 

class GenerationConfig(StrictConfig):
    temperature : float = Field(ge=0)
    max_tokens : int = Field(gt=0)

class AppConfig(StrictConfig):
    project : ProjectConfig
    data : DataConfig
    chunking : ChunkingConfig
    embedding : EmbeddingConfig
    retrieval : RetrievalConfig
    reranking : RerankingConfig
    evaluation : EvaluationConfig
    generation : GenerationConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

def load_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:

    with path.open("r",encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    if not isinstance(raw_config,dict):
        raise ValueError("Configuration must contain a YAML mapping")

    return AppConfig.model_validate(raw_config)