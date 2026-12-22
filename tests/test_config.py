from rag.config import load_config

def test_config_loads_successfully():
    config = load_config()

    assert config.project.name == "LC-Rag"
    assert config.project.version == "0.1.0"

def test_retrieval_configuration():
    config =  load_config()

    assert config.retrieval.top_k == 30
    assert config.retrieval.final_k == 5
    assert config.retrieval.final_k <= config.retrieval.top_k

def test_evaluation_metrics_are_configured():
    config = load_config()

    assert config.evaluation.recall_k == [5,10,20]
    assert config.evaluation.mrr_k == 10
    assert config.evaluation.ndcg_k == 10