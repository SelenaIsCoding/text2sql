from config import load_config


def test_load_config_reads_python_defaults():
    config = load_config()

    assert config["provider"]["model"] == "openai:Qwen/Qwen3-32B"
    assert config["validation"]["database"] == "example.db"
    assert config["validation"]["limit"] is None
    assert config["runtime"]["enable_thinking"] is False


def test_load_config_returns_independent_defaults():
    config = load_config()
    config["provider"]["model"] = "openai:test"

    assert load_config()["provider"]["model"] == "openai:Qwen/Qwen3-32B"
