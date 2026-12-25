from app.llms.model_catalog_remote import parse_models_dev
from app.llms.models import Model


def test_models_dev_openrouter_metadata_matches_unprefixed_remote_id() -> None:
    payload = b"""{
        "openrouter": {
            "id": "openrouter",
            "name": "OpenRouter",
            "models": {
                "z-ai/glm-5.4": {
                    "id": "z-ai/glm-5.4",
                    "name": "Remote GLM 5.3",
                    "reasoning": true
                }
            }
        }
    }"""

    metadata = parse_models_dev(payload)

    assert metadata[Model.OPENROUTER_GLM_5_4].name == "Remote GLM 5.3"


def test_models_dev_normalizes_new_openrouter_catalog_prefix() -> None:
    payload = b"""{
        "openrouter": {
            "id": "openrouter",
            "name": "OpenRouter",
            "models": {
                "deepseek/deepseek-v4.1-flash-1214": {
                    "id": "deepseek/deepseek-v4.1-flash-1214",
                    "name": "Remote DeepSeek V4.1 Flash"
                }
            }
        }
    }"""

    metadata = parse_models_dev(payload)

    assert (
        metadata[Model.OPENROUTER_DEEPSEEK_V4_1_FLASH_1214].name
        == "Remote DeepSeek V4.1 Flash"
    )
