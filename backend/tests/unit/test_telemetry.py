import time
from pydantic import BaseModel
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider


class SampleModel(BaseModel):
    message: str


def test_mock_provider_telemetry_accuracy():
    provider = MockProvider(default_text="Hello from test")
    
    # Text generation
    text = provider.generate_text("Hi there", task="TEST_TASK")
    assert text == "Hello from test"
    
    telemetry = provider.get_last_telemetry()
    assert telemetry is not None
    assert telemetry.provider == "MockProvider"
    assert telemetry.model == "deterministic-rule-engine"
    assert telemetry.task == "TEST_TASK"
    assert telemetry.success is True
    assert telemetry.latency_ms >= 0.0
    assert telemetry.request_start is not None
    assert telemetry.request_end is not None
    assert telemetry.input_tokens == 2
    assert telemetry.output_tokens == 3


def test_mock_provider_structured_telemetry():
    provider = MockProvider()
    provider.register_structured_handler("SampleModel", lambda p: {"message": "structured greeting"})
    
    res = provider.generate_structured("Prompt string", SampleModel, task="STRUCTURED_TASK")
    assert res.message == "structured greeting"
    
    telemetry = provider.get_last_telemetry()
    assert telemetry is not None
    assert telemetry.task == "STRUCTURED_TASK"
    assert telemetry.success is True
    assert telemetry.latency_ms >= 0.0
    assert len(provider.get_telemetry_history()) == 1
