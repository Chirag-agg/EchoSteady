import os

os.environ.setdefault("DEEPGRAM_API_KEY", "test-dg")
os.environ.setdefault("OLLAMA_BASE_URL", "http://localhost:11434/v1")
os.environ.setdefault("OLLAMA_MODEL", "llama3.1")

import pytest

@pytest.fixture(autouse=True)
def _stub_deepgram(monkeypatch, request):
    if "integration" in request.node.keywords:
        return
    # Just stub start() to do nothing in unit tests
    from app.services.deepgram_stt import DeepgramService
    async def _dummy_start(self, room, role):
        pass
    monkeypatch.setattr(DeepgramService, "start", _dummy_start)

@pytest.fixture(autouse=True)
def _stub_wav2vec(monkeypatch, request):
    if "integration" in request.node.keywords:
        return
    from app.services.wav2vec import Wav2Vec2Service
    async def _dummy_start(self, room):
        pass
    monkeypatch.setattr(Wav2Vec2Service, "start", _dummy_start)

@pytest.fixture(autouse=True)
def _stub_ollama(monkeypatch, request):
    if "integration" in request.node.keywords:
        return
    from app.services.ollama_llm import OllamaService
    
    async def _dummy_gloss(*args, **kwargs):
        return "stubbed gloss"
        
    async def _dummy_report(*args, **kwargs):
        return "stubbed report"
        
    monkeypatch.setattr(OllamaService, "gloss_flag", _dummy_gloss)
    monkeypatch.setattr(OllamaService, "generate_report", _dummy_report)
