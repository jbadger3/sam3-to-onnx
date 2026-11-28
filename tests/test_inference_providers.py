import pytest

import exportsam3.onnx_inference as inference


@pytest.mark.parametrize(
    ("device", "available", "vision_providers", "text_providers", "decoder_providers", "preload"),
    [
        ("cpu", ["CPUExecutionProvider"], ["CPUExecutionProvider"], ["CPUExecutionProvider"],
         ["CPUExecutionProvider"], False),
        ("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"],
         ["CUDAExecutionProvider", "CPUExecutionProvider"],
         ["CUDAExecutionProvider", "CPUExecutionProvider"],
         ["CUDAExecutionProvider", "CPUExecutionProvider"], True),
        ("coreml", ["CoreMLExecutionProvider", "CPUExecutionProvider"],
         [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}),
          "CPUExecutionProvider"], ["CPUExecutionProvider"],
         [("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}),
          "CPUExecutionProvider"], False),
    ],
)
def test_provider_selection(monkeypatch, device, available, vision_providers, text_providers,
                            decoder_providers, preload):
    sessions = []
    preloads = []

    class Session:
        def __init__(self, path, providers):
            self.path = path
            self.providers = providers
            self.fallback_disabled = False
            sessions.append(self)

        def get_providers(self):
            return [item[0] if isinstance(item, tuple) else item for item in self.providers]

        def disable_fallback(self):
            self.fallback_disabled = True

    monkeypatch.setattr(inference.ort, "get_available_providers", lambda: available)
    monkeypatch.setattr(inference.ort, "InferenceSession", Session)
    monkeypatch.setattr(inference, "Tokenizer", lambda **kwargs: None)
    monkeypatch.setattr(inference.Sam3ONNXInference, "_preload_ort_dlls", lambda self: preloads.append(True))
    inference.Sam3ONNXInference("vision", "text", "decoder", "bpe", device=device)
    assert [session.providers for session in sessions] == [vision_providers, text_providers, decoder_providers]
    assert sessions[0].fallback_disabled == (device == "coreml")
    assert sessions[2].fallback_disabled == (device == "coreml")
    assert sessions[1].fallback_disabled is False
    assert bool(preloads) == preload


def test_coreml_unavailable_is_reported(monkeypatch):
    monkeypatch.setattr(inference.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="CoreMLExecutionProvider is not available"):
        inference.Sam3ONNXInference("vision", "text", "decoder", "bpe", device="coreml")


def test_coreml_initialization_fallback_is_reported(monkeypatch):
    class FailedCoreMLSession:
        def __init__(self, *args, **kwargs):
            pass

        def disable_fallback(self):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(inference.ort, "get_available_providers",
                        lambda: ["CoreMLExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(inference.ort, "InferenceSession", FailedCoreMLSession)
    with pytest.raises(RuntimeError, match="failed to initialize"):
        inference.Sam3ONNXInference("vision", "text", "decoder", "bpe", device="coreml")
