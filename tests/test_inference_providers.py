import pytest

import exportsam3.onnx_inference as inference


CPU = "CPUExecutionProvider"
COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}


def test_component_providers_per_device():
    cuda = inference.component_providers("cuda")
    assert all(cuda[component] == ["CUDAExecutionProvider", CPU] for component in inference.COMPONENTS)
    coreml = inference.component_providers("coreml")
    assert coreml["image_encoder"] == [("CoreMLExecutionProvider", COREML_OPTIONS), CPU]
    assert coreml["decoder"] == [("CoreMLExecutionProvider", COREML_OPTIONS), CPU]
    assert coreml["text_encoder"] == [CPU]
    cpu = inference.component_providers("cpu")
    assert all(cpu[component] == [CPU] for component in inference.COMPONENTS)
    with pytest.raises(ValueError, match="Unknown device"):
        inference.component_providers("npu")


@pytest.mark.parametrize(("available", "expected"), [
    (["CUDAExecutionProvider", "CoreMLExecutionProvider", CPU], "cuda"),
    (["CoreMLExecutionProvider", CPU], "coreml"),
    ([CPU], "cpu"),
])
def test_default_device_prefers_best_available(monkeypatch, available, expected):
    monkeypatch.setattr(inference.ort, "get_available_providers", lambda: available)
    assert inference.default_device() == expected


class Session:
    instances = []

    def __init__(self, path, sess_options=None, providers=None):
        self.path = str(path)
        self.sess_options = sess_options
        self.providers = providers
        self.fallback_disabled = False
        Session.instances.append(self)

    def get_providers(self):
        return [item[0] if isinstance(item, tuple) else item for item in self.providers]

    def disable_fallback(self):
        self.fallback_disabled = True

    def get_inputs(self):
        return []


@pytest.fixture
def fake_runtime(monkeypatch):
    Session.instances = []
    monkeypatch.setattr(inference.ort, "InferenceSession", Session)
    monkeypatch.setattr(inference, "Tokenizer", lambda **kwargs: None)
    monkeypatch.setattr(inference.Sam3ONNXInference, "_preload_ort_dlls", lambda self: None)
    return Session


def build(device):
    return inference.Sam3ONNXInference("vision", "text", "decoder", "bpe", device=device)


def test_coreml_device_providers_and_fallback(monkeypatch, fake_runtime):
    monkeypatch.setattr(inference.ort, "get_available_providers",
                        lambda: ["CoreMLExecutionProvider", CPU])
    engine = build("coreml")
    assert engine.device == "coreml"
    vision, text, decoder = fake_runtime.instances
    assert vision.providers == [("CoreMLExecutionProvider", COREML_OPTIONS), CPU]
    assert text.providers == [CPU]
    assert decoder.providers == [("CoreMLExecutionProvider", COREML_OPTIONS), CPU]
    assert vision.fallback_disabled and decoder.fallback_disabled
    assert not text.fallback_disabled
    assert set(engine.load_ms) == set(inference.COMPONENTS)


def test_cuda_device_runs_every_component_on_gpu(monkeypatch, fake_runtime):
    monkeypatch.setattr(inference.ort, "get_available_providers",
                        lambda: ["CUDAExecutionProvider", CPU])
    build("cuda")
    assert all(s.providers == ["CUDAExecutionProvider", CPU] for s in fake_runtime.instances)
    assert all(s.fallback_disabled for s in fake_runtime.instances)


def test_mem_reuse_can_be_disabled_for_every_component(monkeypatch, fake_runtime):
    monkeypatch.setattr(inference.ort, "get_available_providers",
                        lambda: ["CUDAExecutionProvider", CPU])
    inference.Sam3ONNXInference(
        "vision", "text", "decoder", "bpe", device="cuda", enable_mem_reuse=False
    )
    assert all(not session.sess_options.enable_mem_reuse for session in fake_runtime.instances)


def test_auto_device_selection(monkeypatch, fake_runtime):
    monkeypatch.setattr(inference.ort, "get_available_providers", lambda: [CPU])
    engine = build(None)
    assert engine.device == "cpu"
    assert all(s.providers == [CPU] for s in fake_runtime.instances)
    assert not any(s.fallback_disabled for s in fake_runtime.instances)


def test_unavailable_device_is_reported(monkeypatch):
    monkeypatch.setattr(inference.ort, "get_available_providers", lambda: [CPU])
    with pytest.raises(RuntimeError, match="CoreMLExecutionProvider, which is not available"):
        build("coreml")


def test_accelerator_initialization_failure_is_reported(monkeypatch, fake_runtime):
    class FailedSession(Session):
        def get_providers(self):
            return [CPU]

    monkeypatch.setattr(inference.ort, "InferenceSession", FailedSession)
    monkeypatch.setattr(inference.ort, "get_available_providers",
                        lambda: ["CoreMLExecutionProvider", CPU])
    with pytest.raises(RuntimeError, match="image_encoder: requested provider .* failed to initialize"):
        build("coreml")


def test_load_timeout_is_enforced(monkeypatch, fake_runtime):
    monkeypatch.setattr(inference.ort, "get_available_providers", lambda: [CPU])
    with pytest.raises(inference.ModelLoadTimeoutError, match="exceeds the 0 s budget"):
        inference.Sam3ONNXInference("vision", "text", "decoder", "bpe", device="cpu", load_timeout_s=0)


class BoxesInput:
    name = "input_boxes"

    def __init__(self, slots):
        self.shape = [1, slots, 4]


@pytest.mark.parametrize("slots", [1, 20])
def test_box_prompts_are_padded_to_decoder_slots(monkeypatch, fake_runtime, slots):
    import numpy as np

    class SlottedSession(Session):
        def get_inputs(self):
            return [BoxesInput(slots)] if self.path == "decoder" else []

    monkeypatch.setattr(inference.ort, "InferenceSession", SlottedSession)
    monkeypatch.setattr(inference.ort, "get_available_providers", lambda: [CPU])
    engine = build("cpu")
    assert engine.num_box_slots == slots
    boxes, labels = engine.pad_box_prompts(
        np.zeros((1, 1, 4), dtype=np.float32), np.full((1, 1), -10, dtype=np.int64)
    )
    assert boxes.shape == (1, slots, 4)
    assert labels.shape == (1, slots)
    assert (labels == -10).all()
    if slots > 1:
        with pytest.raises(ValueError, match=f"supports at most {slots}"):
            engine.pad_box_prompts(
                np.zeros((1, slots + 1, 4), dtype=np.float32),
                np.ones((1, slots + 1), dtype=np.int64),
            )


def test_dynamic_decoder_passes_boxes_through(monkeypatch, fake_runtime):
    import numpy as np

    class DynamicSession(Session):
        def get_inputs(self):
            class DynamicBoxes:
                name = "input_boxes"
                shape = [1, "num_boxes", 4]
            return [DynamicBoxes()] if self.path == "decoder" else []

    monkeypatch.setattr(inference.ort, "InferenceSession", DynamicSession)
    monkeypatch.setattr(inference.ort, "get_available_providers", lambda: [CPU])
    engine = build("cpu")
    assert engine.num_box_slots is None
    boxes = np.zeros((1, 3, 4), dtype=np.float32)
    labels = np.ones((1, 3), dtype=np.int64)
    same_boxes, same_labels = engine.pad_box_prompts(boxes, labels)
    assert same_boxes is boxes and same_labels is labels


def test_component_device_overrides():
    overridden = inference.component_providers("coreml", {"text_encoder": "coreml", "decoder": "cpu"})
    assert overridden["text_encoder"] == [("CoreMLExecutionProvider", COREML_OPTIONS), CPU]
    assert overridden["decoder"] == [CPU]
    assert overridden["image_encoder"] == [("CoreMLExecutionProvider", COREML_OPTIONS), CPU]


def test_override_requiring_unavailable_provider_is_reported(monkeypatch, fake_runtime):
    monkeypatch.setattr(inference.ort, "get_available_providers", lambda: [CPU])
    with pytest.raises(RuntimeError, match="not available"):
        inference.Sam3ONNXInference(
            "vision", "text", "decoder", "bpe", device="cpu",
            component_devices={"decoder": "coreml"},
        )
