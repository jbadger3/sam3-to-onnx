from types import SimpleNamespace
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from transformers.models.sam3.configuration_sam3 import Sam3ViTConfig, Sam3VisionConfig
from transformers.models.sam3.modeling_sam3 import Sam3VisionModel, window_partition, window_unpartition

import exportsam3.export_sam3 as exporter
from exportsam3.export_sam3 import VisionEncoderWrapper, export_vision_encoder
from exportsam3.graph_transforms import partition_windows_5d, unpartition_windows_5d


def make_model():
    config = Sam3ViTConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=16,
        patch_size=4,
        window_size=2,
        pretrain_image_size=8,
        global_attn_indexes=[1],
    )
    return SimpleNamespace(
        vision_encoder=Sam3VisionModel(
            Sam3VisionConfig(backbone_config=config, fpn_hidden_size=32)
        )
    )


@pytest.mark.parametrize(("height", "width"), [(16, 16), (16, 24), (24, 16)])
def test_vision_rotary_positions_and_forward(height, width):
    model = make_model()
    backbone = model.vision_encoder.backbone
    local_layer, global_layer = backbone.layers
    local_rotary = local_layer.rotary_emb
    local_positions = getattr(local_layer, "position_ids", None)
    original_image_size = backbone.config.image_size

    wrapper = VisionEncoderWrapper(model, image_height=height, image_width=width).eval()
    num_patches_h, num_patches_w = height // 4, width // 4
    indices = torch.arange(num_patches_h * num_patches_w)
    expected_positions = torch.stack(
        (indices % num_patches_h, indices // num_patches_h), dim=-1
    ) * (backbone.config.window_size / num_patches_h)

    if hasattr(global_layer, "position_ids"):
        torch.testing.assert_close(global_layer.position_ids, expected_positions)
        assert local_layer.position_ids is local_positions
    else:
        rotary = global_layer.rotary_emb
        assert (rotary.end_x, rotary.end_y) == (num_patches_h, num_patches_w)
        assert rotary.scale == backbone.config.window_size / num_patches_h
    assert local_layer.rotary_emb is local_rotary
    assert backbone.config.image_size == original_image_size

    with torch.no_grad():
        outputs = wrapper(torch.randn(1, 3, height, width))
    assert outputs[2].shape == (1, 32, num_patches_h, num_patches_w)


def test_legacy_rotary_constructor(monkeypatch):
    model = make_model()
    global_layer = model.vision_encoder.backbone.layers[1]
    if hasattr(global_layer, "position_ids"):
        del global_layer.position_ids

    calls = []

    def legacy_rotary(config, end_x, end_y, scale):
        calls.append((config, end_x, end_y, scale))
        return torch.nn.Identity()

    monkeypatch.setattr(exporter, "Sam3ViTRotaryEmbedding", legacy_rotary)
    VisionEncoderWrapper(model, image_height=16, image_width=24)
    assert calls == [(global_layer.config, 4, 6, 0.5)]


def test_vision_onnx_export_rectangular(tmp_path):
    model = make_model()
    export_vision_encoder(
        model, tmp_path, device="cpu", image_height=16, image_width=24,
        graph_transform_opts=False, precision="fp32",
    )
    wrapper = VisionEncoderWrapper(
        model, image_height=16, image_width=24, graph_transform_opts=False
    ).eval()
    images = torch.randn(2, 3, 16, 24)
    with torch.no_grad():
        expected = wrapper(images)
    session = ort.InferenceSession(
        str(tmp_path / "sam3_image_encoder_fp32.onnx"), providers=["CPUExecutionProvider"]
    )
    actual = session.run(None, {"images": images.numpy()})
    for onnx_output, torch_output in zip(actual, expected):
        np.testing.assert_allclose(onnx_output, torch_output.numpy(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(("batch", "height", "width"), [(1, 4, 6), (2, 5, 7), (2, 3, 8)])
def test_coreml_window_layout_matches_transformers(batch, height, width):
    states = torch.randn(batch, height, width, 8)
    expected, expected_padded = window_partition(states, 2)
    actual, padded = partition_windows_5d(states, 2)
    assert padded == expected_padded
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(
        unpartition_windows_5d(actual, 2, padded, (height, width)),
        window_unpartition(expected, 2, expected_padded, (height, width)),
        rtol=0, atol=0,
    )


@pytest.mark.parametrize(("height", "width"), [(16, 24), (20, 28)])
def test_optimized_vision_export_matches_original(tmp_path, height, width):
    model = make_model()
    original = VisionEncoderWrapper(
        model, image_height=height, image_width=width, graph_transform_opts=False
    ).eval()
    optimized = VisionEncoderWrapper(
        model, image_height=height, image_width=width, graph_transform_opts=True
    ).eval()
    images = torch.randn(2, 3, height, width)
    with torch.no_grad():
        expected = original(images)
        actual = optimized(images)
    for optimized_output, original_output in zip(actual, expected):
        torch.testing.assert_close(optimized_output, original_output)

    export_vision_encoder(
        model, tmp_path, device="cpu", image_height=height, image_width=width,
        graph_transform_opts=True, use_external_data=True, precision="fp32",
    )
    model_path = tmp_path / "sam3_image_encoder_fp32.onnx"
    sidecar_path = tmp_path / "sam3_image_encoder_fp32.onnx.data"
    assert sidecar_path.is_file()
    metadata = onnx.load(model_path, load_external_data=False)
    assert any(tensor.external_data for tensor in metadata.graph.initializer)
    assert any(not tensor.external_data for tensor in metadata.graph.initializer)
    onnx.checker.check_model(str(model_path))
    exported = onnx.load(model_path)
    assert exported.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 1
    gemms = [node for node in exported.graph.node if node.op_type == "Gemm"]
    assert gemms
    assert all(next(attr.i for attr in node.attribute if attr.name == "transB") == 1 for node in gemms)
    rotary_nodes = [
        node for node in exported.graph.node
        if "/attention/Neg" in node.name
    ]
    assert len(rotary_nodes) == 2 * len(model.vision_encoder.backbone.layers)
    assert all(node.op_type == "Mul" for node in rotary_nodes)
    session = ort.InferenceSession(
        str(tmp_path / "sam3_image_encoder_fp32.onnx"), providers=["CPUExecutionProvider"]
    )
    with torch.no_grad():
        expected = original(images[:1])
    for onnx_output, original_output in zip(session.run(None, {"images": images[:1].numpy()}), expected):
        np.testing.assert_allclose(onnx_output, original_output.numpy(), rtol=1e-4, atol=1e-5)
    with pytest.raises(ort.capi.onnxruntime_pybind11_state.InvalidArgument):
        session.run(None, {"images": images.numpy()})


def test_external_data_export_replaces_stale_sidecar_and_keeps_small_tensors_inline(tmp_path):
    large = onnx.numpy_helper.from_array(
        np.arange(1024, dtype=np.float32).reshape(32, 32), "large"
    )
    small = onnx.numpy_helper.from_array(np.ones(32, dtype=np.float32), "small")
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node("MatMul", ["input", "large"], ["product"]),
            onnx.helper.make_node("Add", ["product", "small"], ["output"]),
        ],
        "external_data_test",
        [onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 32])],
        [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 32])],
        [large, small],
    )
    model = onnx.helper.make_model(
        graph, opset_imports=[onnx.helper.make_opsetid("", 17)]
    )
    model.ir_version = 10
    model_path = tmp_path / "external.onnx"
    onnx.save_model(model, str(model_path))

    exporter.externalize_model_weights(model_path)
    sidecar_path = tmp_path / "external.onnx.data"
    sidecar_size = sidecar_path.stat().st_size
    sidecar_path.write_bytes(sidecar_path.read_bytes() + b"stale")
    exporter.externalize_model_weights(model_path)

    external_model = onnx.load(model_path, load_external_data=False)
    initializers = {tensor.name: tensor for tensor in external_model.graph.initializer}
    assert initializers["large"].external_data
    assert not initializers["small"].external_data
    assert sidecar_path.stat().st_size == sidecar_size
    assert initializers["large"].external_data[1].value == "0"
    onnx.checker.check_model(str(model_path))
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    result = session.run(None, {"input": np.ones((1, 32), dtype=np.float32)})[0]
    np.testing.assert_array_equal(
        result,
        np.arange(1024, dtype=np.float32).reshape(32, 32).sum(axis=0, keepdims=True) + 1,
    )


@pytest.mark.parametrize(("arguments", "expected_dir", "optimized", "precision"), [
    ([], "onnx_graph_opt_fp16", True, "fp16"),
    (["--precision", "fp32"], "onnx_graph_opt_fp32", True, "fp32"),
    (["--no-graph-transform-opts"], "onnx_fp16", False, "fp16"),
    (["--no-graph-transform-opts", "--precision", "fp32"], "onnx_fp32", False, "fp32"),
])
def test_export_cli_selects_separate_output_directory(monkeypatch, tmp_path, arguments,
                                                      expected_dir, optimized, precision):
    class Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(exporter.Sam3Model, "from_pretrained", lambda *args: Model())
    monkeypatch.setattr(exporter, "export_vision_encoder", lambda model, output, *args, **kwargs: calls.append((output, kwargs)))
    args = ["export_sam3.py", "--module", "vision", "--device", "cpu", *arguments]
    monkeypatch.setattr(sys, "argv", args)
    exporter.main()
    assert calls[0][0] == tmp_path.joinpath("outputs", expected_dir).relative_to(tmp_path)
    assert calls[0][1]["graph_transform_opts"] is optimized
    assert calls[0][1]["precision"] == precision


def test_fp16_export_produces_half_precision_model(tmp_path):
    model = make_model()
    export_vision_encoder(
        model, tmp_path, device="cpu", image_height=16, image_width=16,
        graph_transform_opts=True, precision="fp16",
    )
    path = tmp_path / "sam3_image_encoder_fp16.onnx"
    exported = onnx.load(path)
    assert any(tensor.data_type == onnx.TensorProto.FLOAT16 for tensor in exported.graph.initializer)
    reference = VisionEncoderWrapper(
        model, image_height=16, image_width=16, graph_transform_opts=False
    ).eval()
    images = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        expected = reference(images)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for onnx_output, torch_output in zip(session.run(None, {"images": images.numpy()}), expected):
        assert onnx_output.dtype == np.float32
        np.testing.assert_allclose(onnx_output, torch_output.numpy(), rtol=2e-2, atol=2e-2)
