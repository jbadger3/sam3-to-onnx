import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from exportsam3.graph_transforms import (
    convert_model_to_float16, detach_initializer_outputs, prepare_optimized_model,
    rewrite_rotary_negations, transpose_gemm_weights,
)


def test_prepare_optimized_model_with_multiple_overrides(tmp_path):
    weight = numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), "weight")
    bias = numpy_helper.from_array(np.array([1, 2, 3], dtype=np.float32), "bias")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["boxes", "weight"], ["product"]),
         helper.make_node("Add", ["product", "bias"], ["output"])],
        "decoder",
        [helper.make_tensor_value_info("boxes", TensorProto.FLOAT, ["batch", "num_boxes", 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", "num_boxes", 3])],
        [weight, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    source, output = tmp_path / "source.onnx", tmp_path / "coreml.onnx"
    onnx.save_model(model, source)
    with pytest.raises(ValueError, match="dynamic dimensions"):
        prepare_optimized_model(source, tmp_path / "partial.onnx", {"batch": 1})
    assert prepare_optimized_model(source, output, {"batch": 1, "num_boxes": 1}) == 1
    rewritten = onnx.load(output)
    dims = rewritten.graph.input[0].type.tensor_type.shape.dim
    assert [dim.dim_value for dim in dims] == [1, 1, 2]
    inputs = {"boxes": np.array([[[2, 3]]], dtype=np.float32)}
    before = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, inputs)
    after = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"]).run(None, inputs)
    np.testing.assert_array_equal(before[0], after[0])


@pytest.mark.parametrize(("element_type", "dtype"), [
    (TensorProto.FLOAT, np.float32), (TensorProto.FLOAT16, np.float16),
])
def test_rewrite_rotary_negations_preserves_type_and_other_negations(element_type, dtype):
    graph = helper.make_graph(
        [
            helper.make_node("Neg", ["x"], ["rotary"], name="/layers.0/attention/Neg"),
            helper.make_node("Neg", ["x"], ["other"], name="/neck/Neg"),
        ],
        "rotary",
        [helper.make_tensor_value_info("x", element_type, [3])],
        [helper.make_tensor_value_info(name, element_type, [3]) for name in ("rotary", "other")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    original = model.SerializeToString()
    assert rewrite_rotary_negations(model) == 1
    onnx.checker.check_model(model)
    assert [node.op_type for node in model.graph.node] == ["Mul", "Neg"]
    assert model.graph.initializer[0].data_type == element_type
    inputs = {"x": np.array([-2, 0, 3], dtype=dtype)}
    before = ort.InferenceSession(original, providers=["CPUExecutionProvider"]).run(None, inputs)
    after = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, inputs)
    for expected, actual in zip(before, after):
        np.testing.assert_array_equal(actual, expected)


def test_rewrite_rotary_negations_rejects_non_float():
    graph = helper.make_graph(
        [helper.make_node("Neg", ["x"], ["out"], name="/layers.0/attention/Neg")],
        "rotary",
        [helper.make_tensor_value_info("x", TensorProto.INT32, [1])],
        [helper.make_tensor_value_info("out", TensorProto.INT32, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    with pytest.raises(ValueError, match="floating-point type"):
        rewrite_rotary_negations(model)
    assert model.graph.node[0].op_type == "Neg"


def test_transpose_preserves_shared_weights_and_gemm_results():
    weight = numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), "weight")
    bias = numpy_helper.from_array(np.array([1, 2, 3], dtype=np.float32), "bias")
    nodes = [
        helper.make_node("Gemm", ["x", "weight", "bias"], ["a"]),
        helper.make_node("Gemm", ["x", "weight", "bias"], ["b"], transB=0),
        helper.make_node("MatMul", ["x", "weight"], ["c"]),
    ]
    graph = helper.make_graph(
        nodes, "shared",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3]) for name in ("a", "b", "c")],
        [weight, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    original = model.SerializeToString()
    assert transpose_gemm_weights(model) == 2
    onnx.checker.check_model(model)
    assert model.graph.node[0].input[1] == model.graph.node[1].input[1] != "weight"
    assert model.graph.node[2].input[1] == "weight"
    inputs = {"x": np.array([[2, 3]], dtype=np.float32)}
    before = ort.InferenceSession(original, providers=["CPUExecutionProvider"]).run(None, inputs)
    after = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, inputs)
    for expected, actual in zip(before, after):
        np.testing.assert_array_equal(actual, expected)


def test_prepare_fixed_batch_model_and_preserve_outputs(tmp_path):
    weight = numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), "weight")
    bias = numpy_helper.from_array(np.array([1, 2, 3], dtype=np.float32), "bias")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["images", "weight"], ["product"]),
         helper.make_node("Add", ["product", "bias"], ["output"])],
        "vision",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 1, 1, 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 1, 1, 3])],
        [weight, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    source, output = tmp_path / "source.onnx", tmp_path / "coreml.onnx"
    onnx.save_model(model, source)
    with pytest.raises(ValueError, match="Expected 1 rotary Neg nodes, found 0"):
        prepare_optimized_model(source, output, expected_rotary_negations=1)
    assert not output.exists()
    assert prepare_optimized_model(source, output) == 1
    rewritten = onnx.load(output)
    gemm = next(node for node in rewritten.graph.node if node.op_type == "Gemm")
    assert next(attr.i for attr in gemm.attribute if attr.name == "transB") == 1
    assert rewritten.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 1
    inputs = {"images": np.array([[[[2, 3]]]], dtype=np.float32)}
    before = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, inputs)
    after = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"]).run(None, inputs)
    np.testing.assert_array_equal(before[0], after[0])
    with pytest.raises(FileExistsError):
        prepare_optimized_model(source, output)


@pytest.mark.skipif("CUDAExecutionProvider" not in ort.get_available_providers(), reason="CUDA unavailable")
def test_transposed_gemm_runs_on_cuda():
    weight = numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(2, 3), "weight")
    bias = numpy_helper.from_array(np.array([1, 2, 3], dtype=np.float32), "bias")
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["x", "weight", "bias"], ["output"])], "cuda",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])],
        [weight, bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    assert transpose_gemm_weights(model) == 1
    ort.preload_dlls()
    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    session = ort.InferenceSession(
        model.SerializeToString(), sess_options=options, providers=["CUDAExecutionProvider"]
    )
    session.disable_fallback()
    assert "CUDAExecutionProvider" in session.get_providers()
    result = session.run(None, {"x": np.array([[2, 3]], dtype=np.float32)})
    np.testing.assert_array_equal(result[0], np.array([[10, 16, 22]], dtype=np.float32))


def test_detach_initializer_outputs_preserves_values():
    constant = numpy_helper.from_array(np.array([1.5, -2.0], dtype=np.float32), "position")
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["features"])],
        "encoder",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [2]),
         helper.make_tensor_value_info("position", TensorProto.FLOAT, [2])],
        [constant],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    assert detach_initializer_outputs(model) == 1
    assert detach_initializer_outputs(model) == 0
    onnx.checker.check_model(model)
    assert model.graph.initializer[0].name == "position_constant"
    result = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    ).run(None, {"x": np.array([3.0, 4.0], dtype=np.float32)})
    np.testing.assert_array_equal(result[0], np.array([3.0, 4.0], dtype=np.float32))
    np.testing.assert_array_equal(result[1], np.array([1.5, -2.0], dtype=np.float32))


def test_coreml_float16_conversion_keeps_io_types_and_values(tmp_path):
    weight = numpy_helper.from_array(np.arange(1024, dtype=np.float32).reshape(32, 32), "weight")
    position = numpy_helper.from_array(np.array([0.25, -0.5], dtype=np.float32), "position")
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["images", "weight"], ["features"], transB=0)],
        "vision",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 32])],
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 32]),
         helper.make_tensor_value_info("position", TensorProto.FLOAT, [2])],
        [weight, position],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
    source, target = tmp_path / "source.onnx", tmp_path / "fp16.onnx"
    onnx.save_model(model, source)
    convert_model_to_float16(source, target)
    converted = onnx.load(target)
    onnx.checker.check_model(converted)
    assert all(
        value.type.tensor_type.elem_type == TensorProto.FLOAT
        for value in (*converted.graph.input, *converted.graph.output)
    )
    assert {t.data_type for t in converted.graph.initializer} == {TensorProto.FLOAT16}
    inputs = {"images": np.arange(32, dtype=np.float32).reshape(1, 32)}
    before = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, inputs)
    after = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"]).run(None, inputs)
    for expected, actual in zip(before, after):
        assert actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-3)

    external_target = tmp_path / "fp16_external.onnx"
    convert_model_to_float16(source, external_target, use_external_data=True)
    external_model = onnx.load(external_target, load_external_data=False)
    assert (tmp_path / "fp16_external.onnx.data").is_file()
    assert external_model.graph.initializer[0].external_data
    assert not external_model.graph.initializer[1].external_data
    sidecar = tmp_path / "fp16_external.onnx.data"
    sidecar_size = sidecar.stat().st_size
    convert_model_to_float16(source, external_target, use_external_data=True)
    external_model = onnx.load(external_target, load_external_data=False)
    assert sidecar.stat().st_size == sidecar_size
    assert external_model.graph.initializer[0].external_data[1].value == "0"
