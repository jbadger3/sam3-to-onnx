import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from exportsam3.graph_transforms import detach_initializer_outputs
from exportsam3.optimization import convert_model_to_float16_for_coreml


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
    convert_model_to_float16_for_coreml(source, target)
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
    convert_model_to_float16_for_coreml(source, external_target, use_external_data=True)
    external_model = onnx.load(external_target, load_external_data=False)
    assert (tmp_path / "fp16_external.onnx.data").is_file()
    assert external_model.graph.initializer[0].external_data
    assert not external_model.graph.initializer[1].external_data
    sidecar = tmp_path / "fp16_external.onnx.data"
    sidecar_size = sidecar.stat().st_size
    convert_model_to_float16_for_coreml(source, external_target, use_external_data=True)
    external_model = onnx.load(external_target, load_external_data=False)
    assert sidecar.stat().st_size == sidecar_size
    assert external_model.graph.initializer[0].external_data[1].value == "0"
