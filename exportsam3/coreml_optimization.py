"""Prepare fixed-shape SAM3 ONNX models for CoreML.

Specializes free dimensions, fuses constant-weight MatMul+Add pairs into
Gemm nodes with transposed weights (transB=1), and rewrites rotary attention
Neg nodes as Mul by -1. CoreML's MLProgram compiler is extremely slow loading
transB=0 weights and assigns Neg to the CPU, so both rewrites are required
for fast session initialization and full CoreML graph assignment.
"""

import argparse
import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import AttributeProto, TensorProto, helper, numpy_helper


def rewrite_rotary_negations(model: onnx.ModelProto) -> int:
    nodes = [
        node for node in model.graph.node
        if node.domain in ("", "ai.onnx")
        and node.op_type == "Neg"
        and re.fullmatch(r"/layers\.\d+/(?:layer/)?attention/Neg(?:_\d+)?", node.name)
    ]
    if not nodes:
        return 0

    inferred = onnx.shape_inference.infer_shapes(model)
    types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*inferred.graph.input, *inferred.graph.value_info, *inferred.graph.output)
        if value.type.HasField("tensor_type")
    }
    del inferred
    dtypes = {
        TensorProto.FLOAT: np.float32,
        TensorProto.FLOAT16: np.float16,
        TensorProto.DOUBLE: np.float64,
    }
    node_types = [types.get(node.input[0]) for node in nodes]
    if any(element_type not in dtypes for element_type in node_types):
        raise ValueError("Cannot determine a supported floating-point type for every rotary Neg")

    names = {value.name for value in (*model.graph.input, *model.graph.output, *model.graph.value_info)}
    names.update(tensor.name for tensor in model.graph.initializer)
    names.update(name for node in model.graph.node for name in (*node.input, *node.output))
    constants = {}
    for node, element_type in zip(nodes, node_types):
        if element_type not in constants:
            name = "coreml_rotary_negative_one"
            suffix = 0
            while name in names:
                suffix += 1
                name = f"coreml_rotary_negative_one_{suffix}"
            names.add(name)
            model.graph.initializer.append(
                numpy_helper.from_array(np.array(-1, dtype=dtypes[element_type]), name)
            )
            constants[element_type] = name
        node.op_type = "Mul"
        node.input.append(constants[element_type])
    return len(nodes)


def transpose_gemm_weights(model: onnx.ModelProto) -> int:
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    protected = {value.name for value in (*graph.input, *graph.output)}
    all_names = protected | set(initializers)
    uses = {}
    candidates = {}
    has_subgraphs = False

    for node in graph.node:
        all_names.update(node.output)
        for index, name in enumerate(node.input):
            uses.setdefault(name, []).append((node, index))
        has_subgraphs |= any(
            attr.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS)
            for attr in node.attribute
        )
        if node.domain not in ("", "ai.onnx") or node.op_type != "Gemm" or len(node.input) < 2:
            continue
        trans_b = next((attr for attr in node.attribute if attr.name == "transB"), None)
        if trans_b is not None and trans_b.i != 0:
            continue
        weight = initializers.get(node.input[1])
        if weight is None or len(weight.dims) != 2:
            continue
        candidates.setdefault(weight.name, []).append(node)

    count = 0
    for name, nodes in candidates.items():
        weight = initializers[name]
        exclusive = (
            not has_subgraphs
            and name not in protected
            and len(uses[name]) == len(nodes)
            and all(index == 1 and node.op_type == "Gemm" for node, index in uses[name])
        )
        transposed_name = name
        if not exclusive:
            transposed_name = f"{name}_coreml_transposed"
            suffix = 1
            while transposed_name in all_names:
                transposed_name = f"{name}_coreml_transposed_{suffix}"
                suffix += 1
            all_names.add(transposed_name)
        transposed = numpy_helper.from_array(
            np.ascontiguousarray(numpy_helper.to_array(weight).T), transposed_name
        )
        if exclusive:
            weight.CopyFrom(transposed)
        else:
            graph.initializer.append(transposed)
        for node in nodes:
            node.input[1] = transposed_name
            attr = next((attr for attr in node.attribute if attr.name == "transB"), None)
            if attr is None:
                node.attribute.append(helper.make_attribute("transB", 1))
            else:
                attr.i = 1
            count += 1
    return count


def prepare_coreml_model(
    input_path: Path,
    output_path: Path,
    dimension_overrides: dict[str, int] | None = None,
    expected_rotary_negations: int | None = None,
) -> int:
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing input model: {input_path}")
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if dimension_overrides is None:
        dimension_overrides = {"batch": 1}

    with tempfile.TemporaryDirectory(prefix="sam3-coreml-optimize-") as directory:
        optimized_path = Path(directory) / "optimized.onnx"
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        for name, value in dimension_overrides.items():
            options.add_free_dimension_override_by_name(name, value)
        options.optimized_model_filepath = str(optimized_path)
        session = ort.InferenceSession(
            str(input_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        dynamic = [
            (item.name, item.shape)
            for item in session.get_inputs()
            if any(not isinstance(dim, int) for dim in item.shape)
        ]
        if dynamic:
            raise ValueError(f"Inputs retain dynamic dimensions after overrides: {dynamic}")
        del session
        model = onnx.load(str(optimized_path))
        count = transpose_gemm_weights(model)
        if not count:
            raise ValueError("No constant-weight Gemm nodes with transB=0 found")
        rotary_count = rewrite_rotary_negations(model)
        if expected_rotary_negations is not None and rotary_count != expected_rotary_negations:
            raise ValueError(
                f"Expected {expected_rotary_negations} rotary Neg nodes, found {rotary_count}"
            )
        onnx.save_model(model, str(output_path))
        print(f"Rewrote {rotary_count} rotary Neg nodes for CoreML.")
    return count


def prepare_coreml_vision_model(
    input_path: Path, output_path: Path, expected_rotary_negations: int | None = None
) -> int:
    return prepare_coreml_model(
        input_path, output_path, {"batch": 1}, expected_rotary_negations
    )


def parse_override(value: str) -> tuple[str, int]:
    name, _, number = value.partition("=")
    if not name or not number.isdigit() or int(number) < 1:
        raise argparse.ArgumentTypeError(f"Expected NAME=POSITIVE_INT, got: {value}")
    return name, int(number)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input ONNX model")
    parser.add_argument("output", type=Path, help="New output ONNX model")
    parser.add_argument(
        "--dimension-override", type=parse_override, action="append", metavar="NAME=VALUE",
        help="Free dimension override, may be repeated (default: batch=1)",
    )
    args = parser.parse_args()
    overrides = dict(args.dimension_override) if args.dimension_override else None
    count = prepare_coreml_model(args.input, args.output, overrides)
    print(f"Transposed weights for {count} Gemm nodes; saved {args.output}")


if __name__ == "__main__":
    main()
