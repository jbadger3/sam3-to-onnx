"""Computation graph transforms applied to the SAM3 ONNX exports.

Each transform here changes the exported computation graph for speed or
compatibility while preserving outputs. They were introduced to make the
CoreML execution provider usable (the original export never finished
compiling and ran mostly on the CPU), but benchmarks show the transformed
graphs also run dramatically faster on NVIDIA GPUs, so they are applied to
every export by default. Only standard ONNX operators are used.

Transform summary:

- ``WindowLayer5D`` (export-time, PyTorch): keeps windowed attention tensors
  at rank 5 instead of rank 6.
- ``prepare_optimized_model`` (post-export, ONNX): specializes free
  dimensions, fuses constant MatMul+Add pairs into transposed Gemm nodes,
  and rewrites rotary attention Neg nodes as Mul by -1.
- ``detach_initializer_outputs`` (post-export, ONNX): gives constant graph
  outputs a producing node so float16 conversion works.
- ``convert_model_to_float16`` (post-export, ONNX): fusion-free float16
  conversion that keeps the graph in a single partition.
"""

import argparse
import re
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnx import AttributeProto, TensorProto, helper, numpy_helper
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel


def partition_windows_5d(hidden_states: torch.Tensor, window_size: int):
    """Partition (batch, height, width, channels) into attention windows.

    Equivalent to transformers' ``window_partition``, which reshapes through a
    rank-6 tensor (batch, h_windows, window, w_windows, window, channels).
    CoreML rejects the rank-6 intermediate ("Invalid tensor rank"), splitting
    the image encoder into hundreds of partitions with CPU fallback. Folding
    the batch and height-window dimensions together keeps every intermediate
    at rank 5, which CoreML accepts. Verified bit-identical to the rank-6
    layout for all window configurations.
    """
    batch, height, width, channels = hidden_states.shape
    pad_height = (window_size - height % window_size) % window_size
    pad_width = (window_size - width % window_size) % window_size
    if pad_height or pad_width:
        hidden_states = nn.functional.pad(hidden_states, (0, 0, 0, pad_width, 0, pad_height))
    padded_height, padded_width = height + pad_height, width + pad_width
    hidden_states = hidden_states.reshape(
        batch * (padded_height // window_size),
        window_size,
        padded_width // window_size,
        window_size,
        channels,
    )
    windows = hidden_states.permute(0, 2, 1, 3, 4).reshape(
        -1, window_size, window_size, channels
    )
    return windows, (padded_height, padded_width)


def unpartition_windows_5d(windows: torch.Tensor, window_size: int, padded_shape, image_shape):
    """Inverse of :func:`partition_windows_5d`, also rank-5 throughout."""
    padded_height, padded_width = padded_shape
    height, width = image_shape
    channels = windows.shape[-1]
    windows = windows.reshape(
        -1, padded_width // window_size, window_size, window_size, channels
    )
    hidden_states = windows.permute(0, 2, 1, 3, 4).reshape(
        -1, padded_height, padded_width, channels
    )
    return hidden_states[:, :height, :width, :].contiguous()


class WindowLayer5D(nn.Module):
    """Vision transformer layer that windows attention with rank-5 tensors.

    Wraps a transformers ``Sam3ViTLayer`` whose ``window_size`` is non-zero
    and reimplements its forward pass using the rank-5 window partitioning
    above. Without this, the ONNX export contains rank-6 Reshape/Transpose
    chains that CoreML cannot compile. The wrapped layer's weights and the
    attention computation itself are unchanged.
    """

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer

    def forward(self, hidden_states: torch.Tensor):
        layer = self.layer
        residual = hidden_states
        hidden_states = layer.layer_norm1(hidden_states)
        height, width = hidden_states.shape[1:3]
        hidden_states, padded_shape = partition_windows_5d(hidden_states, layer.window_size)
        if hasattr(layer, "position_ids"):
            positions = layer.rotary_emb(hidden_states, layer.position_ids)
        else:
            positions = layer.rotary_emb()
        hidden_states, _ = layer.attention(hidden_states, positions)
        hidden_states = unpartition_windows_5d(
            hidden_states, layer.window_size, padded_shape, (height, width)
        )
        hidden_states = residual + hidden_states
        return hidden_states + layer.dropout(layer.mlp(layer.layer_norm2(hidden_states)))


def rewrite_rotary_negations(model: onnx.ModelProto) -> int:
    """Rewrite rotary attention ``Neg`` nodes as ``Mul`` by -1.

    The HF rotary embedding computes the paired rotation ``(-b, a)``, which
    exports two ``Neg`` nodes per transformer layer (64 in the full image
    encoder). CoreML MLProgram does not support ``Neg``, so each one fell
    back to the CPU and split the encoder into 33 partitions; warm inference
    took ~7 s. Multiplying by a float -1 constant is mathematically identical
    (verified bit-identical outputs), is supported by CoreML, and left the
    whole encoder in a single partition at ~1.5 s warm.

    Only nodes matching the rotary attention name pattern are rewritten; the
    constant matches each input's floating-point type.
    """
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
            name = "rotary_negative_one"
            suffix = 0
            while name in names:
                suffix += 1
                name = f"rotary_negative_one_{suffix}"
            names.add(name)
            model.graph.initializer.append(
                numpy_helper.from_array(np.array(-1, dtype=dtypes[element_type]), name)
            )
            constants[element_type] = name
        node.op_type = "Mul"
        node.input.append(constants[element_type])
    return len(nodes)


def transpose_gemm_weights(model: onnx.ModelProto) -> int:
    """Transpose constant Gemm weights so the nodes use ``transB=1``.

    ONNX Runtime's basic optimization fuses each constant-weight MatMul+Add
    pair (one per linear layer; 192 in the image encoder) into a Gemm with
    ``transB=0``. CoreML takes minutes to compile weights in that layout but
    seconds when they are pre-transposed with ``transB=1`` — initialization
    dropped from stuck-after-minutes to ~8 s. Weights shared with non-Gemm
    consumers are copied rather than transposed in place, so those consumers
    are unaffected. Output values are unchanged (verified bit-identical).
    """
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


def detach_initializer_outputs(model: onnx.ModelProto) -> int:
    """Give graph outputs that are bare initializers a producing Identity node.

    Fixing the batch dimension lets constant folding reduce the image
    encoder's ``fpn_pos_2`` position encoding to a plain initializer that is
    also a graph output. ``convert_float_to_float16`` with ``keep_io_types``
    then creates a self-referencing Cast for it, producing a graph that is
    not a DAG ("Duplicate definition" / topological sort failures). Routing
    such outputs through an Identity node gives the converter a real producer
    to cast after. Output values are unchanged.
    """
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    names = set(initializers)
    names.update(name for node in model.graph.node for name in (*node.input, *node.output))
    count = 0
    for output in model.graph.output:
        tensor = initializers.get(output.name)
        if tensor is None:
            continue
        renamed = f"{output.name}_constant"
        suffix = 1
        while renamed in names:
            renamed = f"{output.name}_constant_{suffix}"
            suffix += 1
        names.add(renamed)
        for node in model.graph.node:
            for index, name in enumerate(node.input):
                if name == output.name:
                    node.input[index] = renamed
        tensor.name = renamed
        model.graph.node.append(
            helper.make_node("Identity", [renamed], [output.name], name=f"{renamed}_identity")
        )
        count += 1
    return count


def convert_model_to_float16(
    model_path: Path,
    save_path: Path,
    use_external_data: bool = False,
) -> None:
    """Convert a model to float16 without fusion so the graph stays in one piece.

    Fused mixed-precision recipes insert contrib ops and leave float32 islands,
    which fragments CoreML execution into dozens of partitions and is slower
    than fp32 there. This conversion keeps the topology intact: float16
    everywhere, with casts only at the float32 graph inputs and outputs. On an
    M2 Pro it took the image encoder from 1.55 s to 1.26 s warm and halved
    every model size; detections match fp32 (mask IoU mean >= 0.99).
    """
    print(f"Converting {model_path} to float16")
    model = onnx.load(str(model_path))
    detached = detach_initializer_outputs(model)
    if detached:
        print(f"Detached {detached} initializer-backed graph outputs")
    model = convert_float_to_float16(model, keep_io_types=True, op_block_list=[])
    OnnxModel.graph_topological_sort(model.graph)
    if use_external_data:
        save_path.with_name(f"{save_path.name}.data").unlink(missing_ok=True)
    onnx.save_model(
        model,
        str(save_path),
        save_as_external_data=use_external_data,
        all_tensors_to_one_file=use_external_data,
        location=f"{save_path.name}.data" if use_external_data else None,
        size_threshold=1024,
        convert_attribute=False,
    )
    print(f"Saved float16 model to: {save_path}")


def prepare_optimized_model(
    input_path: Path,
    output_path: Path,
    dimension_overrides: dict[str, int] | None = None,
    expected_rotary_negations: int | None = None,
) -> int:
    """Apply the post-export graph transforms to one ONNX model.

    Specializes the given free dimensions (default ``batch=1``; CoreML cannot
    compile dynamic shapes, and fixed shapes let ONNX Runtime's basic
    optimization fold MatMul+Add pairs into Gemm nodes), then transposes the
    Gemm weights and rewrites the rotary negations. Returns the number of
    Gemm nodes converted; ``expected_rotary_negations`` guards against the
    rotary pattern silently changing between transformers versions.
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing input model: {input_path}")
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if dimension_overrides is None:
        dimension_overrides = {"batch": 1}

    with tempfile.TemporaryDirectory(prefix="sam3-graph-transforms-") as directory:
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
        print(f"Rewrote {rotary_count} rotary Neg nodes.")
    return count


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
    count = prepare_optimized_model(args.input, args.output, overrides)
    print(f"Transposed weights for {count} Gemm nodes; saved {args.output}")


if __name__ == "__main__":
    main()
