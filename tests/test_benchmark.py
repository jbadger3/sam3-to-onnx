import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

import benchmark


def save_model(path, inputs, outputs, nodes):
    graph = helper.make_graph(nodes, path.stem, inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    onnx.save(model, path)


def tensor(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


@pytest.fixture
def benchmark_data(tmp_path):
    model_dir = tmp_path / "onnx_graph_opt_fp32"
    model_dir.mkdir()
    image = tensor("images", TensorProto.FLOAT, [1, 3, 4, 4])
    feature_names = ("fpn_feat_0", "fpn_feat_1", "fpn_feat_2", "fpn_pos_2")
    features = [tensor(name, TensorProto.FLOAT, [1, 3, 4, 4]) for name in feature_names]
    save_model(
        model_dir / "sam3_image_encoder_fp32.onnx", [image], features,
        [helper.make_node("Identity", ["images"], [name]) for name in feature_names],
    )
    ids = tensor("input_ids", TensorProto.INT64, [1, 32])
    mask = tensor("attention_mask", TensorProto.INT64, [1, 32])
    text_features = tensor("text_features", TensorProto.FLOAT, [1, 32])
    text_mask = tensor("text_mask", TensorProto.BOOL, [1, 32])
    save_model(
        model_dir / "sam3_text_encoder_fp32.onnx", [ids, mask], [text_features, text_mask],
        [helper.make_node("Cast", ["input_ids"], ["text_features"], to=TensorProto.FLOAT),
         helper.make_node("Cast", ["attention_mask"], ["text_mask"], to=TensorProto.BOOL)],
    )
    boxes = tensor("input_boxes", TensorProto.FLOAT, [1, 1, 4])
    labels = tensor("input_boxes_labels", TensorProto.INT64, [1, 1])
    save_model(
        model_dir / "sam3_decoder_fp32.onnx", [*features, text_features, text_mask, boxes, labels],
        [tensor("pred_masks", TensorProto.FLOAT, [1, 3, 4, 4])],
        [helper.make_node("Identity", ["fpn_feat_0"], ["pred_masks"])],
    )

    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    (data / "prompts").mkdir()
    for name in ("cars", "pills", "plants"):
        Image.fromarray(np.full((6, 8, 3), 127, dtype=np.uint8)).save(data / "images" / f"{name}.jpg")
        (data / "prompts" / f"{name}_prompts.json").write_text(json.dumps({
            "image_name": f"{name}.jpg",
            "tests": [
                {"id": "box_1", "prompts": [{"type": "box", "data": [0, 0, 1, 1]}]},
                {"id": "text_1", "prompts": [{"type": "text", "data": name}]},
            ],
        }))
    return model_dir, data


def run_benchmark(model_dir, data, output, *arguments, fp16_dir=None):
    return subprocess.run(
        [sys.executable, str(Path(benchmark.__file__)), "--fp32-dir", str(model_dir),
         "--fp16-dir", str(fp16_dir or model_dir.parent / "missing"), "--data-dir", str(data),
         "--output-dir", str(output), "--device", "cpu", *arguments],
        text=True, capture_output=True,
    )


def test_cpu_benchmark_creates_csv_and_skips_missing_variant(tmp_path, benchmark_data):
    model_dir, data = benchmark_data
    output = tmp_path / "output"
    result = run_benchmark(model_dir, data, output, "--warmups", "1", "--repetitions", "2")
    assert result.returncode == 0, result.stderr
    assert "Skipping fp16" in result.stderr
    files = list(output.glob("sam3_benchmark_*.csv"))
    assert len(files) == 1
    with files[0].open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["component"] for row in rows] == [*benchmark.COMPONENTS, "round_trip"]
    for row in rows:
        assert row["status"] == "ok"
        assert row["device"] == "cpu"
        assert row["model_variant"] == "onnx_graph_opt_fp32"
        assert row["cpu_model"]
        assert (row["samples"], row["warmup_passes"], row["measured_passes"]) == ("3", "1", "2")
        assert float(row["mean_load_ms"]) >= 0
        assert float(row["mean_cold_ms"]) >= 0
        assert float(row["mean_warm_ms"]) >= 0
        if row["component"] != "round_trip":
            assert "CPUExecutionProvider" in json.loads(row["session_providers"])
            assert json.loads(row["executed_nodes_by_provider"])["CPUExecutionProvider"] > 0
        else:
            assert not row["executed_nodes_by_provider"]


def test_disable_mem_reuse_is_recorded_in_csv(tmp_path, benchmark_data):
    model_dir, data = benchmark_data
    output = tmp_path / "output"
    result = run_benchmark(
        model_dir, data, output, "--disable-mem-reuse", "--warmups", "0", "--repetitions", "1"
    )
    assert result.returncode == 0, result.stderr
    with next(output.glob("*.csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows
    assert {row["enable_mem_reuse"] for row in rows} == {"False"}


def test_both_model_variants_are_benchmarked(tmp_path, benchmark_data):
    model_dir, data = benchmark_data
    fp16 = tmp_path / "onnx_graph_opt_fp16"
    fp16.mkdir()
    for component in benchmark.COMPONENTS:
        shutil.copyfile(
            model_dir / f"sam3_{component}_fp32.onnx",
            fp16 / f"sam3_{component}_fp16.onnx",
        )
    output = tmp_path / "output"
    result = run_benchmark(model_dir, data, output, "--warmups", "0", "--repetitions", "1",
                           fp16_dir=fp16)
    assert result.returncode == 0, result.stderr
    with next(output.glob("*.csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    assert {row["model_variant"] for row in rows} == {"onnx_graph_opt_fp32", "onnx_graph_opt_fp16"}


def test_image_encoder_override_replaces_missing_model(tmp_path, benchmark_data):
    models, data = benchmark_data
    alternative = tmp_path / "vision.onnx"
    (models / "sam3_image_encoder_fp32.onnx").rename(alternative)
    output = tmp_path / "output"
    result = run_benchmark(models, data, output, "--fp32-image-encoder", str(alternative),
                           "--warmups", "0", "--repetitions", "1")
    assert result.returncode == 0, result.stderr
    with next(output.glob("*.csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert all(row["status"] == "ok" for row in rows)


def test_missing_models_is_not_reported_as_success(tmp_path, benchmark_data):
    _, data = benchmark_data
    result = run_benchmark(tmp_path / "missing", data, tmp_path / "output")
    assert result.returncode != 0
    assert "Skipping fp32" in result.stderr
    assert "Skipping fp16" in result.stderr


def test_model_load_failure_is_recorded(tmp_path, benchmark_data):
    model_dir, data = benchmark_data
    (model_dir / "sam3_decoder_fp32.onnx").write_bytes(b"not an onnx model")
    output = tmp_path / "output"
    result = run_benchmark(model_dir, data, output)
    assert result.returncode != 0
    assert "Failed onnx_graph_opt_fp32 / cpu" in result.stderr
    with next(output.glob("*.csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["error"]


def test_load_timeout_records_failed_row(tmp_path, benchmark_data):
    model_dir, data = benchmark_data
    output = tmp_path / "output"
    result = run_benchmark(model_dir, data, output, "--load-timeout", "0")
    assert result.returncode != 0
    assert "exceeds the 0 s budget" in result.stderr
    with next(output.glob("*.csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert "budget" in rows[0]["error"]
    assert not rows[0]["mean_warm_ms"]


def test_requested_unavailable_device_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--device", "cuda"])
    with pytest.raises(ValueError, match="requires CUDAExecutionProvider"):
        benchmark.main()


def test_cold_and_warm_runs_use_expected_sessions(monkeypatch):
    instances = []

    class Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    class Engine:
        def __init__(self, paths, device, bpe_path, component_devices=None, **kwargs):
            self.sessions = {name: Session() for name in benchmark.COMPONENTS}
            self.load_ms = dict.fromkeys(benchmark.COMPONENTS, 1.0)
            self.calls = []
            instances.append(self)

        def run(self, image, text):
            self.calls.append(text)
            return dict.fromkeys((*benchmark.COMPONENTS, "round_trip"), 1.0)

    monkeypatch.setattr(benchmark, "BenchmarkInference", Engine)
    monkeypatch.setattr(benchmark, "profile_counts", lambda *args, **kwargs: {})
    samples = [(None, str(i)) for i in range(3)]
    _, cold, warm, _, _ = benchmark.benchmark({}, "cpu", "bpe", samples, 1, 2)
    assert [len(instance.calls) for instance in instances] == [1, 1, 10]
    assert all(len(values) == 3 for values in cold.values())
    assert all(len(values) == 6 for values in warm.values())


def test_hardware_info_reports_local_machine():
    info = benchmark.hardware_info()
    assert set(info) == {"cpu_model", "cpu_cores", "memory_gb", "gpu_name"}
    assert info["cpu_model"]
    assert int(info["cpu_cores"]) >= 1
    if sys.platform == "darwin":
        assert info["cpu_model"].startswith("Apple")
        assert int(info["memory_gb"]) >= 1


def test_output_filename_includes_cpu_and_optional_gpu():
    timestamp = benchmark.datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=benchmark.timezone.utc)
    cuda = {"cpu_model": "AMD Ryzen Threadripper 2950X", "gpu_name": "NVIDIA GeForce RTX 3090"}
    apple = {"cpu_model": "Apple M2 Pro", "gpu_name": "Apple M2 Pro (integrated)"}
    system = benchmark.platform.system()
    assert benchmark.output_filename(cuda, timestamp) == (
        f"sam3_benchmark_{system}_AMD-Ryzen-Threadripper-2950X_NVIDIA-GeForce-RTX-3090_"
        "20260102T030405_678901Z.csv"
    )
    assert benchmark.output_filename(apple, timestamp) == (
        f"sam3_benchmark_{system}_M2-Pro_20260102T030405_678901Z.csv"
    )


def test_sweep_configurations_flip_text_and_decoder():
    assert benchmark.sweep_configurations("coreml", sweep=False) == [("default", {})]
    assert benchmark.sweep_configurations("cpu", sweep=True) == [("default", {})]
    assert benchmark.sweep_configurations("coreml", sweep=True) == [
        ("default", {}),
        ("text_encoder=coreml", {"text_encoder": "coreml"}),
        ("decoder=cpu", {"decoder": "cpu"}),
    ]
    assert benchmark.sweep_configurations("cuda", sweep=True) == [
        ("default", {}),
        ("text_encoder=cpu", {"text_encoder": "cpu"}),
        ("decoder=cpu", {"decoder": "cpu"}),
    ]
