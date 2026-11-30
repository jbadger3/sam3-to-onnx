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
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    image = tensor("images", TensorProto.FLOAT, ["batch", 3, 4, 4])
    feature_names = ("fpn_feat_0", "fpn_feat_1", "fpn_feat_2", "fpn_pos_2")
    features = [tensor(name, TensorProto.FLOAT, ["batch", 3, 4, 4]) for name in feature_names]
    save_model(
        model_dir / "sam3_image_encoder.onnx", [image], features,
        [helper.make_node("Identity", ["images"], [name]) for name in feature_names],
    )
    ids = tensor("input_ids", TensorProto.INT64, ["batch", 32])
    mask = tensor("attention_mask", TensorProto.INT64, ["batch", 32])
    text_features = tensor("text_features", TensorProto.FLOAT, ["batch", 32])
    text_mask = tensor("text_mask", TensorProto.BOOL, ["batch", 32])
    save_model(
        model_dir / "sam3_text_encoder.onnx", [ids, mask], [text_features, text_mask],
        [helper.make_node("Cast", ["input_ids"], ["text_features"], to=TensorProto.FLOAT),
         helper.make_node("Cast", ["attention_mask"], ["text_mask"], to=TensorProto.BOOL)],
    )
    boxes = tensor("input_boxes", TensorProto.FLOAT, ["batch", "num_boxes", 4])
    labels = tensor("input_boxes_labels", TensorProto.INT64, ["batch", "num_boxes"])
    save_model(
        model_dir / "sam3_decoder.onnx", [*features, text_features, text_mask, boxes, labels],
        [tensor("pred_masks", TensorProto.FLOAT, ["batch", 3, 4, 4])],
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


def test_cpu_benchmark_creates_csv_and_skips_missing_variant(tmp_path, benchmark_data):
    model_dir, data = benchmark_data
    output = tmp_path / "output"
    command = [
        sys.executable, str(Path(benchmark.__file__)), "--standard-dir", str(model_dir),
        "--mixed-dir", str(tmp_path / "missing"), "--data-dir", str(data),
        "--output-dir", str(output), "--provider", "CPUExecutionProvider",
        "--warmups", "1", "--repetitions", "2",
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=True)
    assert "Skipping mixed" in result.stderr
    files = list(output.glob("sam3_benchmark_*.csv"))
    assert len(files) == 1
    with files[0].open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["component"] for row in rows] == [*benchmark.COMPONENTS, "round_trip"]
    for row in rows:
        assert row["status"] == "ok"
        assert row["requested_provider"] == "CPUExecutionProvider"
        assert (row["samples"], row["warmup_passes"], row["measured_passes"]) == ("3", "1", "2")
        assert (row["image_height"], row["image_width"]) == ("4", "4")
        assert float(row["mean_cold_ms"]) >= 0
        assert float(row["mean_warm_ms"]) >= 0
        if row["component"] != "round_trip":
            assert float(row["mean_load_ms"]) >= 0
            assert "CPUExecutionProvider" in json.loads(row["session_providers"])
            assert json.loads(row["executed_nodes_by_provider"])["CPUExecutionProvider"] > 0
        else:
            assert float(row["mean_load_ms"]) >= 0
            assert not row["executed_nodes_by_provider"]


def test_both_model_variants_are_benchmarked(tmp_path, benchmark_data):
    model_dir, data = benchmark_data
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    for component in benchmark.COMPONENTS:
        shutil.copyfile(
            model_dir / f"sam3_{component}.onnx",
            mixed / f"sam3_{component}_mixed.onnx",
        )
    output = tmp_path / "output"
    subprocess.run(
        [sys.executable, str(Path(benchmark.__file__)), "--standard-dir", str(model_dir),
         "--mixed-dir", str(mixed), "--data-dir", str(data), "--output-dir", str(output),
         "--provider", "CPUExecutionProvider", "--warmups", "0", "--repetitions", "1"],
        text=True, capture_output=True, check=True,
    )
    with next(output.glob("*.csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    assert {row["variant"] for row in rows} == {"standard", "mixed"}


def test_benchmark_image_override_and_fixed_shapes(tmp_path, benchmark_data):
    models, data = benchmark_data
    alternative = tmp_path / "vision.onnx"
    shutil.copyfile(models / "sam3_image_encoder.onnx", alternative)
    output = tmp_path / "output"
    subprocess.run(
        [sys.executable, str(Path(benchmark.__file__)), "--standard-dir", str(models),
         "--standard-image-encoder", str(alternative), "--mixed-dir", str(tmp_path / "missing"),
         "--data-dir", str(data), "--output-dir", str(output), "--provider", benchmark.CPU,
         "--fixed-shapes", "--warmups", "0", "--repetitions", "1"],
        text=True, capture_output=True, check=True,
    )
    with next(output.glob("*.csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["model_path"] == str(alternative)
    assert all(row["fixed_shapes"] == "True" for row in rows)


def test_missing_models_is_not_reported_as_success(tmp_path, benchmark_data):
    _, data = benchmark_data
    result = subprocess.run(
        [sys.executable, str(Path(benchmark.__file__)), "--standard-dir", str(tmp_path / "missing"),
         "--mixed-dir", str(tmp_path / "missing"), "--data-dir", str(data),
         "--output-dir", str(tmp_path / "output"), "--provider", "CPUExecutionProvider"],
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Skipping standard" in result.stderr
    assert "Skipping mixed" in result.stderr


def test_model_load_failure_is_recorded(tmp_path, benchmark_data):
    model_dir, data = benchmark_data
    (model_dir / "sam3_decoder.onnx").write_bytes(b"not an onnx model")
    output = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, str(Path(benchmark.__file__)), "--standard-dir", str(model_dir),
         "--mixed-dir", str(tmp_path / "missing"), "--data-dir", str(data),
         "--output-dir", str(output), "--provider", "CPUExecutionProvider"],
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "Failed standard / CPUExecutionProvider" in result.stderr
    with next(output.glob("*.csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["error"]


def test_requested_unavailable_provider_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(sys, "argv", ["benchmark.py", "--provider", "CoreMLExecutionProvider"])
    with pytest.raises(ValueError, match="unavailable"):
        benchmark.main()


def test_cold_and_warm_runs_use_expected_sessions(monkeypatch):
    instances = []

    class Session:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    class Engine:
        def __init__(self, paths, providers, tokenizer, **kwargs):
            self.sessions = {name: Session() for name in benchmark.COMPONENTS}
            self.load_ms = dict.fromkeys(benchmark.COMPONENTS, 1.0)
            self.image_height = self.image_width = 4
            self.calls = []
            instances.append(self)

        def run(self, image, text):
            self.calls.append(text)
            return dict.fromkeys((*benchmark.COMPONENTS, "round_trip"), 1.0)

    monkeypatch.setattr(benchmark, "BenchmarkInference", Engine)
    monkeypatch.setattr(benchmark, "profile_counts", lambda *args: {})
    samples = [(None, str(i)) for i in range(3)]
    _, cold, warm, _, _, _, _ = benchmark.benchmark({}, ["CPUExecutionProvider"], None, samples, 1, 2)
    assert [len(instance.calls) for instance in instances] == [1, 1, 10]
    assert all(len(values) == 3 for values in cold.values())
    assert all(len(values) == 6 for values in warm.values())


def test_fixed_shapes_specializes_session_inputs(benchmark_data):
    models, _ = benchmark_data
    paths = benchmark.model_paths(models, "standard")
    dynamic = benchmark.BenchmarkInference(paths, [benchmark.CPU], None)
    fixed = benchmark.BenchmarkInference(paths, [benchmark.CPU], None, fixed_shapes=True)
    assert dynamic.sessions["image_encoder"].get_inputs()[0].shape[0] == "batch"
    assert fixed.sessions["image_encoder"].get_inputs()[0].shape[0] == 1
    dynamic_boxes = dynamic.sessions["decoder"].get_inputs()[-2]
    fixed_boxes = fixed.sessions["decoder"].get_inputs()[-2]
    assert dynamic_boxes.shape == ["batch", "num_boxes", 4]
    assert fixed_boxes.shape == [1, 1, 4]


def test_text_encoder_always_runs_on_cpu(monkeypatch, benchmark_data):
    models, _ = benchmark_data
    received = {}

    class FakeInput:
        shape = [1, 3, 4, 4]

    class Session:
        def __init__(self, path, sess_options=None, providers=None):
            received[Path(path).stem] = providers
            self.providers = providers

        def get_providers(self):
            return [item[0] if isinstance(item, tuple) else item for item in self.providers]

        def get_inputs(self):
            return [FakeInput()]

        def disable_fallback(self):
            pass

    monkeypatch.setattr(benchmark.ort, "InferenceSession", Session)
    benchmark.BenchmarkInference(
        benchmark.model_paths(models, "standard"),
        ["CoreMLExecutionProvider", benchmark.CPU], None,
        coreml_model_format="MLProgram", coreml_compute_units="CPUAndGPU",
    )
    coreml = ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"})
    assert received["sam3_image_encoder"] == [coreml, benchmark.CPU]
    assert received["sam3_text_encoder"] == [benchmark.CPU]
    assert received["sam3_decoder"] == [coreml, benchmark.CPU]


def test_coreml_model_format_is_passed_to_sessions(monkeypatch, benchmark_data):
    models, _ = benchmark_data
    actual_constructor = benchmark.ort.InferenceSession
    received = []

    def create_session(path, sess_options, providers):
        received.append(providers)
        return actual_constructor(path, sess_options=sess_options, providers=[benchmark.CPU])

    monkeypatch.setattr(benchmark.ort, "InferenceSession", create_session)
    with pytest.raises(RuntimeError, match="requested provider"):
        benchmark.BenchmarkInference(
            benchmark.model_paths(models, "standard"),
            ["CoreMLExecutionProvider", benchmark.CPU], None,
            coreml_model_format="MLProgram", coreml_compute_units="CPUAndGPU",
        )
    assert received == [[
        ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}),
        benchmark.CPU,
    ]]


def test_hardware_info_reports_local_machine():
    info = benchmark.hardware_info()
    assert set(info) == {"cpu_model", "cpu_cores", "memory_gb", "gpu_name"}
    assert info["cpu_model"]
    assert int(info["cpu_cores"]) >= 1
    if sys.platform == "darwin":
        assert info["cpu_model"].startswith("Apple")
        assert int(info["memory_gb"]) >= 1


def test_load_timeout_records_failed_row(tmp_path, benchmark_data):
    model_dir, data = benchmark_data
    output = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, str(Path(benchmark.__file__)), "--standard-dir", str(model_dir),
         "--mixed-dir", str(tmp_path / "missing"), "--data-dir", str(data),
         "--output-dir", str(output), "--provider", "CPUExecutionProvider",
         "--load-timeout", "0"],
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "exceeds the 0 s budget" in result.stderr
    with next(output.glob("*.csv")).open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 1
    assert rows[0]["status"] == "failed"
    assert "budget" in rows[0]["error"]
    assert not rows[0]["mean_warm_ms"]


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
        f"sam3_benchmark_{system}_Apple-M2-Pro_20260102T030405_678901Z.csv"
    )
