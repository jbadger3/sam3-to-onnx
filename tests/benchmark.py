"""Benchmark SAM3 ONNX inference across available execution providers."""

import argparse
import csv
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import onnxruntime as ort
from onnxruntime.capi import onnxruntime_pybind11_state as ort_errors
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from exportsam3.onnx_inference import Sam3ONNXInference
from exportsam3.text_tokenizer import SimpleTokenizer


COMPONENTS = ("image_encoder", "text_encoder", "decoder")
VARIANT_SUFFIXES = {"standard": "", "mixed": "_mixed", "fp16": "_fp16"}
CPU = "CPUExecutionProvider"
DEFAULT_LOAD_TIMEOUT_S = 20.0


class LoadTimeoutError(RuntimeError):
    """All model components did not load within the time budget."""
FIELDS = (
    "timestamp_utc", "platform", "machine", "cpu_model", "cpu_cores", "memory_gb",
    "gpu_name", "onnxruntime_version", "variant",
    "requested_provider", "component", "model_path", "session_providers",
    "coreml_model_format", "coreml_compute_units", "fixed_shapes",
    "image_height", "image_width", "samples", "warmup_passes", "measured_passes",
    "mean_load_ms", "mean_cold_ms", "mean_warm_ms", "executed_nodes_by_provider",
    "status", "error",
)


def read_command(arguments):
    try:
        return subprocess.check_output(arguments, text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def hardware_info():
    """Best-effort hardware identification; empty strings where unavailable."""
    system = platform.system()
    cpu = ""
    memory_gb = ""
    if system == "Darwin":
        cpu = read_command(["sysctl", "-n", "machdep.cpu.brand_string"])
        memory = read_command(["sysctl", "-n", "hw.memsize"])
        if memory.isdigit():
            memory_gb = str(round(int(memory) / 2**30))
    elif system == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    memory_gb = str(round(int(line.split()[1]) / 2**20))
                    break
        except (OSError, ValueError, IndexError):
            pass
    cpu = cpu or platform.processor() or platform.machine()
    cores = os.cpu_count()
    gpu = read_command(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    if system == "Darwin" and not gpu and cpu.startswith("Apple"):
        gpu = f"{cpu} (integrated)"
    return {
        "cpu_model": cpu,
        "cpu_cores": str(cores) if cores else "",
        "memory_gb": memory_gb,
        "gpu_name": gpu.replace("\n", "; "),
    }


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard-dir", type=Path, default=ROOT / "outputs/onnx_graph_opt")
    parser.add_argument("--standard-image-encoder", type=Path, help="Override the standard vision encoder path")
    parser.add_argument("--mixed-dir", type=Path, default=ROOT / "outputs/onnx_mixed")
    parser.add_argument("--fp16-dir", type=Path, default=ROOT / "outputs/onnx_graph_opt")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "tests/data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "tests/benchmarks")
    parser.add_argument("--bpe-path", type=Path, default=ROOT / "exportsam3/assets/bpe_simple_vocab_16e6.txt.gz")
    parser.add_argument("--warmups", type=nonnegative_int, default=1, help="Warmup passes over all images")
    parser.add_argument("--repetitions", type=positive_int, default=3, help="Measured passes over all images")
    parser.add_argument(
        "--provider", action="append", help="Limit to an available ONNX Runtime provider; may be repeated"
    )
    parser.add_argument(
        "--coreml-model-format", choices=("NeuralNetwork", "MLProgram"),
        default="NeuralNetwork", help="CoreML model format (default: NeuralNetwork)",
    )
    parser.add_argument(
        "--coreml-compute-units", choices=("ALL", "CPUOnly", "CPUAndGPU", "CPUAndNeuralEngine"),
        default="ALL", help="CoreML compute units (default: ALL)",
    )
    parser.add_argument(
        "--fixed-shapes", action="store_true",
        help="Specialize the exported batch and num_boxes dimensions to 1",
    )
    parser.add_argument(
        "--load-timeout", type=float, default=DEFAULT_LOAD_TIMEOUT_S,
        help="Abort a test and record it as failed when loading all components "
             f"takes longer than this many seconds (default: {DEFAULT_LOAD_TIMEOUT_S:.0f})",
    )
    return parser.parse_args()


def model_paths(directory, variant):
    suffix = VARIANT_SUFFIXES[variant]
    return {name: directory / f"sam3_{name}{suffix}.onnx" for name in COMPONENTS}


def load_samples(data_dir):
    samples = []
    for name in ("cars", "pills", "plants"):
        with (data_dir / "prompts" / f"{name}_prompts.json").open() as file:
            data = json.load(file)
        case = next(case for case in data["tests"] if case["id"] == "text_1")
        text = next(prompt["data"] for prompt in case["prompts"] if prompt["type"] == "text")
        with Image.open(data_dir / "images" / data["image_name"]) as image:
            samples.append((np.array(image.convert("RGB")), text))
    return samples


class BenchmarkInference(Sam3ONNXInference):
    def __init__(self, paths, providers, tokenizer, profile_dir=None,
                 coreml_model_format="NeuralNetwork", fixed_shapes=False,
                 coreml_compute_units="ALL", load_timeout_s=None):
        self.tokenizer = tokenizer
        self.sessions = {}
        self.load_ms = {}
        for component in COMPONENTS:
            options = ort.SessionOptions()
            if fixed_shapes:
                options.add_free_dimension_override_by_name("batch", 1)
                options.add_free_dimension_override_by_name("num_boxes", 1)
            if profile_dir is not None:
                options.enable_profiling = True
                options.profile_file_prefix = str(profile_dir / component)
            start = perf_counter()
            # The text encoder always runs on CPU, which matches CoreML's speed
            # for it without the compile cost, mirroring the inference API.
            component_providers = [CPU] if component == "text_encoder" else list(providers)
            session_providers = [
                (provider, {"ModelFormat": coreml_model_format, "MLComputeUnits": coreml_compute_units})
                if provider == "CoreMLExecutionProvider" else provider
                for provider in component_providers
            ]
            session = ort.InferenceSession(str(paths[component]), sess_options=options, providers=session_providers)
            self.load_ms[component] = (perf_counter() - start) * 1000
            total_load_s = sum(self.load_ms.values()) / 1000
            if load_timeout_s is not None and total_load_s > load_timeout_s:
                raise LoadTimeoutError(
                    f"Loading aborted after {component}: {total_load_s:.1f} s total "
                    f"exceeds the {load_timeout_s:.0f} s budget"
                )
            session.disable_fallback()
            if component_providers[0] not in session.get_providers():
                raise RuntimeError(f"{component}: requested provider {component_providers[0]} was not initialized")
            self.sessions[component] = session

        image_shape = self.sessions["image_encoder"].get_inputs()[0].shape
        if len(image_shape) != 4 or not all(isinstance(size, int) and size > 0 for size in image_shape[2:]):
            raise ValueError(f"Image encoder requires fixed height and width, got {image_shape}")
        self.image_height, self.image_width = image_shape[2:]

    def run(self, image, text):
        times = {}
        start = perf_counter()
        pixels, _ = self.preprocess_image(image)

        component_start = perf_counter()
        vision = self.sessions["image_encoder"].run(None, {"images": pixels})
        times["image_encoder"] = (perf_counter() - component_start) * 1000

        input_ids = self.tokenizer(text)
        attention_mask = np.array(input_ids != 0, dtype=np.int64)
        component_start = perf_counter()
        text_features, text_mask = self.sessions["text_encoder"].run(
            None, {"input_ids": input_ids, "attention_mask": attention_mask}
        )
        times["text_encoder"] = (perf_counter() - component_start) * 1000

        decoder_inputs = dict(zip(("fpn_feat_0", "fpn_feat_1", "fpn_feat_2", "fpn_pos_2"), vision))
        decoder_inputs.update(
            text_features=text_features,
            text_mask=text_mask,
            input_boxes=np.zeros((1, 1, 4), dtype=np.float32),
            input_boxes_labels=np.full((1, 1), -10, dtype=np.int64),
        )
        component_start = perf_counter()
        self.sessions["decoder"].run(None, decoder_inputs)
        times["decoder"] = (perf_counter() - component_start) * 1000
        times["round_trip"] = (perf_counter() - start) * 1000
        return times


def profile_counts(paths, providers, tokenizer, sample, coreml_model_format, fixed_shapes,
                   coreml_compute_units, load_timeout_s=None):
    with tempfile.TemporaryDirectory(prefix="sam3-benchmark-profile-") as directory:
        engine = BenchmarkInference(
            paths, providers, tokenizer, Path(directory), coreml_model_format, fixed_shapes,
            coreml_compute_units, load_timeout_s,
        )
        engine.run(*sample)
        counts = {}
        for component, session in engine.sessions.items():
            profile_path = Path(session.end_profiling())
            with profile_path.open() as file:
                events = json.load(file)
            nodes = {
                (event["name"], event["args"]["provider"])
                for event in events
                if event.get("cat") == "Node" and event.get("args", {}).get("provider")
            }
            if not nodes:
                raise RuntimeError(f"No provider-assigned nodes found in {component} profile")
            counts[component] = dict(sorted(Counter(provider for _, provider in nodes).items()))
        return counts


def benchmark(paths, providers, tokenizer, samples, warmups, repetitions,
              coreml_model_format="NeuralNetwork", fixed_shapes=False, coreml_compute_units="ALL",
              load_timeout_s=None):
    cold = {name: [] for name in (*COMPONENTS, "round_trip")}
    loads = {name: [] for name in COMPONENTS}
    reported = {}
    for index, sample in enumerate(samples):
        if index:
            del engine
        engine = BenchmarkInference(
            paths, providers, tokenizer, coreml_model_format=coreml_model_format,
            fixed_shapes=fixed_shapes, coreml_compute_units=coreml_compute_units,
            load_timeout_s=load_timeout_s,
        )
        for component in COMPONENTS:
            loads[component].append(engine.load_ms[component])
            actual = engine.sessions[component].get_providers()
            if component in reported and reported[component] != actual:
                raise RuntimeError(f"{component}: session providers changed between cold runs")
            reported[component] = actual
        for name, value in engine.run(*sample).items():
            cold[name].append(value)

    for _ in range(warmups):
        for sample in samples:
            engine.run(*sample)
    warm = {name: [] for name in cold}
    for _ in range(repetitions):
        for sample in samples:
            for name, value in engine.run(*sample).items():
                warm[name].append(value)

    height, width = engine.image_height, engine.image_width
    del engine
    counts = profile_counts(
        paths, providers, tokenizer, samples[0], coreml_model_format, fixed_shapes,
        coreml_compute_units, load_timeout_s,
    )
    return loads, cold, warm, reported, counts, height, width


def sanitize_name(value):
    return re.sub(r"[^A-Za-z0-9]+", "-", value).strip("-")


def output_filename(hardware, timestamp):
    # Darwin already implies Apple, so drop the redundant brand prefix.
    cpu = re.sub(r"^Apple\s+", "", hardware["cpu_model"])
    parts = [platform.system(), cpu]
    gpu = hardware["gpu_name"]
    if gpu and not gpu.startswith(hardware["cpu_model"]):
        parts.append(gpu)
    names = "_".join(name for name in (sanitize_name(part) for part in parts) if name)
    return f"sam3_benchmark_{names}_{timestamp:%Y%m%dT%H%M%S_%fZ}.csv"


def main():
    args = parse_args()
    available = ort.get_available_providers()
    providers = args.provider or [provider for provider in available if provider != "AzureExecutionProvider"]
    if not providers:
        raise RuntimeError("No execution providers available")
    for provider in providers:
        if provider not in available:
            raise ValueError(f"Provider {provider} is unavailable; available providers: {available}")
    samples = load_samples(args.data_dir)
    tokenizer = SimpleTokenizer(bpe_path=str(args.bpe_path), context_length=32)
    hardware = hardware_info()
    timestamp = datetime.now(timezone.utc)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / output_filename(hardware, timestamp)
    errors = 0
    completed = 0
    with output.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for variant, directory in (
            ("standard", args.standard_dir), ("mixed", args.mixed_dir), ("fp16", args.fp16_dir),
        ):
            paths = model_paths(directory, variant)
            if variant == "standard" and args.standard_image_encoder is not None:
                paths["image_encoder"] = args.standard_image_encoder
            missing = [str(path) for path in paths.values() if not path.is_file()]
            if missing:
                print(f"Skipping {variant}: missing models: {', '.join(missing)}", file=sys.stderr)
                continue
            for provider in providers:
                ordered = [provider] if provider == CPU else [provider, CPU]
                common = {
                    "timestamp_utc": timestamp.isoformat(), "platform": platform.system(),
                    "machine": platform.machine(), **hardware,
                    "onnxruntime_version": ort.__version__,
                    "variant": variant, "requested_provider": provider,
                    "coreml_model_format": args.coreml_model_format if provider == "CoreMLExecutionProvider" else "",
                    "coreml_compute_units": args.coreml_compute_units if provider == "CoreMLExecutionProvider" else "",
                    "fixed_shapes": args.fixed_shapes,
                    "samples": len(samples), "warmup_passes": args.warmups,
                    "measured_passes": args.repetitions,
                }
                print(f"Benchmarking {variant} with {provider}...", flush=True)
                try:
                    if provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
                        ort.preload_dlls()
                    loads, cold, warm, reported, counts, height, width = benchmark(
                        paths, ordered, tokenizer, samples, args.warmups, args.repetitions,
                        args.coreml_model_format, args.fixed_shapes, args.coreml_compute_units,
                        args.load_timeout,
                    )
                except (RuntimeError, ValueError, OSError, ort_errors.Fail,
                        ort_errors.InvalidArgument, ort_errors.RuntimeException,
                        ort_errors.NoSuchFile, ort_errors.InvalidGraph,
                        ort_errors.InvalidProtobuf, ort_errors.NotFound,
                        ort_errors.EPFail, ort_errors.NotImplemented) as error:
                    errors += 1
                    status = "failed" if isinstance(error, LoadTimeoutError) else "error"
                    print(f"Failed {variant} / {provider}: {error}", file=sys.stderr)
                    writer.writerow({**common, "status": status, "error": str(error)})
                    file.flush()
                    continue
                for component in (*COMPONENTS, "round_trip"):
                    writer.writerow({
                        **common, "component": component,
                        "model_path": str(paths[component]) if component in paths else "",
                        "session_providers": json.dumps(reported[component]) if component in reported else "",
                        "image_height": height, "image_width": width,
                        "mean_load_ms": (
                            f"{mean(loads[component]):.3f}" if component in loads
                            else f"{sum(mean(values) for values in loads.values()):.3f}"
                        ),
                        "mean_cold_ms": f"{mean(cold[component]):.3f}",
                        "mean_warm_ms": f"{mean(warm[component]):.3f}",
                        "executed_nodes_by_provider": json.dumps(counts[component]) if component in counts else "",
                        "status": "ok",
                    })
                file.flush()
                completed += 1
    print(f"Benchmark results: {output}")
    if not completed or errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
