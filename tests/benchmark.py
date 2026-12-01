"""Benchmark SAM3 ONNX inference using the shared inference engine.

The benchmark tests the fp32 and fp16 exports when each complete set is
present (--fp32-dir and --fp16-dir change the locations). It builds its
sessions through Sam3ONNXInference, so each device runs each component on
exactly the execution providers used in production: everything on the GPU for
cuda, the image encoder and decoder on CoreML MLProgram (CPU and GPU compute)
with the text encoder on CPU for coreml, and everything on CPU for cpu. By
default only the best available device is benchmarked, so the image encoder
never runs on CPU unless --device cpu is requested explicitly (--device may be
repeated). Add --sweep-placements to also benchmark alternate component
placements - the text encoder and decoder are each flipped between CPU and the
device accelerator, one at a time - to check whether the default placement is
the best one on your hardware.

Methodology: the benchmark uses the text_1 prompt for each of the three test
images. For each device and model variant, it loads fresh sessions for each
image and averages the first inference times. It then uses the last sessions
for one warmup pass and three measured passes over the images; --warmups and
--repetitions change these counts. Loading times are averaged separately. The
round-trip timing includes preprocessing and tokenization, but excludes image
file loading, session creation, and postprocessing. Component times cover ONNX
Runtime calls only. A separate profiled inference reports the number of
distinct executed runtime nodes assigned to each provider per component; fused
nodes count as one, so these counts are not counts of the original ONNX
operators or a complete static graph inventory, and profiling is excluded from
timed runs. Session creation does not clear OS or provider caches; cold
timings are first calls on fresh sessions, not necessarily a cold machine.
Incomplete model sets are skipped with a message.

Output: the CSV records the model variant (the models directory name, e.g.
onnx_graph_opt_fp16), device, placement, per-component session providers and
executed-node counts, hardware details (CPU model such as "Apple M2 Pro", core
count, memory, and NVIDIA GPU name when nvidia-smi is available), timings, and
failures. Results are written under tests/benchmarks/ as
sam3_benchmark_[platform]_[cpu]_[gpu]_[timestamp].csv, with the GPU segment
omitted when it repeats the CPU (integrated graphics). If loading all three
components takes longer than 20 seconds (--load-timeout), the test is aborted
and recorded as a failed row with blank timings; the budget is checked after
each component load, so it cannot interrupt a single load already in progress.
"""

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

from exportsam3.onnx_inference import (
    COMPONENTS, DEVICE_PROVIDERS, DEVICES, ModelLoadTimeoutError, Sam3ONNXInference,
    default_component_devices, default_device,
)


VARIANT_SUFFIXES = {"fp32": "_fp32", "fp16": "_fp16"}
DEFAULT_LOAD_TIMEOUT_S = 20.0
FIELDS = (
    "timestamp_utc", "platform", "cpu_model", "cpu_cores", "memory_gb", "gpu_name",
    "onnxruntime_version", "model_variant", "device", "placement", "enable_mem_reuse",
    "component", "session_providers",
    "samples", "warmup_passes", "measured_passes",
    "mean_load_ms", "mean_cold_ms", "mean_warm_ms", "executed_nodes_by_provider",
    "status", "error",
)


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
    parser.add_argument("--fp32-dir", type=Path, default=ROOT / "outputs/onnx_graph_opt_fp32")
    parser.add_argument("--fp32-image-encoder", type=Path, help="Override the fp32 vision encoder path")
    parser.add_argument("--fp16-dir", type=Path, default=ROOT / "outputs/onnx_graph_opt_fp16")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "tests/data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "tests/benchmarks")
    parser.add_argument("--bpe-path", type=Path, default=ROOT / "exportsam3/assets/bpe_simple_vocab_16e6.txt.gz")
    parser.add_argument("--warmups", type=nonnegative_int, default=1, help="Warmup passes over all images")
    parser.add_argument("--repetitions", type=positive_int, default=3, help="Measured passes over all images")
    parser.add_argument(
        "--device", action="append", choices=DEVICES,
        help="Device to benchmark; may be repeated (default: the best available "
             "device, so the image encoder never runs on CPU unless requested)",
    )
    parser.add_argument(
        "--sweep-placements", action="store_true",
        help="Also benchmark alternate component placements: the text encoder "
             "and decoder are each flipped between CPU and the device "
             "accelerator, one at a time. The image encoder always stays on "
             "the accelerator.",
    )
    parser.add_argument(
        "--load-timeout", type=float, default=DEFAULT_LOAD_TIMEOUT_S,
        help="Abort a test and record it as failed when loading all components "
             f"takes longer than this many seconds (default: {DEFAULT_LOAD_TIMEOUT_S:.0f})",
    )
    parser.add_argument(
        "--disable-mem-reuse", action="store_true",
        help="Disable ONNX Runtime node-output memory reuse (useful for testing dynamic-shape CUDA models)",
    )
    return parser.parse_args()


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


def sweep_configurations(device, sweep):
    """Placement configurations to benchmark on a device.

    The default placement always runs; with sweep enabled, the text encoder
    and decoder are each flipped between CPU and the device accelerator, one
    at a time. The image encoder always stays on the accelerator, where it is
    several times faster than CPU on every platform measured.
    """
    configurations = [("default", {})]
    if not sweep or device == "cpu":
        return configurations
    defaults = default_component_devices(device)
    for component in ("text_encoder", "decoder"):
        flipped = "cpu" if defaults[component] != "cpu" else device
        configurations.append((f"{component}={flipped}", {component: flipped}))
    return configurations


class BenchmarkInference(Sam3ONNXInference):
    """The shared inference engine plus per-component timing."""

    def __init__(self, paths, device, bpe_path, component_devices=None,
                 profile_dir=None, load_timeout_s=None, enable_mem_reuse=True):
        super().__init__(
            vision_encoder_path=str(paths["image_encoder"]),
            text_encoder_path=str(paths["text_encoder"]),
            decoder_path=str(paths["decoder"]),
            bpe_path=str(bpe_path),
            device=device,
            component_devices=component_devices,
            profile_dir=profile_dir,
            load_timeout_s=load_timeout_s,
            enable_mem_reuse=enable_mem_reuse,
        )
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
        placeholder_boxes, placeholder_labels = self.pad_box_prompts(
            np.zeros((1, 1, 4), dtype=np.float32), np.full((1, 1), -10, dtype=np.int64)
        )
        decoder_inputs.update(
            text_features=text_features,
            text_mask=text_mask,
            input_boxes=placeholder_boxes,
            input_boxes_labels=placeholder_labels,
        )
        component_start = perf_counter()
        self.sessions["decoder"].run(None, decoder_inputs)
        times["decoder"] = (perf_counter() - component_start) * 1000
        times["round_trip"] = (perf_counter() - start) * 1000
        return times


def profile_counts(paths, device, bpe_path, sample, component_devices=None,
                   load_timeout_s=None, enable_mem_reuse=True):
    with tempfile.TemporaryDirectory(prefix="sam3-benchmark-profile-") as directory:
        engine = BenchmarkInference(
            paths, device, bpe_path, component_devices,
            profile_dir=Path(directory), load_timeout_s=load_timeout_s,
            enable_mem_reuse=enable_mem_reuse,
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


def benchmark(paths, device, bpe_path, samples, warmups, repetitions,
              component_devices=None, load_timeout_s=None, enable_mem_reuse=True):
    cold = {name: [] for name in (*COMPONENTS, "round_trip")}
    loads = {name: [] for name in COMPONENTS}
    reported = {}
    for index, sample in enumerate(samples):
        if index:
            del engine
        engine = BenchmarkInference(
            paths, device, bpe_path, component_devices, load_timeout_s=load_timeout_s,
            enable_mem_reuse=enable_mem_reuse,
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

    del engine
    counts = profile_counts(
        paths, device, bpe_path, samples[0], component_devices, load_timeout_s,
        enable_mem_reuse,
    )
    return loads, cold, warm, reported, counts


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
    devices = args.device or [default_device()]
    for device in devices:
        if DEVICE_PROVIDERS[device] not in available:
            raise ValueError(
                f"Device {device} requires {DEVICE_PROVIDERS[device]}; "
                f"available providers: {available}"
            )
    samples = load_samples(args.data_dir)
    hardware = hardware_info()
    timestamp = datetime.now(timezone.utc)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / output_filename(hardware, timestamp)
    errors = 0
    completed = 0
    with output.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for variant, directory in (("fp32", args.fp32_dir), ("fp16", args.fp16_dir)):
            paths = model_paths(directory, variant)
            if variant == "fp32" and args.fp32_image_encoder is not None:
                paths["image_encoder"] = args.fp32_image_encoder
            missing = [str(path) for path in paths.values() if not path.is_file()]
            if missing:
                print(f"Skipping {variant}: missing models: {', '.join(missing)}", file=sys.stderr)
                continue
            for device in devices:
              for placement, component_devices in sweep_configurations(device, args.sweep_placements):
                common = {
                    "timestamp_utc": timestamp.isoformat(), "platform": platform.system(),
                    **hardware, "onnxruntime_version": ort.__version__,
                    "model_variant": directory.name, "device": device,
                    "placement": placement,
                    "enable_mem_reuse": not args.disable_mem_reuse,
                    "samples": len(samples), "warmup_passes": args.warmups,
                    "measured_passes": args.repetitions,
                }
                print(f"Benchmarking {directory.name} on {device} [{placement}]...", flush=True)
                try:
                    loads, cold, warm, reported, counts = benchmark(
                        paths, device, args.bpe_path, samples, args.warmups,
                        args.repetitions, component_devices, args.load_timeout,
                        not args.disable_mem_reuse,
                    )
                except (RuntimeError, ValueError, OSError, ort_errors.Fail,
                        ort_errors.InvalidArgument, ort_errors.RuntimeException,
                        ort_errors.NoSuchFile, ort_errors.InvalidGraph,
                        ort_errors.InvalidProtobuf, ort_errors.NotFound,
                        ort_errors.EPFail, ort_errors.NotImplemented) as error:
                    errors += 1
                    status = "failed" if isinstance(error, ModelLoadTimeoutError) else "error"
                    print(f"Failed {directory.name} / {device} [{placement}]: {error}", file=sys.stderr)
                    writer.writerow({**common, "status": status, "error": str(error)})
                    file.flush()
                    continue
                for component in (*COMPONENTS, "round_trip"):
                    writer.writerow({
                        **common, "component": component,
                        "session_providers": json.dumps(reported[component]) if component in reported else "",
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
