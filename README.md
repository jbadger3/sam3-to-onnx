# SAM3-to-ONNX

A package for exporting Meta's [SAM 3.0](https://github.com/facebookresearch/sam3) image segmentation model to ONNX.  

## Installation

1. This package uses the Hugging Face model hub and transformers library.
Before you begin make sure you have an account with [Hugging Face](https://huggingface.co/) and have received permission to access the [facebook/sam3 repo](https://huggingface.co/facebook/sam3).

2. Next create a new python environment using your favorite manager (venv, pyenv, uv, conda, etc.)
and run:

```bash
pip install -e .
```

## Conversion to ONNX
First make sure you are logged in to hugging face using:

```bash
hf auth login
```

To create the ONNX models run:

```bash
python exportsam3/export_sam3.py --all
```

This will export all 3 model components that you need to run inference (image
encoder, text encoder, decoder), saving them in `outputs/onnx_graph_opt_fp16`
as `sam3_<component>_fp16.onnx`. By default the export applies graph transforms
that provide both CoreML compatibility and boost to inference speed.  See 
`exportsam3/graph_transforms.py` for details.
transforms from `exportsam3/graph_transforms.py` — rank-5 window partitioning
in the image encoder, constant-weight Gemm fusion with transposed weights, and
a rotary operation rewrite — then converts the models to fp16 with a
fusion-free pass that keeps each graph in a single partition. This combination
is dramatically faster on both CoreML and NVIDIA GPUs, halves every model
size, fixes the batch size to one and the decoder to 20 box-prompt slots
(`predict()` pads unused slots automatically and raises past the cap), and keeps weights
inline, including when `--use-external-data` is set. Model inputs and outputs
stay float32, and each transform is documented in `graph_transforms.py`.

Output directories follow `onnx[_graph_opt]_<precision>` and model names carry
the precision suffix. Use `--precision fp32` to skip the float16 conversion,
and `--no-graph-transform-opts` for dynamic-batch models without the graph
transforms:

```bash
python exportsam3/export_sam3.py --all --precision fp32   # outputs/onnx_graph_opt_fp32
python exportsam3/export_sam3.py --all --no-graph-transform-opts  # outputs/onnx_fp16, dynamic batch
```

For additional export options run:

```bash
python exportsam3/export_sam3.py --help
```

Note: the export device defaults to `cuda`; pass `--device cpu` on machines
without an NVIDIA GPU. The conversions can take a while, so be patient.

## Benchmarking

After exporting the models, run:

```bash
python tests/benchmark.py
```

The benchmark tests the fp32 and fp16 exports when each complete set is
present (`--fp32-dir` and `--fp16-dir` change the locations). It builds its
sessions through `Sam3ONNXInference`, so each device runs each component on
exactly the execution providers used in production: everything on the GPU for
`cuda`, the image encoder and decoder on CoreML MLProgram (CPU and GPU
compute) with the text encoder on CPU for `coreml`, and everything on CPU for
`cpu`. By default only the best available device is benchmarked, so the image
encoder never runs on CPU unless `--device cpu` is requested explicitly
(`--device` may be repeated). Add `--sweep-placements` to also benchmark
alternate component placements — the text encoder and decoder are each flipped
between CPU and the device accelerator, one at a time — to check whether the
default placement is the best one on your hardware.

### Results

The fastest configuration is the default export (`--all`: graph transforms +
fp16) with the default component placement. Warm per-image times for a text
prompt, Apple M2 Pro (32 GB):

| Component | Placement | Warm time |
|---|---|---|
| image_encoder | CoreML (GPU) | 1.29 s |
| text_encoder | CPU | 64 ms |
| decoder | CoreML (GPU) | 296 ms |
| **round trip** | | **1.66 s** |

`--sweep-placements` confirms the placement: moving the text encoder to CoreML
is a wash (1.68 s round trip, +3.4 s session load) and moving the decoder to
CPU is much slower (2.95 s). For comparison, the original un-transformed fp32
export ran ~12.4 s per image on CPU, and the CoreML provider could not load it
at all. On CUDA every component belongs on the GPU (RTX 3090: ~157 ms image
encoder; a text encoder benchmarked on an older CPU cost ~154 ms of a ~389 ms
round trip, which the all-GPU default avoids).

It uses the `text_1` prompt for each of the three test images. For each device
and model variant, it loads fresh sessions for each image and averages the first
inference times. It then uses the last sessions for one warmup pass and three
measured passes over the images; `--warmups` and `--repetitions` change these
counts. Loading times are averaged separately. The round-trip timing includes
preprocessing and tokenization, but excludes image file loading, session creation,
and postprocessing. Component times cover ONNX Runtime calls only.

A separate profiled inference reports the number of distinct executed runtime
nodes assigned to each provider per component. Fused nodes count as one, so
these counts are not counts of the original ONNX operators or a complete static
graph inventory. Profiling is excluded from timed runs. The CSV records the
model variant (the models directory name, e.g. `onnx_graph_opt_fp16`), device,
per-component session providers and executed-node counts, hardware details (CPU
model such as "Apple M2 Pro", core count, memory, and NVIDIA GPU name when
`nvidia-smi` is available), timings, and failures. Results are written under
`tests/benchmarks/`
as `sam3_benchmark_[platform]_[cpu]_[gpu]_[timestamp].csv`, with the GPU segment
omitted when it repeats the CPU (integrated graphics). If loading all three
components takes longer than 20 seconds (`--load-timeout`), the test is aborted
and recorded as a `failed` row with blank timings; the budget is checked after
each component load, so it cannot interrupt a single load already in progress.
Session creation does not
clear OS or provider caches; cold timings are first calls on fresh sessions, not
necessarily a cold machine. Incomplete model sets are skipped with a message.

### Devices

`Sam3ONNXInference` picks the best available device automatically (`cuda`,
then `coreml`, then `cpu`); pass `device=` to override. On CoreML the image
encoder and decoder use MLProgram with CPU and GPU compute while the text
encoder runs on CPU, which matches CoreML's speed for it without the compile
cost. If a requested accelerator is unavailable or fails to initialize, a
`RuntimeError` is raised rather than silently falling back to CPU. The engine
logs device selection, per-component providers, and load times through the
standard `logging` module (logger `exportsam3.onnx_inference`).

## Inference Example

```python

from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort

from exportsam3.onnx_inference import Sam3ONNXInference
from exportsam3.utils import annotate_image, model_outputs_to_annotations

project_root = Path('.')
models_dir = project_root / 'outputs' / 'onnx_graph_opt_fp16'
bpe_path = project_root / 'exportsam3' / 'assets' / 'bpe_simple_vocab_16e6.txt.gz'
image_path = project_root / 'tests' / 'data' / 'images' / 'plants.jpg'
output_path = project_root / 'plants_annotated.jpg'
text_prompt = 'plants in pots'

providers = ort.get_available_providers()

engine = Sam3ONNXInference(
	vision_encoder_path=str(models_dir / 'sam3_image_encoder_fp16.onnx'),
	text_encoder_path=str(models_dir / 'sam3_text_encoder_fp16.onnx'),
	decoder_path=str(models_dir / 'sam3_decoder_fp16.onnx'),
	bpe_path=str(bpe_path),
	# device defaults to the best available: cuda, then coreml, then cpu
)

image = np.array(Image.open(image_path).convert('RGB'))
results = engine.predict(
	image=image,
	text=text_prompt,
	conf_threshold=0.3,
)

annotations = model_outputs_to_annotations([results])
annotate_image(
	image_path=image_path,
	prompts=[{"type": "text", "data": text_prompt}],
	annotations=annotations,
	save_path=output_path,
)

print('num_masks:', len(results['masks']))
print('scores:', [float(s) for s in results['scores']])
print('saved:', output_path)
```
<img src="plants_annotated.jpg" alt="Description" width="500" height="300" >

For box prompts use xywh format:

```python
results = engine.predict(
	image=image,
	boxes=[[200, 200, 225, 225]],
	box_labels=[1],
	conf_threshold=0.3,
)
```

## Acknowledgments And Attributions
Most of the original export code came from [jamamjon's](https://github.com/jamjamjon) [usls](https://github.com/jamjamjon/usls) cross platform Rust library.

Thanks to [Meta Research](https://research.facebook.com/) for continuing to make awesome foundation models that are open source.

## License

This package carries an MIT license.  Please refer to the [SAM3 license](https://github.com/facebookresearch/sam3/blob/main/LICENSE) for the terms related to the underlying model.
