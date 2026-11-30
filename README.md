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
encoder, text encoder, decoder), saving them in `outputs/onnx_graph_opt`. By
default the export applies the graph transforms from
`exportsam3/graph_transforms.py`: rank-5 window partitioning in the image
encoder, constant-weight Gemm fusion with transposed weights, and a rotary
operation rewrite. These dramatically speed up inference on both CoreML and
NVIDIA GPUs, fix the batch size (and decoder `num_boxes`) to one, and keep
weights inline, including when `--use-external-data` is set. Each transform is
documented in `graph_transforms.py`.

For dynamic batch sizes, export un-transformed models to `outputs/onnx`:

```bash
python exportsam3/export_sam3.py --all --no-use-graph-transform-optimizations
```

For additional export options run:

```bash
python exportsam3/export_sam3.py --help
```

### Optimization

You can cut the model sizes of the image encoder and text encoder in half by converting
supported ops and their associated weights to fp16 precision.

Generate mixed precision models using:

```bash
python exportsam3/optimization.py
```

This runs the fused, CPU-oriented recipe on the dynamic-batch export in
`outputs/onnx`, writing `_mixed` models to `outputs/onnx_mixed`.

For the graph-optimized export, use `--precision fp16` instead:

```bash
python exportsam3/optimization.py --precision fp16
```

This reads and writes `outputs/onnx_graph_opt` by default (override with
`--models-dir`/`--output-dir`), converting all three models with a fusion-free
float16 pass into `_fp16` files. Unlike the mixed recipe, this keeps each graph
in a single partition, which CoreML and GPU providers execute without
fragmentation; the mixed recipe is slower than fp32 on CoreML. The fp16 image
encoder and decoder are the fastest models on both CoreML and CUDA.

Notes: 

* with the mixed recipe there is no optimization pass being run on the decoder.  It's already fairly small and inference is fast.

* All of the optimizations run on CPU and can take a while, so be patient.

## Benchmarking

After exporting the models, run:

```bash
python tests/benchmark.py
```

The benchmark tests the standard, mixed, and fp16 exports when each complete
set is present (`--standard-dir`, `--mixed-dir`, and `--fp16-dir` change the
locations). It tests each available ONNX Runtime execution provider separately
with CPU fallback; Azure is excluded by default because it is a remote inference
provider. Use `--provider CoreMLExecutionProvider` (repeatable) to select providers.

It uses the `text_1` prompt for each of the three test images. For each provider
and model variant, it loads fresh sessions for each image and averages the first
inference times. It then uses the last sessions for one warmup pass and three
measured passes over the images; `--warmups` and `--repetitions` change these
counts. Loading times are averaged separately. The round-trip timing includes
preprocessing and tokenization, but excludes image file loading, session creation,
and postprocessing. Component times cover ONNX Runtime calls only.

A separate profiled inference reports the number of distinct executed runtime
nodes assigned to each provider per component. Fused nodes count as one, so
these counts are not counts of the original ONNX operators or a complete static
graph inventory. Profiling is excluded from timed runs. The CSV records requested
and session-reported providers, hardware details (CPU model such as "Apple M2
Pro", core count, memory, and NVIDIA GPU name when `nvidia-smi` is available),
timings, node counts, and failures. Results are written under `tests/benchmarks/`
as `sam3_benchmark_[platform]_[cpu]_[gpu]_[timestamp].csv`, with the GPU segment
omitted when it repeats the CPU (integrated graphics). If loading all three
components takes longer than 20 seconds (`--load-timeout`), the test is aborted
and recorded as a `failed` row with blank timings; the budget is checked after
each component load, so it cannot interrupt a single load already in progress.
Session creation does not
clear OS or provider caches; cold timings are first calls on fresh sessions, not
necessarily a cold machine. Incomplete model sets are skipped with a message.

### CoreML

To use CoreML, pass `device="coreml"` and the model paths from
`outputs/onnx_graph_opt` to `Sam3ONNXInference`. The image encoder and decoder
use CoreML MLProgram with CPU and GPU compute; the text encoder uses CPU,
which matches CoreML's speed for it without the compile cost. CoreML must be
available in ONNX Runtime. The standard `device="cuda"` path is unchanged.

To benchmark with CoreML:

```bash
python tests/benchmark.py --standard-dir outputs/onnx_graph_opt \
  --provider CoreMLExecutionProvider --coreml-model-format MLProgram \
  --coreml-compute-units CPUAndGPU --fixed-shapes
```

`--fixed-shapes` applies ONNX Runtime session overrides; it does not change the
exported files. The benchmark uses batch size one and one no-box placeholder.
Provider format and shape settings are recorded in the CSV. Like the inference
API, the benchmark always runs the text encoder on CPU; the image encoder and
decoder use the requested provider with CPU fallback.

## Inference Example

```python

from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort

from exportsam3.onnx_inference import Sam3ONNXInference
from exportsam3.utils import annotate_image, model_outputs_to_annotations

project_root = Path('.')
models_dir = project_root / 'outputs' / 'onnx'
bpe_path = project_root / 'exportsam3' / 'assets' / 'bpe_simple_vocab_16e6.txt.gz'
image_path = project_root / 'tests' / 'data' / 'images' / 'plants.jpg'
output_path = project_root / 'plants_annotated.jpg'
text_prompt = 'plants in pots'

providers = ort.get_available_providers()
device = 'cuda' if 'CUDAExecutionProvider' in providers else 'cpu'

engine = Sam3ONNXInference(
	vision_encoder_path=str(models_dir / 'sam3_image_encoder.onnx'),
	text_encoder_path=str(models_dir / 'sam3_text_encoder.onnx'),
	decoder_path=str(models_dir / 'sam3_decoder.onnx'),
	bpe_path=str(bpe_path),
	device=device,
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
