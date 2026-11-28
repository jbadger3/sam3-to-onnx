# Benchmark Spec

Specification for development of a benchmarking utility for measuring the inference speed of Sam3 and various aspects of model loading, inference, and total wall time.

The overall goal is to create a benchmark.py file in tests that will run all of our desired benchmarks.  We can then use the output of the benchmarks to guage inference speed on various platforms as well work in export improvements for platforms like MacOS, which are currently very slow.

## requirements

- For all inference tests we want to track the folling paramters:
 1. platform (Darwin, Linux, Windows)
 2. The accelerator/execution provider being used, so CPU, CUDA, CoreML, etc. (include others if needed)
 3. For inference we want to track inference times for each SAM component individually as well as for the round trip.  We should be mindful of coldstart versus warmed up inference calls.  We should do an average in milliseconds over the 3 test images and prompts that are located in tests/data/images
 4. We should test all useful and or available combinations of execution providers on the plaform being tested.  
- For output we should record an easily digestable csv indicating all of the information collected.  This should be recorded in tests/outputs/benchmarks with a suitable name identifying the platform
