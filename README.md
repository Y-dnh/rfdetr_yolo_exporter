# Export Tools

This project is dedicated to model export only.

It no longer contains the benchmark runner, tracker implementations, or runtime
profiling wrappers. The purpose of this repository is to take local training
artifacts and produce deployment-ready export artifacts.

Project layout:
- [export.py](/D:/work/export_tools/export.py) - entrypoint
- [export_config.py](/D:/work/export_tools/export_config.py) - root configuration
- [export_tools/rfdetr](/D:/work/export_tools/export_tools/rfdetr) - locally carried minimal RF-DETR code required for export
- [export_tools/ultralytics](/D:/work/export_tools/export_tools/ultralytics) - locally carried minimal YOLO export surface

External pip dependencies on `rfdetr` and `ultralytics` are intentionally removed.
`torch` is still required because checkpoint-to-graph export starts from PyTorch
weights and model code.

## What Is Supported

Model families:
- `RF-DETR`
- `YOLO11`
- `YOLO26`

Export targets:
- `ONNX`
- `OpenVINO IR`
- `TensorRT engine`
- `all`

Current limitations:
- the YOLO exporter is currently scoped to detection checkpoints only
- only `YOLO11` and `YOLO26` are kept locally; other YOLO families were removed
- the local RF-DETR exporter supports variants `n`, `s`, `m`, `l`, `xl`, and `2xl`

## Artifacts and Portability

### ONNX

`ONNX` is the canonical portable artifact.

It should be treated as the main exchange format because:
- it is portable across Windows, Linux, and Jetson
- it is portable across Python environments
- both `OpenVINO IR` and `TensorRT engine` are typically built from it

### OpenVINO IR

`OpenVINO IR` is the `.xml + .bin` pair.

It is not the same kind of artifact as a `TensorRT engine`.

In practice:
- an `IR` artifact is usually portable across compatible Intel machines
- rebuilding it per machine is usually not required
- the target machine still needs a compatible OpenVINO Runtime and the required device plugin

For Intel CPU and Intel iGPU deployment, `IR` is a normal production artifact
that can usually be copied between compatible Windows and Linux machines.

### TensorRT `.engine`

`TensorRT .engine` should be treated as machine-specific.

It is tied at least to:
- the TensorRT version
- the target GPU architecture
- in some cases, details of the CUDA stack

In practice:
- build the engine on the machine where it will be deployed
- even on the same physical machine, an engine may fail to deserialize in a different environment
- the safest rule is to keep `ONNX` as the master artifact and rebuild the engine locally

## Installation Strategy

Recommended order:
1. create an environment
2. install `torch` and `torchvision` for the target platform
3. install the shared export dependencies from [requirements.txt](/D:/work/export_tools/requirements.txt)
4. install `openvino` if needed
5. install `tensorrt` and `cuda-python` if needed

## 1. Choosing and Installing PyTorch

`torch` is not pinned inside [requirements.txt](/D:/work/export_tools/requirements.txt) because it depends on:
- the operating system
- the Python version
- CPU vs CUDA target
- JetPack and L4T on Jetson

Official selector:
- [PyTorch Start Locally](https://pytorch.org/get-started/locally/)

Use the command generated there for the actual target machine.

### Windows or Linux with NVIDIA GPU

Create an environment first, then install `torch` and `torchvision` using the
official CUDA command from the PyTorch selector.

Example pattern:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Verification:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### CPU-only machine

Use the CPU option in the PyTorch selector and verify that CUDA is not required.

### Jetson

Do not use standard x86 PyTorch wheels on Jetson.

Correct approach:
1. install the matching `JetPack`
2. use a `torch` wheel built specifically for that `JetPack/L4T`
3. do not mix x86 packages with ARM64 Jetson packages

On Jetson, these must stay aligned:
- JetPack
- CUDA
- cuDNN
- TensorRT
- PyTorch wheel

## 2. Shared Export Dependencies

After `torch` is installed:

```bash
python -m pip install -r D:\work\export_tools\requirements.txt
```

[requirements.txt](/D:/work/export_tools/requirements.txt) intentionally contains
only shared exporter dependencies and does not try to solve the platform-specific
PyTorch or TensorRT stack for you.

## 3. OpenVINO

Install OpenVINO if you want:
- to export `OpenVINO IR`
- to validate an Intel deployment path

```bash
python -m pip install openvino
```

Verification:

```bash
python -c "import openvino; print(openvino.__version__)"
```

For Intel iGPU on Linux, `pip install openvino` may still be insufficient if the
system does not expose the correct GPU runtime stack and drivers.

OpenVINO is not the typical target stack for Jetson. In this project, the normal
Jetson path is:
- checkpoint -> `ONNX`
- `ONNX` -> `TensorRT engine` on the Jetson device

## 4. TensorRT

Install TensorRT if you need `.engine` output.

In a Python environment:

```bash
python -m pip install tensorrt cuda-python
```

Verification:

```bash
python -c "import tensorrt as trt; print(trt.__version__)"
python -c "from cuda import bindings; print('cuda-python ok')"
```

An alternative is a system-level TensorRT installation from official NVIDIA
packages if that better matches your target environment.

On Jetson, TensorRT normally comes from `JetPack`, which is the correct route.

Important:
- do not install x86 TensorRT wheels on Jetson
- build the `engine` on the Jetson device itself

## 5. Export Configuration

There is exactly one root configuration file: [export_config.py](/D:/work/export_tools/export_config.py).

Main fields:
- `MODEL_FAMILY`
- `SOURCE_PATH`
- `OUTPUT_DIR`
- `EXPORT_TARGET`
- `MODEL_VARIANT` - RF-DETR only, optional
- `DEVICE`
- `FP16`
- `BATCH_SIZE`
- `DYNAMIC_BATCH`
- `SIMPLIFY`
- `VERBOSE`
- `IMGSZ` - YOLO only
- `SHAPE` - RF-DETR only
- `OPSET_VERSION`
- `OV_COMPRESS_TO_FP16`
- `TRT_WORKSPACE_MB`
- `YOLO_WORKSPACE_GB`

## 6. Running

### Validate the config

```bash
python export.py --validate-only
```

### Run with the root config

```bash
python export.py
```

### Run with a custom config

```bash
python export.py --config path\to\custom_export_config.py
```

## 7. Recommended Workflow

Production-safe workflow:
1. export the checkpoint to `ONNX`
2. build `OpenVINO IR` from that same `ONNX` if you need Intel deployment
3. build `TensorRT engine` from that same `ONNX` on the target NVIDIA machine

This is the correct mental model for both RF-DETR and YOLO in this project.

## 8. What Must Be Built Per Machine

### Must be built for the target machine

- `TensorRT engine`

### Usually does not need rebuilding per machine

- `ONNX`
- `OpenVINO IR` in the typical compatible-runtime case

So the practical rule is:
- `ONNX` can usually be handed off as-is
- `OpenVINO IR` can usually be handed off as-is
- `TensorRT engine` should be rebuilt locally

## 9. Common Problems

### TensorRT engine does not load

Typical causes:
- the engine was built in another environment
- the TensorRT version is different
- the GPU architecture is different
- the engine was built on another platform

What to do:
- do not try to repair the old `.engine`
- rebuild it from `ONNX` in the current environment on the current machine

### OpenVINO does not see the GPU

Check:
- the Intel GPU driver stack
- the OpenVINO runtime installation
- device plugin availability on the target machine

### PyTorch export does not use CUDA

Check:
- that you installed a CUDA-enabled `torch` build
- that the NVIDIA driver is compatible
- that you did not install a CPU wheel by mistake

## 10. Practical Artifact Advice

Store artifacts with naming that makes compatibility explicit.

Example structure:

```text
exports/
  rfdetr/
    model.onnx
    model.openvino.xml
    model.openvino.bin
    model.rtx5060.trt10.16.engine
    model.orin.trt10.x.engine
```

This prevents accidental reuse of a TensorRT engine on an incompatible machine or environment.
