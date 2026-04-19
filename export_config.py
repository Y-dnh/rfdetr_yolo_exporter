from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Main choice
# ---------------------------------------------------------------------------
# MODEL_FAMILY:
#   "rfdetr" -> export RF-DETR checkpoint
#   "yolo"   -> export YOLO11/YOLO26 detection .pt model
#
# EXPORT_TARGET:
#   "onnx"      -> portable ONNX
#   "openvino"  -> OpenVINO IR (.xml + .bin)
#   "tensorrt"  -> TensorRT engine (.engine)
#   "all"       -> ONNX + OpenVINO + TensorRT
#
# Note:
#   - OpenVINO IR is typically portable between compatible machines.
#   - TensorRT .engine should be built on the target NVIDIA machine/env.
# ---------------------------------------------------------------------------

MODEL_FAMILY = "rfdetr"
SOURCE_PATH = PROJECT_ROOT / "rfdetr_medium.pt"
OUTPUT_DIR = PROJECT_ROOT / "exports" / "rfdetr"
EXPORT_TARGET = "openvino"

# ---------------------------------------------------------------------------
# Common export parameters
# ---------------------------------------------------------------------------

MODEL_VARIANT = None      # RF-DETR only. None -> auto-detect from checkpoint.
DEVICE = 0                # Reserved for future use. Keep 0 or "cpu".
FP16 = True
BATCH_SIZE = 1
DYNAMIC_BATCH = False
SIMPLIFY = True
VERBOSE = True

# ---------------------------------------------------------------------------
# YOLO-specific
# ---------------------------------------------------------------------------

IMGSZ = 640               # YOLO only. Example: 640 or (640, 640)
YOLO_WORKSPACE_GB = 4     # TensorRT build workspace for YOLO export

# ---------------------------------------------------------------------------
# RF-DETR-specific
# ---------------------------------------------------------------------------

SHAPE = None              # RF-DETR only. None -> use checkpoint-native resolution
OPSET_VERSION = 17
OV_COMPRESS_TO_FP16 = True
TRT_WORKSPACE_MB = 4096
