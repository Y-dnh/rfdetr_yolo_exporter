from __future__ import annotations

"""YOLO export helpers for YOLO11/YOLO26 detection checkpoints."""

import copy
import os
from pathlib import Path
from typing import Any

import torch

from export_tools.common import ExportConfig, build_trt_engine, expand_export_target, export_openvino_ir, simplify_onnx_model


def ensure_ultralytics_config_dir(project_root: Path) -> Path:
    """Force Ultralytics settings to stay inside the project tree."""

    configured = os.environ.get("YOLO_CONFIG_DIR")
    if configured:
        resolved = Path(configured).expanduser().resolve()
    else:
        resolved = (project_root / ".tmp" / "ultralytics").resolve()
        os.environ["YOLO_CONFIG_DIR"] = str(resolved)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _normalize_imgsz(imgsz: int | tuple[int, int] | None) -> tuple[int, int]:
    """Normalize ``IMGSZ`` into a concrete ``(height, width)`` tuple."""

    if imgsz is None:
        raise ValueError("IMGSZ must be provided for YOLO export.")
    if isinstance(imgsz, int):
        return imgsz, imgsz
    return int(imgsz[0]), int(imgsz[1])


def _as_train_args(raw_args: Any) -> dict[str, Any]:
    """Normalize checkpoint training args into a plain dictionary."""

    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if hasattr(raw_args, "__dict__"):
        return dict(vars(raw_args))
    return {}


def load_yolo_detection_model(weight_path: Path) -> torch.nn.Module:
    """Load a YOLO detection checkpoint without the high-level Ultralytics runtime."""

    from ultralytics.nn.tasks import DetectionModel, guess_model_task, torch_safe_load

    ckpt, resolved_weight = torch_safe_load(weight_path, safe_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float()
    if not isinstance(model, DetectionModel):
        raise ValueError(f"Only YOLO detection checkpoints are supported. Got {type(model).__name__}.")

    model.args = _as_train_args(ckpt.get("train_args"))
    model.pt_path = str(resolved_weight)
    model.task = getattr(model, "task", guess_model_task(model))
    if model.task != "detect":
        raise ValueError(f"Only YOLO detection checkpoints are supported. Resolved task={model.task!r}.")
    if not hasattr(model, "stride"):
        model.stride = torch.tensor([32.0])

    model = model.fuse().eval().cpu()
    for module in model.modules():
        if hasattr(module, "inplace"):
            module.inplace = False
    return model


def prepare_model_for_onnx(
    model: torch.nn.Module,
    imgsz: tuple[int, int],
    batch_size: int,
    dynamic_batch: bool,
) -> tuple[torch.nn.Module, torch.Tensor]:
    """Clone and mutate the YOLO model into export mode."""

    from ultralytics.nn.modules import C2f, Detect

    export_model = copy.deepcopy(model).eval().cpu().float()
    for parameter in export_model.parameters():
        parameter.requires_grad = False

    anchors = sum(int(imgsz[0] / stride) * int(imgsz[1] / stride) for stride in export_model.stride.tolist())
    for module in export_model.modules():
        if isinstance(module, Detect):
            module.dynamic = dynamic_batch
            module.export = True
            module.format = "onnx"
            module.max_det = min(300, anchors)
            module.agnostic_nms = False
            module.xyxy = False
            module.shape = None
        elif isinstance(module, C2f):
            module.forward = module.forward_split

    sample = torch.zeros(batch_size, export_model.yaml.get("channels", 3), imgsz[0], imgsz[1], dtype=torch.float32)
    export_model(sample)
    return export_model, sample


def export_yolo(config: ExportConfig, project_root: Path) -> list[Path]:
    """Export YOLO detection checkpoint to ONNX, OpenVINO IR and/or TensorRT."""

    ensure_ultralytics_config_dir(project_root)
    imgsz = _normalize_imgsz(config.imgsz)
    model = load_yolo_detection_model(config.source_path)
    export_model, sample = prepare_model_for_onnx(
        model=model,
        imgsz=imgsz,
        batch_size=config.batch_size,
        dynamic_batch=config.dynamic_batch,
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("YOLO export")
    print("=" * 72)
    print(f"Source:      {config.source_path}")
    print(f"Output dir:  {config.output_dir}")
    print(f"Target:      {config.export_target}")
    print(f"Input size:  {imgsz[0]}x{imgsz[1]}")

    dynamic_axes: dict[str, dict[int, str]] | None = None
    if config.dynamic_batch:
        dynamic_axes = {
            "images": {0: "batch"},
            "output0": {0: "batch", 2: "anchors"},
        }

    onnx_path = config.output_dir / f"{config.source_path.stem}.onnx"
    torch.onnx.export(
        export_model,
        sample,
        str(onnx_path),
        input_names=["images"],
        output_names=["output0"],
        opset_version=config.opset_version,
        do_constant_folding=True,
        dynamic_axes=dynamic_axes,
        verbose=config.verbose,
        dynamo=False,
    )
    onnx_path = onnx_path.resolve()
    if config.simplify:
        try:
            onnx_path = simplify_onnx_model(onnx_path, verbose=config.verbose)
        except Exception as exc:
            print(f"Warning: YOLO ONNX simplification failed, keeping raw graph. Reason: {exc}")

    requested_targets = expand_export_target(config.export_target)
    created_paths: list[Path] = [onnx_path]
    print(f"  ONNX: {onnx_path}")

    metadata = {
        "family": "yolo",
        "input_name": "images",
        "output_names": ["output0"],
        "imgsz": list(imgsz),
        "batch_size": config.batch_size,
        "source_checkpoint": str(config.source_path),
        "task": getattr(model, "task", "detect"),
        "names": getattr(model, "names", {}),
    }

    if "openvino" in requested_targets:
        openvino_output = config.output_dir / f"{config.source_path.stem}_openvino_model"
        created_paths.extend(
            export_openvino_ir(
                onnx_path=onnx_path,
                output_dir=openvino_output,
                compress_to_fp16=config.ov_compress_to_fp16,
                metadata=metadata,
            )
        )
        print(f"  OpenVINO: {openvino_output}")

    if "tensorrt" in requested_targets:
        engine_path = config.output_dir / f"{config.source_path.stem}.engine"
        workspace_mb = config.trt_workspace_mb
        if config.yolo_workspace_gb is not None:
            workspace_mb = int(config.yolo_workspace_gb) * 1024
        created_paths.append(
            build_trt_engine(
                onnx_path=onnx_path,
                engine_path=engine_path,
                fp16=config.fp16,
                verbose=config.verbose,
                workspace_mb=workspace_mb,
            )
        )
        print(f"  TensorRT: {engine_path}")

    return created_paths
