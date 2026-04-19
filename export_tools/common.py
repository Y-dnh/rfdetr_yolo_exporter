from __future__ import annotations

"""Shared helpers for export-only workflows."""

import importlib.util
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any


VALID_MODEL_FAMILIES = {"rfdetr", "yolo"}
VALID_EXPORT_TARGETS = {"onnx", "openvino", "tensorrt", "all"}


@dataclass(slots=True)
class ExportConfig:
    """Normalized export configuration loaded from ``export_config.py``."""

    model_family: str
    source_path: Path
    output_dir: Path
    export_target: str
    model_variant: str | None
    device: str | int
    fp16: bool
    batch_size: int
    dynamic_batch: bool
    simplify: bool
    verbose: bool
    imgsz: int | tuple[int, int] | None
    shape: tuple[int, int] | None
    opset_version: int
    ov_compress_to_fp16: bool
    trt_workspace_mb: int
    yolo_workspace_gb: int | None
    config_path: Path


def load_python_module(path: Path, module_name: str) -> ModuleType:
    """Load a Python module from an explicit filesystem path."""

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create import spec for {path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_path(value: Path | str, config_root: Path) -> Path:
    """Resolve a config path relative to the config file location."""

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = (config_root / path).resolve()
    return path.resolve()


def parse_size(value: Any) -> int | tuple[int, int] | None:
    """Parse integer or ``HxW`` size values from config."""

    if value is None:
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return int(value[0]), int(value[1])
    raw = str(value).strip().lower()
    if not raw:
        return None
    if "x" in raw:
        left, right = raw.split("x", maxsplit=1)
        return int(left), int(right)
    return int(raw)


def load_config(config_path: Path) -> ExportConfig:
    """Load export settings from a Python config file."""

    module = load_python_module(config_path, "portable_benchmark_runner_export_config")
    config_root = config_path.parent
    return ExportConfig(
        model_family=str(getattr(module, "MODEL_FAMILY")).strip().lower(),
        source_path=resolve_path(getattr(module, "SOURCE_PATH"), config_root),
        output_dir=resolve_path(getattr(module, "OUTPUT_DIR"), config_root),
        export_target=str(getattr(module, "EXPORT_TARGET")).strip().lower(),
        model_variant=(str(getattr(module, "MODEL_VARIANT")).strip().lower() if getattr(module, "MODEL_VARIANT", None) else None),
        device=getattr(module, "DEVICE", 0),
        fp16=bool(getattr(module, "FP16", True)),
        batch_size=int(getattr(module, "BATCH_SIZE", 1)),
        dynamic_batch=bool(getattr(module, "DYNAMIC_BATCH", False)),
        simplify=bool(getattr(module, "SIMPLIFY", True)),
        verbose=bool(getattr(module, "VERBOSE", True)),
        imgsz=parse_size(getattr(module, "IMGSZ", None)),
        shape=parse_size(getattr(module, "SHAPE", None)),
        opset_version=int(getattr(module, "OPSET_VERSION", 17)),
        ov_compress_to_fp16=bool(getattr(module, "OV_COMPRESS_TO_FP16", True)),
        trt_workspace_mb=int(getattr(module, "TRT_WORKSPACE_MB", 4096)),
        yolo_workspace_gb=(int(getattr(module, "YOLO_WORKSPACE_GB")) if getattr(module, "YOLO_WORKSPACE_GB", None) is not None else None),
        config_path=config_path,
    )


def validate_config(config: ExportConfig) -> list[str]:
    """Validate export configuration and return all discovered errors."""

    errors: list[str] = []
    if config.model_family not in VALID_MODEL_FAMILIES:
        errors.append(f"Unsupported MODEL_FAMILY={config.model_family!r}. Expected one of {sorted(VALID_MODEL_FAMILIES)}.")
    if config.export_target not in VALID_EXPORT_TARGETS:
        errors.append(f"Unsupported EXPORT_TARGET={config.export_target!r}. Expected one of {sorted(VALID_EXPORT_TARGETS)}.")
    if not config.source_path.exists() or not config.source_path.is_file():
        errors.append(f"SOURCE_PATH does not exist: {config.source_path}")
    if config.batch_size <= 0:
        errors.append("BATCH_SIZE must be >= 1.")
    if config.model_family == "yolo" and config.imgsz is None:
        errors.append("IMGSZ must be set for MODEL_FAMILY='yolo'.")
    if config.model_family == "rfdetr" and config.shape is not None:
        if not isinstance(config.shape, tuple) or len(config.shape) != 2:
            errors.append("SHAPE must be a tuple like (560, 560) or None.")
        elif any(value % 14 != 0 for value in config.shape):
            errors.append("RF-DETR SHAPE values must be divisible by 14.")
    if config.dynamic_batch and config.export_target in {"tensorrt", "all"}:
        errors.append(
            "DYNAMIC_BATCH=True is not supported for TensorRT export in this project yet. "
            "Use fixed batch size or export ONNX/OpenVINO only."
        )
    return errors


def expand_export_target(export_target: str) -> list[str]:
    """Expand a user-facing export target into concrete export steps."""

    normalized = export_target.strip().lower()
    if normalized == "all":
        return ["onnx", "openvino", "tensorrt"]
    if normalized not in VALID_EXPORT_TARGETS:
        raise ValueError(f"Unsupported EXPORT_TARGET={export_target!r}. Expected one of {sorted(VALID_EXPORT_TARGETS)}.")
    return [normalized]


def simplify_onnx_model(onnx_path: Path, verbose: bool) -> Path:
    """Simplify an ONNX graph with ``onnxsim`` when available."""

    try:
        import onnx
        import onnxsim
    except ImportError as exc:
        raise RuntimeError("ONNX simplification requires both 'onnx' and 'onnxsim'.") from exc

    simplified_path = onnx_path.with_name(f"{onnx_path.stem}.sim.onnx")
    if verbose:
        print(f"Simplifying ONNX: {onnx_path}")
    model = onnx.load(str(onnx_path))
    model_simplified, check_ok = onnxsim.simplify(model)
    if not check_ok:
        raise RuntimeError(f"ONNX simplification failed for {onnx_path}.")
    onnx.save(model_simplified, str(simplified_path))
    return simplified_path.resolve()


def convert_onnx_to_fp16(onnx_path: Path, verbose: bool) -> Path:
    """Convert an ONNX graph to FP16 while keeping IO types stable."""

    try:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16
    except ImportError as exc:
        raise RuntimeError(
            "FP16 ONNX conversion requires 'onnx' and 'onnxruntime'."
        ) from exc

    fp16_path = onnx_path.with_name(f"{onnx_path.stem}.fp16.onnx")
    if verbose:
        print(f"Converting ONNX to FP16: {onnx_path}")
    model = onnx.load(str(onnx_path))
    model_fp16 = convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=False,
    )
    onnx.save(model_fp16, str(fp16_path))
    return fp16_path.resolve()


def write_metadata(output_path: Path, metadata: dict[str, Any]) -> Path:
    """Persist JSON metadata next to exported artifacts."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)
    return output_path.resolve()


def export_openvino_ir(
    onnx_path: Path,
    output_dir: Path,
    compress_to_fp16: bool,
    metadata: dict[str, Any] | None = None,
) -> list[Path]:
    """Convert an ONNX model into OpenVINO IR and optional metadata."""

    try:
        import openvino as ov
    except ImportError as exc:
        raise RuntimeError("OpenVINO is not installed in this environment.") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    model = ov.convert_model(str(onnx_path))
    xml_path = output_dir / f"{onnx_path.stem}.xml"
    ov.save_model(model, str(xml_path), compress_to_fp16=compress_to_fp16)

    created = [xml_path.resolve(), xml_path.with_suffix(".bin").resolve()]
    if metadata:
        created.append(write_metadata(output_dir / "metadata.json", metadata))
    return created


def build_trt_engine(onnx_path: Path, engine_path: Path, fp16: bool, verbose: bool, workspace_mb: int) -> Path:
    """Build a TensorRT engine from an ONNX model using the TensorRT Python API."""

    try:
        import tensorrt as trt
    except ImportError as exc:
        raise RuntimeError("TensorRT is not installed in this environment.") from exc

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with onnx_path.open("rb") as handle:
        parsed = parser.parse(handle.read())
    if not parsed:
        errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT ONNX parsing failed for {onnx_path}: {errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        raise RuntimeError("TensorRT failed to build a serialized engine.")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with engine_path.open("wb") as handle:
        handle.write(engine_bytes)
    return engine_path.resolve()


def relocate_artifact(exported_path: Path, output_dir: Path) -> Path:
    """Move an artifact into the configured output directory."""

    output_dir.mkdir(parents=True, exist_ok=True)
    source = exported_path.resolve()
    if source.parent == output_dir.resolve():
        return source

    destination = output_dir / source.name
    if destination.exists():
        if destination.is_dir():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    return Path(shutil.move(str(source), str(destination))).resolve()
