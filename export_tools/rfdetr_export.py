from __future__ import annotations

"""RF-DETR export helpers with no dependency on the high-level training API."""

import argparse
import copy
import math
from pathlib import Path
from typing import Any

import torch

from export_tools.common import (
    ExportConfig,
    build_trt_engine,
    convert_onnx_to_fp16,
    expand_export_target,
    export_openvino_ir,
    simplify_onnx_model,
)


MODEL_ARCHITECTURES: dict[tuple[int, int, int], str] = {
    (384, 16, 384): "n",
    (384, 16, 512): "s",
    (384, 16, 576): "m",
    (384, 14, 560): "b",
    (256, 16, 704): "l",
    (768, 20, 700): "xl",
    (768, 20, 880): "2xl",
}

MODEL_NAMES: dict[str, str] = {
    "n": "Nano",
    "s": "Small",
    "m": "Medium",
    "b": "Base",
    "l": "Large",
    "xl": "XLarge",
    "2xl": "2XLarge",
}


def load_state_dict(checkpoint_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load RF-DETR checkpoint weights and lightweight metadata."""

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    metadata: dict[str, Any] = {}

    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
        metadata["epoch"] = checkpoint.get("epoch")
        metadata["best_map"] = checkpoint.get("best_map")
        metadata["class_names"] = checkpoint.get("class_names")
        args = checkpoint.get("args")
        if metadata.get("class_names") is None and hasattr(args, "class_names"):
            metadata["class_names"] = args.class_names
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise ValueError(f"Unsupported RF-DETR checkpoint format: {checkpoint_path}")
    return state_dict, metadata


def detect_architecture(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Detect RF-DETR architecture from checkpoint weights."""

    proj_key = "backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight"
    pos_key = "backbone.0.encoder.encoder.embeddings.position_embeddings"
    if proj_key not in state_dict or pos_key not in state_dict:
        raise ValueError("Checkpoint does not look like an RF-DETR model.")

    proj_weight = state_dict[proj_key]
    embedding_dim = int(proj_weight.shape[0])
    patch_size = int(proj_weight.shape[2])
    hidden_dim = int(state_dict["class_embed.weight"].shape[1])
    num_classes = int(state_dict["class_embed.bias"].shape[0])

    num_tokens = int(state_dict[pos_key].shape[1])
    pos_enc_size = int(math.sqrt(num_tokens - 1))
    resolution = int(pos_enc_size * patch_size)

    dec_layers = 0
    for key in state_dict:
        if key.startswith("transformer.decoder.layers."):
            layer_num = int(key.split(".")[3])
            dec_layers = max(dec_layers, layer_num + 1)

    arch_key = (embedding_dim, patch_size, resolution)
    model_size = MODEL_ARCHITECTURES.get(arch_key, "unknown")
    return {
        "model_size": model_size,
        "model_name": MODEL_NAMES.get(model_size, f"Unknown {arch_key}"),
        "num_classes": num_classes,
        "resolution": resolution,
        "embedding_dim": embedding_dim,
        "hidden_dim": hidden_dim,
        "patch_size": patch_size,
        "dec_layers": dec_layers,
    }


def build_args_from_variant(variant: str, num_classes: int, resolution: int, infer_shape: tuple[int, int]) -> argparse.Namespace:
    """Build the minimal RF-DETR argument namespace required by ``build_model``."""

    from rfdetr.config import RFDETRBaseConfig, RFDETRLargeConfig, RFDETRMediumConfig, RFDETRNanoConfig, RFDETRSmallConfig

    config_map = {
        "n": RFDETRNanoConfig,
        "s": RFDETRSmallConfig,
        "m": RFDETRMediumConfig,
        "b": RFDETRBaseConfig,
        "l": RFDETRLargeConfig,
    }
    if variant not in config_map:
        raise ValueError(
            f"Unsupported RF-DETR MODEL_VARIANT={variant!r} in export-only mode. "
            "Supported variants: n, s, m, b, l."
        )

    config = config_map[variant](num_classes=num_classes, pretrain_weights=None, device="cpu", resolution=resolution)
    return argparse.Namespace(
        num_classes=config.num_classes,
        grad_accum_steps=1,
        print_freq=10,
        lr=1e-4,
        lr_encoder=1.5e-4,
        batch_size=1,
        weight_decay=1e-4,
        epochs=12,
        lr_drop=11,
        clip_max_norm=0.1,
        lr_vit_layer_decay=0.8,
        lr_component_decay=1.0,
        do_benchmark=False,
        dropout=0.0,
        drop_mode="standard",
        drop_schedule="constant",
        cutoff_epoch=0,
        device="cpu",
        encoder=config.encoder,
        vit_encoder_num_layers=12,
        pretrained_encoder=None,
        pretrain_weights=None,
        pretrain_exclude_keys=None,
        pretrain_keys_modify_to_load=None,
        pretrained_distiller=None,
        window_block_indexes=None,
        drop_path=0.0,
        out_feature_indexes=config.out_feature_indexes,
        projector_scale=config.projector_scale,
        hidden_dim=config.hidden_dim,
        dec_layers=config.dec_layers,
        patch_size=config.patch_size,
        num_windows=config.num_windows,
        sa_nheads=config.sa_nheads,
        ca_nheads=config.ca_nheads,
        dec_n_points=config.dec_n_points,
        bbox_reparam=config.bbox_reparam,
        lite_refpoint_refine=config.lite_refpoint_refine,
        layer_norm=config.layer_norm,
        resolution=config.resolution,
        group_detr=config.group_detr,
        gradient_checkpointing=config.gradient_checkpointing,
        positional_encoding_size=config.positional_encoding_size,
        ia_bce_loss=config.ia_bce_loss,
        cls_loss_coef=config.cls_loss_coef,
        segmentation_head=config.segmentation_head,
        mask_downsample_ratio=config.mask_downsample_ratio,
        num_queries=int(getattr(config, "num_queries", 300)),
        num_select=int(getattr(config, "num_select", 300)),
        encoder_only=False,
        backbone_only=False,
        two_stage=config.two_stage,
        use_cls_token=False,
        position_embedding="sine",
        freeze_encoder=False,
        rms_norm=False,
        backbone_lora=False,
        force_no_pretrain=False,
        aux_loss=True,
        dim_feedforward=2048,
        decoder_norm="LN",
        freeze_batch_norm=False,
        set_cost_class=2.0,
        set_cost_bbox=5.0,
        set_cost_giou=2.0,
        bbox_loss_coef=5.0,
        giou_loss_coef=2.0,
        focal_alpha=0.25,
        sum_group_losses=False,
        use_varifocal_loss=False,
        use_position_supervised_loss=False,
        amp=False,
        dataset_file="coco",
        coco_path=None,
        dataset_dir=None,
        square_resize_div_64=False,
        output_dir="output",
        dont_save_weights=False,
        checkpoint_interval=10,
        seed=42,
        resume="",
        start_epoch=0,
        eval=False,
        use_ema=False,
        ema_decay=0.9997,
        ema_tau=0,
        num_workers=2,
        world_size=1,
        dist_url="env://",
        sync_bn=False,
        fp16_eval=False,
        multi_scale=False,
        expanded_scales=False,
        do_random_resize_via_padding=False,
        warmup_epochs=1,
        lr_scheduler="step",
        lr_min_factor=0.0,
        early_stopping=False,
        early_stopping_patience=10,
        early_stopping_min_delta=0.001,
        early_stopping_use_ema=False,
        subcommand=None,
        shape=infer_shape,
    )


def build_rfdetr_model(state_dict: dict[str, Any], detected: dict[str, Any], variant: str, infer_shape: tuple[int, int]) -> tuple[torch.nn.Module, int]:
    """Instantiate an RF-DETR model and load checkpoint weights."""

    from rfdetr.models import build_model

    args = build_args_from_variant(variant=variant, num_classes=int(detected["num_classes"]) - 1, resolution=int(detected["resolution"]), infer_shape=infer_shape)
    model = build_model(args)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected RF-DETR checkpoint keys during export: {unexpected[:10]}")
    if missing and any(not key.endswith("num_batches_tracked") for key in missing):
        print(f"Warning: RF-DETR loaded with missing keys: {missing[:10]}")
    model = copy.deepcopy(model).eval().cpu()
    if hasattr(model, "export"):
        model.export()
    return model, int(args.num_select)


def export_rfdetr(config: ExportConfig) -> list[Path]:
    """Export RF-DETR checkpoint to ONNX, OpenVINO IR and/or TensorRT."""

    state_dict, checkpoint_metadata = load_state_dict(config.source_path)
    detected = detect_architecture(state_dict)
    resolved_variant = config.model_variant or str(detected["model_size"]).lower()
    if detected["model_size"] != "unknown" and config.model_variant and resolved_variant != detected["model_size"]:
        raise RuntimeError(
            f"MODEL_VARIANT={config.model_variant!r} does not match checkpoint architecture {detected['model_size']!r}."
        )
    if resolved_variant == "unknown":
        raise RuntimeError("Failed to detect RF-DETR architecture. Set MODEL_VARIANT explicitly.")

    infer_shape = (int(detected["resolution"]), int(detected["resolution"])) if config.shape is None else (int(config.shape[0]), int(config.shape[1]))
    model, num_select = build_rfdetr_model(state_dict=state_dict, detected=detected, variant=resolved_variant, infer_shape=infer_shape)

    sample = torch.zeros(config.batch_size, 3, infer_shape[0], infer_shape[1], dtype=torch.float32)
    dynamic_axes: dict[str, dict[int, str]] | None = None
    if config.dynamic_batch:
        dynamic_axes = {
            "input": {0: "batch"},
            "dets": {0: "batch"},
            "labels": {0: "batch"},
        }

    config.output_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 72)
    print("RF-DETR export")
    print("=" * 72)
    print(f"Source:      {config.source_path}")
    print(f"Output dir:  {config.output_dir}")
    print(f"Target:      {config.export_target}")
    print(f"Variant:     {resolved_variant}")
    print(f"Input size:  {infer_shape[0]}x{infer_shape[1]}")

    requested_targets = expand_export_target(config.export_target)
    created_paths: list[Path] = []

    onnx_path = config.output_dir / "inference_model.onnx"
    torch.onnx.export(
        model,
        sample,
        str(onnx_path),
        input_names=["input"],
        output_names=["dets", "labels"],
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
            print(f"Warning: RF-DETR ONNX simplification failed, keeping raw graph. Reason: {exc}")
    if config.fp16:
        try:
            onnx_path = convert_onnx_to_fp16(onnx_path, verbose=config.verbose)
        except Exception as exc:
            raise RuntimeError(f"RF-DETR FP16 ONNX conversion failed: {exc}") from exc
    created_paths.append(onnx_path)
    print(f"  ONNX: {onnx_path}")

    metadata = {
        "family": "rfdetr",
        "variant": resolved_variant,
        "input_name": "input",
        "output_names": ["dets", "labels"],
        "resolution": list(infer_shape),
        "batch_size": config.batch_size,
        "num_select": num_select,
        "class_names": list(checkpoint_metadata.get("class_names") or []),
        "source_checkpoint": str(config.source_path),
    }

    if "openvino" in requested_targets:
        openvino_output = config.output_dir / "openvino"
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
        engine_path = config.output_dir / f"{onnx_path.stem}.engine"
        created_paths.append(
            build_trt_engine(
                onnx_path=onnx_path,
                engine_path=engine_path,
                fp16=config.fp16,
                verbose=config.verbose,
                workspace_mb=config.trt_workspace_mb,
            )
        )
        print(f"  TensorRT: {engine_path}")

    return created_paths
