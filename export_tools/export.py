from __future__ import annotations

"""Export entrypoint for RF-DETR and YOLO checkpoints."""

import argparse
import sys
from pathlib import Path

EXPORT_TOOLS_ROOT = Path(__file__).resolve().parent
if str(EXPORT_TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(EXPORT_TOOLS_ROOT))

from export_tools.common import load_config, validate_config
from export_tools.rfdetr_export import export_rfdetr
from export_tools.yolo_export import export_yolo

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def default_config_path() -> Path:
    """Return the default root-level export config path."""

    return PROJECT_ROOT / "export_config.py"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for config-driven export."""

    parser = argparse.ArgumentParser(description="Export RF-DETR or YOLO checkpoints using export_config.py.")
    parser.add_argument(
        "--config",
        default=str(default_config_path()),
        help="Path to export_config.py. Defaults to the project root config.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate export_config.py and exit without exporting.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run export from the selected config file."""

    args = build_parser().parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()
    config = load_config(config_path)
    errors = validate_config(config)
    if errors:
        for error in errors:
            print(f"[ERROR] {error}")
        return 1
    if args.validate_only:
        print("Export configuration is valid.")
        return 0

    try:
        created_paths = export_rfdetr(config) if config.model_family == "rfdetr" else export_yolo(config, project_root=PROJECT_ROOT)
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1

    print("\nCreated artifacts:")
    for path in created_paths:
        print(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
