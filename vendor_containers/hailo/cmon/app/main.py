from pathlib import Path
import argparse
import yaml

from app.converter import Converter, ROOT


def resolve_config_path(config_path: str | Path) -> Path:
    p = Path(config_path).expanduser()
    if p.is_file():
        return p
    if p.is_absolute():
        for prefix in (Path("/workspace/cmon"), Path("/cmon")):
            try:
                candidate = ROOT / p.relative_to(prefix)
                if candidate.is_file():
                    return candidate
            except ValueError:
                pass
    else:
        candidate = ROOT / p
        if candidate.is_file():
            return candidate
    return p


def load_yaml(config_path: str | Path) -> dict:
    resolved = resolve_config_path(config_path)

    if not resolved.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with resolved.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert ONNX/HAR models to Hailo HEF using a YAML config."
    )

    parser.add_argument(
        "--config",
        "-c",
        default="/workspace/cmon/config.yaml",
        type=Path,
        help="Path to YAML config file.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    output_path = Converter(cfg).run_pipeline()

    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
