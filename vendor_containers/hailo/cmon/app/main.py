from pathlib import Path
import argparse
import json
import yaml

try:
    from .converter import Converter, ROOT, collect_hailo_preflight
except ImportError:
    from app.converter import Converter, ROOT, collect_hailo_preflight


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
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Run Parse -> Optimize -> analyze_noise and generate Hailo Profiler HTML report without compiling .hef.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Print JSON environment preflight summary (Python/TF/DFC versions, RAM, arch, GPU) and exit 0.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if getattr(args, "preflight", False):
        print(json.dumps(collect_hailo_preflight()))
        return
    cfg = load_yaml(args.config)

    converter = Converter(cfg)
    if getattr(args, "analyze_only", False):
        output_path = converter.run_analytics()
    else:
        output_path = converter.run_pipeline()

    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
