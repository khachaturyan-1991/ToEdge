"""SDK container management (status, package upload, build, cancel, remove) without UI code."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from app.core.docker_runner import (
    check_docker_daemon,
    check_vendor_image,
    is_docker_gpu_available,
    list_installed_vendor_versions,
    remove_vendor_images,
)
from app.core.image_builder import (
    DEFAULT_AXELERA_SDK_VERSION,
    DEFAULT_DX_COM_VERSION,
    DEFAULT_NXP_NEUTRON_SDK_VERSION,
    ImageBuildJob,
    NXP_NEUTRON_SDK_VERSIONS,
    SUPPORTED_SDK_VERSIONS,
    available_disk_gb,
    cancel_active_build,
    configure_qaihub_token,
    extract_hailo_wheel_version,
    extract_qualcomm_zip_version,
    find_hailo_wheels,
    find_qualcomm_zips,
    get_active_build_job,
)
from app.core.onnx_profiler import onnx_context_dir, onnx_docker_image
from app.core.upload_limits import ensure_free_disk_space, max_sdk_archive_bytes, validate_zip_or_wheel_archive
from app.vendors import get_vendor_adapters
from app.vendors.qaihub import QAIHUB_TOKEN_VOLUME

ONNX_SLUG = "onnx"

# Vendors whose SDK is a licensed package the user must upload: slug -> (extension, build arg)
_PACKAGES: dict[str, tuple[str, str]] = {"qualcomm": ("zip", "QAIRT_ZIP"), "hailo": ("whl", "HAILO_WHL")}

_GUARD = Lock()
_LATEST_BUILDS: dict[str, ImageBuildJob] = {}


@dataclass(frozen=True)
class SdkTarget:
    slug: str
    title: str
    subtitle: str
    icon: str
    repo: str
    default_tag: str
    context_dir: Path
    package_ext: str | None
    image_for_version: object  # Callable[[str], str]


def sdk_targets() -> dict[str, SdkTarget]:
    """Every buildable SDK image: one per enabled vendor plus the ONNX utilities container."""
    targets: dict[str, SdkTarget] = {}
    for slug, adapter in get_vendor_adapters().items():
        if not adapter.enabled:
            continue
        targets[slug] = SdkTarget(
            slug=slug,
            title=adapter.card_title,
            subtitle=adapter.name,
            icon=adapter.icon,
            repo=adapter.image_repo(),
            default_tag=adapter.docker_image(),
            context_dir=adapter.cmon_dir.parent,
            package_ext=_PACKAGES.get(slug, (None, None))[0],
            image_for_version=adapter.image_for_version,
        )
    onnx_tag = onnx_docker_image()
    onnx_repo = onnx_tag.rsplit(":", 1)[0]
    targets[ONNX_SLUG] = SdkTarget(
        slug=ONNX_SLUG,
        title="ONNX Utilities",
        subtitle="Model profiling, simplification and layer-noise analysis",
        icon="construction",
        repo=onnx_repo,
        default_tag=onnx_tag,
        context_dir=onnx_context_dir(),
        package_ext=None,
        image_for_version=lambda v, repo=onnx_repo: f"{repo}:{v}",
    )
    return targets


def _detected_package(target: SdkTarget) -> str | None:
    if target.slug == "qualcomm":
        found = find_qualcomm_zips(target.context_dir)
    elif target.slug == "hailo":
        found = find_hailo_wheels(target.context_dir)
    else:
        return None
    return found[-1].name if found else None


def _package_version(target: SdkTarget, package_name: str) -> str:
    if target.slug == "qualcomm":
        return extract_qualcomm_zip_version(package_name)
    return extract_hailo_wheel_version(package_name)


def build_target_tag(target: SdkTarget, version: str | None = None) -> tuple[str, dict[str, str]]:
    """Return the image tag the next build produces and its Docker build args."""
    if target.package_ext:
        package = _detected_package(target)
        if not package:
            raise ValueError(f"Upload the {target.title} SDK package (.{target.package_ext}) first.")
        build_arg = _PACKAGES[target.slug][1]
        buildargs = {build_arg: package}
        if target.slug == "hailo" and is_docker_gpu_available():
            buildargs["BASE_IMAGE"] = "nvidia/cuda:12.5.1-cudnn-runtime-ubuntu22.04"
        return target.image_for_version(_package_version(target, package)), buildargs
    if target.slug == "nxp":
        chosen = (
            str(version if version is not None else (os.environ.get("EIQ_NEUTRON_SDK_VERSION") or "")).strip()
            or DEFAULT_NXP_NEUTRON_SDK_VERSION
        )
        if chosen not in SUPPORTED_SDK_VERSIONS["nxp"] or chosen == "1.0":
            raise ValueError(
                f"Unsupported NXP Neutron SDK version '{chosen}'. "
                f"Expected one of: {', '.join(NXP_NEUTRON_SDK_VERSIONS)}."
            )
        return target.image_for_version(chosen), {"EIQ_NEUTRON_SDK_VERSION": chosen}
    if target.slug == "deepx":
        version_dx = (os.environ.get("DX_COM_VERSION") or "").strip() or DEFAULT_DX_COM_VERSION
        return target.default_tag, {"DX_COM_VERSION": version_dx}
    if target.slug == "axelera":
        version_ax = (os.environ.get("AXELERA_SDK_VERSION") or "").strip() or DEFAULT_AXELERA_SDK_VERSION
        return target.default_tag, {"AXELERA_SDK_VERSION": version_ax}
    return target.default_tag, {}


def _build_snapshot(slug: str) -> dict | None:
    with _GUARD:
        job = _LATEST_BUILDS.get(slug)
    job = get_active_build_job(slug) or job
    if job is None:
        return None
    return {
        "tag": job.tag,
        "status": job.status,
        "error": job.error,
        "logs": "".join(list(job.logs)),
    }


def sdk_status(target: SdkTarget) -> dict:
    installed = list_installed_vendor_versions(target.repo)
    ready = bool(installed) or check_vendor_image(target.default_tag) is None
    package = _detected_package(target)
    next_tag: str | None
    try:
        next_tag = build_target_tag(target)[0]
    except ValueError:
        next_tag = None
    return {
        "slug": target.slug,
        "title": target.title,
        "subtitle": target.subtitle,
        "icon": target.icon,
        "repo": target.repo,
        "ready": ready,
        "installed_versions": installed,
        "available_versions": list(NXP_NEUTRON_SDK_VERSIONS) if target.slug == "nxp" else [],
        "default_version": DEFAULT_NXP_NEUTRON_SDK_VERSION if target.slug == "nxp" else None,
        "package": {
            "required": target.package_ext is not None,
            "extension": target.package_ext,
            "detected": package,
        },
        "next_build_tag": next_tag,
        "build": _build_snapshot(target.slug),
        "supports_token": target.slug == "qaihub",
    }


def environment_status() -> dict:
    """Host facts the install page shows: Docker reachability and free disk space."""
    try:
        free_gb = round(available_disk_gb("/workspace"), 1)
    except Exception:
        free_gb = None
    return {"docker_error": check_docker_daemon(), "free_disk_gb": free_gb}


def package_upload_limit() -> int:
    return max_sdk_archive_bytes()


def new_package_staging(target: SdkTarget, filename: str) -> tuple[Path, Path]:
    """Return `(partial_path, final_path)` for an SDK package upload into the build context."""
    if target.package_ext is None:
        raise ValueError(f"{target.title} does not take an uploaded SDK package.")
    name = Path(str(filename or "").replace("\\", "/")).name
    if Path(name).suffix.lower() != f".{target.package_ext}":
        raise ValueError(f"Please upload a .{target.package_ext} file.")
    ensure_free_disk_space(target.context_dir)
    target.context_dir.mkdir(parents=True, exist_ok=True)
    return target.context_dir / f".{name}.{uuid4().hex}.part", target.context_dir / name


def publish_package(target: SdkTarget, partial: Path, final: Path) -> dict:
    """Validate the uploaded archive and move it into the build context. Blocking."""
    try:
        validate_zip_or_wheel_archive(partial, kind=target.package_ext or "zip")
        partial.replace(final)
    finally:
        partial.unlink(missing_ok=True)
    return {"package": final.name, "next_build_tag": build_target_tag(target)[0]}


def start_build(target: SdkTarget, version: str | None = None) -> ImageBuildJob:
    """Start an image build on a background thread (a newer build supersedes a running one)."""
    tag, buildargs = build_target_tag(target, version=version)
    job = ImageBuildJob(target.slug, target.context_dir, tag, buildargs=buildargs)
    with _GUARD:
        _LATEST_BUILDS[target.slug] = job
    Thread(target=job.start, name=f"build-{target.slug}", daemon=True).start()
    return job


def cancel_build(slug: str) -> bool:
    return cancel_active_build(slug)


def remove_versions(target: SdkTarget, version: str | None) -> list[str]:
    """Remove one installed version, or every version when `version` is None or 'all'."""
    remove_all = not version or version == "all"
    return remove_vendor_images(
        target.default_tag if remove_all else target.repo,
        None if remove_all else version,
        vendor_slug=target.slug,
    )


def configure_token(target: SdkTarget, token: str) -> None:
    """Store a Qualcomm AI Hub API token in the persistent token volume."""
    if target.slug != "qaihub":
        raise ValueError("Only Qualcomm AI Hub uses an API token.")
    clean = str(token or "").strip()
    if not clean:
        raise ValueError("Enter an API token.")
    installed = list_installed_vendor_versions(target.repo)
    image = target.image_for_version(installed[0]) if installed else target.default_tag
    configure_qaihub_token(clean, image, QAIHUB_TOKEN_VOLUME)
