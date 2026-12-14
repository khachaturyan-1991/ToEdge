"""ToEdge — NiceGUI pages (landing + vendor config editors)."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from uuid import uuid4
import zipfile

from fastapi import HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, Response, StreamingResponse
from nicegui import app, ui, run
import tempfile

from app.core.analytics import (
    AnalyticsJob,
    _has_local_calibration_data,
    cancel_active_analytics,
    evaluate_analytics_freshness,
    get_active_analytics_job,
    is_vendor_analytics_running,
    load_analytics_state,
    load_analytics_summary,
)
from app.core.calibration_pipeline import (
    ALLOWED_IMAGE_EXTS,
    SYNTHETIC_CALIBRATION_BADGE,
    detect_calibration_source,
)
from app.core.config import get_nested, load_config, save_config, set_nested
from app.core.converter import (
    ConversionJob,
    cancel_active_workspace_run,
    get_export_lock,
    is_vendor_export_running,
    read_active_run_state,
)
from app.core.docker_runner import (
    check_docker_daemon,
    check_vendor_image,
    list_installed_vendor_versions,
    remove_vendor_images,
)
from app.core.history_db import (
    PROJECT_ROOT,
    delete_conversions,
    format_performance_summary,
    get_conversion,
    list_conversions,
    resolve_db_path,
)
from app.core.workspace_paths import is_approved_artifact_path
from app.core.image_builder import (
    DEFAULT_DX_COM_VERSION,
    ImageBuildJob,
    available_disk_gb,
    cancel_active_build,
    configure_qaihub_token,
    extract_hailo_wheel_version,
    extract_qualcomm_zip_version,
    find_hailo_wheels,
    find_qualcomm_zips,
    get_active_build_job,
    is_supported_sdk_version,
)
from app.core.model_inputs import inspect_inputs, local_model_path
from app.core.upload_limits import (
    ensure_free_disk_space,
    get_upload_item_size,
    max_onnx_upload_bytes,
    max_sdk_archive_bytes,
    validate_saved_file_size,
    validate_zip_or_wheel_archive,
)
from app.core.onnx_profiler import (
    format_param_bytes,
    is_local_onnxsim_available,
    onnx_context_dir,
    onnx_docker_image,
    run_onnx_profiler,
)
from app.ui.components import (
    format_metric_provenance_details,
    inject_theme,
    render_breadcrumb,
    render_config_form,
    render_header,
    render_vendor_grid,
)
from app.vendors import build_vendor_registry
from app.vendors.qaihub import QAIHUB_TOKEN_VOLUME


VENDORS: dict[str, dict] = build_vendor_registry()


def _autoscroll_log_textarea(widget: ui.textarea, text: str) -> None:
    """Update a log textarea and scroll its native <textarea> to the bottom when new content arrives."""
    if getattr(widget, "value", None) == text:
        return
    widget.set_value(text)
    wid = getattr(widget, "id", None)
    if wid is None:
        return
    try:
        ui.run_javascript(
            f"requestAnimationFrame(() => {{ "
            f"const root = typeof getHtmlElement === 'function' ? getHtmlElement({wid}) : document.getElementById('c' + {wid}); "
            f"const ta = root ? (root.tagName === 'TEXTAREA' ? root : root.querySelector('textarea')) : null; "
            f"if (ta) {{ ta.scrollTop = ta.scrollHeight; }} "
            f"}});"
        )
    except Exception:
        pass


@ui.page("/")
def landing_page():
    """Vendor selection — the first thing users see."""
    inject_theme()
    render_header()
    with ui.element("div").classes("page-container"):
        ui.label("Select a Vendor").classes("page-title landing-title")
        ui.label("Choose the target edge platform for your model conversion.").classes("page-subtitle landing-subtitle")
        render_vendor_grid(VENDORS)


@ui.page("/install")
def install_sdks_page(vendor: str | None = None):
    """Single-page vendor SDK container installer and status dashboard."""
    selected_vendor = str(vendor or "").strip().lower()
    inject_theme()
    render_header()
    with ui.element("div").classes("page-container"):
        render_breadcrumb("Install SDKs")
        ui.label("Install SDKs").classes("page-title")
        ui.label(
            "Build and manage local vendor SDK containers required for model conversion."
        ).classes("page-subtitle")

        free_gb = available_disk_gb("/workspace")
        ui.label(f"● Available disk space: {free_gb:.1f} GB free").classes(
            "save-indicator saved"
        )
        daemon_err = check_docker_daemon()
        if daemon_err:
            ui.label(daemon_err).classes("text-negative text-sm q-mb-md").props("role=alert")

        build_jobs: dict[str, ImageBuildJob | None] = {
            **{slug: get_active_build_job(slug) for slug in VENDORS},
            "onnx": get_active_build_job("onnx"),
        }
        log_widgets: dict[str, ui.textarea] = {}

        def refresh_build_logs():
            for s, job in build_jobs.items():
                if job is not None and s in log_widgets:
                    _autoscroll_log_textarea(log_widgets[s], "".join(list(job.logs)))

        def _format_ready_pill(repo: str, versions: list[str], fallback_tag: str, ready: bool) -> str:
            if versions:
                return f"● Ready ({repo}: {', '.join(versions)})"
            if ready:
                return f"● Ready ({fallback_tag})"
            return "▲ Not installed"

        def _render_vendor_install_card(slug: str, info: dict) -> None:
            adapter = info["adapter"]
            vendor_dir = adapter.cmon_dir.parent
            image_repo = adapter.image_repo()
            image_tag = adapter.docker_image()
            installed_versions = list_installed_vendor_versions(image_repo)
            is_ready = bool(installed_versions) or (check_vendor_image(image_tag) is None)

            qualcomm_zip_state = {"name": ""}
            hailo_whl_state = {"name": ""}
            qaihub_token_input = None
            qaihub_token_status = None
            qaihub_save_btn = None

            def _can_enable_install() -> bool:
                if slug == "qualcomm":
                    return bool(qualcomm_zip_state["name"])
                if slug == "hailo":
                    return bool(hailo_whl_state["name"])
                return True

            card_classes = "tactile-card" + (" install-card--focused" if slug == selected_vendor else "")
            with ui.element("div").classes(card_classes).props(f'id="install-card-{slug}"'):
                with ui.row().classes("items-center justify-between w-full q-mb-md"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon(info["icon"]).style("font-size:1.5rem; color:var(--accent);")
                        ui.label(f"{info['name']} ({adapter.name})").style(
                            "font-size:1.1rem; font-weight:600; color:var(--text-primary);"
                        )
                    status_pill = ui.label(
                        _format_ready_pill(image_repo, installed_versions, image_tag, is_ready)
                    ).classes(
                        "save-indicator saved" if is_ready else "save-indicator missing"
                    ).style("margin-bottom:0;")

                installed_summary_lbl = ui.label(
                    f"Installed versions: {', '.join(f'{image_repo}:{v}' for v in installed_versions)}"
                    if installed_versions
                    else "Installed versions: none"
                ).classes("config-field-help q-mb-sm")

                if slug == "qualcomm":
                    existing_zips = find_qualcomm_zips(vendor_dir)
                    if existing_zips:
                        qualcomm_zip_state["name"] = existing_zips[-1].name

                    with ui.element("div").classes("config-field"):
                        with ui.element("label").classes("config-field-label"):
                            ui.label("Qualcomm QAIRT SDK (.zip)")
                        with ui.element("div").classes("config-field-control"):
                            async def upload_qualcomm_zip(event):
                                zip_uploader.disable()
                                zip_btn.disable()
                                tmp_dest: Path | None = None
                                try:
                                    fname = Path(event.file.name.replace("\\", "/")).name
                                    if Path(fname).suffix.lower() != ".zip":
                                        raise ValueError("Please upload a .zip file.")
                                    pre_sz = get_upload_item_size(event.file)
                                    if pre_sz is not None and pre_sz > max_sdk_archive_bytes():
                                        raise ValueError("Uploaded .zip archive exceeds maximum allowed size.")
                                    ensure_free_disk_space(vendor_dir, required_bytes=pre_sz or 0)
                                    vendor_dir.mkdir(parents=True, exist_ok=True)
                                    dest = vendor_dir / fname
                                    tmp_dest = vendor_dir / f".{fname}.{uuid4().hex}.part"
                                    await event.file.save(tmp_dest)
                                    await run.io_bound(
                                        validate_zip_or_wheel_archive,
                                        tmp_dest,
                                        kind="zip",
                                    )
                                    tmp_dest.replace(dest)
                                    qualcomm_zip_state["name"] = fname
                                    zip_ver = extract_qualcomm_zip_version(fname)
                                    target_img = adapter.image_for_version(zip_ver)
                                    zip_status.set_text(
                                        f"Uploaded archive: {fname} → image tag {target_img} (click 'Install' below to build container)"
                                    )
                                    zip_status.classes(replace="text-sm text-positive")
                                    build_status.set_text(f"Archive ready — click 'Install' to build {target_img}")
                                    build_status.classes(replace="text-sm text-warning")
                                    if get_active_build_job(slug) is None:
                                        install_btn.enable()
                                except Exception as exc:
                                    zip_status.set_text(f"Archive upload failed: {exc}")
                                    zip_status.classes(replace="text-sm text-negative")
                                finally:
                                    if tmp_dest is not None and tmp_dest.exists():
                                        try:
                                            tmp_dest.unlink()
                                        except OSError:
                                            pass
                                    zip_uploader.reset()
                                    zip_uploader.enable()
                                    zip_btn.enable()

                            zip_uploader = (
                                ui.upload(
                                    label="Upload QAIRT SDK .zip",
                                    auto_upload=True,
                                    on_upload=upload_qualcomm_zip,
                                )
                                .props("accept=.zip")
                                .style("display:none")
                            )
                            zip_input = (
                                ui.element("input")
                                .props('type="file" accept=".zip"')
                                .style("display:none")
                            )
                            zip_input.on(
                                "change",
                                js_handler=(
                                    f"(e) => {{ const inp = e.target; const u = getElement({zip_uploader.id}); "
                                    f"if (u && u.$refs.qRef && inp.files.length) {{ u.$refs.qRef.addFiles(Array.from(inp.files)); }} "
                                    f"inp.value = ''; }}"
                                ),
                            )
                            zip_btn = (
                                ui.button("Choose QAIRT SDK archive (.zip)", icon="upload_file")
                                .props("outline color=primary")
                                .on("click", js_handler=f"() => getHtmlElement({zip_input.id}).click()")
                            )
                            initial_zip_ver = (
                                extract_qualcomm_zip_version(qualcomm_zip_state["name"])
                                if qualcomm_zip_state["name"]
                                else ""
                            )
                            zip_status = ui.label(
                                (
                                    f"Detected archive: {qualcomm_zip_state['name']} → image tag {adapter.image_for_version(initial_zip_ver)}"
                                    + ("" if is_ready else " (not built yet — click 'Install' below)")
                                )
                                if qualcomm_zip_state["name"]
                                else "Upload QAIRT SDK .zip (e.g. v2.45.0.260326.zip) to enable installation."
                            ).classes("text-sm")
                            ui.label(
                                "The Qualcomm image version tag is automatically derived from the uploaded .zip filename (saved locally to vendor_containers/qualcomm/)."
                            ).classes("config-field-help")

                elif slug == "hailo":
                    existing_whls = find_hailo_wheels(vendor_dir)
                    if existing_whls:
                        hailo_whl_state["name"] = existing_whls[-1].name

                    with ui.element("div").classes("config-field"):
                        with ui.element("label").classes("config-field-label"):
                            ui.label("Hailo DFC Wheel (.whl)")
                        with ui.element("div").classes("config-field-control"):
                            async def upload_hailo_whl(event):
                                whl_uploader.disable()
                                whl_btn.disable()
                                tmp_dest: Path | None = None
                                try:
                                    fname = Path(event.file.name.replace("\\", "/")).name
                                    if Path(fname).suffix.lower() != ".whl":
                                        raise ValueError("Please upload a .whl file.")
                                    pre_sz = get_upload_item_size(event.file)
                                    if pre_sz is not None and pre_sz > max_sdk_archive_bytes():
                                        raise ValueError("Uploaded .whl file exceeds maximum allowed size.")
                                    ensure_free_disk_space(vendor_dir, required_bytes=pre_sz or 0)
                                    vendor_dir.mkdir(parents=True, exist_ok=True)
                                    dest = vendor_dir / fname
                                    tmp_dest = vendor_dir / f".{fname}.{uuid4().hex}.part"
                                    await event.file.save(tmp_dest)
                                    await run.io_bound(
                                        validate_zip_or_wheel_archive,
                                        tmp_dest,
                                        kind="whl",
                                    )
                                    tmp_dest.replace(dest)
                                    hailo_whl_state["name"] = fname
                                    whl_ver = extract_hailo_wheel_version(fname)
                                    target_img = adapter.image_for_version(whl_ver)
                                    whl_status.set_text(
                                        f"Uploaded wheel: {fname} → image tag {target_img} (click 'Install' below to build container)"
                                    )
                                    whl_status.classes(replace="text-sm text-positive")
                                    build_status.set_text(f"Wheel ready — click 'Install' to build {target_img}")
                                    build_status.classes(replace="text-sm text-warning")
                                    if get_active_build_job(slug) is None:
                                        install_btn.enable()
                                except Exception as exc:
                                    whl_status.set_text(f"Wheel upload failed: {exc}")
                                    whl_status.classes(replace="text-sm text-negative")
                                finally:
                                    if tmp_dest is not None and tmp_dest.exists():
                                        try:
                                            tmp_dest.unlink()
                                        except OSError:
                                            pass
                                    whl_uploader.reset()
                                    whl_uploader.enable()
                                    whl_btn.enable()

                            whl_uploader = (
                                ui.upload(
                                    label="Upload Hailo SDK .whl",
                                    auto_upload=True,
                                    on_upload=upload_hailo_whl,
                                )
                                .props("accept=.whl")
                                .style("display:none")
                            )
                            whl_input = (
                                ui.element("input")
                                .props('type="file" accept=".whl"')
                                .style("display:none")
                            )
                            whl_input.on(
                                "change",
                                js_handler=(
                                    f"(e) => {{ const inp = e.target; const u = getElement({whl_uploader.id}); "
                                    f"if (u && u.$refs.qRef && inp.files.length) {{ u.$refs.qRef.addFiles(Array.from(inp.files)); }} "
                                    f"inp.value = ''; }}"
                                ),
                            )
                            whl_btn = (
                                ui.button("Choose Hailo SDK wheel (.whl)", icon="upload_file")
                                .props("outline color=primary")
                                .on("click", js_handler=f"() => getHtmlElement({whl_input.id}).click()")
                            )
                            initial_whl_ver = (
                                extract_hailo_wheel_version(hailo_whl_state["name"])
                                if hailo_whl_state["name"]
                                else ""
                            )
                            whl_status = ui.label(
                                (
                                    f"Detected wheel: {hailo_whl_state['name']} → image tag {adapter.image_for_version(initial_whl_ver)}"
                                    + ("" if is_ready else " (not built yet — click 'Install' below)")
                                )
                                if hailo_whl_state["name"]
                                else "Upload hailo_dataflow_compiler-*.whl to enable installation."
                            ).classes("text-sm")
                            ui.label(
                                "The Hailo image version tag is automatically derived from the uploaded .whl filename."
                            ).classes("config-field-help")

                elif slug == "nxp":
                    ui.label(
                        "Installs TensorFlow, LiteRT, and onnx2tf inside an isolated Ubuntu container for ONNX → SavedModel → INT8/FP16 .tflite quantization."
                    ).classes("config-field-help q-mb-md")

                elif slug == "deepx":
                    ui.label(
                        "Installs DEEPX Model Compiler (dx-com / dxcom) inside an isolated Ubuntu linux/amd64 container for ONNX → INT8 .dxnn NPU compilation."
                    ).classes("config-field-help q-mb-md")

                elif slug == "qaihub":
                    with ui.element("div").classes("config-field"):
                        with ui.element("label").classes("config-field-label"):
                            ui.label("AI Hub API Token")
                        with ui.element("div").classes("config-field-control"):
                            qaihub_token_input = ui.input(
                                password=True,
                                password_toggle_button=True,
                                placeholder="Paste your Qualcomm AI Hub API token",
                            ).props("outlined dense").classes("w-full")
                            qaihub_token_status = ui.label(
                                "Token is stored inside the persistent ~/.qai_hub Docker volume (never saved in .env or config.yaml)."
                            ).classes("config-field-help")

                            async def save_qaihub_token_only():
                                tok = str(qaihub_token_input.value or "").strip()
                                if not tok:
                                    qaihub_token_status.set_text("Enter an API token first.")
                                    qaihub_token_status.classes(replace="text-sm text-negative")
                                    return
                                qaihub_save_btn.disable()
                                qaihub_token_status.set_text("Configuring qai-hub token in persistent volume…")
                                qaihub_token_status.classes(replace="text-sm")
                                try:
                                    await run.io_bound(
                                        configure_qaihub_token,
                                        tok,
                                        image_tag,
                                        QAIHUB_TOKEN_VOLUME,
                                    )
                                    qaihub_token_input.set_value("")
                                    qaihub_token_status.set_text("● API token configured in persistent ~/.qai_hub volume.")
                                    qaihub_token_status.classes(replace="text-sm text-positive")
                                except Exception as exc:
                                    qaihub_token_status.set_text(f"Token configuration failed: {exc}")
                                    qaihub_token_status.classes(replace="text-sm text-negative")
                                finally:
                                    qaihub_save_btn.enable()

                            qaihub_save_btn = (
                                ui.button("Save Token", icon="vpn_key", on_click=save_qaihub_token_only)
                                .props("outline color=primary")
                                .classes("q-mt-xs")
                            )
                            qaihub_save_btn.set_enabled(is_ready)

                active_job = build_jobs.get(slug)
                with ui.row().classes("items-center justify-between w-full q-mt-md"):
                    build_status = ui.label(
                        f"Installing {active_job.tag}…"
                        if active_job is not None
                        else ("Installed" if is_ready else "")
                    ).classes("text-sm")
                    with ui.row().classes("items-center gap-3"):
                        open_btn = ui.button(
                            f"Open {info['name']} Converter →",
                            on_click=lambda: ui.navigate.to(f"/vendor/{slug}"),
                        ).props("outline color=positive")
                        open_btn.set_visibility(is_ready)

                        remove_btn = ui.button("Remove", icon="delete").props("outline color=negative")
                        remove_btn.set_visibility(is_ready)

                        cancel_btn = ui.button("Cancel", icon="stop").props("outline color=negative")

                        install_btn = ui.button(
                            "Install / Build Version" if is_ready else "Install",
                            icon="build",
                        ).props("color=primary")
                        if active_job is not None:
                            install_btn.disable()
                            cancel_btn.enable()
                        else:
                            cancel_btn.disable()
                            if not _can_enable_install():
                                install_btn.disable()

                with ui.expansion(
                    "Build log", icon="terminal", value=(active_job is not None)
                ).classes("w-full q-mt-sm") as build_log_expansion:
                    log_widgets[slug] = (
                        ui.textarea(
                            value="".join(list(active_job.logs)) if active_job is not None else ""
                        )
                        .props("readonly outlined")
                        .classes("w-full log-output-textarea")
                    )

                with ui.dialog() as remove_dialog, ui.element("div").classes("tactile-card history-confirm-dialog"):
                    remove_title = ui.label(f"Remove {info['name']} SDK?").style(
                        "font-size:1.05rem; font-weight:600; color:var(--text-primary); margin-bottom:8px;"
                    )
                    remove_desc = ui.label(
                        "This will delete the selected local Docker image(s) for this vendor to free disk space."
                    ).classes("config-field-help q-mb-sm")
                    remove_ver_select = (
                        ui.select(options={"all": "All installed versions"}, value="all")
                        .props("outlined dense")
                        .classes("w-full q-mb-md")
                    )
                    with ui.row().classes("items-center justify-end w-full gap-3"):
                        ui.button("Cancel", on_click=remove_dialog.close).props("outline color=primary")
                        confirm_remove_btn = ui.button("Remove SDK", icon="delete").props("color=negative")

                async def open_remove_dialog():
                    vers = list_installed_vendor_versions(image_repo)
                    if len(vers) > 1:
                        opts = {"all": f"All installed versions ({len(vers)})"}
                        for v in vers:
                            opts[v] = f"{image_repo}:{v}"
                        remove_ver_select.options = opts
                        remove_ver_select.value = "all"
                        remove_ver_select.update()
                        remove_ver_select.set_visibility(True)
                        remove_desc.set_text(
                            "Choose a specific version or remove all installed Docker images for this vendor."
                        )
                    elif len(vers) == 1:
                        remove_ver_select.options = {vers[0]: f"{image_repo}:{vers[0]}"}
                        remove_ver_select.value = vers[0]
                        remove_ver_select.update()
                        remove_ver_select.set_visibility(False)
                        remove_desc.set_text(f"This will remove Docker image {image_repo}:{vers[0]} from your machine.")
                    else:
                        remove_ver_select.options = {"all": image_tag}
                        remove_ver_select.value = "all"
                        remove_ver_select.update()
                        remove_ver_select.set_visibility(False)
                        remove_desc.set_text(f"This will remove Docker image {image_tag} from your machine.")
                    remove_title.set_text(f"Remove {info['name']} SDK?")
                    remove_dialog.open()

                async def execute_remove_sdk():
                    chosen_ver = str(remove_ver_select.value or "all").strip()
                    confirm_remove_btn.disable()
                    remove_btn.disable()
                    install_btn.disable()
                    build_status.set_text("Removing SDK image(s)…")
                    build_status.classes(replace="text-sm")
                    try:
                        removed = await run.io_bound(
                            lambda: remove_vendor_images(
                                image_tag if chosen_ver == "all" else image_repo,
                                None if chosen_ver == "all" else chosen_ver,
                                vendor_slug=slug,
                            )
                        )
                        remove_dialog.close()
                        updated_vers = list_installed_vendor_versions(image_repo)
                        still_ready = bool(updated_vers) or (check_vendor_image(image_tag) is None)
                        status_pill.set_text(_format_ready_pill(image_repo, updated_vers, image_tag, still_ready))
                        status_pill.classes(replace="save-indicator saved" if still_ready else "save-indicator missing")
                        if updated_vers:
                            installed_summary_lbl.set_text(
                                f"Installed versions: {', '.join(f'{image_repo}:{v}' for v in updated_vers)}"
                            )
                        else:
                            installed_summary_lbl.set_text("Installed versions: none")
                        open_btn.set_visibility(still_ready)
                        remove_btn.set_visibility(still_ready)
                        install_btn.set_text("Install / Build Version" if still_ready else "Install")
                        if qaihub_save_btn is not None:
                            qaihub_save_btn.set_enabled(still_ready)
                        if removed:
                            build_status.set_text(f"Removed {', '.join(removed)}")
                            build_status.classes(replace="text-sm text-positive")
                        else:
                            build_status.set_text("No matching SDK images found")
                            build_status.classes(replace="text-sm")
                    except Exception as exc:
                        remove_dialog.close()
                        build_status.set_text(f"Remove failed: {exc}")
                        build_status.classes(replace="text-sm text-negative")
                    finally:
                        confirm_remove_btn.enable()
                        remove_btn.enable()
                        if _can_enable_install():
                            install_btn.enable()

                remove_btn.on_click(open_remove_dialog)
                confirm_remove_btn.on_click(execute_remove_sdk)

                def _sync_vendor_ready_ui(fallback_tag: str, *, force_ready: bool = False) -> bool:
                    updated_vers = list_installed_vendor_versions(image_repo)
                    now_ready = (
                        force_ready
                        or bool(updated_vers)
                        or (check_vendor_image(fallback_tag) is None)
                    )
                    status_pill.set_text(
                        _format_ready_pill(image_repo, updated_vers, fallback_tag, now_ready)
                    )
                    status_pill.classes(
                        replace="save-indicator saved" if now_ready else "save-indicator missing"
                    )
                    if updated_vers:
                        installed_summary_lbl.set_text(
                            f"Installed versions: {', '.join(f'{image_repo}:{v}' for v in updated_vers)}"
                        )
                    elif now_ready:
                        installed_summary_lbl.set_text(f"Installed versions: {fallback_tag}")
                    else:
                        installed_summary_lbl.set_text("Installed versions: none")
                    install_btn.set_text("Install / Build Version" if now_ready else "Install")
                    open_btn.set_visibility(now_ready)
                    remove_btn.set_visibility(now_ready)
                    if qaihub_save_btn is not None:
                        qaihub_save_btn.set_enabled(now_ready)
                    return now_ready

                async def run_sdk_build():
                    buildargs: dict[str, str] = {}
                    target_tag = image_tag
                    if slug == "qualcomm":
                        if not qualcomm_zip_state["name"]:
                            build_status.set_text("Upload a QAIRT .zip archive first.")
                            build_status.classes(replace="text-sm text-negative")
                            return
                        buildargs["QAIRT_ZIP"] = qualcomm_zip_state["name"]
                        zip_ver = extract_qualcomm_zip_version(qualcomm_zip_state["name"])
                        target_tag = adapter.image_for_version(zip_ver)
                    elif slug == "hailo":
                        if not hailo_whl_state["name"]:
                            build_status.set_text("Upload a Hailo .whl file first.")
                            build_status.classes(replace="text-sm text-negative")
                            return
                        buildargs["HAILO_WHL"] = hailo_whl_state["name"]
                        whl_ver = extract_hailo_wheel_version(hailo_whl_state["name"])
                        target_tag = adapter.image_for_version(whl_ver)
                    elif slug == "deepx":
                        buildargs["DX_COM_VERSION"] = (
                            (os.environ.get("DX_COM_VERSION") or "").strip() or DEFAULT_DX_COM_VERSION
                        )

                    install_btn.disable()
                    cancel_btn.enable()
                    build_log_expansion.set_value(True)
                    build_status.set_text(f"Installing {target_tag}…")
                    build_status.classes(replace="text-sm")
                    job = ImageBuildJob(slug, vendor_dir, target_tag, buildargs=buildargs)
                    build_jobs[slug] = job
                    log_widgets[slug].set_value("")
                    try:
                        await run.io_bound(job.start)
                        if build_jobs.get(slug) is not job:
                            return
                        refresh_build_logs()
                        if job.cancelled or job.status == "cancelled":
                            _sync_vendor_ready_ui(target_tag, force_ready=False)
                            build_status.set_text("Installation cancelled.")
                            build_status.classes(replace="text-sm text-warning")
                            return
                        if job.status == "completed":
                            if slug == "qaihub":
                                if qaihub_save_btn is not None:
                                    qaihub_save_btn.enable()
                                if qaihub_token_input is not None and str(qaihub_token_input.value or "").strip():
                                    try:
                                        await run.io_bound(
                                            configure_qaihub_token,
                                            str(qaihub_token_input.value).strip(),
                                            target_tag,
                                            QAIHUB_TOKEN_VOLUME,
                                        )
                                        qaihub_token_input.set_value("")
                                        if qaihub_token_status is not None:
                                            qaihub_token_status.set_text(
                                                "● API token configured in persistent ~/.qai_hub volume."
                                            )
                                            qaihub_token_status.classes(replace="text-sm text-positive")
                                    except Exception as tok_exc:
                                        if qaihub_token_status is not None:
                                            qaihub_token_status.set_text(f"Token setup failed: {tok_exc}")
                                            qaihub_token_status.classes(replace="text-sm text-negative")
                            _sync_vendor_ready_ui(target_tag, force_ready=True)
                            build_status.set_text(f"Installed {target_tag}")
                            build_status.classes(replace="text-sm text-positive")
                        else:
                            _sync_vendor_ready_ui(target_tag, force_ready=False)
                            build_status.set_text(job.error or "Failed")
                            build_status.classes(replace="text-sm text-negative")
                    except Exception as exc:
                        if build_jobs.get(slug) is job and not job.cancelled:
                            _sync_vendor_ready_ui(target_tag, force_ready=False)
                            build_status.set_text(f"Failed: {exc}")
                            build_status.classes(replace="text-sm text-negative")
                    finally:
                        cancel_btn.disable()
                        if _can_enable_install():
                            install_btn.enable()

                async def cancel_sdk_build():
                    cancel_btn.disable()
                    build_status.set_text(f"Cancelling {info['name']} installation…")
                    build_status.classes(replace="text-sm text-warning")
                    active = build_jobs.get(slug)
                    if active is not None:
                        active.cancelled = True
                    await run.io_bound(cancel_active_build, slug)
                    refresh_build_logs()
                    _sync_vendor_ready_ui(image_tag, force_ready=False)
                    build_status.set_text("Installation cancelled.")
                    build_status.classes(replace="text-sm text-warning")
                    if _can_enable_install():
                        install_btn.enable()

                install_btn.on_click(run_sdk_build)
                cancel_btn.on_click(cancel_sdk_build)

        for slug, info in VENDORS.items():
            if not info["enabled"] or info["adapter"] is None:
                continue
            _render_vendor_install_card(slug, info)

        def _render_onnx_utility_card() -> None:
            onnx_tag = onnx_docker_image()
            onnx_repo = onnx_tag.split(":", 1)[0].strip()
            installed_vers = list_installed_vendor_versions(onnx_repo)
            is_ready = bool(installed_vers) or (check_vendor_image(onnx_tag) is None)
            local_onnxsim = is_local_onnxsim_available()

            card_classes = "tactile-card" + (
                " install-card--focused" if (selected_vendor == "onnx" and not is_ready) else ""
            )
            with ui.element("div").classes(card_classes).props('id="install-card-onnx"'):
                with ui.row().classes("items-center justify-between w-full q-mb-md"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon("analytics").style("font-size:1.5rem; color:var(--accent);")
                        ui.label("ONNX Utilities (Profiler & onnxsim Simplifier)").style(
                            "font-size:1.1rem; font-weight:600; color:var(--text-primary);"
                        )
                    onnx_status_pill = ui.label(
                        _format_ready_pill(onnx_repo, installed_vers, onnx_tag, is_ready)
                    ).classes(
                        "save-indicator saved" if is_ready else "save-indicator missing"
                    ).style("margin-bottom:0;")

                ui.label(
                    "Optional helper container (onnx-local:1.0) providing isolated ONNX graph profiling and onnxsim simplification. "
                    + (
                        "Local fallback: onnx inspection + local onnxsim available."
                        if local_onnxsim
                        else "Local fallback: in-process ONNX inspection is always available; install this container to enable onnxsim (.simplified.onnx)."
                    )
                ).classes("config-field-help q-mb-md")

                active_onnx_job = build_jobs.get("onnx")
                with ui.row().classes("items-center justify-between w-full q-mt-md"):
                    onnx_build_status = ui.label(
                        f"Installing {active_onnx_job.tag}…"
                        if active_onnx_job is not None
                        else ("Installed" if is_ready else "")
                    ).classes("text-sm")
                    with ui.row().classes("items-center gap-3"):
                        onnx_remove_btn = ui.button("Remove", icon="delete").props("outline color=negative")
                        onnx_remove_btn.set_visibility(is_ready)
                        onnx_cancel_btn = ui.button("Cancel", icon="stop").props("outline color=negative")
                        onnx_install_btn = ui.button(
                            "Rebuild Utility Container" if is_ready else "Install Utility Container",
                            icon="build",
                        ).props("color=primary")
                        if active_onnx_job is not None:
                            onnx_install_btn.disable()
                            onnx_cancel_btn.enable()
                        else:
                            onnx_cancel_btn.disable()

                with ui.expansion(
                    "Build log", icon="terminal", value=(active_onnx_job is not None)
                ).classes("w-full q-mt-sm") as onnx_log_expansion:
                    log_widgets["onnx"] = (
                        ui.textarea(
                            value="".join(list(active_onnx_job.logs)) if active_onnx_job is not None else ""
                        )
                        .props("readonly outlined")
                        .classes("w-full log-output-textarea")
                    )

                async def run_onnx_build():
                    onnx_install_btn.disable()
                    onnx_cancel_btn.enable()
                    onnx_log_expansion.set_value(True)
                    onnx_build_status.set_text(f"Installing {onnx_tag}…")
                    onnx_build_status.classes(replace="text-sm")
                    job = ImageBuildJob("onnx", onnx_context_dir(), onnx_tag)
                    build_jobs["onnx"] = job
                    log_widgets["onnx"].set_value("")
                    try:
                        await run.io_bound(job.start)
                        if build_jobs.get("onnx") is not job:
                            return
                        refresh_build_logs()
                        updated_vers = list_installed_vendor_versions(onnx_repo)
                        now_ready = (
                            (job.status == "completed")
                            or bool(updated_vers)
                            or (check_vendor_image(onnx_tag) is None)
                        )
                        onnx_status_pill.set_text(
                            _format_ready_pill(onnx_repo, updated_vers, onnx_tag, now_ready)
                        )
                        onnx_status_pill.classes(
                            replace="save-indicator saved" if now_ready else "save-indicator missing"
                        )
                        onnx_install_btn.set_text(
                            "Rebuild Utility Container" if now_ready else "Install Utility Container"
                        )
                        onnx_remove_btn.set_visibility(now_ready)
                        if job.cancelled or job.status == "cancelled":
                            onnx_build_status.set_text("Installation cancelled.")
                            onnx_build_status.classes(replace="text-sm text-warning")
                        elif job.status == "completed":
                            onnx_build_status.set_text(f"Installed {onnx_tag}")
                            onnx_build_status.classes(replace="text-sm text-positive")
                        else:
                            onnx_build_status.set_text(job.error or "Failed")
                            onnx_build_status.classes(replace="text-sm text-negative")
                    except Exception as exc:
                        if build_jobs.get("onnx") is job and not job.cancelled:
                            onnx_build_status.set_text(f"Failed: {exc}")
                            onnx_build_status.classes(replace="text-sm text-negative")
                    finally:
                        onnx_cancel_btn.disable()
                        onnx_install_btn.enable()

                async def cancel_onnx_build():
                    onnx_cancel_btn.disable()
                    onnx_build_status.set_text("Cancelling utility container installation…")
                    onnx_build_status.classes(replace="text-sm text-warning")
                    active = build_jobs.get("onnx")
                    if active is not None:
                        active.cancelled = True
                    await run.io_bound(cancel_active_build, "onnx")
                    refresh_build_logs()
                    onnx_build_status.set_text("Installation cancelled.")
                    onnx_build_status.classes(replace="text-sm text-warning")
                    onnx_install_btn.enable()

                async def remove_onnx_image():
                    onnx_remove_btn.disable()
                    onnx_install_btn.disable()
                    try:
                        removed = await run.io_bound(
                            lambda: remove_vendor_images(onnx_tag, None, vendor_slug="onnx")
                        )
                        updated_vers = list_installed_vendor_versions(onnx_repo)
                        still_ready = bool(updated_vers) or (check_vendor_image(onnx_tag) is None)
                        onnx_status_pill.set_text(_format_ready_pill(onnx_repo, updated_vers, onnx_tag, still_ready))
                        onnx_status_pill.classes(replace="save-indicator saved" if still_ready else "save-indicator missing")
                        onnx_remove_btn.set_visibility(still_ready)
                        onnx_install_btn.set_text("Rebuild Utility Container" if still_ready else "Install Utility Container")
                        onnx_build_status.set_text(f"Removed {', '.join(removed)}" if removed else "No image found")
                    except Exception as exc:
                        onnx_build_status.set_text(f"Remove failed: {exc}")
                        onnx_build_status.classes(replace="text-sm text-negative")
                    finally:
                        onnx_remove_btn.enable()
                        onnx_install_btn.enable()

                onnx_install_btn.on_click(run_onnx_build)
                onnx_cancel_btn.on_click(cancel_onnx_build)
                onnx_remove_btn.on_click(remove_onnx_image)

        _render_onnx_utility_card()

        ui.timer(0.5, refresh_build_logs)
        if selected_vendor in VENDORS:
            target_card_id = f"install-card-{selected_vendor}"
            ui.timer(
                0.15,
                lambda cid=target_card_id: ui.run_javascript(
                    f"const el = document.getElementById({json.dumps(cid)}); "
                    f"if (el) {{ el.scrollIntoView({{ behavior: 'smooth', block: 'center' }}); }}"
                ),
                once=True,
            )


@ui.page("/vendor/{slug}")
def vendor_config_page(slug: str):
    """Single scrollable config editor for a given vendor."""
    inject_theme()
    info = VENDORS.get(slug)
    if not info or not info["enabled"]:
        ui.navigate.to("/")
        return

    adapter = info["adapter"]
    config_path = str(adapter.active_config_path)
    config_load_warning: str | None = None
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        config = load_config(str(adapter.config_template_path))
    except ValueError as exc:
        config_load_warning = f"Active config was malformed ({exc}); loaded default template."
        config = load_config(str(adapter.config_template_path))

    render_header()

    with ui.element("div").classes("page-container"):
        render_breadcrumb(info["name"])
        with ui.element("div").classes("page-header-row"):
            ui.label(f"{info['name']} Configuration").classes("page-title")
            save_label = ui.label("● All changes saved").classes("save-indicator saved")
        ui.label("Edit conversion parameters below. Changes are saved automatically.").classes("page-subtitle")
        if config_load_warning:
            ui.label(config_load_warning).classes("text-warning text-sm q-mb-md").props("role=alert")

        installed_versions = list_installed_vendor_versions(adapter.image_repo())
        saved_docker_ver = str(config.get("docker_version") or "").strip()
        if installed_versions:
            active_docker_ver = (
                saved_docker_ver if saved_docker_ver in installed_versions else installed_versions[0]
            )
            version_options = installed_versions
        else:
            active_docker_ver = saved_docker_ver or adapter.default_image_version()
            version_options = [active_docker_ver]

        if saved_docker_ver != active_docker_ver and installed_versions:
            config["docker_version"] = active_docker_ver
        else:
            config.setdefault("docker_version", active_docker_ver)
        if hasattr(adapter, "apply_config_defaults") and callable(adapter.apply_config_defaults):
            adapter.apply_config_defaults(config, docker_version=active_docker_ver)
        if hasattr(adapter, "on_docker_version_change"):
            adapter.on_docker_version_change(config, active_docker_ver)
        last_known_mtime_ns: int | None = None
        try:
            last_known_mtime_ns = save_config(config, config_path)
        except Exception as exc:
            save_label.set_text(f"▲ Save failed: {exc}")
            save_label.classes(replace="save-indicator missing")

        image_warning = check_vendor_image(adapter.image_for_version(active_docker_ver))
        if image_warning:
            ui.label(image_warning).classes("text-warning text-sm q-mb-md")
        elif not is_supported_sdk_version(slug, active_docker_ver):
            ui.label(
                f"Experimental SDK version '{active_docker_ver}' selected for {info['name']} "
                "(outside the tested baseline)."
            ).classes("text-warning text-sm q-mb-md")

        export_job = None
        terminal_export_message: str | None = None
        analytics_job: AnalyticsJob | None = (
            get_active_analytics_job(slug) if getattr(adapter, "supports_analytics", False) else None
        )
        analytics_status_message: str | None = None
        analytics_status_tone: str = "neutral"
        analytics_was_running: bool = bool(
            analytics_job is not None and analytics_job.status == "running"
        )

        def _safe_notify(message: str, *, notify_type: str = "info") -> None:
            try:
                ui.notify(message, type=notify_type)
            except Exception:
                pass
        initial_model_path = str(config.get("model", {}).get("path", "") or "").strip()
        initial_inputs = (config.get("model", {}) or {}).get("inputs") or []
        if not initial_model_path:
            model_error: str | None = None
        elif initial_inputs:
            model_error = adapter.input_error(initial_inputs)
        else:
            model_error = "Inspecting model inputs…"
        model_profile: dict | None = None
        model_revision = 0

        def missing_required_labels() -> list[str]:
            missing: list[str] = []
            for f in adapter.config_fields:
                if f.get("optional") and not f.get("required", False):
                    continue
                has_explicit = (
                    adapter._has_explicit_key(config, f["key"])
                    if hasattr(adapter, "_has_explicit_key") and callable(adapter._has_explicit_key)
                    else True
                )
                value = get_nested(config, f["key"])
                if value is None and not has_explicit:
                    value = (
                        adapter.default_for_field(f, docker_version=active_docker_ver)
                        if hasattr(adapter, "default_for_field") and callable(adapter.default_for_field)
                        else f.get("default")
                    )
                if value is None or (isinstance(value, str) and not value.strip()):
                    missing.append(f["label"])
            return missing

        def fields_complete() -> bool:
            return len(missing_required_labels()) == 0

        def _has_calibration_data() -> bool:
            if not getattr(adapter, "uses_local_calibration", True):
                return True
            raw_cal = str(get_nested(config, "calibration.directory") or "calibration/").strip() or "calibration/"
            try:
                cal_dir = local_model_path(adapter.cmon_dir, raw_cal)
            except ValueError:
                return False
            return detect_calibration_source(cal_dir) == "uploaded"

        def _should_show_synthetic_badge() -> bool:
            if not getattr(adapter, "uses_local_calibration", True):
                return False
            if _has_calibration_data():
                return bool(
                    export_job is not None
                    and export_job.status == "running"
                    and getattr(export_job, "calibration_source", None) == "synthetic"
                )
            if export_job is not None and getattr(export_job, "calibration_source", None) == "synthetic":
                return True
            current_path = str(config.get("model", {}).get("path", "") or "").strip()
            if not current_path or model_error is not None:
                return False
            try:
                model_file = local_model_path(adapter.cmon_dir, current_path)
            except ValueError:
                return False
            return model_file.is_file()

        def _has_required_model_script() -> bool:
            has_script_field = any(f.get("key") == "optimize.model_script" for f in adapter.config_fields)
            if not has_script_field:
                return True
            raw_script = str(get_nested(config, "optimize.model_script") or "").strip()
            if not raw_script:
                return True
            try:
                script_path = local_model_path(adapter.cmon_dir, raw_script)
            except ValueError:
                return False
            if script_path.is_file() and script_path.stat().st_size > 0:
                return True
            if raw_script == "model_script.alls":
                default_alls = PROJECT_ROOT / "vendor_containers" / "hailo" / "cmon" / "model_script.alls"
                return default_alls.is_file() and default_alls.stat().st_size > 0
            return False

        def get_preflight_error() -> str | None:
            current_path = str(config.get("model", {}).get("path", "") or "").strip()
            if not current_path:
                return "Upload an ONNX model to enable export."
            try:
                model_file = local_model_path(adapter.cmon_dir, current_path)
            except ValueError as exc:
                return str(exc)
            if not model_file.is_file():
                return f"Configured ONNX model not found: {current_path}"
            if model_error:
                return model_error
            missing = missing_required_labels()
            if missing:
                return f"Required fields needed: {', '.join(missing)}"
            cfg_err = (
                adapter.config_error(config)
                if hasattr(adapter, "config_error") and callable(adapter.config_error)
                else None
            )
            if cfg_err:
                return cfg_err
            if not _has_required_model_script():
                return "Upload a Hailo model script (.alls) to enable export."
            selected_ver = str(config.get("docker_version") or "").strip() or active_docker_ver
            img_err = check_vendor_image(adapter.image_for_version(selected_ver))
            if img_err:
                return img_err
            return None

        def _is_export_active() -> bool:
            if export_job is not None and export_job.status == "running":
                return True
            if _has_unreconciled_run():
                return True
            return is_vendor_export_running(slug)

        def _is_analytics_active() -> bool:
            if not getattr(adapter, "supports_analytics", False):
                return False
            if analytics_was_running:
                return True
            if analytics_job is not None and analytics_job.status == "running":
                return True
            return is_vendor_analytics_running(slug)

        def _is_upload_or_export_busy() -> bool:
            return _is_export_active() or _is_analytics_active() or get_export_lock(slug).locked()

        def _has_unreconciled_run() -> bool:
            return read_active_run_state(adapter.cmon_dir) is not None

        def _refresh_analytics_ui() -> None:
            refresh_panel = select_updaters.get("__refresh_analytics_panel__")
            if callable(refresh_panel):
                refresh_panel()

        def update_export_state(preserve_terminal_status: bool = False):
            calibration_badge.set_visibility(_should_show_synthetic_badge())
            refresh_adv = select_updaters.get("__refresh_advanced_state__")
            if callable(refresh_adv):
                refresh_adv()
            _refresh_analytics_ui()
            if _is_export_active():
                export_button.props("color=negative")
                export_button.set_enabled(False)
                cancel_button.set_visibility(True)
                export_status.set_text("Exporting…")
                return
            if _is_analytics_active():
                export_button.props("color=negative")
                export_button.set_enabled(False)
                cancel_button.set_visibility(False)
                export_status.set_text("Running layer noise analysis…")
                return
            if get_export_lock(slug).locked():
                export_button.props("color=negative")
                export_button.set_enabled(False)
                cancel_button.set_visibility(_has_unreconciled_run())
                export_status.set_text("Preparing inputs…")
                return

            cancel_button.set_visibility(_has_unreconciled_run())
            preflight_err = get_preflight_error()
            ready = preflight_err is None
            export_button.props(f'color={"positive" if ready else "negative"}')
            export_button.set_enabled(ready)
            if preflight_err is not None:
                if preserve_terminal_status and terminal_export_message:
                    export_status.set_text(terminal_export_message)
                else:
                    export_status.set_text(preflight_err)
            elif terminal_export_message:
                export_status.set_text(terminal_export_message)
            else:
                export_status.set_text("Ready to export.")

        @ui.refreshable
        def model_details():
            current_path = str(config.get("model", {}).get("path", "") or "").strip()
            has_model = bool(current_path)
            if not has_model and not model_error:
                ui.label(
                    "Upload an .onnx model to inspect input tensor name, shape, and data type."
                ).classes("model-empty-hint")
                return
            if has_model:
                tensors = config.get("model", {}).get("inputs", [])
                rows = [
                    [
                        ("Input name", t["name"]),
                        (
                            "Shape",
                            f"dynamic batch -> {json.dumps(t['shape'])}"
                            if t.get("dynamic_batch")
                            else json.dumps(t["shape"]),
                        ),
                        ("Data type", t["dtype"]),
                    ]
                    for t in tensors
                ] or [[("Input name", ""), ("Shape", ""), ("Data type", "")]]
                for row_fields in rows:
                    with ui.row().classes("w-full"):
                        for label, value in row_fields:
                            with ui.column().classes("gap-1 flex-1"):
                                ui.label(label).classes("config-field-label")
                                ui.input(value=str(value)).props(
                                    'readonly outlined input-class="text-center text-weight-bold"'
                                ).classes("w-full")
                if model_profile and model_profile.get("profile"):
                    prof = model_profile["profile"]
                    params_info = prof.get("params", {}) or {}
                    ops_info = prof.get("ops", {}) or {}
                    val_info = prof.get("validation", {}) or {}
                    total_params = int(params_info.get("total_params", 0))
                    total_bytes = int(params_info.get("total_bytes", 0))
                    total_nodes = int(ops_info.get("total_nodes", 0))
                    op_counts = ops_info.get("op_counts", {}) or {}
                    top_ops = ", ".join(f"{k}: {v}" for k, v in list(op_counts.items())[:4])
                    opsets = val_info.get("opsets", {}) or {}
                    opset_ver = next(iter(opsets.values()), "—")
                    with ui.element("div").classes("model-profile-bar"):
                        ui.label(
                            f"Params: {total_params:,} ({format_param_bytes(total_bytes)})"
                        ).classes("model-profile-pill")
                        ui.label(
                            f"Nodes: {total_nodes:,}" + (f" ({top_ops})" if top_ops else "")
                        ).classes("model-profile-pill")
                        ui.label(f"Opset: {opset_ver}").classes("model-profile-pill")
                    if model_profile.get("simplified_rel_path"):
                        simplified_rel = str(model_profile["simplified_rel_path"])
                        with ui.row().classes("items-center gap-3 q-mt-xs"):
                            ui.label(
                                f"● Simplified model saved: {simplified_rel} (original preserved at {current_path})"
                            ).classes("text-sm text-positive")
                            if simplified_rel != current_path:
                                async def _use_simplified_model(target_rel=simplified_rel):
                                    if _is_export_active():
                                        return
                                    try:
                                        simp_inputs = await run.io_bound(
                                            inspect_inputs,
                                            local_model_path(adapter.cmon_dir, target_rel),
                                        )
                                        await apply_inspection(target_rel, simp_inputs)
                                    except Exception as exc:
                                        nonlocal model_error
                                        model_error = f"Failed to select simplified model: {exc}"
                                        model_details.refresh()

                                ui.button(
                                    "Use simplified model",
                                    icon="check_circle",
                                    on_click=_use_simplified_model,
                                ).props("outline dense color=positive")
                    if model_profile.get("warning"):
                        ui.label(f"▲ {model_profile['warning']}").classes("text-warning text-sm q-mt-xs").props(
                            "role=status"
                        )
            if model_error:
                ui.label(model_error).classes("text-negative").props("role=alert")

        def update_model_picker_ui():
            current_path = str(config.get("model", {}).get("path", "") or "").strip()
            model_pick_btn.set_text("Replace model" if current_path else "Choose ONNX model")
            model_path_label.set_text(current_path if current_path else "No ONNX model selected")
            model_path_label.classes(
                replace="model-picker-path" + ("" if current_path else " empty")
            )

        def _prepare_calibration_locked():
            export_lock = get_export_lock(slug)
            if not export_lock.acquire(blocking=False):
                return
            try:
                cal_dir = adapter.cmon_dir / "calibration"
                images_dir = cal_dir / "images"
                if images_dir.is_dir() and any(
                    p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS for p in images_dir.iterdir()
                ):
                    try:
                        adapter.prepare_calibration(config, dest_dir=cal_dir)
                    except Exception:
                        pass
            finally:
                export_lock.release()

        async def apply_inspection(model_path: str, inputs: list[dict]):
            nonlocal model_error, last_known_mtime_ns
            updated = adapter.sync_config_with_inputs(config, model_path, inputs)
            try:
                last_known_mtime_ns = save_config(updated, config_path)
                save_label.set_text("● All changes saved")
                save_label.classes(replace="save-indicator saved")
            except Exception as exc:
                save_label.set_text(f"▲ Save failed: {exc}")
                save_label.classes(replace="save-indicator missing")
            config.clear()
            config.update(updated)
            model_error = adapter.input_error(inputs)
            if model_error is None:
                await run.io_bound(_prepare_calibration_locked)
            save_label.set_text("● All changes saved")
            update_model_picker_ui()
            model_details.refresh()
            refresh_prep = select_updaters.get("__refresh_preprocessing_preview__")
            if callable(refresh_prep):
                refresh_prep()
            update_export_state()

        async def upload_model(event):
            nonlocal model_error, model_profile, model_revision, terminal_export_message
            if _is_export_active() or _is_analytics_active():
                export_status.set_text(f"Cannot upload a model while a {info['name']} job is running.")
                uploader.reset()
                return
            terminal_export_message = None
            model_revision += 1
            revision = model_revision
            uploader.disable()
            model_pick_btn.disable()
            model_error = "Inspecting uploaded model…"
            model_profile = None
            update_export_state()
            model_details.refresh()
            staging_dir: Path | None = None
            destination: Path | None = None
            promoted = False
            try:
                if Path(event.file.name).suffix.lower() != ".onnx":
                    raise ValueError("Please upload an .onnx model.")
                pre_sz = get_upload_item_size(event.file)
                max_onnx = max_onnx_upload_bytes()
                if pre_sz is not None and pre_sz > max_onnx:
                    raise ValueError(
                        f"ONNX model exceeds maximum allowed upload size ({max_onnx // (1024 * 1024)} MiB)."
                    )
                ensure_free_disk_space(adapter.cmon_dir, required_bytes=pre_sz or 0)
                model_uuid = uuid4().hex
                clean_name = Path(event.file.name.replace("\\", "/")).name
                staging_dir = adapter.cmon_dir / "models" / f".staging_{model_uuid}"
                staging_dir.mkdir(parents=True, exist_ok=True)
                staged_model = staging_dir / clean_name
                await event.file.save(staged_model)
                validate_saved_file_size(
                    staged_model,
                    max_bytes=max_onnx,
                    label="Uploaded ONNX model",
                )
                inputs = await run.io_bound(inspect_inputs, staged_model)
                relative = Path("models") / model_uuid / clean_name
                destination = adapter.cmon_dir / relative
                staging_dir.rename(destination.parent)
                promoted = True
                prof_result = await run.io_bound(
                    run_onnx_profiler,
                    adapter.cmon_dir,
                    relative.as_posix(),
                    bool(simplify_cb.value),
                )
                if revision == model_revision:
                    model_profile = prof_result if prof_result.get("ok") else None
                    await apply_inspection(relative.as_posix(), inputs)
                    if hasattr(adapter, "on_model_uploaded") and callable(adapter.on_model_uploaded):
                        upload_updates = adapter.on_model_uploaded(config, model_profile) or {}
                        if isinstance(upload_updates, dict) and upload_updates:
                            field_updaters = select_updaters.get("__field_updaters__") or {}
                            for upd_key, upd_val in upload_updates.items():
                                _autosave(upd_key, upd_val)
                                if isinstance(field_updaters, dict) and upd_key in field_updaters:
                                    field_updaters[upd_key](upd_val)
                            if "optimize.flavor.compression_level" in upload_updates:
                                _safe_notify(
                                    f"Default compression_level set to {upload_updates['optimize.flavor.compression_level']} based on model size",
                                    notify_type="info",
                                )
                            else:
                                _safe_notify("Applied model-based default settings", notify_type="info")
            except Exception as exc:
                if promoted and destination is not None and destination.parent.is_dir():
                    import shutil as _shutil
                    _shutil.rmtree(destination.parent, ignore_errors=True)
                model_error = f"Model upload failed: {exc}"
                model_details.refresh()
                update_export_state()
            finally:
                if staging_dir is not None and staging_dir.is_dir():
                    import shutil as _shutil
                    _shutil.rmtree(staging_dir, ignore_errors=True)
                uploader.reset()
                uploader.enable()
                model_pick_btn.enable()

        select_updaters: dict = {}

        def _render_sdk_environment_section() -> None:
            with ui.element("div").classes("config-section"):
                ui.html(
                    '<div class="config-section-title"><span class="material-icons">deployed_code</span>SDK Environment</div>'
                )
                with ui.element("div").classes("config-field"):
                    with ui.element("label").props('for="config-docker-version"').classes("config-field-label"):
                        ui.label("SDK / Container Version")
                    with ui.element("div").classes("config-field-control"):
                        version_select = (
                            ui.select(options=version_options, value=active_docker_ver)
                            .props('outlined dense input-id="config-docker-version"')
                            .classes("w-full")
                        )
                        version_help_lbl = ui.label(
                            f"Active conversion image: {adapter.image_for_version(active_docker_ver)}"
                        ).classes("config-field-help")

                        def _on_version_change(_e):
                            chosen = str(version_select.value or "").strip() or active_docker_ver
                            _autosave("docker_version", chosen)
                            version_help_lbl.set_text(
                                f"Active conversion image: {adapter.image_for_version(chosen)}"
                            )
                            if hasattr(adapter, "on_docker_version_change"):
                                dep_updates = adapter.on_docker_version_change(config, chosen)
                                for dep_key, (allowed_opts, selected_val) in dep_updates.items():
                                    _autosave(dep_key, selected_val)
                                    if dep_key in select_updaters:
                                        select_updaters[dep_key](allowed_opts, selected_val)

                        version_select.on("update:model-value", _on_version_change)

        with ui.element("div").classes("config-section"):
            ui.html('<div class="config-section-title"><span class="material-icons">smart_toy</span>Model</div>')
            uploader = (
                ui.upload(label="Upload ONNX model", auto_upload=True, on_upload=upload_model)
                .props("accept=.onnx")
                .style("display:none")
            )
            onnx_file_input = (
                ui.element("input")
                .props('type="file" accept=".onnx"')
                .style("display:none")
            )
            onnx_file_input.on(
                "change",
                js_handler=(
                    f"(e) => {{ const inp = e.target; const u = getElement({uploader.id}); "
                    f"if (u && u.$refs.qRef && inp.files.length) {{ u.$refs.qRef.addFiles(Array.from(inp.files)); }} "
                    f"inp.value = ''; }}"
                ),
            )
            with ui.element("div").classes("model-picker-row"):
                model_pick_btn = (
                    ui.button(
                        "Replace model" if initial_model_path else "Choose ONNX model",
                        icon="upload_file",
                    )
                    .props("outline color=primary")
                    .on("click", js_handler=f"() => getHtmlElement({onnx_file_input.id}).click()")
                )
                model_path_label = ui.label(
                    initial_model_path if initial_model_path else "No ONNX model selected"
                ).classes("model-picker-path" + ("" if initial_model_path else " empty"))
                simplify_cb = ui.checkbox("Save simplified copy (.simplified.onnx)", value=False).classes(
                    "text-sm model-simplify-toggle"
                )
            model_details()

        async def _on_simplify_toggle(_e):
            nonlocal model_profile
            revision = model_revision
            value = str(config.get("model", {}).get("path", "") or "").strip()
            if not value or _is_export_active():
                return
            if not bool(simplify_cb.value):
                if isinstance(model_profile, dict) and model_profile.get("simplified_rel_path"):
                    model_profile = dict(model_profile)
                    model_profile["simplified_rel_path"] = None
                    model_details.refresh()
                return
            if value.endswith(".simplified.onnx"):
                return
            try:
                prof_result = await run.io_bound(run_onnx_profiler, adapter.cmon_dir, value, True)
                if revision == model_revision:
                    model_profile = prof_result if prof_result.get("ok") else None
                    model_details.refresh()
            except Exception:
                pass

        simplify_cb.on("update:model-value", _on_simplify_toggle)

        async def inspect_current_model():
            nonlocal model_error, model_profile
            revision = model_revision
            value = str(config.get("model", {}).get("path", "") or "").strip()
            if not value:
                if revision == model_revision:
                    config.setdefault("model", {})["inputs"] = []
                    model_error = None
                    model_profile = None
                    update_model_picker_ui()
                    model_details.refresh()
                    update_export_state()
                return
            try:
                inputs = await run.io_bound(inspect_inputs, local_model_path(adapter.cmon_dir, value))
                prof_result = await run.io_bound(run_onnx_profiler, adapter.cmon_dir, value, False)
                if revision == model_revision:
                    model_profile = prof_result if prof_result.get("ok") else None
                    await apply_inspection(value, inputs)
            except Exception as exc:
                if revision == model_revision:
                    config.setdefault("model", {})["inputs"] = []
                    model_error = f"Model inspection failed: {exc}"
                    model_profile = None
                    model_details.refresh()
                    update_export_state()

        ui.timer(0.1, inspect_current_model, once=True)

        def refresh_export():
            nonlocal analytics_was_running
            if export_job is not None:
                _autoscroll_log_textarea(export_log, "".join(list(export_job.logs)))
            if analytics_job is not None:
                now_running = _is_analytics_active()
                # Logs only change while the job runs; refresh once more on the tick it finishes.
                refresh_logs_fn = select_updaters.get("__refresh_analytics_logs__")
                if callable(refresh_logs_fn) and (now_running or analytics_was_running):
                    refresh_logs_fn()
                if analytics_was_running and not now_running:
                    analytics_was_running = False
                    update_export_state(preserve_terminal_status=True)
                else:
                    analytics_was_running = now_running

        def _resolve_analytics_image() -> str:
            img_fn = getattr(adapter, "analytics_docker_image", None)
            if callable(img_fn):
                img = img_fn()
                if isinstance(img, str) and img.strip():
                    return img.strip()
            return adapter.docker_image()

        def _analytics_requirement_label() -> str:
            lbl_fn = getattr(adapter, "analytics_image_requirement_label", None)
            if callable(lbl_fn):
                lbl = lbl_fn()
                if isinstance(lbl, str) and lbl.strip():
                    return lbl.strip()
            return _resolve_analytics_image()

        def _is_analytics_image_ready() -> bool:
            target_img = _resolve_analytics_image()
            try:
                return check_vendor_image(target_img, allow_any_repo_tag=True) is None
            except TypeError:
                return check_vendor_image(target_img) is None

        def get_analytics_preflight_error() -> str | None:
            if not _is_analytics_image_ready():
                return f"Requires {_analytics_requirement_label()} — install it on /install first."
            current_path = str(config.get("model", {}).get("path", "") or "").strip()
            if not current_path:
                return "Upload an ONNX model before running analysis."
            try:
                model_file = local_model_path(adapter.cmon_dir, current_path)
            except ValueError as exc:
                return str(exc)
            if not model_file.is_file():
                return f"Configured ONNX model not found: {current_path}"
            if model_error:
                return model_error
            missing = missing_required_labels()
            if missing:
                return f"Required fields needed: {', '.join(missing)}"
            cfg_err = (
                adapter.config_error(config)
                if hasattr(adapter, "config_error") and callable(adapter.config_error)
                else None
            )
            if cfg_err:
                return cfg_err
            if not _has_required_model_script():
                return "Upload a model script (.alls) before running analysis."
            if getattr(adapter, "uses_local_calibration", True) and not _has_local_calibration_data(
                adapter.cmon_dir, config
            ):
                return (
                    "Upload calibration images in the Calibration section before running quantization sensitivity analysis."
                )
            return None

        def _get_analytics_ui_state() -> dict:
            is_running = _is_analytics_active()
            is_busy = _is_export_active() or get_export_lock(slug).locked()
            img_ready = _is_analytics_image_ready()
            req_lbl = _analytics_requirement_label()
            report_exists = False
            try:
                rpath = adapter.analytics_report_path(config)
                report_exists = bool(
                    isinstance(rpath, Path)
                    and is_approved_artifact_path(rpath, extra_roots=(adapter.cmon_dir,))
                    and rpath.is_file()
                    and not rpath.is_symlink()
                    and rpath.stat().st_size > 0
                )
            except Exception:
                report_exists = False
            analytics_state = load_analytics_state(adapter, config)
            summary = analytics_state["summary"]
            is_stale = bool(analytics_state["is_stale"])
            stale_reasons = list(analytics_state["stale_reasons"])
            suggestion = (
                adapter.suggest_analytics_overrides(summary, config)
                if hasattr(adapter, "suggest_analytics_overrides") and callable(adapter.suggest_analytics_overrides)
                else {}
            )
            return {
                "is_running": is_running,
                "is_busy": is_busy,
                "analytics_image_ready": img_ready,
                "requirement_label": req_lbl,
                "can_run": img_ready and not is_running and not is_busy,
                "report_exists": report_exists,
                "summary": summary,
                "is_stale": is_stale,
                "stale_reasons": stale_reasons,
                "suggestion": suggestion,
                "status_message": analytics_status_message,
                "status_tone": analytics_status_tone,
                "logs": "".join(list(analytics_job.logs)) if analytics_job is not None else "",
            }

        def apply_analytics_suggestion(target_key: str, lines: list[str]) -> None:
            if not target_key or not lines:
                return
            current_summary = load_analytics_summary(adapter, config)
            if isinstance(current_summary, dict) and (
                current_summary.get("is_synthetic")
                or str(current_summary.get("dataset_source") or "").strip().lower() == "synthetic_random"
            ):
                _safe_notify(
                    "Cannot apply overrides from synthetic/random smoke-test analysis. Upload representative images first.",
                    notify_type="warning",
                )
                _refresh_analytics_ui()
                return
            freshness = evaluate_analytics_freshness(adapter, config, current_summary)
            if freshness["is_stale"]:
                reason_txt = "; ".join(freshness["stale_reasons"]) or "inputs changed"
                _safe_notify(
                    f"Cannot apply overrides from a stale report ({reason_txt}). Re-run Analysis first.",
                    notify_type="warning",
                )
                _refresh_analytics_ui()
                return
            _autosave(target_key, list(lines))
            field_updaters = select_updaters.get("__field_updaters__") or {}
            if isinstance(field_updaters, dict) and target_key in field_updaters:
                field_updaters[target_key](list(lines))
            _safe_notify(
                f"Applied {len(lines)} suggested override(s) to {target_key}",
                notify_type="positive",
            )
            _refresh_analytics_ui()

        async def run_analytics_action():
            nonlocal analytics_job, analytics_status_message, analytics_status_tone, analytics_was_running
            if _is_analytics_active() or _is_upload_or_export_busy():
                msg = f"Another {info['name']} job is already running."
                analytics_status_message = msg
                analytics_status_tone = "warning"
                _safe_notify(msg, notify_type="warning")
                _refresh_analytics_ui()
                return

            preflight_err = get_analytics_preflight_error()
            if preflight_err:
                analytics_status_message = preflight_err
                analytics_status_tone = "warning"
                _safe_notify(preflight_err, notify_type="warning")
                _refresh_analytics_ui()
                return

            analytics_status_message = "● Running layer noise analysis…"
            analytics_status_tone = "neutral"
            current_job = AnalyticsJob(slug, config)
            analytics_job = current_job
            analytics_was_running = True
            uploader.disable()
            model_pick_btn.disable()
            export_button.disable()
            _refresh_analytics_ui()
            refresh_logs_fn = select_updaters.get("__refresh_analytics_logs__")
            if callable(refresh_logs_fn):
                refresh_logs_fn(open_drawer=True)
            try:
                await run.io_bound(current_job.start, adapter)
                if callable(refresh_logs_fn):
                    refresh_logs_fn()
                if current_job.status == "completed":
                    analytics_status_message = "● Analysis complete"
                    analytics_status_tone = "positive"
                    _safe_notify(
                        "Layer noise analysis complete — report is ready.",
                        notify_type="positive",
                    )
                elif current_job.status == "cancelled":
                    analytics_status_message = current_job.error or "Analysis cancelled by user."
                    analytics_status_tone = "warning"
                    _safe_notify(analytics_status_message, notify_type="warning")
                else:
                    analytics_status_message = current_job.error or "Analysis failed."
                    analytics_status_tone = "negative"
                    _safe_notify(analytics_status_message, notify_type="negative")
            except Exception as exc:
                analytics_status_message = f"Analysis failed: {exc}"
                analytics_status_tone = "negative"
                _safe_notify(analytics_status_message, notify_type="negative")
            finally:
                analytics_was_running = False
                uploader.enable()
                model_pick_btn.enable()
                update_export_state(preserve_terminal_status=True)

        async def cancel_analytics_action():
            nonlocal analytics_status_message, analytics_status_tone, analytics_was_running
            try:
                if analytics_job is not None and analytics_job.status in ("running", "unknown"):
                    ok = await run.io_bound(analytics_job.cancel)
                    if not ok:
                        analytics_status_message = (
                            analytics_job.error or "Cancellation failed; worker status is unknown."
                        )
                        analytics_status_tone = "negative"
                    else:
                        analytics_status_message = "Analysis cancelled by user."
                        analytics_status_tone = "warning"
                else:
                    await run.io_bound(cancel_active_analytics, slug)
                    analytics_status_message = "Analysis cancelled by user."
                    analytics_status_tone = "warning"
            except Exception as exc:
                analytics_status_message = f"Cancellation failed: {exc}"
                analytics_status_tone = "negative"
            analytics_was_running = False
            _safe_notify(analytics_status_message, notify_type=analytics_status_tone)
            update_export_state(preserve_terminal_status=True)

        async def export_model():
            nonlocal export_job, terminal_export_message
            if _is_export_active() or _is_analytics_active():
                export_status.set_text(f"Another {info['name']} job is already running.")
                export_button.set_enabled(False)
                return
            preflight_err = get_preflight_error()
            if preflight_err:
                terminal_export_message = None
                export_status.set_text(preflight_err)
                update_export_state()
                return

            terminal_export_message = None
            export_button.disable()
            cancel_button.set_visibility(True)
            uploader.disable()
            model_pick_btn.disable()
            log_drawer.set_visibility(True)
            export_status.set_text("Exporting…")
            current_job = ConversionJob(slug, config)
            export_job = current_job
            export_log.set_value("")
            _refresh_analytics_ui()
            try:
                await run.io_bound(current_job.start, adapter)
                refresh_export()
                if current_job.status == "completed":
                    job_src = getattr(current_job, "metric_source", None)
                    job_meta = getattr(current_job, "metric_meta", None)
                    prov_info = format_metric_provenance_details(job_src, job_meta)
                    if (
                        current_job.fps is not None
                        or current_job.latency_ms is not None
                        or str(job_src or "").strip().lower() == "unavailable"
                    ):
                        perf_summary = format_performance_summary(
                            current_job.fps,
                            current_job.latency_ms,
                            job_src,
                            job_meta,
                        )
                        extra_parts: list[str] = []
                        if prov_info["fallback_warning"]:
                            extra_parts.append(f"⚠ {prov_info['fallback_warning']}")
                        if prov_info["scope_note"]:
                            extra_parts.append(prov_info["scope_note"])
                        extra_suffix = f" {' '.join(extra_parts)}" if extra_parts else ""
                        terminal_export_message = (
                            f"Export completed ({perf_summary}). "
                            f"Files are in the configured output directory.{extra_suffix}"
                        )
                    else:
                        terminal_export_message = (
                            "Export completed. Files are in the configured output directory."
                        )
                else:
                    terminal_export_message = current_job.error or "Export failed."
                export_status.set_text(terminal_export_message)
            except Exception as exc:
                terminal_export_message = f"Export failed: {exc}"
                export_status.set_text(terminal_export_message)
            finally:
                update_export_state(preserve_terminal_status=True)
                uploader.enable()
                model_pick_btn.enable()

        async def cancel_export():
            nonlocal terminal_export_message
            try:
                if export_job is not None and export_job.status in ("running", "unknown"):
                    ok = await run.io_bound(export_job.cancel)
                    if not ok:
                        terminal_export_message = export_job.error or "Cancellation failed; worker status is unknown."
                    else:
                        terminal_export_message = "Export cancelled by user."
                else:
                    await run.io_bound(
                        lambda: cancel_active_workspace_run(adapter.cmon_dir, vendor_slug=slug)
                    )
                    terminal_export_message = "Export cancelled by user."
            except Exception as exc:
                terminal_export_message = f"Cancellation failed: {exc}"
            export_status.set_text(terminal_export_message)
            update_export_state(preserve_terminal_status=True)

        def _autosave(key: str, value, label_ref=save_label):
            nonlocal last_known_mtime_ns
            if isinstance(value, str) and value.strip().startswith("["):
                try:
                    value = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    pass
            set_nested(config, key, value)
            label_ref.text = "● Saving…"
            label_ref.classes(replace="save-indicator saving")
            try:
                last_known_mtime_ns = save_config(
                    config,
                    config_path,
                    expected_mtime_ns=last_known_mtime_ns,
                    merge_key=key,
                )
                label_ref.text = "● All changes saved"
                label_ref.classes(replace="save-indicator saved")
            except Exception as exc:
                label_ref.text = f"▲ Save failed: {exc}"
                label_ref.classes(replace="save-indicator missing")
            update_export_state()

        analytics_handlers = None
        if getattr(adapter, "supports_analytics", False):
            initial_analytics_img_ready = _is_analytics_image_ready()
            analytics_handlers = {
                "report_url": f"/api/vendor/{slug}/analytics-report",
                "install_url": "/install",
                "analytics_image_ready": initial_analytics_img_ready,
                "requirement_label": _analytics_requirement_label(),
                "on_run": run_analytics_action,
                "on_cancel": cancel_analytics_action,
                "on_apply_suggestion": apply_analytics_suggestion,
                "get_state": _get_analytics_ui_state,
                "autoscroll_fn": _autoscroll_log_textarea,
            }

        if getattr(adapter, "supports_preflight", False) and (
            check_vendor_image(adapter.resolve_docker_image(config)) is None
        ):
            preflight_state: dict[str, object] = {"data": None}
            with ui.element("div").classes("prep-preview-box q-mb-md") as preflight_card:
                with ui.row().classes("items-center justify-between w-full gap-2 flex-wrap"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        ui.label("Environment Preflight").classes("prep-preview-title")
                        pf_mode_badge = ui.label("Not checked").classes("model-profile-pill analytics-snr-pill")
                    pf_btn = ui.button("Check Environment", icon="speed").props("outline dense color=primary")
                pf_details = ui.label(
                    "Run preflight to detect GPU acceleration, SDK/TensorFlow versions, and host RAM."
                ).classes("text-xs q-mt-xs").style("color: var(--text-secondary);")
                pf_effective_banner = ui.label("").classes("save-indicator warning analytics-snr-pill q-mt-xs")
                pf_effective_banner.set_visibility(False)

            def _refresh_preflight_banner() -> None:
                data = preflight_state.get("data")
                if isinstance(data, dict):
                    mode = str(data.get("execution_mode") or "cpu").lower()
                    if mode == "gpu":
                        pf_mode_badge.set_text("● GPU")
                        pf_mode_badge.classes(replace="save-indicator saved analytics-snr-pill")
                    else:
                        pf_mode_badge.set_text("▲ CPU only")
                        pf_mode_badge.classes(replace="save-indicator warning analytics-snr-pill")
                    ram_gb = float(data.get("ram_total_gb") or 0.0)
                    ram_part = f"RAM {ram_gb:.1f} GB" + (" (< 16 GB!)" if 0.0 < ram_gb < 16.0 else "")
                    gpus = ", ".join(str(g) for g in (data.get("tf_gpus") or [])) or "none"
                    pf_details.set_text(
                        f"SDK {data.get('hailo_sdk_version') or '?'} · "
                        f"Python {data.get('python_version') or '?'} · "
                        f"{data.get('arch') or '?'} · {ram_part} · TF GPUs: {gpus}"
                    )
                    pf_btn.set_text("Refresh")
                eval_fn = getattr(adapter, "evaluate_effective_settings", None)
                if callable(eval_fn):
                    eff = eval_fn(config, data if isinstance(data, dict) else None, None)
                    if isinstance(eff, dict) and eff.get("differs"):
                        reasons = "; ".join(str(r) for r in (eff.get("reasons") or []) if r)
                        pf_effective_banner.set_text(
                            f"▲ Requested level {eff.get('requested_optimization_level')} "
                            f"→ Effective level {eff.get('effective_optimization_level')} "
                            f"({eff.get('execution_mode')}): {reasons}"
                        )
                        pf_effective_banner.set_visibility(True)
                    else:
                        pf_effective_banner.set_visibility(False)

            async def _run_preflight_click():
                pf_btn.disable()
                pf_btn.props("loading")
                try:
                    preflight_state["data"] = await run.io_bound(
                        lambda: adapter.run_preflight(force_refresh=True, config=dict(config))
                    )
                finally:
                    pf_btn.props(remove="loading")
                    pf_btn.enable()
                _refresh_preflight_banner()

            pf_btn.on_click(_run_preflight_click)
            _refresh_preflight_banner()

        select_updaters.update(
            render_config_form(
                adapter,
                config,
                _autosave,
                ui_mod=ui,
                run_mod=run,
                extra_advanced_renderer=_render_sdk_environment_section,
                analytics_handlers=analytics_handlers,
            )
            or {}
        )

        with ui.element("div").classes("sticky-export-bar"):
            with ui.row().classes("items-center justify-between w-full gap-3"):
                with ui.column().classes("gap-1 flex-1"):
                    calibration_badge = (
                        ui.label(f"▲ {SYNTHETIC_CALIBRATION_BADGE}")
                        .classes("save-indicator warning calibration-warning-badge")
                        .style("margin-bottom:0; width:fit-content;")
                    )
                    calibration_badge.set_visibility(False)
                    export_status = ui.label("").classes("text-sm")
                    ui.label(adapter.export_hint).classes("export-hint-text")
                ui.button(
                    "Export log",
                    icon="terminal",
                    on_click=lambda: log_drawer.set_visibility(not log_drawer.visible),
                ).props("outline color=primary")
                cancel_button = ui.button(
                    "Cancel",
                    icon="stop",
                    on_click=cancel_export,
                ).props("outline color=negative")
                cancel_button.set_visibility(False)
                export_button = ui.button("Export", icon="play_arrow", on_click=export_model).props("color=negative")
                export_button.disable()
            with ui.element("div").classes("export-log-drawer w-full") as log_drawer:
                export_log = (
                    ui.textarea()
                    .props("readonly outlined")
                    .classes("w-full log-output-textarea")
                )
            log_drawer.set_visibility(False)

        update_export_state()
        ui.timer(0.5, refresh_export)


def build_history_download_response(run_id: str, db_path: Path | str | None = None):
    """Build a FileResponse (single primary artifact) or zip Response (multi-file artifact like Qualcomm .cpp+.bin)."""
    rec = get_conversion(run_id, db_path=db_path)
    if rec is None:
        raise HTTPException(status_code=404, detail="Conversion record not found.")

    active_db = resolve_db_path(db_path)
    extra_roots = (active_db.parent,) if db_path is not None else ()
    raw_paths = [Path(p) for p in rec.get("artifact_paths", [])]
    for candidate in raw_paths:
        if not is_approved_artifact_path(candidate, extra_roots=extra_roots):
            raise HTTPException(
                status_code=403,
                detail="Artifact path is outside approved workspace directory.",
            )

    existing_files = [p.resolve() for p in raw_paths if p.is_file() and not p.is_symlink()]
    if not existing_files:
        raise HTTPException(status_code=404, detail="Compiled artifact file(s) no longer exist on disk.")

    vendor_slug = rec.get("vendor_slug", "")
    if vendor_slug in ("hailo", "nxp", "deepx") or len(existing_files) == 1:
        primary = existing_files[0]
        return FileResponse(
            path=str(primary),
            filename=primary.name,
            media_type="application/octet-stream",
        )

    spooled = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
    with zipfile.ZipFile(spooled, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in existing_files:
            zf.write(fpath, arcname=fpath.name)
    total_size = spooled.tell()
    spooled.seek(0)
    stem = existing_files[0].stem or "model"
    zip_filename = f"{stem}_{vendor_slug}_artifacts.zip"

    def _stream_zip():
        try:
            while True:
                chunk = spooled.read(64 * 1024)
                if not chunk:
                    break
                yield chunk
        finally:
            spooled.close()

    return StreamingResponse(
        _stream_zip(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{zip_filename}"',
            "Content-Length": str(total_size),
        },
    )


@app.get("/api/vendor/{slug}/analytics-report")
def get_vendor_analytics_report(slug: str):
    """HTTP endpoint serving the standalone HTML layer noise / sensitivity report for `slug`."""
    info = VENDORS.get(slug)
    adapter = info.get("adapter") if isinstance(info, dict) else None
    if (
        not info
        or not info.get("enabled", True)
        or adapter is None
        or not getattr(adapter, "supports_analytics", False)
    ):
        raise HTTPException(
            status_code=404,
            detail="Analytics report is not supported for this vendor.",
        )

    try:
        cfg = load_config(str(adapter.active_config_path))
    except (FileNotFoundError, ValueError):
        try:
            cfg = load_config(str(adapter.config_template_path))
        except Exception:
            cfg = {}

    try:
        report_path = adapter.analytics_report_path(cfg)
    except ValueError as exc:
        raise HTTPException(
            status_code=403,
            detail="Analytics report path is outside approved workspace directory.",
        ) from exc

    if report_path is None or not isinstance(report_path, Path):
        raise HTTPException(status_code=404, detail="Analytics report is not configured.")

    if report_path.is_symlink() or not is_approved_artifact_path(
        report_path, extra_roots=(adapter.cmon_dir,)
    ):
        raise HTTPException(
            status_code=403,
            detail="Analytics report path is outside approved workspace directory.",
        )

    try:
        report_resolved = report_path.resolve()
        report_resolved.relative_to(adapter.cmon_dir.resolve())
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=403,
            detail="Analytics report path is outside approved workspace directory.",
        ) from exc

    if not report_resolved.is_file():
        raise HTTPException(
            status_code=404,
            detail="Analytics report has not been generated yet.",
        )

    return FileResponse(path=str(report_resolved), media_type="text/html")


@app.get("/api/vendor/{slug}/effective-script")
def get_vendor_effective_script(slug: str):
    """HTTP endpoint returning the effective compiler script for `slug` as a downloadable attachment."""
    info = VENDORS.get(slug)
    adapter = info.get("adapter") if isinstance(info, dict) else None
    if not info or not info.get("enabled", True) or adapter is None:
        raise HTTPException(status_code=404, detail="Unknown vendor.")

    build_fn = getattr(adapter, "build_effective_script", None)
    if not callable(build_fn):
        raise HTTPException(
            status_code=404,
            detail="Effective script is not supported for this vendor.",
        )

    try:
        cfg = load_config(str(adapter.active_config_path))
    except (FileNotFoundError, ValueError):
        try:
            cfg = load_config(str(adapter.config_template_path))
        except Exception:
            cfg = {}

    try:
        payload = build_fn(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not isinstance(payload, dict) or not payload.get("effective_text"):
        raise HTTPException(
            status_code=404,
            detail="Effective script is not available for this vendor.",
        )

    raw_name = str(payload.get("filename") or "effective_model_script.alls").strip()
    safe_name = Path(raw_name).name or "effective_model_script.alls"
    return PlainTextResponse(
        content=str(payload["effective_text"]),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


@app.get("/api/history/{run_id}/download")
def download_history_artifact(run_id: str):
    """HTTP endpoint serving the saved model artifact(s) for a conversion history row."""
    return build_history_download_response(run_id)


@ui.page("/history")
def history_page():
    """Conversion history browser with multi-select deletion and one-click artifact download."""
    inject_theme()
    render_header()
    with ui.element("div").classes("page-container page-container--wide"):
        render_breadcrumb("Conversion History")
        with ui.element("div").classes("page-header-row"):
            ui.label("Conversion History").classes("page-title")
            count_pill = ui.label("● 0 records").classes("save-indicator saved")
        ui.label(
            "Browse past model conversions, download compiled edge artifacts, or remove old runs."
        ).classes("page-subtitle")

        with ui.element("div").classes("tactile-card history-toolbar"):
            with ui.row().classes("items-center justify-between w-full gap-3"):
                with ui.row().classes("items-center gap-3 flex-1"):
                    search_input = (
                        ui.input(placeholder="Search model, I/O, vendor, or artifact…")
                        .props("outlined dense clearable debounce=250")
                        .classes("history-search-input")
                    )
                    vendor_select = (
                        ui.select(
                            options={
                                "all": "All Vendors",
                                "qualcomm": "Qualcomm",
                                "qaihub": "Qualcomm AI Hub",
                                "hailo": "Hailo",
                                "nxp": "NXP",
                                "deepx": "DEEPX",
                            },
                            value="all",
                        )
                        .props("outlined dense")
                        .classes("history-vendor-select")
                    )
                with ui.row().classes("items-center gap-3"):
                    delete_files_cb = ui.checkbox("Also delete output files from disk", value=False).classes(
                        "text-sm"
                    )
                    delete_btn = ui.button("Delete Selected", icon="delete").props("color=negative")
                    delete_btn.disable()

        columns = [
            {
                "name": "created_at_display",
                "label": "Date",
                "field": "created_at_display",
                "align": "left",
                "sortable": True,
            },
            {
                "name": "original_model_name",
                "label": "Original Model",
                "field": "original_model_name",
                "align": "left",
                "sortable": True,
            },
            {
                "name": "io_details",
                "label": "I/O Details",
                "field": "io_details",
                "align": "left",
            },
            {
                "name": "vendor_display",
                "label": "Vendor",
                "field": "vendor_name",
                "align": "left",
                "sortable": True,
            },
            {
                "name": "performance_display",
                "label": "Performance",
                "field": "fps",
                "align": "left",
                "sortable": True,
            },
            {
                "name": "artifact_name",
                "label": "Saved Model",
                "field": "artifact_name",
                "align": "left",
            },
        ]

        history_table = (
            ui.table(columns=columns, rows=[], row_key="id", selection="multiple")
            .classes("w-full history-table")
            .props("flat bordered")
        )
        history_table.add_slot(
            "body-cell-created_at_display",
            """
            <q-td :props="props">
                <span>
                    {{
                        (() => {
                            const raw = props.row.created_at || '';
                            if (raw.endsWith('Z') || /[+-]\\d{2}:?\\d{2}$/.test(raw)) {
                                const d = new Date(raw);
                                if (!isNaN(d.getTime())) {
                                    const pad = (n) => String(n).padStart(2, '0');
                                    return d.getFullYear() + '-' + pad(d.getMonth() + 1) + '-' + pad(d.getDate())
                                        + ' ' + pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds());
                                }
                            }
                            return props.row.created_at_display;
                        })()
                    }}
                </span>
            </q-td>
            """,
        )
        history_table.add_slot(
            "body-cell-io_details",
            """
            <q-td :props="props">
                <div class="history-io-cell">
                    <div v-for="(line, idx) in props.row.io_lines" :key="idx" class="history-io-line">
                        {{ line }}
                    </div>
                </div>
            </q-td>
            """,
        )
        history_table.add_slot(
            "body-cell-vendor_display",
            """
            <q-td :props="props">
                <div class="history-vendor-cell">
                    <span class="history-vendor-name">{{ props.row.vendor_name }}</span>
                    <span class="history-settings-sub">{{ props.row.settings_summary }}</span>
                    <span :class="props.row.status === 'completed' ? 'save-indicator saved history-status-pill' : 'save-indicator missing history-status-pill'">
                        {{ props.row.status === 'completed' ? '● Completed' : '▲ Failed' }}
                    </span>
                    <span v-if="props.row.calibration_warning_badge" class="save-indicator warning history-status-pill">
                        ▲ {{ props.row.calibration_warning_badge }}
                    </span>
                </div>
            </q-td>
            """,
        )
        history_table.add_slot(
            "body-cell-performance_display",
            """
            <q-td :props="props">
                <div v-if="(props.row.fps !== null && props.row.fps !== undefined) || (props.row.latency_ms !== null && props.row.latency_ms !== undefined)" class="history-io-cell">
                    <span v-if="props.row.fps !== null && props.row.fps !== undefined" style="font-weight:600; color:var(--status-positive);">{{ Number(props.row.fps).toFixed(1) }} FPS</span>
                    <span v-if="props.row.latency_ms !== null && props.row.latency_ms !== undefined" class="history-settings-sub">
                        {{ Number(props.row.latency_ms).toFixed(2) }} ms
                    </span>
                    <span v-if="props.row.metric_provenance_label" class="history-settings-sub">
                        {{ props.row.metric_provenance_label }}
                    </span>
                </div>
                <span v-else style="color:var(--text-muted);">—</span>
            </q-td>
            """,
        )
        history_table.add_slot(
            "body-cell-artifact_name",
            """
            <q-td :props="props">
                <a v-if="props.row.can_download"
                   :href="'/api/history/' + props.row.id + '/download'"
                   download
                   class="history-download-link">
                    ⬇ {{ props.row.artifact_name }}
                </a>
                <span v-else style="color:var(--text-muted);">—</span>
            </q-td>
            """,
        )

        def format_timestamp(iso_ts: str) -> str:
            if not iso_ts:
                return "—"
            cleaned = iso_ts.replace("T", " ").replace("UTC", "").replace("Z", "").strip()
            for sep in ("+", "-"):
                if len(cleaned) > 19 and cleaned[19] == sep:
                    cleaned = cleaned[:19]
            return cleaned

        def refresh_table():
            records = list_conversions(
                vendor_slug=str(vendor_select.value or "all"),
                search=str(search_input.value or ""),
            )
            rows = []
            for r in records:
                has_files = any(Path(p).is_file() for p in r.get("artifact_paths", []))
                raw_io = str(r.get("io_details") or "—")
                io_lines = [
                    part.strip()
                    for line in raw_io.splitlines()
                    for part in line.split(" | ")
                    if part.strip()
                ] or ["—"]
                src = str(r.get("metric_source") or "").strip().lower()
                meta = r.get("metric_meta") if isinstance(r.get("metric_meta"), dict) else {}
                prov_info = format_metric_provenance_details(src, meta)
                prov_tag = str(prov_info["label"] or "")
                if meta.get("device"):
                    prov_tag = f"{prov_tag} · {meta['device']}".strip(" ·")
                if prov_info["fallback_warning"]:
                    prov_tag = f"{prov_tag} · ⚠ Fallback".strip(" ·")
                cal_src = str(r.get("calibration_source") or "").strip().lower()
                cal_badge = SYNTHETIC_CALIBRATION_BADGE if cal_src == "synthetic" else ""
                rows.append(
                    {
                        **r,
                        "created_at_display": format_timestamp(r.get("created_at", "")),
                        "io_lines": io_lines,
                        "can_download": r.get("status") == "completed" and has_files,
                        "metric_provenance_label": prov_tag,
                        "calibration_warning_badge": cal_badge,
                    }
                )
            history_table.rows = rows
            history_table.selected = []
            history_table.update()
            total = len(rows)
            count_pill.set_text(f"● {total} record{'' if total == 1 else 's'}")
            delete_btn.set_enabled(False)

        def on_selection_change():
            delete_btn.set_enabled(bool(history_table.selected))

        history_table.on("selection", lambda _: ui.timer(0.05, on_selection_change, once=True))
        search_input.on("update:model-value", lambda _: refresh_table())
        vendor_select.on("update:model-value", lambda _: refresh_table())

        with ui.dialog() as confirm_dialog, ui.element("div").classes("tactile-card history-confirm-dialog"):
            confirm_title = ui.label("Delete selected conversion records?").style(
                "font-size:1.05rem; font-weight:600; color:var(--text-primary); margin-bottom:8px;"
            )
            confirm_desc = ui.label("").classes("config-field-help q-mb-md")
            with ui.row().classes("items-center justify-end w-full gap-3"):
                ui.button("Cancel", on_click=confirm_dialog.close).props("outline color=primary")

                def execute_delete():
                    selected_ids = [row["id"] for row in (history_table.selected or []) if "id" in row]
                    delete_conversions(selected_ids, delete_files=bool(delete_files_cb.value))
                    confirm_dialog.close()
                    refresh_table()

                ui.button("Delete", icon="delete", on_click=execute_delete).props("color=negative")

        def open_delete_confirm():
            selected_count = len(history_table.selected or [])
            if not selected_count:
                return
            confirm_title.set_text(
                f"Delete {selected_count} selected conversion record{'' if selected_count == 1 else 's'}?"
            )
            if delete_files_cb.value:
                confirm_desc.set_text(
                    "This will permanently remove the selected history entries and delete their compiled output files from disk."
                )
            else:
                confirm_desc.set_text(
                    "This will remove the selected entries from the history table (compiled output files on disk will be kept)."
                )
            confirm_dialog.open()

        delete_btn.on_click(open_delete_confirm)
        refresh_table()
