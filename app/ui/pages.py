"""ToEdge — NiceGUI pages (landing + vendor config editors)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from uuid import uuid4
import zipfile

from fastapi import HTTPException
from fastapi.responses import FileResponse, Response
from nicegui import app, ui, run

from app.core.calibration_pipeline import ALLOWED_IMAGE_EXTS
from app.core.config import get_nested, load_config, save_config, set_nested
from app.core.converter import ConversionJob
from app.core.docker_runner import (
    check_docker_daemon,
    check_vendor_image,
    list_installed_vendor_versions,
    remove_vendor_images,
)
from app.core.history_db import (
    delete_conversions,
    get_conversion,
    list_conversions,
)
from app.core.image_builder import (
    ImageBuildJob,
    available_disk_gb,
    configure_qaihub_token,
    extract_hailo_wheel_version,
    extract_qualcomm_zip_version,
    find_hailo_wheels,
    find_qualcomm_zips,
)
from app.core.model_inputs import inspect_inputs, local_model_path
from app.core.onnx_profiler import format_param_bytes, run_onnx_profiler
from app.ui.components import (
    inject_theme,
    render_breadcrumb,
    render_config_form,
    render_header,
    render_vendor_grid,
)
from app.vendors.deepx import DeepxAdapter
from app.vendors.hailo import HailoAdapter
from app.vendors.nxp import NxpAdapter
from app.vendors.qaihub import QAIHUB_TOKEN_VOLUME, QaiHubAdapter
from app.vendors.qualcomm import QualcommAdapter


VENDORS: dict[str, dict] = {
    "qualcomm": {
        "name": "Qualcomm",
        "desc": "QAIRT / QNN — INT8, FP16",
        "icon": "memory",
        "adapter": QualcommAdapter(),
        "enabled": True,
    },
    "qaihub": {
        "name": "Qualcomm AI Hub",
        "desc": "AI Hub Cloud — QNN, TFLite, ONNX",
        "icon": "cloud_upload",
        "adapter": QaiHubAdapter(),
        "enabled": True,
    },
    "hailo": {
        "name": "Hailo",
        "desc": "Dataflow Compiler — HEF",
        "icon": "developer_board",
        "adapter": HailoAdapter(),
        "enabled": True,
    },
    "nxp": {
        "name": "NXP",
        "desc": "eIQ / LiteRT — INT8, FP16",
        "icon": "settings_input_component",
        "adapter": NxpAdapter(),
        "enabled": True,
    },
    "deepx": {
        "name": "DEEPX",
        "desc": "DX-COM / DXNN — INT8",
        "icon": "precision_manufacturing",
        "adapter": DeepxAdapter(),
        "enabled": True,
    },
}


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
def install_sdks_page():
    """Single-page vendor SDK container installer and status dashboard."""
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
            slug: None for slug in VENDORS
        }
        log_widgets: dict[str, ui.textarea] = {}

        def refresh_build_logs():
            for s, job in build_jobs.items():
                if job is not None and s in log_widgets:
                    log_widgets[s].set_value("".join(list(job.logs)))

        for slug, info in VENDORS.items():
            if not info["enabled"] or info["adapter"] is None:
                continue
            adapter = info["adapter"]
            vendor_dir = adapter.cmon_dir.parent
            image_repo = adapter.image_repo()
            image_tag = adapter.docker_image()
            installed_versions = list_installed_vendor_versions(image_repo)
            is_ready = bool(installed_versions) or (check_vendor_image(image_tag) is None)

            def _format_ready_pill(repo: str, versions: list[str], fallback_tag: str, ready: bool) -> str:
                if versions:
                    return f"● Ready ({repo}: {', '.join(versions)})"
                if ready:
                    return f"● Ready ({fallback_tag})"
                return "▲ Not installed"

            with ui.element("div").classes("tactile-card"):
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

                qualcomm_zip_state = {"name": ""}
                hailo_whl_state = {"name": ""}
                qaihub_token_input = None
                qaihub_token_status = None
                qaihub_save_btn = None

                if slug == "qualcomm":
                    existing_zips = find_qualcomm_zips(vendor_dir)
                    if existing_zips:
                        qualcomm_zip_state["name"] = existing_zips[-1].name

                    with ui.element("div").classes("config-field"):
                        with ui.element("label").classes("config-field-label"):
                            ui.label("Qualcomm QAIRT SDK (.zip)")
                        with ui.element("div").classes("config-field-control"):
                            async def upload_qualcomm_zip(
                                event,
                                vdir=vendor_dir,
                                state=qualcomm_zip_state,
                                adp=adapter,
                            ):
                                zip_uploader.disable()
                                zip_btn.disable()
                                try:
                                    fname = Path(event.file.name.replace("\\", "/")).name
                                    if Path(fname).suffix.lower() != ".zip":
                                        raise ValueError("Please upload a .zip file.")
                                    vdir.mkdir(parents=True, exist_ok=True)
                                    dest = vdir / fname
                                    tmp_dest = vdir / f".{fname}.part"
                                    await event.file.save(tmp_dest)
                                    with zipfile.ZipFile(tmp_dest, "r") as zf:
                                        if not zf.namelist():
                                            raise ValueError("Uploaded .zip archive is empty.")
                                    tmp_dest.replace(dest)
                                    state["name"] = fname
                                    zip_ver = extract_qualcomm_zip_version(fname)
                                    zip_status.set_text(
                                        f"Uploaded archive: {fname} → image tag {adp.image_for_version(zip_ver)}"
                                    )
                                    zip_status.classes(replace="text-sm text-positive")
                                    install_btn.enable()
                                except Exception as exc:
                                    zip_status.set_text(f"Archive upload failed: {exc}")
                                    zip_status.classes(replace="text-sm text-negative")
                                finally:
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
                                f"Detected archive: {qualcomm_zip_state['name']} → image tag {adapter.image_for_version(initial_zip_ver)}"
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
                            async def upload_hailo_whl(
                                event,
                                vdir=vendor_dir,
                                state=hailo_whl_state,
                                adp=adapter,
                            ):
                                whl_uploader.disable()
                                whl_btn.disable()
                                try:
                                    fname = Path(event.file.name.replace("\\", "/")).name
                                    if Path(fname).suffix.lower() != ".whl":
                                        raise ValueError("Please upload a .whl file.")
                                    vdir.mkdir(parents=True, exist_ok=True)
                                    dest = vdir / fname
                                    tmp_dest = vdir / f".{fname}.part"
                                    await event.file.save(tmp_dest)
                                    with zipfile.ZipFile(tmp_dest, "r") as zf:
                                        if not zf.namelist():
                                            raise ValueError("Uploaded .whl archive is empty.")
                                    tmp_dest.replace(dest)
                                    state["name"] = fname
                                    whl_ver = extract_hailo_wheel_version(fname)
                                    whl_status.set_text(
                                        f"Uploaded wheel: {fname} → image tag {adp.image_for_version(whl_ver)}"
                                    )
                                    whl_status.classes(replace="text-sm text-positive")
                                    install_btn.enable()
                                except Exception as exc:
                                    whl_status.set_text(f"Wheel upload failed: {exc}")
                                    whl_status.classes(replace="text-sm text-negative")
                                finally:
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
                                f"Detected wheel: {hailo_whl_state['name']} → image tag {adapter.image_for_version(initial_whl_ver)}"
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

                            async def save_qaihub_token_only(
                                t_inp=qaihub_token_input,
                                t_lbl=qaihub_token_status,
                                img_tag=image_tag,
                            ):
                                tok = str(t_inp.value or "").strip()
                                if not tok:
                                    t_lbl.set_text("Enter an API token first.")
                                    t_lbl.classes(replace="text-sm text-negative")
                                    return
                                save_tok_btn.disable()
                                t_lbl.set_text("Configuring qai-hub token in persistent volume…")
                                t_lbl.classes(replace="text-sm")
                                try:
                                    await run.io_bound(
                                        configure_qaihub_token,
                                        tok,
                                        img_tag,
                                        QAIHUB_TOKEN_VOLUME,
                                    )
                                    t_inp.set_value("")
                                    t_lbl.set_text("● API token configured in persistent ~/.qai_hub volume.")
                                    t_lbl.classes(replace="text-sm text-positive")
                                except Exception as exc:
                                    t_lbl.set_text(f"Token configuration failed: {exc}")
                                    t_lbl.classes(replace="text-sm text-negative")
                                finally:
                                    save_tok_btn.enable()

                            qaihub_save_btn = (
                                ui.button("Save Token", icon="vpn_key", on_click=save_qaihub_token_only)
                                .props("outline color=primary")
                                .classes("q-mt-xs")
                            )
                            qaihub_save_btn.set_enabled(is_ready)
                            save_tok_btn = qaihub_save_btn

                with ui.row().classes("items-center justify-between w-full q-mt-md"):
                    build_status = ui.label(
                        "Installed" if is_ready else ""
                    ).classes("text-sm")
                    with ui.row().classes("items-center gap-3"):
                        open_btn = ui.button(
                            f"Open {info['name']} Converter →",
                            on_click=lambda s=slug: ui.navigate.to(f"/vendor/{s}"),
                        ).props("outline color=positive")
                        open_btn.set_visibility(is_ready)

                        remove_btn = ui.button("Remove", icon="delete").props("outline color=negative")
                        remove_btn.set_visibility(is_ready)

                        install_btn = ui.button(
                            "Install / Build Version" if is_ready else "Install",
                            icon="build",
                        ).props("color=primary")
                        if slug == "qualcomm" and not qualcomm_zip_state["name"]:
                            install_btn.disable()
                        if slug == "hailo" and not hailo_whl_state["name"]:
                            install_btn.disable()

                with ui.expansion("Build log", icon="terminal").classes("w-full q-mt-sm"):
                    log_widgets[slug] = ui.textarea().props("readonly outlined").classes("w-full")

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

                async def open_remove_dialog(
                    vname=info["name"],
                    repo=image_repo,
                    default_tag=image_tag,
                    dlg=remove_dialog,
                    rtitle=remove_title,
                    rdesc=remove_desc,
                    rsel=remove_ver_select,
                ):
                    vers = list_installed_vendor_versions(repo)
                    if len(vers) > 1:
                        opts = {"all": f"All installed versions ({len(vers)})"}
                        for v in vers:
                            opts[v] = f"{repo}:{v}"
                        rsel.options = opts
                        rsel.value = "all"
                        rsel.update()
                        rsel.set_visibility(True)
                        rdesc.set_text(
                            "Choose a specific version or remove all installed Docker images for this vendor."
                        )
                    elif len(vers) == 1:
                        rsel.options = {vers[0]: f"{repo}:{vers[0]}"}
                        rsel.value = vers[0]
                        rsel.update()
                        rsel.set_visibility(False)
                        rdesc.set_text(f"This will remove Docker image {repo}:{vers[0]} from your machine.")
                    else:
                        rsel.options = {"all": default_tag}
                        rsel.value = "all"
                        rsel.update()
                        rsel.set_visibility(False)
                        rdesc.set_text(f"This will remove Docker image {default_tag} from your machine.")
                    rtitle.set_text(f"Remove {vname} SDK?")
                    dlg.open()

                async def execute_remove_sdk(
                    repo=image_repo,
                    default_tag=image_tag,
                    pill=status_pill,
                    inst_lbl=installed_summary_lbl,
                    bstatus=build_status,
                    ibtn=install_btn,
                    obtn=open_btn,
                    rbtn=remove_btn,
                    qsave_btn=qaihub_save_btn,
                    dlg=remove_dialog,
                    rsel=remove_ver_select,
                    crbtn=confirm_remove_btn,
                ):
                    chosen_ver = str(rsel.value or "all").strip()
                    crbtn.disable()
                    rbtn.disable()
                    ibtn.disable()
                    bstatus.set_text("Removing SDK image(s)…")
                    bstatus.classes(replace="text-sm")
                    try:
                        removed = await run.io_bound(
                            remove_vendor_images,
                            default_tag if chosen_ver == "all" else repo,
                            None if chosen_ver == "all" else chosen_ver,
                        )
                        dlg.close()
                        updated_vers = list_installed_vendor_versions(repo)
                        still_ready = bool(updated_vers) or (check_vendor_image(default_tag) is None)
                        pill.set_text(_format_ready_pill(repo, updated_vers, default_tag, still_ready))
                        pill.classes(replace="save-indicator saved" if still_ready else "save-indicator missing")
                        if updated_vers:
                            inst_lbl.set_text(
                                f"Installed versions: {', '.join(f'{repo}:{v}' for v in updated_vers)}"
                            )
                        else:
                            inst_lbl.set_text("Installed versions: none")
                        obtn.set_visibility(still_ready)
                        rbtn.set_visibility(still_ready)
                        ibtn.set_text("Install / Build Version" if still_ready else "Install")
                        if qsave_btn is not None:
                            qsave_btn.set_enabled(still_ready)
                        if removed:
                            bstatus.set_text(f"Removed {', '.join(removed)}")
                            bstatus.classes(replace="text-sm text-positive")
                        else:
                            bstatus.set_text("No matching SDK images found")
                            bstatus.classes(replace="text-sm")
                    except Exception as exc:
                        dlg.close()
                        bstatus.set_text(f"Remove failed: {exc}")
                        bstatus.classes(replace="text-sm text-negative")
                    finally:
                        crbtn.enable()
                        rbtn.enable()
                        if not ((slug == "qualcomm" and not qualcomm_zip_state["name"]) or (slug == "hailo" and not hailo_whl_state["name"])):
                            ibtn.enable()

                remove_btn.on_click(open_remove_dialog)
                confirm_remove_btn.on_click(execute_remove_sdk)

                async def run_sdk_build(
                    s=slug,
                    adp=adapter,
                    repo=image_repo,
                    vdir=vendor_dir,
                    default_tag=image_tag,
                    pill=status_pill,
                    inst_lbl=installed_summary_lbl,
                    bstatus=build_status,
                    ibtn=install_btn,
                    obtn=open_btn,
                    rbtn=remove_btn,
                    qstate=qualcomm_zip_state,
                    hstate=hailo_whl_state,
                    qtok=qaihub_token_input,
                    qtok_lbl=qaihub_token_status,
                    qsave_btn=qaihub_save_btn,
                ):
                    buildargs: dict[str, str] = {}
                    target_tag = default_tag
                    if s == "qualcomm":
                        if not qstate["name"]:
                            bstatus.set_text("Upload a QAIRT .zip archive first.")
                            bstatus.classes(replace="text-sm text-negative")
                            return
                        buildargs["QAIRT_ZIP"] = qstate["name"]
                        zip_ver = extract_qualcomm_zip_version(qstate["name"])
                        target_tag = adp.image_for_version(zip_ver)
                    elif s == "hailo":
                        if not hstate["name"]:
                            bstatus.set_text("Upload a Hailo .whl file first.")
                            bstatus.classes(replace="text-sm text-negative")
                            return
                        buildargs["HAILO_WHL"] = hstate["name"]
                        whl_ver = extract_hailo_wheel_version(hstate["name"])
                        target_tag = adp.image_for_version(whl_ver)

                    ibtn.disable()
                    bstatus.set_text(f"Installing {target_tag}…")
                    bstatus.classes(replace="text-sm")
                    job = ImageBuildJob(s, vdir, target_tag, buildargs=buildargs)
                    build_jobs[s] = job
                    log_widgets[s].set_value("")
                    try:
                        await run.io_bound(job.start)
                        refresh_build_logs()
                        if job.status == "completed":
                            if s == "qaihub":
                                if qsave_btn is not None:
                                    qsave_btn.enable()
                                if qtok is not None and str(qtok.value or "").strip():
                                    try:
                                        await run.io_bound(
                                            configure_qaihub_token,
                                            str(qtok.value).strip(),
                                            target_tag,
                                            QAIHUB_TOKEN_VOLUME,
                                        )
                                        qtok.set_value("")
                                        if qtok_lbl is not None:
                                            qtok_lbl.set_text(
                                                "● API token configured in persistent ~/.qai_hub volume."
                                            )
                                            qtok_lbl.classes(replace="text-sm text-positive")
                                    except Exception as tok_exc:
                                        if qtok_lbl is not None:
                                            qtok_lbl.set_text(f"Token setup failed: {tok_exc}")
                                            qtok_lbl.classes(replace="text-sm text-negative")
                            updated_vers = list_installed_vendor_versions(repo)
                            bstatus.set_text(f"Installed {target_tag}")
                            bstatus.classes(replace="text-sm text-positive")
                            pill.set_text(_format_ready_pill(repo, updated_vers, target_tag, True))
                            pill.classes(replace="save-indicator saved")
                            if updated_vers:
                                inst_lbl.set_text(
                                    f"Installed versions: {', '.join(f'{repo}:{v}' for v in updated_vers)}"
                                )
                            else:
                                inst_lbl.set_text(f"Installed versions: {target_tag}")
                            ibtn.set_text("Install / Build Version")
                            obtn.set_visibility(True)
                            rbtn.set_visibility(True)
                        else:
                            bstatus.set_text(job.error or "Failed")
                            bstatus.classes(replace="text-sm text-negative")
                    except Exception as exc:
                        bstatus.set_text(f"Failed: {exc}")
                        bstatus.classes(replace="text-sm text-negative")
                    finally:
                        ibtn.enable()

                install_btn.on_click(run_sdk_build)

        ui.timer(0.5, refresh_build_logs)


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
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        config = load_config(str(adapter.config_template_path))

    render_header()

    with ui.element("div").classes("page-container"):
        render_breadcrumb(info["name"])
        with ui.element("div").classes("page-header-row"):
            ui.label(f"{info['name']} Configuration").classes("page-title")
            save_label = ui.label("● All changes saved").classes("save-indicator saved")
        ui.label("Edit conversion parameters below. Changes are saved automatically.").classes("page-subtitle")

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
        if hasattr(adapter, "on_docker_version_change"):
            adapter.on_docker_version_change(config, active_docker_ver)
        try:
            save_config(config, config_path)
        except OSError:
            pass

        image_warning = check_vendor_image(adapter.image_for_version(active_docker_ver))
        if image_warning:
            ui.label(image_warning).classes("text-warning text-sm q-mb-md")

        export_job = None
        initial_model_path = str(config.get("model", {}).get("path", "") or "").strip()
        model_error: str | None = "Inspecting model inputs…" if initial_model_path else None
        model_profile: dict | None = None
        model_revision = 0

        def missing_required_labels() -> list[str]:
            missing: list[str] = []
            for f in adapter.config_fields:
                if f.get("optional"):
                    continue
                value = get_nested(config, f["key"])
                if value is None:
                    value = f.get("default")
                if value is None or (isinstance(value, str) and not value.strip()):
                    missing.append(f["label"])
            return missing

        def fields_complete() -> bool:
            return len(missing_required_labels()) == 0

        def update_export_state():
            current_path = str(config.get("model", {}).get("path", "") or "").strip()
            has_model = bool(current_path)
            missing = missing_required_labels()
            ready = has_model and model_error is None and not missing
            export_button.props(f'color={"positive" if ready else "negative"}')
            export_button.set_enabled(ready)
            if export_job is None or export_job.status not in ("running",):
                if not has_model:
                    export_status.set_text("Upload an ONNX model to enable export.")
                elif model_error:
                    export_status.set_text(model_error)
                elif missing:
                    export_status.set_text(f"Required fields needed: {', '.join(missing)}")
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
                    [("Input name", t["name"]), ("Shape", json.dumps(t["shape"])), ("Data type", t["dtype"])]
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
                        ui.label(
                            f"● Simplified model saved: {model_profile['simplified_rel_path']}"
                        ).classes("text-sm text-positive q-mt-xs")
            if model_error:
                ui.label(model_error).classes("text-negative").props("role=alert")

        def update_model_picker_ui():
            current_path = str(config.get("model", {}).get("path", "") or "").strip()
            model_pick_btn.set_text("Replace model" if current_path else "Choose ONNX model")
            model_path_label.set_text(current_path if current_path else "No ONNX model selected")
            model_path_label.classes(
                replace="model-picker-path" + ("" if current_path else " empty")
            )

        def apply_inspection(model_path: str, inputs: list[dict]):
            nonlocal model_error
            updated = adapter.sync_config_with_inputs(config, model_path, inputs)
            save_config(updated, config_path)
            config.clear()
            config.update(updated)
            model_error = adapter.input_error(inputs)
            if model_error is None:
                cal_dir = adapter.cmon_dir / "calibration"
                images_dir = cal_dir / "images"
                if images_dir.is_dir() and any(
                    p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS for p in images_dir.iterdir()
                ):
                    try:
                        adapter.prepare_calibration(config, dest_dir=cal_dir)
                    except Exception:
                        pass
            save_label.set_text("● All changes saved")
            update_model_picker_ui()
            model_details.refresh()
            update_export_state()

        async def upload_model(event):
            nonlocal model_error, model_profile, model_revision
            model_revision += 1
            revision = model_revision
            uploader.disable()
            model_pick_btn.disable()
            model_error = "Inspecting uploaded model…"
            model_profile = None
            update_export_state()
            model_details.refresh()
            try:
                if Path(event.file.name).suffix.lower() != ".onnx":
                    raise ValueError("Please upload an .onnx model.")
                relative = Path("models") / uuid4().hex / Path(event.file.name.replace("\\", "/")).name
                destination = adapter.cmon_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                await event.file.save(destination)
                inputs = await run.io_bound(inspect_inputs, destination)
                prof_result = await run.io_bound(
                    run_onnx_profiler,
                    adapter.cmon_dir,
                    relative.as_posix(),
                    bool(simplify_cb.value),
                )
                if revision == model_revision:
                    model_profile = prof_result if prof_result.get("ok") else None
                    apply_inspection(relative.as_posix(), inputs)
            except Exception as exc:
                model_error = f"Model upload failed: {exc}"
                model_details.refresh()
                update_export_state()
            finally:
                uploader.reset()
                uploader.enable()
                model_pick_btn.enable()

        select_updaters: dict = {}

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
                    apply_inspection(value, inputs)
            except Exception as exc:
                if revision == model_revision:
                    config.setdefault("model", {})["inputs"] = []
                    model_error = f"Model inspection failed: {exc}"
                    model_profile = None
                    model_details.refresh()
                    update_export_state()

        ui.timer(0.1, inspect_current_model, once=True)

        def refresh_export():
            if export_job is not None:
                export_log.set_value("".join(list(export_job.logs)))

        async def export_model():
            nonlocal export_job
            if model_error:
                export_status.set_text(model_error)
                return
            export_button.disable()
            uploader.disable()
            model_pick_btn.disable()
            log_drawer.set_visibility(True)
            export_status.set_text("Exporting…")
            export_job = ConversionJob(slug, config)
            export_log.set_value("")
            try:
                await run.io_bound(export_job.start, adapter)
                refresh_export()
                if export_job.status == "completed":
                    if export_job.fps is not None and export_job.latency_ms is not None:
                        export_status.set_text(
                            f"Export completed ({export_job.latency_ms:.2f} ms · {export_job.fps:.2f} FPS). "
                            "Files are in the configured output directory."
                        )
                    else:
                        export_status.set_text(
                            "Export completed. Files are in the configured output directory."
                        )
                else:
                    export_status.set_text(export_job.error or "Export failed.")
            except Exception as exc:
                export_status.set_text(f"Export failed: {exc}")
            finally:
                update_export_state()
                uploader.enable()
                model_pick_btn.enable()

        def _autosave(key: str, value, label_ref=save_label):
            if isinstance(value, str) and value.strip().startswith("["):
                try:
                    value = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    pass
            set_nested(config, key, value)
            label_ref.text = "● Saving…"
            label_ref.classes(replace="save-indicator saving")
            save_config(config, config_path)
            label_ref.text = "● All changes saved"
            label_ref.classes(replace="save-indicator saved")
            update_export_state()

        select_updaters.update(
            render_config_form(adapter, config, _autosave, ui_mod=ui, run_mod=run) or {}
        )

        with ui.element("div").classes("sticky-export-bar"):
            with ui.row().classes("items-center justify-between w-full gap-3"):
                with ui.column().classes("gap-1 flex-1"):
                    export_status = ui.label("").classes("text-sm")
                    ui.label(adapter.export_hint).classes("export-hint-text")
                ui.button(
                    "Export log",
                    icon="terminal",
                    on_click=lambda: log_drawer.set_visibility(not log_drawer.visible),
                ).props("outline color=primary")
                export_button = ui.button("Export", icon="play_arrow", on_click=export_model).props("color=negative")
                export_button.disable()
            with ui.element("div").classes("export-log-drawer w-full") as log_drawer:
                export_log = ui.textarea().props("readonly outlined").classes("w-full")
            log_drawer.set_visibility(False)

        update_export_state()
        ui.timer(0.5, refresh_export)


def build_history_download_response(run_id: str, db_path: Path | str | None = None):
    """Build a FileResponse (single primary artifact) or zip Response (multi-file artifact like Qualcomm .cpp+.bin)."""
    rec = get_conversion(run_id, db_path=db_path)
    if rec is None:
        raise HTTPException(status_code=404, detail="Conversion record not found.")

    existing_files = [Path(p) for p in rec.get("artifact_paths", []) if Path(p).is_file()]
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

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in existing_files:
            zf.write(fpath, arcname=fpath.name)
    stem = existing_files[0].stem or "model"
    zip_filename = f"{stem}_{vendor_slug}_artifacts.zip"
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{zip_filename}"'},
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
                        .props("outlined dense clearable")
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
                </div>
            </q-td>
            """,
        )
        history_table.add_slot(
            "body-cell-performance_display",
            """
            <q-td :props="props">
                <div v-if="props.row.fps !== null && props.row.fps !== undefined" class="history-io-cell">
                    <span style="font-weight:600; color:var(--status-positive);">{{ Number(props.row.fps).toFixed(1) }} FPS</span>
                    <span v-if="props.row.latency_ms !== null && props.row.latency_ms !== undefined" class="history-settings-sub">
                        {{ Number(props.row.latency_ms).toFixed(2) }} ms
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
                rows.append(
                    {
                        **r,
                        "created_at_display": format_timestamp(r.get("created_at", "")),
                        "io_lines": io_lines,
                        "can_download": r.get("status") == "completed" and has_files,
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
