"""ToEdge — NiceGUI pages (landing + vendor config editors)."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from nicegui import ui, run

from app.core.calibration_pipeline import ALLOWED_IMAGE_EXTS
from app.core.config import get_nested, load_config, save_config, set_nested
from app.core.converter import ConversionJob
from app.core.docker_runner import check_vendor_image
from app.core.image_builder import (
    QUALCOMM_QAIRT_VERSIONS,
    ImageBuildJob,
    available_disk_gb,
    find_hailo_wheels,
)
from app.core.model_inputs import inspect_inputs, local_model_path
from app.ui.components import (
    inject_theme,
    render_breadcrumb,
    render_config_form,
    render_header,
    render_vendor_grid,
)
from app.vendors.hailo import HailoAdapter
from app.vendors.nxp import NxpAdapter
from app.vendors.qualcomm import QualcommAdapter


VENDORS: dict[str, dict] = {
    "qualcomm": {
        "name": "Qualcomm",
        "desc": "QAIRT / QNN — INT8, FP16",
        "icon": "memory",
        "adapter": QualcommAdapter(),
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
            image_tag = adapter.docker_image()
            is_ready = check_vendor_image(image_tag) is None

            with ui.element("div").classes("tactile-card"):
                with ui.row().classes("items-center justify-between w-full q-mb-md"):
                    with ui.row().classes("items-center gap-2"):
                        ui.icon(info["icon"]).style("font-size:1.5rem; color:var(--accent);")
                        ui.label(f"{info['name']} ({adapter.name})").style(
                            "font-size:1.1rem; font-weight:600; color:var(--text-primary);"
                        )
                    status_pill = ui.label(
                        f"● Ready ({image_tag})" if is_ready else "▲ Not installed"
                    ).classes(
                        "save-indicator saved" if is_ready else "save-indicator missing"
                    ).style("margin-bottom:0;")

                qairt_version_select = None
                hailo_whl_state = {"name": ""}

                if slug == "qualcomm":
                    with ui.element("div").classes("config-field"):
                        with ui.element("label").classes("config-field-label"):
                            ui.label("QAIRT Version")
                        with ui.element("div").classes("config-field-control"):
                            qairt_version_select = ui.select(
                                options=QUALCOMM_QAIRT_VERSIONS,
                                value=QUALCOMM_QAIRT_VERSIONS[0],
                            ).props("outlined dense").classes("w-full")
                            ui.label(
                                "The Qualcomm Community SDK archive downloads automatically from Qualcomm Software Center during the container build."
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
                            ):
                                whl_uploader.disable()
                                whl_btn.disable()
                                try:
                                    fname = Path(event.file.name.replace("\\", "/")).name
                                    if Path(fname).suffix.lower() != ".whl":
                                        raise ValueError("Please upload a .whl file.")
                                    vdir.mkdir(parents=True, exist_ok=True)
                                    dest = vdir / fname
                                    await event.file.save(dest)
                                    state["name"] = fname
                                    whl_status.set_text(f"Uploaded wheel: {fname}")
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
                            whl_status = ui.label(
                                f"Detected wheel: {hailo_whl_state['name']}"
                                if hailo_whl_state["name"]
                                else "Upload hailo_dataflow_compiler-*.whl to enable installation."
                            ).classes("text-sm")
                            ui.label(
                                "Private Hailo Dataflow Compiler wheel (saved locally to vendor_containers/hailo/)."
                            ).classes("config-field-help")

                elif slug == "nxp":
                    ui.label(
                        "Installs TensorFlow, LiteRT, and onnx2tf inside an isolated Ubuntu container for ONNX → SavedModel → INT8/FP16 .tflite quantization."
                    ).classes("config-field-help q-mb-md")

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

                        install_btn = ui.button(
                            "Reinstall" if is_ready else "Install",
                            icon="build",
                        ).props("color=primary")
                        if slug == "hailo" and not hailo_whl_state["name"]:
                            install_btn.disable()

                with ui.expansion("Build log", icon="terminal").classes("w-full q-mt-sm"):
                    log_widgets[slug] = ui.textarea().props("readonly outlined").classes("w-full")

                async def run_sdk_build(
                    s=slug,
                    vname=info["name"],
                    vdir=vendor_dir,
                    tag=image_tag,
                    pill=status_pill,
                    bstatus=build_status,
                    ibtn=install_btn,
                    obtn=open_btn,
                    qselect=qairt_version_select,
                    hstate=hailo_whl_state,
                ):
                    buildargs: dict[str, str] = {}
                    if s == "qualcomm" and qselect is not None:
                        buildargs["QAIRT_VERSION"] = str(qselect.value)
                    elif s == "hailo":
                        if not hstate["name"]:
                            bstatus.set_text("Upload a Hailo .whl file first.")
                            bstatus.classes(replace="text-sm text-negative")
                            return
                        buildargs["HAILO_WHL"] = hstate["name"]

                    ibtn.disable()
                    bstatus.set_text("Installing…")
                    bstatus.classes(replace="text-sm")
                    job = ImageBuildJob(s, vdir, tag, buildargs=buildargs)
                    build_jobs[s] = job
                    log_widgets[s].set_value("")
                    try:
                        await run.io_bound(job.start)
                        refresh_build_logs()
                        if job.status == "completed":
                            bstatus.set_text("Installed")
                            bstatus.classes(replace="text-sm text-positive")
                            pill.set_text(f"● Ready ({tag})")
                            pill.classes(replace="save-indicator saved")
                            ibtn.set_text("Reinstall")
                            obtn.set_visibility(True)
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
        image_warning = check_vendor_image(adapter.docker_image())
        if image_warning:
            ui.label(image_warning).classes("text-warning text-sm q-mb-md")

        export_job = None
        initial_model_path = str(config.get("model", {}).get("path", "") or "").strip()
        model_error: str | None = "Inspecting model inputs…" if initial_model_path else None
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
            nonlocal model_error, model_revision
            model_revision += 1
            revision = model_revision
            uploader.disable()
            model_pick_btn.disable()
            model_error = "Inspecting uploaded model…"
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
                if revision == model_revision:
                    apply_inspection(relative.as_posix(), inputs)
            except Exception as exc:
                model_error = f"Model upload failed: {exc}"
                model_details.refresh()
                update_export_state()
            finally:
                uploader.reset()
                uploader.enable()
                model_pick_btn.enable()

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
            model_details()

        async def inspect_current_model():
            nonlocal model_error
            revision = model_revision
            value = str(config.get("model", {}).get("path", "") or "").strip()
            if not value:
                if revision == model_revision:
                    config.setdefault("model", {})["inputs"] = []
                    model_error = None
                    update_model_picker_ui()
                    model_details.refresh()
                    update_export_state()
                return
            try:
                inputs = await run.io_bound(inspect_inputs, local_model_path(adapter.cmon_dir, value))
                if revision == model_revision:
                    apply_inspection(value, inputs)
            except Exception as exc:
                if revision == model_revision:
                    config.setdefault("model", {})["inputs"] = []
                    model_error = f"Model inspection failed: {exc}"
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
                export_status.set_text(
                    "Export completed. Files are in the configured output directory."
                    if export_job.status == "completed"
                    else (export_job.error or "Export failed.")
                )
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

        render_config_form(adapter, config, _autosave, ui_mod=ui, run_mod=run)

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
