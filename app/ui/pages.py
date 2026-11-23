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
    "nvidia": {
        "name": "NVIDIA Jetson",
        "desc": "TensorRT — DLA / GPU",
        "icon": "videogame_asset",
        "adapter": None,
        "enabled": False,
    },
}


@ui.page("/")
def landing_page():
    """Vendor selection — the first thing users see."""
    inject_theme()
    render_header()
    with ui.element("div").classes("page-container"):
        ui.label("Select a Vendor").classes("page-title")
        ui.label("Choose the target edge platform for your model conversion.").classes("page-subtitle")
        image_statuses = [
            (info["name"], info["adapter"].docker_image(), check_vendor_image(info["adapter"].docker_image()) is None)
            for info in VENDORS.values()
            if info["enabled"] and info["adapter"] is not None
        ]
        if image_statuses:
            with ui.row().classes("items-center gap-3 q-mb-md"):
                for vname, img, ok in image_statuses:
                    badge_cls = "save-indicator saved" if ok else "text-warning text-sm"
                    ui.label(f"{'●' if ok else '▲'} {vname} ({img}): {'ready' if ok else 'not built'}").classes(badge_cls)
        render_vendor_grid(VENDORS)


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
        ui.label(f"{info['name']} Configuration").classes("page-title")
        ui.label("Edit conversion parameters below. Changes are saved automatically.").classes("page-subtitle")
        save_label = ui.label("● All changes saved").classes("save-indicator saved")
        image_warning = check_vendor_image(adapter.docker_image())
        if image_warning:
            ui.label(image_warning).classes("text-warning text-sm q-mb-md")

        export_job = None
        model_error = "Inspecting model inputs…"
        model_revision = 0

        def fields_complete() -> bool:
            for f in adapter.config_fields:
                if f.get("optional"):
                    continue
                value = get_nested(config, f["key"])
                if value is None or (isinstance(value, str) and not value.strip()):
                    return False
            return True

        def update_export_state():
            ready = model_error is None and fields_complete()
            export_button.props(f'color={"positive" if ready else "negative"}')
            export_button.set_enabled(ready)

        @ui.refreshable
        def model_details():
            has_model = bool(config.get("model", {}).get("path"))
            tensors = config.get("model", {}).get("inputs", []) if has_model else []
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
            model_details.refresh()
            update_export_state()

        async def upload_model(event):
            nonlocal model_error, model_revision
            model_revision += 1
            revision = model_revision
            uploader.disable()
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
                uploader.enable()

        with ui.element("div").classes("config-section"):
            ui.html('<div class="config-section-title"><span class="material-icons">smart_toy</span>Model</div>')
            uploader = ui.upload(label="Upload ONNX model", auto_upload=True, on_upload=upload_model).props("accept=.onnx").classes("w-full q-mb-md")
            model_details()

        async def inspect_current_model():
            nonlocal model_error
            revision = model_revision
            try:
                value = config.get("model", {}).get("path", "")
                if not value:
                    raise ValueError("Upload an ONNX model before exporting.")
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

        with ui.row().classes("items-center justify-between w-full"):
            export_status = ui.label("").classes("text-sm")
            export_button = ui.button("Export", icon="play_arrow", on_click=export_model).props("color=negative")
            export_button.disable()
        ui.label(adapter.export_hint).classes("text-sm")
        with ui.expansion("Export log", icon="terminal").classes("w-full"):
            export_log = ui.textarea().props("readonly outlined").classes("w-full")
        ui.timer(0.5, refresh_export)
