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
    render_header,
    render_vendor_grid,
)
from app.vendors.hailo import HailoAdapter
from app.vendors.qualcomm import QualcommAdapter


# ── Vendor registry ────────────────────────────────────────────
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
        "desc": "eIQ / TensorRT — NPU",
        "icon": "settings_input_component",
        "adapter": None,
        "enabled": False,
    },
    "nvidia": {
        "name": "NVIDIA Jetson",
        "desc": "TensorRT — DLA / GPU",
        "icon": "videogame_asset",
        "adapter": None,
        "enabled": False,
    },
}


# ── Landing page ───────────────────────────────────────────────
@ui.page("/")
def landing_page():
    """Vendor selection — the first thing users see."""
    inject_theme()
    render_header()
    with ui.element("div").classes("page-container"):
        ui.label("Select a Vendor").classes("page-title")
        ui.label(
            "Choose the target edge platform for your model conversion."
        ).classes("page-subtitle")
        image_statuses = []
        for info in VENDORS.values():
            if info["enabled"] and info["adapter"] is not None:
                img = info["adapter"].docker_image()
                err = check_vendor_image(img)
                image_statuses.append((info["name"], img, err is None))
        if image_statuses:
            with ui.row().classes("items-center gap-3 q-mb-md"):
                for vname, img, ok in image_statuses:
                    badge_cls = "save-indicator saved" if ok else "text-warning text-sm"
                    prefix = "●" if ok else "▲"
                    state = "ready" if ok else "not built"
                    ui.label(f"{prefix} {vname} ({img}): {state}").classes(badge_cls)
        render_vendor_grid(VENDORS)


# ── Vendor config page ─────────────────────────────────────────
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
        ui.label(
            "Edit conversion parameters below. Changes are saved automatically."
        ).classes("page-subtitle")

        save_label = ui.label("● All changes saved").classes(
            "save-indicator saved"
        )
        image_warning = check_vendor_image(adapter.docker_image())
        if image_warning:
            ui.label(image_warning).classes("text-warning text-sm q-mb-md")

        export_job = None
        model_error = "Inspecting model inputs…"
        model_revision = 0

        def fields_complete() -> bool:
            """True when every required adapter config field has a non-empty value."""
            for f in adapter.config_fields:
                if f.get("optional"):
                    continue
                value = get_nested(config, f["key"])
                if value is None or (isinstance(value, str) and not value.strip()):
                    return False
            return True

        def update_export_state():
            """Enable Export (green) only when the model is valid and all fields are filled."""
            ready = model_error is None and fields_complete()
            export_button.props(f'color={"positive" if ready else "negative"}')
            export_button.set_enabled(ready)

        @ui.refreshable
        def model_details():
            has_model = bool(config.get("model", {}).get("path"))
            tensors = config.get("model", {}).get("inputs", []) if has_model else []
            rows = [
                [
                    ("Input name", tensor["name"]),
                    ("Shape", json.dumps(tensor["shape"])),
                    ("Data type", tensor["dtype"]),
                ]
                for tensor in tensors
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
                    p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
                    for p in images_dir.iterdir()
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
            ui.html(
                '<div class="config-section-title">'
                '<span class="material-icons">smart_toy</span>'
                "Model</div>"
            )
            uploader = ui.upload(
                label="Upload ONNX model",
                auto_upload=True,
                on_upload=upload_model,
            ).props("accept=.onnx").classes("w-full q-mb-md")
            model_details()

        async def inspect_current_model():
            nonlocal model_error
            revision = model_revision
            try:
                value = config.get("model", {}).get("path", "")
                if not value:
                    raise ValueError("Upload an ONNX model before exporting.")
                inputs = await run.io_bound(
                    inspect_inputs,
                    local_model_path(adapter.cmon_dir, value),
                )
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
                if export_job.status == "completed":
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

        def _autosave(key: str, value, label_ref=save_label):
            """Write updated value back to the YAML file."""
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

        # ── Build form from adapter field descriptors ──
        current_section = None
        for field in adapter.config_fields:
            section = field.get("section", "General")
            if section != current_section:
                if current_section is not None:
                    section_container.__exit__(None, None, None)
                current_section = section
                section_container = ui.element("div").classes("config-section")
                section_container.__enter__()
                icon = field.get("icon", "settings")
                ui.html(
                    f'<div class="config-section-title">'
                    f'<span class="material-icons">{icon}</span>'
                    f"{section}</div>"
                )

            key = field["key"]
            current_value = get_nested(config, key)
            ftype = field["type"]
            label = field["label"]
            help_text = field.get("help", "")
            input_id = f"config-{key.replace('.', '-')}"

            with ui.element("div").classes("config-field"):
                with ui.element("label").props(f'for="{input_id}"').classes(
                    "config-field-label"
                ):
                    ui.label(label)
                with ui.element("div").classes("config-field-control"):
                    if ftype == "text":
                        if isinstance(current_value, list):
                            display_value = json.dumps(current_value) if current_value else ""
                        else:
                            display_value = str(current_value) if current_value is not None else ""
                        control = ui.input(value=display_value)
                    elif ftype == "number":
                        control = ui.number(value=current_value or 0)
                    elif ftype == "select":
                        control = ui.select(
                            options=field.get("options", []),
                            value=current_value,
                        )
                    elif ftype == "folder":
                        cal_dir = adapter.cmon_dir / "calibration"
                        existing_count = len(list(cal_dir.glob("*.npy"))) if cal_dir.is_dir() else 0
                        if (cal_dir / "data.npy").is_file():
                            cal_status_text = "Calibration dataset ready (calibration/data.npy)"
                        elif existing_count:
                            cal_status_text = f"{existing_count} .npy file(s) in calibration/"
                        else:
                            cal_status_text = "No calibration files uploaded yet."

                        async def upload_calibration_folder(event, k=key, dest_dir=cal_dir):
                            folder_btn.disable()
                            try:
                                image_files = [
                                    f for f in event.files
                                    if Path(f.name.replace("\\", "/")).suffix.lower() in ALLOWED_IMAGE_EXTS
                                ]
                                if not image_files:
                                    cal_status.set_text("No .png, .jpg, or .jpeg images found in the selected folder.")
                                    cal_status.classes(replace="text-sm text-negative")
                                    return
                                images_dir = dest_dir / "images"
                                images_dir.mkdir(parents=True, exist_ok=True)
                                for old in images_dir.iterdir():
                                    if old.is_file() and old.suffix.lower() in ALLOWED_IMAGE_EXTS:
                                        old.unlink()
                                for old in dest_dir.glob("*.npy"):
                                    old.unlink()
                                for f in image_files:
                                    filename = Path(f.name.replace("\\", "/")).name
                                    await f.save(images_dir / filename)
                                cal_status.set_text("Converting calibration images to .npy…")
                                processed = await run.io_bound(
                                    adapter.prepare_calibration,
                                    config,
                                    dest_dir,
                                )
                                _autosave(k, "calibration/")
                                cal_status.set_text(
                                    f"Converted {processed} image(s) to .npy in calibration/"
                                )
                                cal_status.classes(replace="text-sm text-positive")
                            except Exception as exc:
                                cal_status.set_text(f"Calibration upload failed: {exc}")
                                cal_status.classes(replace="text-sm text-negative")
                            finally:
                                cal_uploader.reset()
                                folder_btn.enable()

                        cal_uploader = ui.upload(
                            multiple=True,
                            auto_upload=True,
                            on_begin_upload=lambda: cal_status.set_text("Uploading calibration folder…"),
                            on_multi_upload=upload_calibration_folder,
                        ).style("display:none")
                        folder_input = ui.element("input").props(
                            'type="file" webkitdirectory directory multiple'
                        ).style("display:none")
                        folder_input.on(
                            "change",
                            js_handler=(
                                f"(e) => {{ "
                                f"const inp = e.target; "
                                f"const u = getElement({cal_uploader.id}); "
                                f"if (u && u.$refs.qRef && inp.files.length) {{ "
                                f"u.$refs.qRef.addFiles(Array.from(inp.files)); "
                                f"}} "
                                f"inp.value = ''; "
                                f"}}"
                            ),
                        )
                        folder_btn = ui.button(
                            "Choose calibration folder",
                            icon="folder_open",
                        ).props("outline color=primary").on(
                            "click",
                            js_handler=f"() => getHtmlElement({folder_input.id}).click()",
                        )
                        cal_status = ui.label(cal_status_text).classes("text-sm")
                        if help_text:
                            ui.label(help_text).classes("config-field-help")
                        continue
                    elif ftype == "file":
                        accept_ext = field.get("accept", ".alls")
                        dest_rel = field.get("dest", "model_script.alls")
                        current_file = str(current_value).strip() if current_value else ""
                        existing_path = local_model_path(
                            adapter.cmon_dir,
                            current_file or dest_rel,
                        )
                        file_status_text = (
                            f"Active script: {existing_path.name}"
                            if existing_path.is_file()
                            else f"No {accept_ext} script uploaded yet."
                        )

                        async def upload_single_file(event, k=key, ext=accept_ext, target_rel=dest_rel):
                            file_uploader.disable()
                            try:
                                if Path(event.file.name).suffix.lower() != ext.lower():
                                    raise ValueError(f"Please upload a {ext} file.")
                                dest_path = adapter.cmon_dir / target_rel
                                dest_path.parent.mkdir(parents=True, exist_ok=True)
                                await event.file.save(dest_path)
                                _autosave(k, target_rel)
                                file_status.set_text(f"Uploaded {event.file.name} → {target_rel}")
                                file_status.classes(replace="text-sm text-positive")
                            except Exception as exc:
                                file_status.set_text(f"Upload failed: {exc}")
                                file_status.classes(replace="text-sm text-negative")
                            finally:
                                file_uploader.reset()
                                file_uploader.enable()

                        file_uploader = ui.upload(
                            label=f"Upload {label}",
                            auto_upload=True,
                            on_upload=upload_single_file,
                        ).props(f"accept={accept_ext}").classes("w-full")
                        file_status = ui.label(file_status_text).classes("text-sm")
                        if help_text:
                            ui.label(help_text).classes("config-field-help")
                        continue
                    else:
                        continue

                    control.props(
                        f'outlined dense input-id="{input_id}"'
                    ).classes("w-full")
                    control.on(
                        "update:model-value",
                        lambda e, k=key: _autosave(k, e.args),
                    )
                    if help_text:
                        ui.label(help_text).classes("config-field-help")

        if current_section is not None:
            section_container.__exit__(None, None, None)

        with ui.row().classes("items-center justify-between w-full"):
            export_status = ui.label("").classes("text-sm")
            export_button = ui.button("Export", icon="play_arrow", on_click=export_model).props("color=negative")
            export_button.disable()
        ui.label(adapter.export_hint).classes("text-sm")
        with ui.expansion("Export log", icon="terminal").classes("w-full"):
            export_log = ui.textarea().props("readonly outlined").classes("w-full")
        ui.timer(0.5, refresh_export)
