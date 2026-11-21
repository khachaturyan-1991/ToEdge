"""ToEdge — NiceGUI pages (landing + vendor config editors)."""

from __future__ import annotations

import json
from pathlib import Path

from nicegui import app, ui, run

from app.core.config import load_config, save_config
from app.core.converter import ConversionJob
from app.vendors.qualcomm import QualcommAdapter

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CSS_PATH = Path(__file__).parent / "style.css"


def _inject_theme():
    """Inject the custom CSS and font links into the page <head>."""
    css_text = CSS_PATH.read_text(encoding="utf-8")
    ui.add_head_html(
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap">'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/icon?family=Material+Icons">'
        f"<style>{css_text}</style>"
    )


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
        "adapter": None,
        "enabled": False,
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


# ── Helpers ────────────────────────────────────────────────────
def _get_nested(d: dict, dotted_key: str):
    """Retrieve a value from a nested dict using a dotted key."""
    keys = dotted_key.split(".")
    for k in keys:
        if isinstance(d, dict):
            d = d.get(k)
        else:
            return None
    return d


def _set_nested(d: dict, dotted_key: str, value):
    """Set a value in a nested dict using a dotted key."""
    keys = dotted_key.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def _header():
    """Render the shared top bar with logo and theme toggle."""
    with ui.element("div").classes("toedge-header"):
        ui.html('<div class="toedge-logo">To<span>Edge</span></div>')
        ui.button(
            icon="dark_mode",
            on_click=lambda: ui.run_javascript(
                "document.body.classList.toggle('dark-mode');"
            ),
        ).props("flat round dense").classes("theme-toggle")


# ── Landing page ───────────────────────────────────────────────
@ui.page("/")
def landing_page():
    """Vendor selection — the first thing users see."""
    _inject_theme()
    _header()
    with ui.element("div").classes("page-container"):
        ui.label("Select a Vendor").classes("page-title")
        ui.label(
            "Choose the target edge platform for your model conversion."
        ).classes("page-subtitle")

        with ui.element("div").classes("vendor-grid"):
            for slug, info in VENDORS.items():
                enabled = info["enabled"]
                with ui.element("div").classes(
                    f"vendor-card {slug}"
                    + ("" if enabled else " disabled")
                ) as card:
                    ui.icon(info["icon"]).classes("vendor-icon")
                    ui.label(info["name"]).classes("vendor-name")
                    ui.label(info["desc"]).classes("vendor-desc")
                    if not enabled:
                        ui.label("Coming soon").style(
                            "font-size:0.72rem; color:var(--text-muted); "
                            "margin-top:10px; font-style:italic;"
                        )
                    else:
                        card.on(
                            "click",
                            lambda s=slug: ui.navigate.to(f"/vendor/{s}"),
                        )
                        card.style("cursor:pointer;")


# ── Vendor config page ─────────────────────────────────────────
@ui.page("/vendor/{slug}")
def vendor_config_page(slug: str):
    """Single scrollable config editor for a given vendor."""
    _inject_theme()
    info = VENDORS.get(slug)
    if not info or not info["enabled"]:
        ui.navigate.to("/")
        return

    adapter = info["adapter"]

    # Determine which config file to load
    config_path = str(adapter.active_config_path)
    try:
        config = load_config(config_path)
    except FileNotFoundError:
        config = load_config(str(adapter.config_template_path))

    _header()

    with ui.element("div").classes("page-container"):
        # Breadcrumb
        with ui.element("div").classes("breadcrumb"):
            ui.link("← Vendors", "/").style(
                "text-decoration:none; color:var(--accent); font-weight:500;"
            )
            ui.label("/").classes("separator")
            ui.label(info["name"]).style("color:var(--text-primary); font-weight:600;")

        ui.label(f"{info['name']} Configuration").classes("page-title")
        ui.label(
            "Edit conversion parameters below. Changes are saved automatically."
        ).classes("page-subtitle")

        # Save indicator
        save_label = ui.label("● All changes saved").classes(
            "save-indicator saved"
        )

        export_job = None

        def refresh_export():
            if export_job is not None:
                export_log.set_value(''.join(list(export_job.logs)))

        async def export_model():
            nonlocal export_job
            export_button.disable()
            export_status.set_text('Exporting…')
            export_job = ConversionJob(slug, config)
            export_log.set_value('')
            try:
                await run.io_bound(export_job.start, adapter)
                refresh_export()
                if export_job.status == 'completed':
                    export_status.set_text('Export completed. Files are in the configured output directory.')
                else:
                    export_status.set_text(export_job.error or 'Export failed.')
            except Exception as exc:
                export_status.set_text(f'Export failed: {exc}')
            finally:
                export_button.enable()

        with ui.row().classes('items-center w-full'):
            export_button = ui.button('Export', icon='play_arrow', on_click=export_model)
            export_status = ui.label('Ready to export').classes('text-sm')
        ui.label('Exports QNN .cpp and .bin files. Paths must be visible inside the conversion container.').classes('text-sm')
        with ui.expansion('Export log', icon='terminal').classes('w-full'):
            export_log = ui.textarea().props('readonly outlined').classes('w-full')
        ui.timer(0.5, refresh_export)

        # ── Auto-save callback ──
        def _autosave(key: str, value, label_ref=save_label):
            """Write updated value back to the YAML file."""
            # Parse list-like strings back to lists
            if isinstance(value, str) and value.strip().startswith("["):
                try:
                    value = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    pass

            _set_nested(config, key, value)
            label_ref.text = "● Saving…"
            label_ref.classes(replace="save-indicator saving")
            save_config(config, config_path)
            label_ref.text = "● All changes saved"
            label_ref.classes(replace="save-indicator saved")

        # ── Build form from adapter field descriptors ──
        current_section = None
        for field in adapter.config_fields:
            section = field.get("section", "General")

            # Open a new section card when the section name changes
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
            current_value = _get_nested(config, key)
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
                        display_value = (
                            str(current_value) if current_value is not None else ""
                        )
                        control = ui.input(value=display_value)
                    elif ftype == "number":
                        control = ui.number(value=current_value or 0)
                    elif ftype == "select":
                        control = ui.select(
                            options=field.get("options", []),
                            value=current_value,
                        )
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

        # close the last section context
        if current_section is not None:
            section_container.__exit__(None, None, None)
