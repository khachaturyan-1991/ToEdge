"""Reusable NiceGUI layout and form components for ToEdge pages."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Callable
from uuid import uuid4

from nicegui import ui, run as ng_run

from app.core.analytics import is_vendor_analytics_running, load_analytics_summary
from app.core.calibration_pipeline import (
    ALLOWED_IMAGE_EXTS,
    build_preprocessing_preview,
    deduplicate_image_filename,
    detect_calibration_source,
    resolve_target_hw_dtype_and_layout,
)
from app.core.config import get_nested, set_nested
from app.core.converter import get_export_lock
from app.core.docker_runner import check_vendor_image
from app.core.model_inputs import local_model_path
from app.core.upload_limits import (
    ensure_free_disk_space,
    get_upload_item_size,
    max_calibration_file_count,
    max_calibration_image_bytes,
    max_calibration_total_bytes,
    max_script_upload_bytes,
    validate_saved_file_size,
)

TOKENS_PATH = Path(__file__).parent / "tokens.css"
CSS_PATH = Path(__file__).parent / "style.css"


def inject_theme() -> None:
    """Inject design tokens and custom CSS into the page <head> (fully offline-safe)."""
    tokens_text = TOKENS_PATH.read_text(encoding="utf-8")
    css_text = CSS_PATH.read_text(encoding="utf-8")
    ui.add_head_html(
        '<meta name="color-scheme" content="dark light">'
        f"<style>{tokens_text}\n{css_text}</style>"
    )


def render_header() -> None:
    """Render the shared top bar with logo on the left and History, Install SDKs, and theme toggle on the right."""
    with ui.element("div").classes("toedge-header"):
        ui.html('<a href="/" class="toedge-logo" style="text-decoration:none;">To<span>Edge</span></a>')
        with ui.element("div").classes("toedge-header-right"):
            ui.link("History", "/history").classes("header-nav-link")
            ui.link("Install SDKs", "/install").classes("header-nav-link")
            ui.button(
                icon="dark_mode",
                on_click=lambda: ui.run_javascript(
                    "document.body.classList.toggle('light-mode');"
                ),
            ).props('flat round dense aria-label="Toggle color theme"').classes("theme-toggle")


def render_breadcrumb(vendor_name: str) -> None:
    """Render the breadcrumb navigation bar on vendor pages."""
    with ui.element("div").classes("breadcrumb"):
        ui.link("← Vendors", "/").classes("breadcrumb-pill")
        ui.label("/").classes("separator")
        ui.label(vendor_name).style("color:var(--text-primary); font-weight:600;")


def render_vendor_grid(
    vendors: dict[str, dict],
    *,
    ui_mod=ui,
    image_checker=check_vendor_image,
) -> None:
    """Render the 3-column grid of selectable vendor cards with keyboard focus/activation and in-card status pills."""
    with ui_mod.element("div").classes("vendor-grid"):
        for slug, info in vendors.items():
            enabled = bool(info["enabled"])
            adapter = info.get("adapter")
            image_ready = (
                enabled
                and adapter is not None
                and image_checker(adapter.docker_image(), allow_any_repo_tag=True) is None
            )
            target_route = f"/vendor/{slug}" if image_ready else f"/install?vendor={slug}"
            with ui_mod.element("div").classes(
                f"vendor-card {slug}" + ("" if enabled else " disabled")
            ) as card:
                if enabled and adapter is not None:
                    badge_cls = (
                        "save-indicator saved vendor-card-status"
                        if image_ready
                        else "save-indicator missing vendor-card-status"
                    )
                    ui_mod.label("● Ready" if image_ready else "▲ Not installed").classes(badge_cls)
                ui_mod.icon(info["icon"]).classes("vendor-icon")
                ui_mod.label(info["name"]).classes("vendor-name")
                ui_mod.label(info["desc"]).classes("vendor-desc")
                if not enabled:
                    card.props('aria-disabled="true" tabindex="-1"')
                    ui_mod.label("Coming soon").style(
                        "font-size:0.72rem; color:var(--text-muted); "
                        "margin-top:10px; font-style:italic;"
                    )
                else:
                    status_desc = "Ready" if image_ready else "Not installed"
                    aria_label = f"{info['name']} — {info['desc']} ({status_desc})"
                    card.props(
                        f'role="button" tabindex="0" aria-disabled="false" aria-label="{aria_label}"'
                    )
                    card.on("click", lambda route=target_route: ui_mod.navigate.to(route))
                    card.on("keydown.enter", lambda route=target_route: ui_mod.navigate.to(route))
                    card.on("keydown.space.prevent", lambda route=target_route: ui_mod.navigate.to(route))
                    card.style("cursor:pointer;")


TEXT_INPUT_DEBOUNCE_MS = 400


def render_config_form(
    adapter,
    config: dict,
    autosave_fn,
    ui_mod=ui,
    run_mod=ng_run,
    extra_advanced_renderer: Callable[[], None] | None = None,
    analytics_handlers: dict | None = None,
) -> dict[str, Callable]:
    """
    Build sectioned configuration controls from `adapter.config_fields`:
    renders non-advanced fields in the visible top section first, followed by all
    `'advanced': True` fields inside a single collapsible `'Advanced'` expansion
    (`value=False` by default, or auto-opened if `config_error()` flags an advanced setting).
    """
    slider_updaters: dict[str, Callable[[int], None]] = {}
    field_updaters: dict[str, Callable[[object], None]] = {}
    select_updaters: dict[str, Callable] = {}
    conditional_refreshers: list[Callable[[], None]] = []
    analytics_input_controls: list[object] = []
    active_docker_ver = str(config.get("docker_version") or "").strip() or None

    if hasattr(adapter, "apply_config_defaults") and callable(adapter.apply_config_defaults):
        adapter.apply_config_defaults(config, docker_version=active_docker_ver)

    adv_expansion_ref: dict[str, object] = {"expansion": None, "pill": None}

    def _compute_adv_pill() -> tuple[str, str]:
        mod_count = (
            adapter.count_modified_advanced_fields(config)
            if hasattr(adapter, "count_modified_advanced_fields") and callable(adapter.count_modified_advanced_fields)
            else 0
        )
        if mod_count <= 0:
            return "Default", "save-indicator saved advanced-status-pill"
        return f"{mod_count} modified", "save-indicator saving advanced-status-pill"

    def _refresh_conditionals() -> None:
        for refresh_fn in conditional_refreshers:
            refresh_fn()

    advanced_refresh_count = {"n": 0}

    def _refresh_advanced_state() -> None:
        advanced_refresh_count["n"] += 1
        _refresh_conditionals()
        pill = adv_expansion_ref["pill"]
        exp = adv_expansion_ref["expansion"]
        if pill is not None:
            txt, cls = _compute_adv_pill()
            pill.set_text(txt)
            pill.classes(replace=cls)
        if (
            exp is not None
            and hasattr(adapter, "has_advanced_config_error")
            and callable(adapter.has_advanced_config_error)
            and adapter.has_advanced_config_error(config)
        ):
            if hasattr(exp, "open") and callable(exp.open):
                exp.open()
            else:
                exp.value = True

    def wrapped_autosave(k: str, v: object) -> None:
        refreshes_before = advanced_refresh_count["n"]
        autosave_fn(k, v)
        # The vendor page's autosave already refreshes advanced state; avoid doing that work twice.
        if advanced_refresh_count["n"] == refreshes_before:
            _refresh_advanced_state()

    def _render_fields_list(fields: list[dict]) -> None:
        current_section = None
        section_container = None
        last_prep_key = next(
            (f["key"] for f in reversed(fields) if str(f.get("key", "")).startswith("calibration.preprocessing.")),
            None,
        )
        for field in fields:
            section = field.get("section", "General")
            if section != current_section:
                if current_section is not None and section_container is not None:
                    section_container.__exit__(None, None, None)
                current_section = section
                section_container = ui_mod.element("div").classes("config-section")
                section_container.__enter__()
                icon = field.get("icon", "settings")
                ui_mod.html(
                    f'<div class="config-section-title">'
                    f'<span class="material-icons">{icon}</span>'
                    f"{section}</div>"
                )

            key = field["key"]
            has_explicit = (
                adapter._has_explicit_key(config, key)
                if hasattr(adapter, "_has_explicit_key") and callable(adapter._has_explicit_key)
                else True
            )
            current_value = get_nested(config, key)
            if current_value is None and not has_explicit:
                default_val = (
                    adapter.default_for_field(field, docker_version=active_docker_ver)
                    if hasattr(adapter, "default_for_field") and callable(adapter.default_for_field)
                    else field.get("default")
                )
                if default_val is not None:
                    current_value = default_val
                    set_nested(config, key, current_value)

            ftype = field["type"]
            label = field["label"]
            help_text = field.get("help", "")
            input_id = f"config-{key.replace('.', '-')}"

            if ftype == "analytics_panel":
                _render_analytics_panel(
                    adapter,
                    config,
                    field,
                    analytics_handlers,
                    select_updaters,
                    analytics_input_controls,
                    ui_mod,
                )
                continue

            with ui_mod.element("div").classes("config-field") as field_row:
                visible_when = field.get("visible_when")
                if isinstance(visible_when, (tuple, list)) and len(visible_when) == 2:
                    dep_key, dep_expected = visible_when

                    def _sync_field_visibility(row=field_row, dk=dep_key, dv=dep_expected) -> None:
                        actual = get_nested(config, dk)
                        is_vis = (
                            actual in dv
                            if isinstance(dv, (list, tuple, set, frozenset))
                            else actual == dv
                        )
                        row.set_visibility(bool(is_vis))

                    _sync_field_visibility()
                    conditional_refreshers.append(_sync_field_visibility)

                with ui_mod.element("label").props(f'for="{input_id}"').classes("config-field-label"):
                    ui_mod.label(label)
                with ui_mod.element("div").classes("config-field-control"):
                    if ftype == "text":
                        if isinstance(current_value, list):
                            display_value = json.dumps(current_value) if current_value else ""
                        else:
                            display_value = str(current_value) if current_value is not None else ""
                        control = ui_mod.input(value=display_value)

                        def _set_text_val(new_val: object, ctrl=control) -> None:
                            if isinstance(new_val, list):
                                ctrl.value = json.dumps(new_val) if new_val else ""
                            else:
                                ctrl.value = str(new_val) if new_val is not None else ""
                            ctrl.update()

                        field_updaters[key] = _set_text_val
                    elif ftype == "number":
                        control = ui_mod.number(value=current_value or 0)

                        def _set_num_val(new_val: object, ctrl=control) -> None:
                            ctrl.value = new_val if new_val is not None else 0
                            ctrl.update()

                        field_updaters[key] = _set_num_val
                    elif ftype == "select":
                        if isinstance(current_value, dict):
                            current_value = current_value.get("label") or current_value.get("value")
                        options_fn = field.get("options_for_version")
                        if callable(options_fn):
                            options = list(options_fn(active_docker_ver))
                        else:
                            options = list(field.get("options", []))
                        option_labels = field.get("option_labels")
                        is_explicit_empty = has_explicit and (
                            current_value is None
                            or (isinstance(current_value, str) and not current_value.strip())
                        )
                        if options and current_value not in options and not is_explicit_empty:
                            current_value = options[0]
                            set_nested(config, key, current_value)
                        if isinstance(option_labels, dict):
                            select_opts: list | dict = {
                                opt: str(option_labels.get(opt, opt)) for opt in options
                            }
                        else:
                            select_opts = options
                        select_val = current_value if current_value in options else None
                        control = ui_mod.select(options=select_opts, value=select_val)

                        def _update_select(
                            new_opts: list | dict,
                            new_val: object,
                            ctrl=control,
                            opt_lbls=option_labels,
                        ) -> None:
                            if isinstance(new_opts, dict):
                                valid_keys = list(new_opts.keys())
                                ctrl.options = dict(new_opts)
                            elif isinstance(opt_lbls, dict):
                                valid_keys = list(new_opts)
                                ctrl.options = {
                                    opt: str(opt_lbls.get(opt, opt)) for opt in valid_keys
                                }
                            else:
                                valid_keys = list(new_opts)
                                ctrl.options = valid_keys
                            ctrl.value = new_val if new_val in valid_keys else None
                            ctrl.update()

                        def _set_select_val(
                            new_val: object,
                            ctrl=control,
                            allowed=options,
                        ) -> None:
                            ctrl.value = new_val if new_val in allowed else None
                            ctrl.update()

                        select_updaters[key] = _update_select
                        field_updaters[key] = _set_select_val
                    elif ftype == "slider":
                        _render_slider_field(
                            key,
                            current_value,
                            field,
                            help_text,
                            wrapped_autosave,
                            slider_updaters,
                            ui_mod,
                        )
                        if key in slider_updaters:
                            field_updaters[key] = lambda v, fn=slider_updaters[key]: fn(int(v))
                        continue
                    elif ftype == "folder":
                        _render_folder_field(
                            adapter,
                            config,
                            key,
                            help_text,
                            wrapped_autosave,
                            ui_mod,
                            run_mod,
                            on_uploaded=lambda: (
                                select_updaters["__refresh_preprocessing_preview__"]()
                                if callable(select_updaters.get("__refresh_preprocessing_preview__"))
                                else None
                            ),
                        )
                        continue
                    elif ftype == "file":
                        _render_file_field(
                            adapter,
                            key,
                            label,
                            current_value,
                            field,
                            help_text,
                            wrapped_autosave,
                            field_updaters,
                            ui_mod,
                            config=config,
                            conditional_refreshers=conditional_refreshers,
                        )
                        continue
                    else:
                        continue

                    control.props(f'outlined dense input-id="{input_id}"').classes("w-full")
                    if ftype in ("text", "number"):
                        # Save once typing pauses instead of on every keystroke.
                        control.props(f"debounce={TEXT_INPUT_DEBOUNCE_MS}")
                    if section == "Analytics" or key.startswith("analytics."):
                        analytics_input_controls.append(control)
                    on_change_updates = field.get("on_change_updates")
                    if ftype == "select":
                        def _handle_select_change(
                            _e,
                            k=key,
                            ctrl=control,
                            side_fn=on_change_updates,
                        ) -> None:
                            chosen = "" if ctrl.value is None else ctrl.value
                            wrapped_autosave(k, chosen)
                            if callable(side_fn):
                                extra = side_fn(chosen) or {}
                                for extra_k, extra_v in extra.items():
                                    if extra_k == k:
                                        continue
                                    if extra_k in field_updaters:
                                        field_updaters[extra_k](extra_v)
                                    wrapped_autosave(extra_k, extra_v)

                        control.on("update:model-value", _handle_select_change)
                    else:
                        control.on("update:model-value", lambda e, k=key: wrapped_autosave(k, e.args))

                    warning_when = field.get("warning_when")
                    if isinstance(warning_when, (tuple, list)) and len(warning_when) == 3:
                        warn_key, warn_expected, warn_msg = warning_when
                        warn_lbl = (
                            ui_mod.label(f"▲ {warn_msg}")
                            .classes("text-warning text-sm q-mt-xs config-field-warning")
                            .props("role=status")
                        )

                        def _sync_field_warning(
                            el=warn_lbl,
                            wk=warn_key,
                            wv=warn_expected,
                        ) -> None:
                            actual = get_nested(config, wk)
                            show = (
                                actual in wv
                                if isinstance(wv, (list, tuple, set, frozenset))
                                else actual == wv
                            )
                            el.set_visibility(bool(show))

                        _sync_field_warning()
                        conditional_refreshers.append(_sync_field_warning)

                    if help_text:
                        ui_mod.label(help_text).classes("config-field-help")

            if last_prep_key is not None and key == last_prep_key:
                _render_preprocessing_preview(
                    adapter,
                    config,
                    select_updaters,
                    conditional_refreshers,
                    ui_mod,
                )

        if current_section is not None and section_container is not None:
            section_container.__exit__(None, None, None)

    basic_fields = [f for f in adapter.config_fields if not f.get("advanced", False)]
    advanced_fields = [f for f in adapter.config_fields if f.get("advanced", False)]

    _render_fields_list(basic_fields)

    if advanced_fields or extra_advanced_renderer is not None:
        initial_open = (
            adapter.has_advanced_config_error(config)
            if hasattr(adapter, "has_advanced_config_error") and callable(adapter.has_advanced_config_error)
            else False
        )
        pill_text, pill_cls = _compute_adv_pill()
        with ui_mod.expansion("Advanced", icon="tune", value=bool(initial_open)).classes(
            "w-full advanced-expansion"
        ) as adv_expansion:
            adv_expansion_ref["expansion"] = adv_expansion
            if hasattr(adv_expansion, "add_slot"):
                with adv_expansion.add_slot("header"):
                    with ui_mod.row().classes("items-center justify-between w-full q-pr-sm"):
                        with ui_mod.row().classes("items-center gap-2"):
                            ui_mod.icon("tune").classes("advanced-header-icon")
                            ui_mod.label("Advanced").classes("advanced-header-title")
                        adv_expansion_ref["pill"] = ui_mod.label(pill_text).classes(pill_cls)
            else:
                adv_expansion_ref["pill"] = ui_mod.label(pill_text).classes(pill_cls)

            if extra_advanced_renderer is not None:
                extra_advanced_renderer()
            _render_fields_list(advanced_fields)

    select_updaters["__refresh_advanced_state__"] = _refresh_advanced_state
    select_updaters["__advanced_expansion__"] = adv_expansion_ref["expansion"]
    select_updaters["__field_updaters__"] = field_updaters
    return select_updaters


def _render_slider_field(
    key: str,
    current_value,
    field: dict,
    help_text: str,
    autosave_fn,
    slider_updaters: dict[str, Callable[[int], None]],
    ui_mod,
) -> None:
    min_val = int(field.get("min", 0))
    max_val = int(field.get("max", 4))
    step_val = int(field.get("step", 1))
    default_val = int(field.get("default", min_val))
    try:
        val = int(current_value) if current_value is not None else default_val
    except (TypeError, ValueError):
        val = default_val
    val = max(min_val, min(max_val, val))
    level_labels: dict[int, str] = field.get("level_labels", {})

    with ui_mod.element("div").classes("slider-field-box"):
        with ui_mod.element("div").classes("slider-header-row"):
            badge_lbl = ui_mod.label(level_labels.get(val, str(val))).classes("slider-level-badge")
            ui_mod.label(f"Level {min_val}–{max_val}").classes("slider-range-hint")
        slider = (
            ui_mod.slider(min=min_val, max=max_val, step=step_val, value=val)
            .props("markers snap label-always color=primary")
            .classes("w-full tactile-slider")
        )
        if level_labels:
            with ui_mod.element("div").classes("slider-ticks-row"):
                for lvl in range(min_val, max_val + 1, step_val):
                    ui_mod.label(level_labels.get(lvl, str(lvl))).classes("slider-tick-label")

    def on_slider_change(e, k=key, bl=badge_lbl, ll=level_labels, dval=default_val):
        try:
            new_v = int(round(float(e.args))) if e.args is not None else dval
        except (TypeError, ValueError):
            new_v = dval
        bl.set_text(ll.get(new_v, str(new_v)))
        autosave_fn(k, new_v)

    slider.on("update:model-value", on_slider_change)

    def set_slider_val(new_v: int, s=slider, bl=badge_lbl, ll=level_labels):
        iv = int(new_v)
        s.value = iv
        bl.set_text(ll.get(iv, str(iv)))

    slider_updaters[key] = set_slider_val
    if help_text:
        ui_mod.label(help_text).classes("config-field-help")


def _render_folder_field(
    adapter,
    config: dict,
    key: str,
    help_text: str,
    autosave_fn,
    ui_mod,
    run_mod,
    on_uploaded: Callable[[], None] | None = None,
) -> None:
    cal_dir = adapter.cmon_dir / "calibration"
    cal_src = detect_calibration_source(cal_dir)
    existing_count = len(list(cal_dir.glob("*.npy"))) if cal_dir.is_dir() else 0
    if cal_src == "uploaded":
        if (cal_dir / "data.npy").is_file():
            cal_status_text = "Calibration dataset ready (calibration/data.npy)"
        elif existing_count:
            cal_status_text = f"{existing_count} .npy file(s) in calibration/"
        else:
            cal_status_text = "Calibration images ready in calibration/images/"
    else:
        cal_status_text = "No calibration folder uploaded (synthetic calibration will be generated automatically)."

    async def upload_calibration_folder(event, k=key, dest_dir=cal_dir):
        export_lock = get_export_lock(adapter.slug)
        if not export_lock.acquire(blocking=False):
            cal_status.set_text(
                f"Cannot modify calibration while a {adapter.name} export is running."
            )
            cal_status.classes(replace="text-sm text-negative")
            cal_uploader.reset()
            return

        folder_btn.disable()
        staging_dir = dest_dir.parent / f".calibration_staging_{uuid4().hex}"
        backup_dir = dest_dir.parent / f".calibration_backup_{uuid4().hex}"
        lock_released = False
        try:
            image_files = [
                f for f in event.files
                if Path(f.name.replace("\\", "/")).suffix.lower() in ALLOWED_IMAGE_EXTS
            ]
            if not image_files:
                cal_status.set_text("No .png, .jpg, or .jpeg images found in the selected folder.")
                cal_status.classes(replace="text-sm text-negative")
                return
            max_files = max_calibration_file_count()
            if len(image_files) > max_files:
                raise ValueError(
                    f"Calibration folder contains {len(image_files)} images (maximum allowed is {max_files})."
                )
            max_img_bytes = max_calibration_image_bytes()
            max_tot_bytes = max_calibration_total_bytes()
            known_total = 0
            for f in image_files:
                sz = get_upload_item_size(f)
                if sz is not None:
                    if sz <= 0:
                        raise ValueError(f"Calibration image '{f.name}' is empty.")
                    if sz > max_img_bytes:
                        raise ValueError(
                            f"Calibration image '{f.name}' exceeds per-image limit ({max_img_bytes // (1024 * 1024)} MiB)."
                        )
                    known_total += sz
                    if known_total > max_tot_bytes:
                        raise ValueError(
                            f"Calibration folder exceeds aggregate size limit ({max_tot_bytes // (1024 * 1024)} MiB)."
                        )
            ensure_free_disk_space(dest_dir.parent, required_bytes=known_total)
            staging_images = staging_dir / "images"
            staging_images.mkdir(parents=True, exist_ok=True)
            seen_names: set[str] = set()
            renamed_duplicates = 0
            saved_total = 0
            for f in image_files:
                unique_name, was_renamed = deduplicate_image_filename(f.name, seen_names)
                if was_renamed:
                    renamed_duplicates += 1
                img_dest = staging_images / unique_name
                await f.save(img_dest)
                saved_total += validate_saved_file_size(
                    img_dest,
                    max_bytes=max_img_bytes,
                    label=f"Calibration image '{unique_name}'",
                )
                if saved_total > max_tot_bytes:
                    raise ValueError(
                        f"Calibration folder exceeds aggregate size limit ({max_tot_bytes // (1024 * 1024)} MiB)."
                    )
            cal_status.set_text("Converting calibration images to .npy…")
            processed = await run_mod.io_bound(adapter.prepare_calibration, config, staging_dir)

            # Atomically publish the validated staging directory
            if dest_dir.exists():
                dest_dir.rename(backup_dir)
            try:
                staging_dir.rename(dest_dir)
            except Exception:
                if backup_dir.exists() and not dest_dir.exists():
                    backup_dir.rename(dest_dir)
                raise
            finally:
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)

            export_lock.release()
            lock_released = True
            autosave_fn(k, "calibration/")
            dup_note = (
                f" ({renamed_duplicates} duplicate filename(s) renamed)"
                if renamed_duplicates
                else ""
            )
            cal_status.set_text(f"Converted {processed} image(s) to .npy in calibration/{dup_note}")
            cal_status.classes(replace="text-sm text-positive")
            if callable(on_uploaded):
                on_uploaded()
        except Exception as exc:
            cal_status.set_text(f"Calibration upload failed: {exc}")
            cal_status.classes(replace="text-sm text-negative")
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            cal_uploader.reset()
            folder_btn.enable()
            if not lock_released:
                export_lock.release()

    cal_uploader = ui_mod.upload(
        multiple=True,
        auto_upload=True,
        on_begin_upload=lambda: cal_status.set_text("Uploading calibration folder…"),
        on_multi_upload=upload_calibration_folder,
    ).style("display:none")
    folder_input = ui_mod.element("input").props('type="file" webkitdirectory directory multiple').style("display:none")
    folder_input.on(
        "change",
        js_handler=(
            f"(e) => {{ const inp = e.target; const u = getElement({cal_uploader.id}); "
            f"if (u && u.$refs.qRef && inp.files.length) {{ u.$refs.qRef.addFiles(Array.from(inp.files)); }} "
            f"inp.value = ''; }}"
        ),
    )
    folder_btn = ui_mod.button("Choose calibration folder", icon="folder_open").props("outline color=primary").on(
        "click", js_handler=f"() => getHtmlElement({folder_input.id}).click()"
    )
    cal_status = ui_mod.label(cal_status_text).classes("text-sm")
    if help_text:
        ui_mod.label(help_text).classes("config-field-help")


def _render_preprocessing_preview(
    adapter,
    config: dict,
    select_updaters: dict[str, Callable],
    conditional_refreshers: list[Callable[[], None]],
    ui_mod,
) -> None:
    """Render a vendor-agnostic side-by-side Original vs. Preprocessed calibration preview."""
    preview_state: dict[str, int] = {"index": 0, "total": 0}

    with ui_mod.element("div").classes("prep-preview-box") as preview_box:
        with ui_mod.row().classes("items-center justify-between w-full gap-2 q-mb-sm"):
            ui_mod.label("Preprocessing Preview").classes("prep-preview-title")
            with ui_mod.row().classes("items-center gap-2") as nav_row:
                prev_btn = ui_mod.button(icon="chevron_left").props("flat dense round")
                sample_lbl = ui_mod.label("").classes("text-xs").style("color: var(--text-secondary);")
                next_btn = ui_mod.button(icon="chevron_right").props("flat dense round")

        content_row = ui_mod.element("div").classes("prep-preview-grid")

    def _refresh_preview() -> None:
        raw_cal = str(get_nested(config, "calibration.directory") or "calibration/").strip() or "calibration/"
        try:
            cal_dir = local_model_path(adapter.cmon_dir, raw_cal)
        except Exception:
            preview_box.set_visibility(False)
            return

        images_dir = cal_dir / "images"
        try:
            target_h, target_w, dtype, _ = resolve_target_hw_dtype_and_layout(config, adapter.cmon_dir)
        except Exception:
            target_h, target_w, dtype = 224, 224, "float32"

        prep_cfg = get_nested(config, "calibration.preprocessing")
        preview = build_preprocessing_preview(
            images_dir=images_dir,
            target_h=target_h,
            target_w=target_w,
            preprocessing_cfg=prep_cfg if isinstance(prep_cfg, dict) else {},
            dtype=dtype,
            sample_index=preview_state["index"],
        )
        if preview is None:
            preview_box.set_visibility(False)
            return

        preview_state["index"] = int(preview["sample_index"])
        preview_state["total"] = int(preview["total_images"])
        preview_box.set_visibility(True)

        has_multiple = preview_state["total"] > 1
        nav_row.set_visibility(has_multiple)
        if has_multiple:
            sample_lbl.set_text(f"{preview_state['index'] + 1} / {preview_state['total']}")

        orig_meta = preview["original_meta"]
        prep_meta = preview["preprocessed_meta"]
        strategy_lbl = str(prep_meta["resize_strategy"]).replace("_", " ").title()
        color_note = " · BGR (displayed as RGB)" if prep_meta["color_format"] == "bgr" else " · RGB"

        content_row.clear()
        with content_row:
            with ui_mod.element("div").classes("prep-preview-pane"):
                ui_mod.label(f"Original — {orig_meta['filename']}").classes("prep-preview-caption")
                ui_mod.image(preview["original_data_uri"]).classes("prep-preview-img")
                ui_mod.label(
                    f"{orig_meta['shape']} · {orig_meta['dtype']} · range {orig_meta['value_range']}"
                ).classes("prep-preview-meta")
            with ui_mod.element("div").classes("prep-preview-pane"):
                ui_mod.label(f"Preprocessed ({strategy_lbl}{color_note})").classes("prep-preview-caption")
                ui_mod.image(preview["preprocessed_data_uri"]).classes("prep-preview-img")
                ui_mod.label(
                    f"{prep_meta['shape']} · {prep_meta['dtype']} · range {prep_meta['value_range']}"
                ).classes("prep-preview-meta")

    def _step_sample(delta: int) -> None:
        if preview_state["total"] <= 1:
            return
        preview_state["index"] = (preview_state["index"] + delta) % preview_state["total"]
        _refresh_preview()

    prev_btn.on_click(lambda _e=None: _step_sample(-1))
    next_btn.on_click(lambda _e=None: _step_sample(1))

    conditional_refreshers.append(_refresh_preview)
    select_updaters["__refresh_preprocessing_preview__"] = _refresh_preview
    _refresh_preview()


def _render_file_field(
    adapter,
    key: str,
    label: str,
    current_value,
    field: dict,
    help_text: str,
    autosave_fn,
    field_updaters: dict[str, Callable[[object], None]],
    ui_mod,
    config: dict | None = None,
    conditional_refreshers: list[Callable[[], None]] | None = None,
) -> None:
    accept_ext = field.get("accept", ".alls")
    dest_rel = field.get("dest", "model_script.alls")
    on_upload_hook = field.get("on_upload")
    current_file = str(current_value).strip() if current_value else ""
    existing_path = local_model_path(adapter.cmon_dir, current_file or dest_rel)
    has_existing = existing_path.is_file()
    file_status_text = (
        f"Active script: {existing_path.name}" if has_existing else f"No {accept_ext} script uploaded yet."
    )
    initial_script_text = (
        existing_path.read_text(encoding="utf-8", errors="replace") if has_existing else ""
    )

    async def upload_single_file(event, k=key, ext=accept_ext, target_rel=dest_rel, hook=on_upload_hook):
        export_lock = get_export_lock(adapter.slug)
        if not export_lock.acquire(blocking=False):
            file_status.set_text(
                f"Cannot replace {label} while a {adapter.name} export is running."
            )
            file_status.classes(replace="text-sm text-negative")
            file_uploader.reset()
            return

        file_uploader.disable()
        file_btn.disable()
        tmp_path: Path | None = None
        lock_released = False
        try:
            if Path(event.file.name).suffix.lower() != ext.lower():
                raise ValueError(f"Please upload a {ext} file.")
            dest_path = adapter.cmon_dir / target_rel
            ensure_free_disk_space(dest_path.parent)
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest_path.parent / f".{dest_path.name}.{uuid4().hex}.part"
            await event.file.save(tmp_path)
            validate_saved_file_size(
                tmp_path,
                max_bytes=max_script_upload_bytes(),
                label=f"Uploaded {ext} file",
            )
            tmp_path.replace(dest_path)
            export_lock.release()
            lock_released = True
            autosave_fn(k, target_rel)
            if callable(hook):
                extra_updates = hook(dest_path) or {}
                for extra_key, extra_val in extra_updates.items():
                    if extra_key in field_updaters:
                        field_updaters[extra_key](extra_val)
                    autosave_fn(extra_key, extra_val)
            file_status.set_text(f"Uploaded {event.file.name} → {target_rel}")
            file_status.classes(replace="text-sm text-positive")
            if callable(script_viewer_ref.get("refresh")):
                script_viewer_ref["refresh"]()
            else:
                script_viewer.set_value(dest_path.read_text(encoding="utf-8", errors="replace"))
                script_expansion.set_visibility(True)
        except Exception as exc:
            file_status.set_text(f"Upload failed: {exc}")
            file_status.classes(replace="text-sm text-negative")
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            file_uploader.reset()
            file_uploader.enable()
            file_btn.enable()
            if not lock_released:
                export_lock.release()

    file_uploader = ui_mod.upload(
        label=f"Upload {label}", auto_upload=True, on_upload=upload_single_file
    ).props(f"accept={accept_ext}").style("display:none")
    file_input = ui_mod.element("input").props(f'type="file" accept="{accept_ext}"').style("display:none")
    file_input.on(
        "change",
        js_handler=(
            f"(e) => {{ const inp = e.target; const u = getElement({file_uploader.id}); "
            f"if (u && u.$refs.qRef && inp.files.length) {{ u.$refs.qRef.addFiles(Array.from(inp.files)); }} "
            f"inp.value = ''; }}"
        ),
    )
    file_btn = ui_mod.button(f"Choose {label.lower()}", icon="upload_file").props("outline color=primary").on(
        "click", js_handler=f"() => getHtmlElement({file_input.id}).click()"
    )
    script_viewer_ref: dict[str, object] = {"refresh": None}

    file_status = ui_mod.label(file_status_text).classes("text-sm")
    if help_text:
        ui_mod.label(help_text).classes("config-field-help")
    with ui_mod.expansion("View model script", icon="description").classes("w-full q-mt-sm") as script_expansion:
        build_effective_fn = getattr(adapter, "build_effective_script", None)
        has_effective_hook = callable(build_effective_fn) and isinstance(config, dict)
        initial_payload: dict | None = None
        if has_effective_hook:
            try:
                res = build_effective_fn(config)
                initial_payload = res if isinstance(res, dict) else None
            except Exception:
                initial_payload = None

        if has_effective_hook and initial_payload is not None:
            slug = str(getattr(adapter, "slug", None) or "vendor")
            script_view_state = {"mode": "effective"}
            with ui_mod.row().classes("items-center justify-between w-full gap-2 q-mb-xs flex-wrap"):
                mode_toggle = ui_mod.toggle(
                    {
                        "effective": "Effective script (sent to compiler)",
                        "uploaded": "Uploaded script (read-only)",
                    },
                    value="effective",
                ).props("dense no-caps toggle-color=primary")
                with ui_mod.row().classes("items-center gap-2"):
                    changed_badge = ui_mod.label("Modified by UI settings").classes(
                        "save-indicator warning"
                    )
                    download_btn = ui_mod.button(
                        "Download effective script",
                        icon="download",
                    ).props(
                        f'flat dense color=primary href="/api/vendor/{slug}/effective-script" target="_blank"'
                    )
            script_viewer = (
                ui_mod.textarea(value=str(initial_payload.get("effective_text") or ""))
                .props("readonly outlined autogrow")
                .classes("w-full")
            )
            script_error_lbl = ui_mod.label("").classes("text-xs text-negative")
            script_error_lbl.set_visibility(False)

            def _refresh_script_viewer() -> None:
                try:
                    payload = build_effective_fn(config)
                except ValueError as exc:
                    script_error_lbl.set_text(str(exc))
                    script_error_lbl.set_visibility(True)
                    changed_badge.set_visibility(False)
                    download_btn.disable()
                    script_expansion.set_visibility(True)
                    return
                if not isinstance(payload, dict):
                    script_expansion.set_visibility(has_existing)
                    return
                script_error_lbl.set_visibility(False)
                eff_txt = str(payload.get("effective_text") or "")
                up_txt = str(payload.get("uploaded_text") or "")
                is_changed = bool(payload.get("changed", eff_txt.strip() != up_txt.strip()))
                changed_badge.set_visibility(is_changed)
                if eff_txt:
                    download_btn.enable()
                else:
                    download_btn.disable()
                shown = eff_txt if script_view_state["mode"] == "effective" else up_txt
                script_viewer.set_value(shown)
                script_expansion.set_visibility(bool(eff_txt or up_txt or has_existing))

            def _on_mode_change(e) -> None:
                val = getattr(e, "value", None)
                script_view_state["mode"] = "uploaded" if val == "uploaded" else "effective"
                _refresh_script_viewer()

            mode_toggle.on_value_change(_on_mode_change)
            script_viewer_ref["refresh"] = _refresh_script_viewer
            if isinstance(conditional_refreshers, list):
                conditional_refreshers.append(_refresh_script_viewer)
            _refresh_script_viewer()
        else:
            script_viewer = (
                ui_mod.textarea(value=initial_script_text)
                .props("readonly outlined autogrow")
                .classes("w-full")
            )
            script_expansion.set_visibility(has_existing)


def _format_analytics_timestamp(raw_ts: object) -> str:
    text = str(raw_ts or "").strip()
    if not text:
        return ""
    cleaned = text.replace("T", " ")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1]
    elif cleaned.endswith("+00:00"):
        cleaned = cleaned[:-6]
    if "." in cleaned:
        head, _, tail = cleaned.partition(".")
        tz_part = ""
        for sep in ("+", "-"):
            if sep in tail:
                idx = tail.find(sep)
                tz_part = tail[idx:]
                break
        cleaned = f"{head}{tz_part}"
    return f"{cleaned.strip()} UTC" if cleaned.strip() else ""


def format_metric_provenance_details(
    metric_source: str | None,
    metric_meta: dict | None = None,
) -> dict[str, str | None]:
    """
    Vendor-agnostic formatter returning canonical provenance label, fallback warning,
    and measurement scope note for export status and history views.
    """
    meta = metric_meta if isinstance(metric_meta, dict) else {}
    src = str(metric_source or meta.get("source") or "").strip().lower()
    if src in ("hardware_measured", "measured"):
        label = "Hardware-measured"
    elif src in ("compiler_estimate", "estimated"):
        label = "Compiler estimate"
    elif src == "unavailable":
        label = "Unavailable"
    else:
        label = ""

    fb = str(meta.get("fallback_reason") or "").strip()
    fallback_warning = (
        f"Runtime data was NOT used (fell back to compiler estimate): {fb}"
        if fb
        else None
    )
    raw_scope = str(meta.get("measurement_scope_note") or "").strip()
    scope_note = raw_scope if raw_scope else (
        "Scope: model/device performance only — not camera-to-result application latency."
        if label
        else None
    )
    return {
        "label": label,
        "fallback_warning": fallback_warning,
        "scope_note": scope_note,
    }


def _classify_analytics_snr_pills(
    summary: dict,
    *,
    is_stale: bool = False,
    stale_reasons: list[str] | None = None,
) -> list[tuple[str, str]]:
    """
    Build vendor-agnostic `(label_text, css_class)` tuples for `analytics_panel`.
    Never claims all layers pass when `is_stale` is True or unless
    `coverage_status == 'complete'` and `low_snr_layers` is empty.
    """
    if is_stale:
        pills: list[tuple[str, str]] = [
            (
                "▲ Stale report — does not match current model or configuration",
                "save-indicator warning analytics-snr-pill",
            )
        ]
        for reason in (stale_reasons or [])[:4]:
            text = str(reason or "").strip()
            if text:
                pills.append((text, "model-profile-pill analytics-snr-pill"))
        return pills

    try:
        threshold = float(summary.get("low_snr_threshold_db", 10.0) or 10.0)
    except (TypeError, ValueError):
        threshold = 10.0

    raw_low = summary.get("low_snr_layers")
    low_layers = (
        [item for item in raw_low if isinstance(item, dict)]
        if isinstance(raw_low, list)
        else []
    )
    note = str(summary.get("note") or "").strip()
    raw_cov = str(summary.get("coverage_status") or "").strip().lower()
    if raw_cov not in ("unavailable", "partial", "complete"):
        if note and not low_layers:
            coverage_status = "unavailable"
        else:
            coverage_status = "complete"
    else:
        coverage_status = raw_cov

    analyzed = summary.get("analyzed_layers")
    total = summary.get("total_layers")
    ratio_str = (
        f" ({int(analyzed)}/{int(total)} layers)"
        if isinstance(analyzed, int) and isinstance(total, int) and total > 0
        else ""
    )

    pills: list[tuple[str, str]] = []
    if coverage_status == "unavailable":
        pills.append(
            (
                "▲ SNR summary unavailable — open HTML report",
                "save-indicator warning analytics-snr-pill",
            )
        )
        return pills

    ds_source = str(summary.get("dataset_source") or "").strip().lower()
    is_synthetic = bool(summary.get("is_synthetic")) or ds_source == "synthetic_random"
    is_limited = bool(summary.get("is_limited_diagnostic"))
    if is_synthetic:
        pills.append(
            (
                "▲ Synthetic data — build smoke test only, not accuracy evidence",
                "save-indicator warning analytics-snr-pill",
            )
        )
        pills.append(
            (
                "Synthetic / Smoke Test Only",
                "save-indicator warning analytics-snr-pill",
            )
        )
    elif ds_source == "separate":
        pills.append(("● Separate analysis set", "model-profile-pill analytics-snr-pill"))
    elif ds_source == "reused_calibration":
        pills.append(("● Reused calibration set", "model-profile-pill analytics-snr-pill"))

    if is_limited:
        pills.append(
            (
                "▲ Limited diagnostic (< 64 samples)",
                "save-indicator warning analytics-snr-pill",
            )
        )

    if coverage_status == "partial":
        pills.append(
            (
                f"▲ Partial SNR coverage{ratio_str}",
                "save-indicator warning analytics-snr-pill",
            )
        )

    if low_layers:
        for item in low_layers[:8]:
            lname = str(item.get("name") or "layer")
            snr_val = item.get("snr_db")
            snr_txt = (
                f"{float(snr_val):.1f} dB"
                if isinstance(snr_val, (int, float)) and not isinstance(snr_val, bool)
                else "? dB"
            )
            worst_out = str(item.get("worst_output") or "").strip()
            suffix = f" ({worst_out})" if worst_out else ""
            pills.append(
                (
                    f"▲ {lname}: {snr_txt}{suffix}",
                    "save-indicator warning analytics-snr-pill",
                )
            )
        if len(low_layers) > 8:
            pills.append(
                (
                    f"+{len(low_layers) - 8} more (< {threshold:g} dB)",
                    "save-indicator warning analytics-snr-pill",
                )
            )
    elif coverage_status == "partial":
        pills.append(
            (
                f"● No low-SNR layers in analyzed subset{ratio_str}",
                "model-profile-pill analytics-snr-pill",
            )
        )
    else:
        pills.append(
            (
                f"● All analyzed layers ≥ {threshold:g} dB{ratio_str}",
                "save-indicator saved analytics-snr-pill",
            )
        )
    return pills


def _format_analytics_summary_status(summary: dict | None) -> str:
    if not isinstance(summary, dict):
        return ""
    parts: list[str] = []
    ts_str = _format_analytics_timestamp(summary.get("generated_at"))
    if ts_str:
        parts.append(f"Last run: {ts_str}")
    dc = summary.get("data_count")
    bs = summary.get("batch_size")
    if isinstance(dc, int) and dc > 0:
        req_dc = summary.get("requested_data_count")
        if isinstance(req_dc, int) and req_dc > 0 and req_dc != dc:
            sample_str = f"Effective: {dc} / {req_dc} requested"
        else:
            sample_str = f"Effective: {dc} sample{'' if dc == 1 else 's'}"
        if isinstance(bs, int) and bs > 0:
            parts.append(f"{sample_str} (batch {bs})")
        else:
            parts.append(sample_str)
    total_layers = summary.get("total_layers")
    if isinstance(total_layers, int) and total_layers > 0:
        parts.append(f"{total_layers} layers")
    return " · ".join(parts)


def _render_analytics_panel(
    adapter,
    config: dict,
    field: dict,
    analytics_handlers: dict | None,
    select_updaters: dict[str, Callable],
    analytics_input_controls: list[object],
    ui_mod,
) -> None:
    """Render a vendor-agnostic pre-compile layer noise & sensitivity analysis card control."""
    handlers = analytics_handlers if isinstance(analytics_handlers, dict) else {}
    slug = str(getattr(adapter, "slug", None) or "vendor")
    report_url = str(handlers.get("report_url") or f"/api/vendor/{slug}/analytics-report")
    install_url = str(handlers.get("install_url") or "/install")
    on_run = handlers.get("on_run")
    on_cancel = handlers.get("on_cancel")
    on_apply_suggestion = handlers.get("on_apply_suggestion")
    autoscroll_fn = handlers.get("autoscroll_fn")

    def _resolve_default_requirement_label() -> str:
        explicit_lbl = handlers.get("requirement_label")
        if isinstance(explicit_lbl, str) and explicit_lbl.strip():
            return explicit_lbl.strip()
        lbl_fn = getattr(adapter, "analytics_image_requirement_label", None)
        if callable(lbl_fn):
            lbl = lbl_fn()
            if isinstance(lbl, str) and lbl.strip():
                return lbl.strip()
        img_fn = getattr(adapter, "analytics_docker_image", None)
        if callable(img_fn):
            img = img_fn()
            if isinstance(img, str) and img.strip():
                return img.strip()
        return str(adapter.docker_image())

    def _resolve_default_image_ready() -> bool:
        if "analytics_image_ready" in handlers:
            return bool(handlers["analytics_image_ready"])
        img_fn = getattr(adapter, "analytics_docker_image", None)
        target_img = img_fn() if callable(img_fn) else adapter.docker_image()
        try:
            return check_vendor_image(target_img, allow_any_repo_tag=True) is None
        except TypeError:
            return check_vendor_image(target_img) is None

    def _default_get_state() -> dict:
        is_running = is_vendor_analytics_running(slug)
        is_busy = get_export_lock(slug).locked()
        img_ready = _resolve_default_image_ready()
        report_exists = False
        try:
            rpath = adapter.analytics_report_path(config)
            report_exists = bool(
                isinstance(rpath, Path) and rpath.is_file() and rpath.stat().st_size > 0
            )
        except Exception:
            report_exists = False
        return {
            "is_running": is_running,
            "is_busy": is_busy,
            "analytics_image_ready": img_ready,
            "requirement_label": _resolve_default_requirement_label(),
            "can_run": img_ready and not is_running and not is_busy,
            "report_exists": report_exists,
            "summary": load_analytics_summary(adapter, config),
            "status_message": None,
            "status_tone": "neutral",
            "logs": "",
        }

    get_state: Callable[[], dict] = (
        handlers["get_state"] if callable(handlers.get("get_state")) else _default_get_state
    )

    label = str(field.get("label") or "Layer Noise & Sensitivity Analysis")
    help_text = str(field.get("help") or "")
    default_req_label = _resolve_default_requirement_label()

    with ui_mod.element("div").classes("analytics-panel-box"):
        with ui_mod.element("div").classes("analytics-missing-banner").props("role=status") as missing_banner:
            missing_lbl = ui_mod.label(f"▲ Requires {default_req_label} —").classes(
                "text-warning text-sm"
            )
            ui_mod.link("Install SDKs", install_url).classes("analytics-install-link text-sm")
        missing_banner.set_visibility(False)

        with ui_mod.element("div").classes("analytics-panel-header"):
            with ui_mod.element("div").classes("analytics-panel-heading"):
                ui_mod.label(label).classes("analytics-panel-title")
                if help_text:
                    ui_mod.label(help_text).classes("config-field-help").style("margin-top:4px;")
            with ui_mod.element("div").classes("analytics-panel-actions"):
                cancel_btn = ui_mod.button("Cancel Analysis", icon="stop").props(
                    "outline color=negative"
                )
                cancel_btn.set_visibility(False)
                run_btn = ui_mod.button("Run Analysis", icon="analytics").props("color=primary")
                open_btn = ui_mod.button("Open Report", icon="open_in_new").props(
                    "outline color=primary"
                )

        status_lbl = ui_mod.label("No analysis report generated yet.").classes(
            "analytics-status-line text-sm"
        )
        pills_box = ui_mod.element("div").classes("analytics-snr-pills")
        pills_box.set_visibility(False)
        suggestion_box = ui_mod.element("div").classes("analytics-suggestion-box q-mt-sm")
        suggestion_box.set_visibility(False)

        with ui_mod.expansion("Analysis log", icon="terminal", value=False).classes(
            "w-full q-mt-sm analytics-log-expansion"
        ) as log_expansion:
            log_textarea = (
                ui_mod.textarea(value="")
                .props("readonly outlined")
                .classes("w-full log-output-textarea")
            )

    if callable(on_run):
        run_btn.on_click(on_run)
    if callable(on_cancel):
        cancel_btn.on_click(on_cancel)

    def _refresh_panel() -> None:
        st = get_state() or {}
        is_running = bool(st.get("is_running"))
        is_busy = bool(st.get("is_busy"))
        if "analytics_image_ready" in st:
            image_ready = bool(st.get("analytics_image_ready"))
        elif "analytics_image_ready" in handlers:
            image_ready = bool(handlers["analytics_image_ready"])
        else:
            image_ready = True
        req_lbl = str(st.get("requirement_label") or default_req_label).strip() or default_req_label

        can_run = image_ready and bool(st.get("can_run", True)) and not is_running and not is_busy
        report_exists = bool(st.get("report_exists"))
        summary = st.get("summary") if isinstance(st.get("summary"), dict) else None
        is_stale = bool(st.get("is_stale"))
        is_synthetic_run = bool(isinstance(summary, dict) and (
            summary.get("is_synthetic")
            or str(summary.get("dataset_source") or "").strip().lower() == "synthetic_random"
        ))
        raw_reasons = st.get("stale_reasons")
        stale_reasons = (
            [str(r) for r in raw_reasons if str(r).strip()]
            if isinstance(raw_reasons, list)
            else []
        )
        status_msg = str(st.get("status_message") or "").strip()
        status_tone = str(st.get("status_tone") or "neutral").strip()

        missing_lbl.set_text(f"▲ Requires {req_lbl} —")
        missing_banner.set_visibility(not image_ready)

        inputs_enabled = image_ready and not is_running
        for ctrl in analytics_input_controls:
            if hasattr(ctrl, "set_enabled") and callable(ctrl.set_enabled):
                ctrl.set_enabled(inputs_enabled)
            elif not inputs_enabled and hasattr(ctrl, "disable") and callable(ctrl.disable):
                ctrl.disable()
            elif inputs_enabled and hasattr(ctrl, "enable") and callable(ctrl.enable):
                ctrl.enable()

        if is_running:
            run_btn.set_text("Analyzing…")
            run_btn.props("loading color=primary")
            run_btn.set_enabled(False)
        else:
            run_btn.set_text("Run Analysis")
            run_btn.props(remove="loading")
            run_btn.set_enabled(can_run)

        cancel_btn.set_visibility(is_running)
        cancel_btn.set_enabled(is_running)

        if report_exists:
            if is_stale:
                open_btn.set_text("Open Stale Report")
                open_btn.props(f'outline color=warning href="{report_url}" target="_blank"')
            else:
                open_btn.set_text("Open Report")
                open_btn.props(f'outline color=primary href="{report_url}" target="_blank"')
            open_btn.set_enabled(True)
        else:
            open_btn.set_text("Open Report")
            open_btn.props(remove="href")
            open_btn.set_enabled(False)

        summary_line = _format_analytics_summary_status(summary)
        if is_running:
            status_lbl.set_text(status_msg or "● Running layer noise analysis…")
            status_lbl.classes(replace="analytics-status-line text-sm")
        elif status_msg:
            tone_cls = (
                " text-negative"
                if status_tone == "negative"
                else " text-warning"
                if status_tone == "warning"
                else " text-positive"
                if status_tone == "positive"
                else ""
            )
            display_msg = (
                f"{status_msg} · {summary_line}"
                if (summary_line and status_tone == "positive")
                else status_msg
            )
            status_lbl.set_text(display_msg)
            status_lbl.classes(replace=f"analytics-status-line text-sm{tone_cls}")
        elif summary_line:
            status_lbl.set_text(summary_line)
            status_lbl.classes(replace="analytics-status-line text-sm")
        elif report_exists:
            status_lbl.set_text("● Profiler HTML report available.")
            status_lbl.classes(replace="analytics-status-line text-sm text-positive")
        else:
            status_lbl.set_text("No analysis report generated yet.")
            status_lbl.classes(replace="analytics-status-line text-sm")

        pills_box.clear()
        if isinstance(summary, dict):
            pills_box.set_visibility(True)
            with pills_box:
                for pill_text, pill_cls in _classify_analytics_snr_pills(
                    summary,
                    is_stale=is_stale,
                    stale_reasons=stale_reasons,
                ):
                    ui_mod.label(pill_text).classes(pill_cls)
        else:
            pills_box.set_visibility(False)

        suggestion_box.clear()
        suggestion = st.get("suggestion")
        if suggestion is None and isinstance(summary, dict) and hasattr(adapter, "suggest_analytics_overrides"):
            try:
                suggestion = adapter.suggest_analytics_overrides(summary, config)
            except Exception:
                suggestion = {}
        if isinstance(suggestion, dict) and suggestion:
            sug_lines = [str(x).strip() for x in (suggestion.get("lines") or []) if str(x).strip()]
            sug_note = str(suggestion.get("note") or "").strip()
            target_key = str(suggestion.get("target_key") or "").strip()
            if sug_lines and target_key:
                suggestion_box.set_visibility(True)
                with suggestion_box:
                    with ui_mod.row().classes("items-center justify-between w-full gap-2"):
                        lbl_txt = (
                            f"Suggested overrides ({len(sug_lines)}) — blocked for synthetic data:"
                            if is_synthetic_run
                            else f"Suggested overrides ({len(sug_lines)}) — stale, re-run Analysis:"
                            if is_stale
                            else f"Suggested overrides ({len(sug_lines)}):"
                        )
                        ui_mod.label(lbl_txt).classes("text-sm text-weight-medium")
                        apply_btn = ui_mod.button(
                            "Apply Suggested Overrides",
                            icon="auto_fix_high",
                        ).props("outline dense color=primary")
                        if is_stale or is_synthetic_run:
                            apply_btn.set_enabled(False)
                        elif callable(on_apply_suggestion):
                            apply_btn.on_click(
                                lambda _e=None, tk=target_key, ln=list(sug_lines): on_apply_suggestion(tk, ln)
                            )
                    ui_mod.label("\n".join(sug_lines[:5]) + ("\n…" if len(sug_lines) > 5 else "")).classes(
                        "text-xs font-mono q-mt-xs"
                    ).style("white-space: pre-wrap; color: var(--text-secondary);")
                    if is_synthetic_run:
                        ui_mod.label(
                            "Synthetic/random data cannot be used as accuracy evidence. Upload real images to apply overrides."
                        ).classes("text-xs text-warning q-mt-xs")
                    elif is_stale:
                        ui_mod.label(
                            "Re-run Analysis to refresh recommendations for the current model and configuration."
                        ).classes("text-xs text-warning q-mt-xs")
            elif sug_note:
                suggestion_box.set_visibility(True)
                with suggestion_box:
                    ui_mod.label(f"▲ {sug_note}").classes("text-warning text-sm")
            else:
                suggestion_box.set_visibility(False)
        else:
            suggestion_box.set_visibility(False)

    def _refresh_logs(*, open_drawer: bool = False) -> None:
        if open_drawer:
            log_expansion.set_value(True)
        st = get_state() or {}
        logs_txt = str(st.get("logs") or "")
        if callable(autoscroll_fn):
            autoscroll_fn(log_textarea, logs_txt)
        elif getattr(log_textarea, "value", None) != logs_txt:
            log_textarea.set_value(logs_txt)

    select_updaters["__refresh_analytics_panel__"] = _refresh_panel
    select_updaters["__refresh_analytics_logs__"] = _refresh_logs
    initial_state = get_state() or {}
    _refresh_panel()
    _refresh_logs(open_drawer=bool(initial_state.get("is_running")))
