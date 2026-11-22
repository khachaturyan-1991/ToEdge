"""Reusable NiceGUI layout and form components for ToEdge pages."""

from __future__ import annotations

from pathlib import Path

from nicegui import ui

TOKENS_PATH = Path(__file__).parent / "tokens.css"
CSS_PATH = Path(__file__).parent / "style.css"


def inject_theme() -> None:
    """Inject design tokens, custom CSS, and font links into the page <head>."""
    tokens_text = TOKENS_PATH.read_text(encoding="utf-8")
    css_text = CSS_PATH.read_text(encoding="utf-8")
    ui.add_head_html(
        '<meta name="color-scheme" content="dark light">'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap">'
        '<link rel="stylesheet" href="https://fonts.googleapis.com/icon?family=Material+Icons">'
        f"<style>{tokens_text}\n{css_text}</style>"
    )


def render_header() -> None:
    """Render the shared top bar with logo and theme toggle."""
    with ui.element("div").classes("toedge-header"):
        ui.html('<div class="toedge-logo">To<span>Edge</span></div>')
        ui.button(
            icon="dark_mode",
            on_click=lambda: ui.run_javascript(
                "document.body.classList.toggle('light-mode');"
            ),
        ).props('flat round dense aria-label="Toggle color theme"').classes("theme-toggle")


def render_breadcrumb(vendor_name: str) -> None:
    """Render the breadcrumb navigation bar on vendor pages."""
    with ui.element("div").classes("breadcrumb"):
        ui.link("← Vendors", "/").style(
            "text-decoration:none; color:var(--accent); font-weight:500;"
        )
        ui.label("/").classes("separator")
        ui.label(vendor_name).style("color:var(--text-primary); font-weight:600;")


def render_vendor_grid(vendors: dict[str, dict]) -> None:
    """Render the grid of selectable vendor cards on the landing page."""
    with ui.element("div").classes("vendor-grid"):
        for slug, info in vendors.items():
            enabled = info["enabled"]
            with ui.element("div").classes(
                f"vendor-card {slug}" + ("" if enabled else " disabled")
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
