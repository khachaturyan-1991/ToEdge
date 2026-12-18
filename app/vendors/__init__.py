"""Vendor adapter registry and UI catalog helpers."""

from __future__ import annotations

from app.vendors.axelera import AxeleraAdapter
from app.vendors.base import VendorAdapter
from app.vendors.deepx import DeepxAdapter
from app.vendors.hailo import HailoAdapter
from app.vendors.nxp import NxpAdapter
from app.vendors.qaihub import QaiHubAdapter
from app.vendors.qualcomm import QualcommAdapter


def get_vendor_adapters() -> dict[str, VendorAdapter]:
    """Return ordered mapping of vendor slug -> VendorAdapter instance."""
    adapters: list[VendorAdapter] = [
        QualcommAdapter(),
        QaiHubAdapter(),
        HailoAdapter(),
        NxpAdapter(),
        DeepxAdapter(),
        AxeleraAdapter(),
    ]
    return {adapter.slug: adapter for adapter in adapters}


def get_vendor_adapter(slug: str) -> VendorAdapter | None:
    """Return the VendorAdapter for `slug` (case-insensitive), or None if unknown."""
    key = str(slug or "").strip().lower()
    return get_vendor_adapters().get(key)


def build_vendor_registry() -> dict[str, dict]:
    """Build the UI vendor card registry directly from registered VendorAdapter instances."""
    return {
        slug: adapter.to_registry_entry()
        for slug, adapter in get_vendor_adapters().items()
    }


__all__ = [
    "AxeleraAdapter",
    "DeepxAdapter",
    "HailoAdapter",
    "NxpAdapter",
    "QaiHubAdapter",
    "QualcommAdapter",
    "VendorAdapter",
    "build_vendor_registry",
    "get_vendor_adapter",
    "get_vendor_adapters",
]
