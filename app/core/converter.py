"""Conversion orchestration (placeholder)."""

from __future__ import annotations


class ConversionJob:
    """Represents a single model conversion request.

    Scaffolding for Phase 2 — job creation, tracking, and result
    retrieval will be implemented here.
    """

    def __init__(self, vendor_slug: str, config: dict):
        self.vendor_slug = vendor_slug
        self.config = config
        self.status = "pending"

    def start(self):
        raise NotImplementedError("Job execution will be added in Phase 2.")
