"""Narrow compatibility shim for MSC with older botocore images."""

from __future__ import annotations

from typing import Any

from botocore.config import Config


def install_checksum_compat(config_class: type[Any]) -> tuple[str, ...]:
    optional_names = (
        "request_checksum_calculation",
        "response_checksum_validation",
    )
    supported = getattr(config_class, "OPTION_DEFAULTS", {})
    unsupported = tuple(name for name in optional_names if name not in supported)
    if not unsupported or getattr(config_class.__init__, "_task2_checksum_compat", False):
        return unsupported
    original_init = config_class.__init__

    def compatible_init(self: Any, *args: Any, **kwargs: Any) -> None:
        for name in unsupported:
            kwargs.pop(name, None)
        original_init(self, *args, **kwargs)

    compatible_init._task2_checksum_compat = True  # type: ignore[attr-defined]
    config_class.__init__ = compatible_init
    return unsupported


install_checksum_compat(Config)
