"""Cloud GPU provider drivers."""

from .base import CloudDriver, DriverError, SessionHandle, TunnelHandle, UsageSnapshot
from .colab import ColabDriver
from .runpod import RunPodDriver

DRIVERS = {
    "colab": ColabDriver,
    "runpod": RunPodDriver,
}


def get_driver(provider_id: str) -> CloudDriver:
    cls = DRIVERS.get(str(provider_id or "").strip().lower())
    if cls is None:
        raise DriverError(f"Unknown cloud provider: {provider_id}")
    return cls()


__all__ = [
    "CloudDriver",
    "ColabDriver",
    "DRIVERS",
    "DriverError",
    "RunPodDriver",
    "SessionHandle",
    "TunnelHandle",
    "UsageSnapshot",
    "get_driver",
]
