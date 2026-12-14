"""Wrist RGB and motion interface shared by the sky scanner's robot backends."""

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Protocol, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray


class SkyView(TypedDict):
    type: Literal['look']
    azimuth: float
    elevation: float
    aim_ray: list[float]
    avoid_self: bool
    center_base_m: list[float]


class WristScanAdapter(Protocol):
    """Collect sensor evidence in a level base frame with +Z up."""

    name: str
    camera: str
    roi: tuple[int, int, int, int]
    origin_tolerance_m: float

    @property
    def K(self) -> ArrayLike:
        """Pinhole intrinsics for the rectified RGB images."""
        ...

    @property
    def center_bounds(self) -> ArrayLike:
        """Lower and upper bounds for the optical centre in base metres."""
        ...

    def capture(self, run: Path, batch: str, commands: Mapping[str, SkyView]) -> None:
        """Write RGB and synchronized sensors, or a motion rejection for each view."""
        ...

    def occlusion(self, folder: Path, sensors: dict, transform: NDArray[np.float64]) -> NDArray | None:
        """Return a pixel mask for occluded rays, if any."""
        ...
