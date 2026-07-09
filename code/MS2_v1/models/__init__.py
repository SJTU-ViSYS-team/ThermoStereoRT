"""
ThermoStereo release model registry.

We expose the open-source model name as `ThermoStereo`.
"""

from .ThermoStereo.thermostereo import ThermoStereo

from .Lightstereo.lightstereo import LightStereo
from .RAFTStereo.raft_stereo import RAFTStereo
from .StereoNet2018.StereoNet import StereoNet
from .Selective_Stereo_IGEV.igev_stereo import IGEVStereo

__all__ = [
    "ThermoStereo",
    "LightStereo",
    "RAFTStereo",
    "StereoNet",
    "IGEVStereo",
]