"""
abra_sim: Simulation library for the ABRACADABRA-10cm detector.

Simulates gravitational wave (GW) and axion dark matter signals as they would
appear in the ABRACADABRA lumped-element detector, following the physics
described in:

  Pappas Kaliroe, "ABRACADABRA-10cm Detector", PhD Thesis, 2024.
  Chapters 4 (detector), 5 (axion analysis), 6 (gravitational wave search).

Modules
-------
gw_signal        : GW strain waveform generation (plane wave + binary chirp)
axion_signal     : Axion dark matter signal generation
detector_geometry: Toroidal magnet geometry and pickup flux formulae
squid            : SQUID noise model and flux-to-voltage transfer
readout          : Electronics chain (filters, digitizer)
noise            : Noise spectral density models
daq              : Data acquisition simulation (time series, PSD)
pipeline         : End-to-end simulation pipeline
"""

from . import gw_signal
from . import axion_signal
from . import detector_geometry
from . import squid
from . import readout
from . import noise
from . import daq
from . import pipeline

__version__ = "0.1.0"
__all__ = [
    "gw_signal",
    "axion_signal",
    "detector_geometry",
    "squid",
    "readout",
    "noise",
    "daq",
    "pipeline",
]
