"""Link budget: EIRP through to margin, swept across a pass.

The headline output is :class:`PassLinkProfile` -- margin as a function of
time, with the above-threshold windows identified -- and not a single number at
closest approach. See CLAUDE.md rule 8.
"""

from .budget import (
    Antenna,
    BudgetLine,
    LinkBudget,
    LinkBudgetResult,
    PassLinkProfile,
    Receiver,
    Transmitter,
    ground_spillover_fraction,
    sky_temperature_k,
    sweep_look_angles,
    sweep_pass,
)
from .doppler import (
    DopplerCurve,
    doppler_curve,
    doppler_shift_hz,
    doppler_shift_two_way_hz,
    tuning_frequency_hz,
)
from .losses import (
    NotApplicable,
    Polarisation,
    PolarisationStatistics,
    UnverifiedCoefficients,
    air_mass,
    beamwidth_from_gain_rad,
    faraday_polarisation_loss_statistics,
    faraday_rotation_rad,
    free_space_path_loss_db,
    gaseous_attenuation_db,
    pointing_loss_db,
    polarisation_loss_db,
    rain_attenuation_db,
    zenith_gaseous_attenuation_db,
)
from .modcod import (
    BOLTZMANN_DBW_K_HZ,
    ChannelSnrScheme,
    ModCod,
    UnverifiedModCod,
    ebn0_for_bpsk,
    ebn0_for_coherent_fsk,
    ebn0_for_dbpsk,
    ebn0_for_noncoherent_fsk,
)
from .modcod import get as get_modcod
from .modcod import table as modcod_table
from .presets import PRESETS

__all__ = [
    "LinkBudget", "LinkBudgetResult", "PassLinkProfile", "BudgetLine",
    "Antenna", "Transmitter", "Receiver",
    "sweep_pass", "sweep_look_angles",
    "sky_temperature_k", "ground_spillover_fraction",
    "Polarisation", "PolarisationStatistics",
    "free_space_path_loss_db", "gaseous_attenuation_db",
    "zenith_gaseous_attenuation_db", "air_mass", "rain_attenuation_db",
    "polarisation_loss_db", "faraday_rotation_rad",
    "faraday_polarisation_loss_statistics", "pointing_loss_db",
    "beamwidth_from_gain_rad", "NotApplicable", "UnverifiedCoefficients",
    "ModCod", "ChannelSnrScheme", "UnverifiedModCod", "get_modcod",
    "modcod_table", "BOLTZMANN_DBW_K_HZ",
    "ebn0_for_bpsk", "ebn0_for_coherent_fsk", "ebn0_for_noncoherent_fsk",
    "ebn0_for_dbpsk",
    "DopplerCurve", "doppler_curve", "doppler_shift_hz",
    "doppler_shift_two_way_hz", "tuning_frequency_hz",
    "PRESETS",
]
