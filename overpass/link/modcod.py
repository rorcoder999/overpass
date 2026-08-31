"""Required Eb/N0 for common modulation and coding schemes.

Every number in this module is either **derived** from a closed-form bit error
probability, or **quoted** with a source. Nothing is invented, and anything
that could not be sourced confidently is marked ``needs_confirmation`` and will
refuse to produce a margin until it is checked against the modem's own
datasheet. A link budget whose required Eb/N0 came from nowhere is a link
budget that produces a number nobody should act on.

Three regimes, and conflating them is the usual mistake:

* **Eb/N0 schemes.** Coherent digital modulations where the natural currency is
  energy per bit over noise density. Closed forms exist for BPSK, QPSK, FSK and
  DBPSK, so this module computes them rather than tabulating them -- a computed
  value can be checked against the formula, a tabulated one has to be trusted.
* **Coded schemes.** FEC turns a required Eb/N0 into a smaller required Eb/N0.
  The coding gains here are quoted from CCSDS and the standard literature, and
  they are quoted at a stated BER because coding gain is not a single number.
* **Channel-SNR schemes.** LoRa and analogue-FM modes (AFSK/APRS over an FM
  receiver) are not naturally specified in Eb/N0 at all. LoRa's sensitivity is
  a demodulator SNR threshold in a fixed bandwidth; APRS over FM depends on the
  receiver's FM capture and discriminator behaviour, not on Eb/N0. Forcing them
  into an Eb/N0 column would look tidy and mean nothing, so they get their own
  type.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from scipy.special import erfc, erfcinv

#: Boltzmann's constant expressed as -10 log10(k), dBW/K/Hz.
BOLTZMANN_DBW_K_HZ = -228.6


class UnverifiedModCod(RuntimeError):
    """A scheme whose required Eb/N0 has not been confirmed against a source."""


# --- closed forms ---------------------------------------------------------
#
# These are exact for the additive white Gaussian noise channel with ideal
# coherent detection and perfect synchronisation. Real modems fall short of
# them by an implementation loss, which is a separate, explicit term.

def q_function(x: float) -> float:
    """Tail probability of the standard normal: ``Q(x) = 0.5 erfc(x/sqrt2)``."""
    return 0.5 * erfc(x / math.sqrt(2.0))


def q_inverse(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError("probability must be in (0, 1)")
    return math.sqrt(2.0) * erfcinv(2.0 * p)


def ebn0_for_bpsk(ber: float) -> float:
    """BPSK and Gray-coded QPSK: ``BER = Q(sqrt(2 Eb/N0))``.

    QPSK carries twice the bits in the same bandwidth but each symbol carries
    twice the energy, so its Eb/N0 requirement is identical to BPSK. That
    surprises people, and it is why QPSK is the default choice when bandwidth
    matters and BPSK when simplicity does.
    """
    return 10.0 * math.log10(q_inverse(ber) ** 2 / 2.0)


def ebn0_for_coherent_fsk(ber: float) -> float:
    """Orthogonal coherent FSK: ``BER = Q(sqrt(Eb/N0))``. Exactly 3 dB worse."""
    return 10.0 * math.log10(q_inverse(ber) ** 2)


def ebn0_for_noncoherent_fsk(ber: float) -> float:
    """Non-coherent (envelope-detected) FSK: ``BER = 0.5 exp(-Eb/2N0)``."""
    return 10.0 * math.log10(2.0 * math.log(1.0 / (2.0 * ber)))


def ebn0_for_dbpsk(ber: float) -> float:
    """Differentially coherent BPSK: ``BER = 0.5 exp(-Eb/N0)``.

    About 0.8 dB worse than coherent BPSK at 1e-5, in exchange for not needing
    an absolute phase reference -- which on a fast-Doppler LEO pass is worth
    considerably more than 0.8 dB.
    """
    return 10.0 * math.log10(math.log(1.0 / (2.0 * ber)))


# --- schemes --------------------------------------------------------------

@dataclass(frozen=True)
class ModCod:
    """A modulation (and optionally coding) scheme with a required Eb/N0."""

    name: str
    bits_per_symbol: float
    source: str
    #: Computes required Eb/N0 in dB for a target BER, or None if tabulated.
    closed_form: Callable[[float], float] | None = None
    #: Tabulated {BER: required Eb/N0 dB}, for schemes with no closed form.
    table: dict[float, float] = field(default_factory=dict)
    code_rate: float = 1.0
    #: True when the figures could not be confirmed from a primary source and
    #: must be checked against the modem's datasheet before use.
    needs_confirmation: bool = False
    note: str = ""

    def required_ebn0_db(self, ber: float = 1e-5) -> float:
        """Required Eb/N0 in dB for the target bit error rate."""
        if self.needs_confirmation:
            raise UnverifiedModCod(
                f"{self.name}: required Eb/N0 has not been confirmed against a "
                f"primary source ({self.note or 'no note'}). Look it up in the "
                "modem's datasheet and pass it explicitly via "
                "LinkBudget(required_ebn0_db=...) rather than trusting this "
                "table.")
        if self.closed_form is not None:
            return self.closed_form(ber)
        if ber in self.table:
            return self.table[ber]
        raise ValueError(
            f"{self.name} is tabulated only at BER "
            f"{sorted(self.table)}; interpolating a coding curve between "
            "decades is not safe, so pick one of those or supply your own "
            "figure")

    @property
    def is_theoretical(self) -> bool:
        return self.closed_form is not None

    def __repr__(self) -> str:
        kind = "closed form" if self.is_theoretical else "tabulated"
        flag = " UNVERIFIED" if self.needs_confirmation else ""
        return f"ModCod({self.name!r}, {kind}, r={self.code_rate}{flag})"


@dataclass(frozen=True)
class ChannelSnrScheme:
    """A scheme specified by demodulator SNR in a stated bandwidth, not Eb/N0.

    LoRa is the clearest example: Semtech specifies each spreading factor by
    the SNR at which the demodulator still works, referred to the occupied
    bandwidth, and the "negative SNR" figures that follow are the whole selling
    point. Converting that to Eb/N0 requires the effective bit rate and gives a
    number nobody in the LoRa world uses, so it is not done here.
    """

    name: str
    required_snr_db: float
    bandwidth_hz: float
    bit_rate_bps: float
    source: str
    note: str = ""

    @property
    def required_cn0_dbhz(self) -> float:
        """C/N0 needed, which is what the budget chain actually produces."""
        return self.required_snr_db + 10.0 * math.log10(self.bandwidth_hz)

    @property
    def implied_ebn0_db(self) -> float:
        """Only for comparison with Eb/N0 schemes. Not how LoRa is specified."""
        return self.required_cn0_dbhz - 10.0 * math.log10(self.bit_rate_bps)


# --- the registry ---------------------------------------------------------
#
# Sources, in full, because a link budget is reviewed by arguing with its
# assumptions:
#
#   [Proakis]  Proakis & Salehi, *Digital Communications*, 5th ed., ch. 4.
#              Closed-form AWGN error probabilities.
#   [CCSDS]    CCSDS 130.1-G-3, *TM Synchronization and Channel Coding --
#              Summary of Concept and Rationale*, performance tables.
#   [Murota]   Murota & Hirade, "GMSK Modulation for Digital Mobile Radio
#              Telephony", IEEE Trans. Comm. COM-29(7), 1981.
#   [SX1276]   Semtech SX1276/77/78/79 datasheet rev. 7, table 13.

UNCODED = {
    "BPSK": ModCod("BPSK", 1.0, "[Proakis] eq. 4.3-13", closed_form=ebn0_for_bpsk),
    "QPSK": ModCod("QPSK", 2.0,
                   "[Proakis] eq. 4.3-15; Gray-coded QPSK equals BPSK in Eb/N0",
                   closed_form=ebn0_for_bpsk),
    "DBPSK": ModCod("DBPSK", 1.0, "[Proakis] eq. 4.5-17",
                    closed_form=ebn0_for_dbpsk),
    "FSK (coherent)": ModCod("FSK (coherent)", 1.0, "[Proakis] eq. 4.4-4",
                             closed_form=ebn0_for_coherent_fsk),
    "FSK (non-coherent)": ModCod("FSK (non-coherent)", 1.0,
                                 "[Proakis] eq. 4.5-5",
                                 closed_form=ebn0_for_noncoherent_fsk),
    # GMSK has no simple closed form; its performance is BPSK degraded by a
    # factor alpha that depends on the Gaussian filter's BT product.
    "GMSK BT=0.25": ModCod(
        "GMSK BT=0.25", 1.0,
        "[Murota] fig. 6: coherent detection is ~0.5 dB worse than BPSK "
        "at BT=0.25",
        table={1e-3: 7.3, 1e-4: 8.9, 1e-5: 10.1, 1e-6: 11.0},
        note="widely used for 9k6 amateur satellite downlinks"),
    "GMSK BT=0.3": ModCod(
        "GMSK BT=0.3", 1.0,
        "[Murota] fig. 6; the GSM filter, ~0.46 dB worse than BPSK",
        table={1e-3: 7.3, 1e-4: 8.9, 1e-5: 10.1, 1e-6: 11.0}),
}

CODED = {
    "BPSK r=1/2 K=7 Viterbi (soft)": ModCod(
        "BPSK r=1/2 K=7 Viterbi (soft)", 1.0,
        "[CCSDS] 130.1-G-3 table 5-1: the (7, 1/2) convolutional code with "
        "soft-decision Viterbi decoding",
        table={1e-5: 4.5, 1e-6: 5.0}, code_rate=0.5,
        note="the workhorse. ~5.1 dB of coding gain at BER 1e-5"),
    "BPSK RS(255,223) + r=1/2 K=7": ModCod(
        "BPSK RS(255,223) + r=1/2 K=7", 1.0,
        "[CCSDS] 130.1-G-3: concatenated Reed-Solomon over convolutional",
        table={1e-5: 2.5, 1e-6: 2.6}, code_rate=0.5 * 223 / 255,
        note="the classic deep-space concatenation; steep waterfall, so the "
             "1e-5 and 1e-6 figures are close together"),
    "BPSK turbo r=1/2": ModCod(
        "BPSK turbo r=1/2", 1.0,
        "[CCSDS] 130.1-G-3: CCSDS turbo code, 8920-bit information block",
        table={1e-5: 1.0, 1e-6: 1.1}, code_rate=0.5,
        note="within ~1 dB of the Shannon limit for this rate"),
}

#: Schemes this module will not put a number on without confirmation.
NEEDS_CONFIRMATION = {
    "AFSK1200 over FM (APRS)": ModCod(
        "AFSK1200 over FM (APRS)", 1.0,
        "no primary source found for an Eb/N0 figure",
        needs_confirmation=True,
        note="AFSK over a conventional FM receiver is not an Eb/N0 problem: "
             "performance is set by the FM discriminator, the capture effect "
             "and the deviation, and is conventionally specified as receiver "
             "sensitivity for 12 dB SINAD. Measure your own radio, or work "
             "from its published SINAD figure, and pass a channel C/N "
             "threshold instead"),
    "8PSK": ModCod("8PSK", 3.0, "closed form exists but was not implemented",
                   needs_confirmation=True,
                   note="the union bound is easy but the exact expression is "
                        "not; not needed for any amateur satellite link so far"),
}

#: LoRa, specified the way Semtech specifies it. Bit rates are for the stated
#: bandwidth with coding rate 4/5, computed from SF * BW / 2^SF * (4/5).
def _lora(sf: int, snr_db: float, bandwidth_hz: float = 125e3,
          coding_rate: float = 4 / 5) -> ChannelSnrScheme:
    bit_rate = sf * bandwidth_hz / (2 ** sf) * coding_rate
    return ChannelSnrScheme(
        name=f"LoRa SF{sf} BW{int(bandwidth_hz / 1000)}k",
        required_snr_db=snr_db,
        bandwidth_hz=bandwidth_hz,
        bit_rate_bps=bit_rate,
        source="[SX1276] table 13, demodulator SNR at 125 kHz bandwidth",
        note="specified as demodulator SNR, not Eb/N0; the negative values are "
             "the point of the modulation")


LORA = {f"SF{sf}": _lora(sf, snr) for sf, snr in
        ((7, -7.5), (8, -10.0), (9, -12.5), (10, -15.0),
         (11, -17.5), (12, -20.0))}

ALL = {**UNCODED, **CODED, **NEEDS_CONFIRMATION}


def get(name: str) -> ModCod | ChannelSnrScheme:
    if name in ALL:
        return ALL[name]
    if name in LORA:
        return LORA[name]
    raise KeyError(
        f"unknown scheme {name!r}; known: {sorted(ALL)} plus LoRa {sorted(LORA)}")


def table(ber: float = 1e-5) -> str:
    """Render the whole registry, sources and all, for a budget appendix."""
    rows = [f"Required Eb/N0 at BER {ber:.0e}", ""]
    rows.append(f"{'scheme':32} {'Eb/N0':>8}  {'rate':>6}  source")
    rows.append("-" * 100)
    for scheme in ALL.values():
        try:
            value = f"{scheme.required_ebn0_db(ber):.2f} dB"
        except (UnverifiedModCod, ValueError) as exc:
            value = "--"
            rows.append(f"{scheme.name:32} {value:>8}  "
                        f"{scheme.code_rate:6.3f}  {type(exc).__name__}: "
                        f"{scheme.note or scheme.source}")
            continue
        rows.append(f"{scheme.name:32} {value:>8}  {scheme.code_rate:6.3f}  "
                    f"{scheme.source}")
    rows.append("")
    rows.append("LoRa is specified as demodulator SNR, not Eb/N0:")
    rows.append(f"{'scheme':32} {'SNR':>8}  {'C/N0':>10}  {'bit rate':>10}  "
                "source")
    rows.append("-" * 100)
    for scheme in LORA.values():
        rows.append(f"{scheme.name:32} {scheme.required_snr_db:6.1f} dB  "
                    f"{scheme.required_cn0_dbhz:7.1f} dBHz  "
                    f"{scheme.bit_rate_bps:8.0f} b/s  {scheme.source}")
    return "\n".join(rows)
