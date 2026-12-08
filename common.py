"""Shared helpers for the HFSF2026 starter notebooks.

The canonical copy of this file lives in https://github.com/hfsf2026/datasets
(``common.py``). Every project repository ships an *identical* copy, so if you
improve something, please do it in the ``datasets`` repository first and copy it.

Contents
--------
paths & config ...... DATA_DIR, PLOT_DIR, n_events(), superntuple_files(), foundation_files()
SuperNtuple (ROOT) .. common_branches(), iterate_superntuple(), load_superntuple(), collection()
kinematics .......... delta_phi(), delta_r(), energy(), pairwise_delta_r(), nearest_match()
index branches ...... gather()
vertices / tracks ... hs_vertex_index(), pv0_is_hs(), pv_track_mask()
calorimeter cells ... SAMPLING_NAMES, EM_SAMPLINGS, HAD_SAMPLINGS, sampling_is_em(), cell_time_valid()
foundation H5 ....... load_h5(), MEV_FIELDS, event_ids(), event_slices()
ML hygiene .......... split_by_event_number(), assert_no_truth(), set_seed(), torch_device()
plots & stats ....... COLORS, set_style(), atlas_label(), savefig(), binned_stats(), roc_rejection(),
                      rejection_at(), plot_rocs()

Units (see datasets/docs/ for all details)
------------------------------------------
* SuperNtuple (ROOT): GeV, mm, times in **ps** (-999 = no time).  Cells: GeV, ps.
* Foundation H5: **MeV**, mm, times in **ns**.  ``load_h5(..., gev=True)`` converts the
  energy/momentum fields listed in ``MEV_FIELDS`` to GeV and nothing else.
"""
from __future__ import annotations

import fnmatch
import glob
import os
import random
import re
from pathlib import Path
from typing import Iterable, Sequence

import awkward as ak
import numpy as np

try:  # vector gives awkward records 4-vector behaviour (jets.deltaR(...), jets.mass, ...)
    import vector

    vector.register_awkward()
except ImportError:  # pragma: no cover
    vector = None

# =============================================================================
# Paths & configuration
# =============================================================================
#DEFAULT_DATA_DIR = "/sdf/data/atlas/g/HFSWorkshop/data"
DEFAULT_DATA_DIR = "/eos/user/w/wul/HFSWorkshop/data"
DATA_DIR = Path(os.environ.get("HFSF_DATA") or DEFAULT_DATA_DIR)
# Plots go to ./plots by default (ignored by git: the repositories are public).
PLOT_DIR = Path(os.environ.get("HFSF_PLOT_DIR") or "plots")

SUPERNTUPLE_DIRS = {
    "ttbar": DATA_DIR / "superntuple" / "ttbar",
    "vbf": DATA_DIR / "superntuple" / "vbf",
}
FOUNDATION_DIRS = {
    "mc21mu200": DATA_DIR / "foundation_h5" / "mc21mu200",  # HL-LHC, <mu>=200, sub-dirs JZ1..JZ6
    "mc23a": DATA_DIR / "foundation_h5" / "mc23a",  # Run 3, sub-dir JZ2
}
TREE_NAME = "ntuple"


def n_events(default: int) -> int:
    """Number of events (or jets) to process. The ``N_EVENTS`` environment variable overrides ``default``."""
    return int(os.environ.get("N_EVENTS", default))


def superntuple_files(sample: str = "ttbar") -> list[str]:
    """Sorted list of SuperNtuple ROOT files for ``sample`` ('ttbar' or 'vbf')."""
    d = SUPERNTUPLE_DIRS[sample]
    files = sorted(glob.glob(str(d / "*.root")))
    if not files:
        raise FileNotFoundError(f"No ROOT files in {d}. Is HFSF_DATA set correctly?")
    return files


def foundation_files(campaign: str = "mc21mu200", jz=None, max_files_per_slice: int | None = None) -> list[str]:
    """Foundation H5 files for a campaign ('mc21mu200' or 'mc23a') and JZ slice(s) (int, list or None=all)."""
    base = FOUNDATION_DIRS[campaign]
    if jz is None:
        slices = sorted((p.name for p in base.glob("JZ*")), key=lambda s: int(s[2:]))
    else:
        slices = [f"JZ{int(j)}" for j in np.atleast_1d(jz)]
    files: list[str] = []
    for s in slices:
        fs = sorted(glob.glob(str(base / s / "*.h5")))
        files += fs[:max_files_per_slice] if max_files_per_slice else fs
    if not files:
        raise FileNotFoundError(f"No H5 files for campaign={campaign}, jz={jz} under {base}")
    return files


# =============================================================================
# SuperNtuple (event-level ROOT ntuple, tree "ntuple")
# =============================================================================
def common_branches(files: Sequence[str]) -> list[str]:
    """Branch names present in *all* files. Productions differ slightly (e.g. ``distFrontBunchTrain``
    exists only in the VBF file, ``Track_isTruthHS`` only in ttbar), so always use the intersection."""
    import uproot

    names: set[str] | None = None
    for f in files:
        with uproot.open(f) as fh:
            keys = set(fh[TREE_NAME].keys())
        names = keys if names is None else names & keys
    return sorted(names or [])


def _resolve_branches(requested, available: Sequence[str]) -> list[str]:
    """Expand glob patterns such as ``'Track_*'`` against the available branch names."""
    requested = [requested] if isinstance(requested, str) else list(requested)
    out: list[str] = []
    for r in requested:
        matches = [b for b in available if fnmatch.fnmatchcase(b, r)]
        if not matches:
            raise KeyError(f"Branch or pattern {r!r} is not present in all input files")
        out += [m for m in matches if m not in out]
    return out


def iterate_superntuple(sample: str = "ttbar", branches=("*",), n_events: int | None = None,
                        files: Sequence[str] | None = None, step_size: str = "100 MB"):
    """Yield awkward Arrays (chunks of events, one record per event) and stop after ``n_events``.

    Only read the branches you need: an event has ~2000 tracks and 500-650 cells at <mu>=200.
    """
    import uproot

    files = list(files) if files else superntuple_files(sample)
    names = _resolve_branches(branches, common_branches(files))
    seen = 0
    for chunk in uproot.iterate([f"{f}:{TREE_NAME}" for f in files], names, step_size=step_size, library="ak"):
        if n_events is not None and seen + len(chunk) > n_events:
            chunk = chunk[: n_events - seen]
        seen += len(chunk)
        yield chunk
        if n_events is not None and seen >= n_events:
            break


def load_superntuple(sample: str = "ttbar", branches=("*",), n_events: int | None = None,
                     files: Sequence[str] | None = None, step_size: str = "100 MB") -> ak.Array:
    """Load (part of) a SuperNtuple sample into a single awkward Array with one record per event.

    Example::

        ev = load_superntuple("ttbar", ["AntiKt4EMPFlowJets_*", "TruthHSJet_*"], n_events=2000)
    """
    chunks = list(iterate_superntuple(sample, branches, n_events, files, step_size))
    if not chunks:
        raise RuntimeError("No events read")
    return chunks[0] if len(chunks) == 1 else ak.concatenate(chunks)


def collection(events: ak.Array, prefix: str, fields: Iterable[str] | None = None, with_name: str | None = None) -> ak.Array:
    """Zip the branches ``<prefix>_<field>`` into one jagged array of records (one list per event).

    Example::

        jets = collection(ev, "AntiKt4EMPFlowJets")   # jets.pt, jets.eta, jets.truthHSJet_idx, ...
        truth = collection(ev, "TruthHSJet")

    Collections with pt/eta/phi/m get vector's ``Momentum4D`` behaviour (``jets.deltaR(truth[...])``).
    """
    plen = len(prefix) + 1
    wanted = None if fields is None else set(fields)
    cols = {b[plen:]: events[b] for b in events.fields
            if b.startswith(prefix + "_") and (wanted is None or b[plen:] in wanted)}
    if not cols:
        raise KeyError(f"No branches starting with {prefix + '_'!r} were loaded")
    if with_name is None and vector is not None and {"pt", "eta", "phi", "m"} <= set(cols):
        with_name = "Momentum4D"
    return ak.zip(cols, depth_limit=2, with_name=with_name)


# =============================================================================
# Kinematics (work on numpy and awkward arrays alike)
# =============================================================================
def delta_phi(phi1, phi2):
    """phi1 - phi2 wrapped into [-pi, pi)."""
    return (phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi


def delta_r(eta1, phi1, eta2, phi2):
    return np.sqrt((eta1 - eta2) ** 2 + delta_phi(phi1, phi2) ** 2)


def energy(pt, eta, m):
    """Energy from (pt, eta, m). The SuperNtuple stores no jet energy branch."""
    return np.sqrt((pt * np.cosh(eta)) ** 2 + m ** 2)


def pairwise_delta_r(eta_a, phi_a, eta_b, phi_b) -> ak.Array:
    """Per-event ΔR matrix for two jagged collections: ``out[i][j][k] = ΔR(a_j, b_k)`` in event i."""
    a = ak.zip({"eta": eta_a, "phi": phi_a})
    b = ak.zip({"eta": eta_b, "phi": phi_b})
    pa, pb = ak.unzip(ak.cartesian([a, b], nested=True))
    return delta_r(pa.eta, pa.phi, pb.eta, pb.phi)


def nearest_match(eta_a, phi_a, eta_b, phi_b):
    """For every object in collection a: index of the closest object in b and the ΔR to it.

    Returns ``(idx, dr)`` jagged like ``eta_a``; idx = -1 and dr = inf when b is empty.
    """
    dr = pairwise_delta_r(eta_a, phi_a, eta_b, phi_b)
    idx = ak.fill_none(ak.argmin(dr, axis=-1), -1)
    best = ak.fill_none(ak.min(dr, axis=-1), np.inf)
    return idx, best


def gather(values, index, fill=np.nan) -> ak.Array:
    """Follow a nested index branch: ``out[e][j][k] = values[e][index[e][j][k]]``.

    Example: per-jet ghost-track pT::

        trk_pt = gather(ev.Track_pt, ev.AntiKt4EMPFlowJets_ghostTrack_idx)   # [event][jet][track]

    ``values`` is jagged [event][object]; ``index`` is [event][jet][k] with indices into the same event
    (plain awkward indexing ``values[index]`` does not work for this). Negative or out-of-range indices give
    ``fill``. Jets without entries keep empty lists (works correctly at event boundaries).
    """
    n_obj = ak.to_numpy(ak.num(values, axis=1)).astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(n_obj)[:-1]])
    n_jet = ak.to_numpy(ak.num(index, axis=1)).astype(np.int64)
    n_k = ak.to_numpy(ak.flatten(ak.num(index, axis=2))).astype(np.int64)
    flat_idx = ak.to_numpy(ak.flatten(index, axis=None)).astype(np.int64)
    n_per_event = ak.to_numpy(ak.sum(ak.num(index, axis=2), axis=1)).astype(np.int64)
    event_of = np.repeat(np.arange(len(n_jet)), n_per_event)
    flat_vals = ak.to_numpy(ak.flatten(values, axis=1))
    ok = (flat_idx >= 0) & (flat_idx < n_obj[event_of])
    pos = np.where(ok, starts[event_of] + flat_idx, 0)
    if len(flat_vals) == 0:
        out = np.full(len(flat_idx), fill)
    else:
        picked = flat_vals[pos]
        if np.all(ok):
            out = picked
        else:
            dtype = np.result_type(picked.dtype, np.asarray(fill).dtype)
            out = np.where(ok, picked, np.asarray(fill, dtype=dtype)).astype(dtype)
    return ak.unflatten(ak.unflatten(out, n_k), n_jet)


# =============================================================================
# Vertices and tracks (SuperNtuple)
# =============================================================================
def hs_vertex_index(events: ak.Array, max_dz: float = 0.1) -> np.ndarray:
    """Index of the reco vertex matched to the *truth* hard-scatter vertex, per event (-1 if none).

    The match is the reco vertex closest in z to the truth HS vertex, with |Δz| < ``max_dz`` [mm].
    Dummy vertices (sumPt2 == 0) are ignored.

    Needs branches: RecoVtx_z, RecoVtx_sumPt2, TruthVtx_z, TruthVtx_isHS.
    NB: ``RecoVtx_isHS`` is simply the reco primary vertex PV0 (highest sum pT^2), *not* truth-matched;
    at <mu>=200 PV0 is not always the true HS vertex (how often depends strongly on the sample).
    Never use ``RecoVtx_isPU`` (it accumulates across events).
    """
    z_hs = ak.fill_none(ak.firsts(events.TruthVtx_z[events.TruthVtx_isHS]), np.nan)
    dz = np.abs(events.RecoVtx_z - z_hs)
    dz = ak.where(events.RecoVtx_sumPt2 > 0, dz, np.inf)
    idx = ak.fill_none(ak.argmin(dz, axis=1), -1)
    ok = ak.fill_none(ak.min(dz, axis=1) < max_dz, False)
    return ak.to_numpy(ak.where(ok, idx, -1)).astype(np.int64)


def pv0_is_hs(events: ak.Array, max_dz: float = 0.1) -> np.ndarray:
    """True for events where the reco primary vertex PV0 is the truth hard-scatter vertex."""
    return hs_vertex_index(events, max_dz) == 0


def pv_track_mask(events: ak.Array, vertex_index=0, max_dz_sintheta: float = 1.0, min_pt: float = 1.0,
                  require_quality: bool = True, max_rel_qoverp_err: float | None = None) -> ak.Array:
    """Tracks compatible with reco vertex ``vertex_index`` (an int, or one index per event; default PV0).

    Cut: |(Track_z0 - RecoVtx_z) * sin(Track_theta)| < ``max_dz_sintheta`` [mm] and Track_pt > ``min_pt`` [GeV]
    (+ ``Track_quality`` if requested). Track_z0 is w.r.t. the beamspot whose z offset (~µm) is negligible.
    At <mu>=200 a 1 mm window still accepts pile-up tracks from nearby vertices: compare with
    ``Track_recoVtx_idx == vertex_index`` (tighter, but many tracks are attached to no vertex).

    ``max_rel_qoverp_err`` (e.g. 0.5) additionally requires sigma(q/p)/|q/p| below that value (needs Track_qOverP
    and Track_var_qOverP). This removes the rare mis-measured tracks with TeV-PeV transverse momenta, but also other
    poorly measured tracks, a sizeable fraction of those with a reconstructed pT above a few tens of GeV.
    Needs: Track_z0, Track_theta, Track_pt, (Track_quality), RecoVtx_z. Returns a jagged bool array (no None).
    """
    vidx = ak.local_index(events.RecoVtx_z)
    z_vtx = ak.fill_none(ak.firsts(events.RecoVtx_z[vidx == vertex_index]), np.nan)
    dz = (events.Track_z0 - z_vtx) * np.sin(events.Track_theta)
    mask = (np.abs(dz) < max_dz_sintheta) & (events.Track_pt > min_pt)
    if require_quality:
        mask = mask & events.Track_quality
    if max_rel_qoverp_err is not None:
        rel = np.sqrt(np.abs(events.Track_var_qOverP)) / np.abs(events.Track_qOverP)
        mask = mask & (rel < max_rel_qoverp_err)
    return ak.values_astype(ak.fill_none(mask, False), bool)


# =============================================================================
# Calorimeter cells (SuperNtuple)
# =============================================================================
# Cell_sampling follows the CaloSampling enum (consistent with Cell_detName). Use it, not Cell_layer.
SAMPLING_NAMES = [
    "PreSamplerB", "EMB1", "EMB2", "EMB3", "PreSamplerE", "EME1", "EME2", "EME3",
    "HEC0", "HEC1", "HEC2", "HEC3", "TileBar0", "TileBar1", "TileBar2",
    "TileGap1", "TileGap2", "TileGap3", "TileExt0", "TileExt1", "TileExt2",
    "FCAL0", "FCAL1", "FCAL2",
]
EM_SAMPLINGS = (0, 1, 2, 3, 4, 5, 6, 7, 21)  # presamplers, EMB, EME, FCAL0 (EM FCal)
HAD_SAMPLINGS = tuple(range(8, 21)) + (22, 23)  # HEC, Tile, FCAL1-2
TILE_SAMPLINGS = tuple(range(12, 21))
_IS_EM = np.zeros(32, dtype=bool)
_IS_EM[list(EM_SAMPLINGS)] = True


def sampling_is_em(sampling) -> ak.Array:
    """Boolean mask: cell (or array of samplings) belongs to an electromagnetic sampling."""
    flat = ak.to_numpy(ak.flatten(sampling, axis=None)).astype(np.int64)
    out = _IS_EM[flat]
    for counts in reversed(_nested_counts(sampling)):
        out = ak.unflatten(out, counts)
    return out


def _nested_counts(arr) -> list:
    """Counts needed to rebuild the jagged structure of ``arr`` from a flat array (outermost first)."""
    counts = []
    cur = arr
    while cur.ndim > 1:
        counts.append(ak.to_numpy(ak.flatten(ak.num(cur, axis=1), axis=None)))
        cur = ak.flatten(cur, axis=1)
    return counts


def cell_time_valid(events: ak.Array) -> ak.Array:
    """True where ``Cell_time`` is meaningful: LAr needs provenance & 0x2000, Tile provenance & 0x8080
    (same convention as CaloTopoClusterMaker). Invalid LAr times are stored as 0.
    Needs: Cell_provenance, Cell_sampling."""
    prov = events.Cell_provenance
    tile = (events.Cell_sampling >= 12) & (events.Cell_sampling <= 20)
    return ak.where(tile, (prov & 0x8080) != 0, (prov & 0x2000) != 0)


# =============================================================================
# Foundation H5 (jet-level, one row per jet, r2h5 layout v03)
# =============================================================================
# Fields stored in MeV that load_h5(gev=True) converts to GeV. Nothing else is rescaled
# (eta, fractions, times in ns, vertex sumPt2 which is already GeV^2, ...).
MEV_FIELDS = {
    "jets": {
        "pt", "m", "energy", "pt_btagJes",
        "JetConstitScaleMomentum_pt", "JetConstitScaleMomentum_m", "energy_constit",
        "JetEMScaleMomentum_pt", "JetEMScaleMomentum_m", "energy_EM",
        "JetPileupScaleMomentum_pt", "JetPileupScaleMomentum_m", "energy_pileup",
        "JetEtaJESScaleMomentum_m", "energy_EtaJES",
        "JetGSCScaleMomentum_pt", "JetGSCScaleMomentum_m", "energy_GSC",
        "truth_pt", "truth_m", "truth_energy", "truthWZ_pt", "truthWZ_m", "truthWZ_energy",
        "truthInTime_pt", "truthOutOfTime_pt", "HadronConeExclTruthLabelPt", "GhostTruthPt",
        "TrackSumPt", "TrackSumMass", "ActiveArea4vec_pt", "GhostTrackPt",
        "IsoFixedCone5Pt", "IsoFixedCone5PtPUsub",
        "SumPtTrkPt500_PV0", "SumPtChargedPFOPt500_PV0", "SumPtTrkPt1000_PV0", "SumPtChargedPFOPt1000_PV0",
        "rho", "rhoNeut",
    } | {f"EnergyPerSampling_{i}" for i in range(28)},
    "tracks_ghost": {"pt"},
    "tracks_pu": {"pt"},
    "vertices": {"jetSumPt"},
    "clusters": {"rawE", "rawM", "calE", "clusterE_ML"},  # clusterE_ML_unc is not an energy: left as stored
    "flows": {"pt", "energy", "pt_ML", "pt_raw", "TracksExpectedEnergyDeposit"},
    "electrons": {"pt", "ftag_et"},
    "muons": {"pt", "idTrack_pt", "ET_Core", "ET_EMCore", "ET_HECCore", "ET_TileCore", "ptcone30",
              "ptvarcone30", "topoetcone20", "topoetcone40", "neflowisol20",
              "EnergyLoss", "MeasEnergyLoss", "ParamEnergyLoss", "EnergyLossSigma"},
}


def _jz_of(path: str) -> int:
    m = re.search(r"JZ(\d+)", path)
    return int(m.group(1)) if m else -1


def _read_fields(ds, names: list[str], n: int) -> dict:
    """Read the listed fields of a structured h5py dataset (first n rows); float16 -> float32."""
    arr = ds.fields(names)[:n]
    out = {}
    for k in names:
        v = arr[k]
        out[k] = v.astype(np.float32) if v.dtype == np.float16 else v
    return out


def load_h5(files: Sequence[str], jet_fields: Sequence[str] | None = None, groups: dict | None = None,
            n_jets: int | None = None, gev: bool = True, complete_events: bool = True,
            n_jets_per_file: int | None = None):
    """Read foundation H5 files into a jet table plus aligned constituent arrays.

    Parameters
    ----------
    files : list of .h5 paths (e.g. ``foundation_files("mc21mu200", jz=[2, 3])``)
    jet_fields : fields of the ``jets`` table to read (None = all ~170, slow)
    groups : e.g. ``{"vertices": ["rank", "jetSumPt"], "tracks_ghost": None}`` (None = all fields).
             ``valid`` is always added; padding entries are 0, so always mask with it.
    n_jets : stop after this many jets in total (rounded down to complete events if ``complete_events``).
             Files are read in order, so with several JZ slices use ``n_jets_per_file`` to sample all of them.
    n_jets_per_file : read at most this many jets from each file (also rounded down to complete events)
    gev : convert the fields in ``MEV_FIELDS`` from MeV to GeV

    Returns
    -------
    jets : pandas.DataFrame, one row per jet, plus columns ``file_idx``, ``jz`` and ``event_id``
           (unique across the files of this call, starting at 0; jets of one event are contiguous and
           sorted by calibrated pt). eventNumber values repeat between JZ slices: use event_id to group.
    consts : dict ``group -> dict(field -> ndarray of shape [n_jets, n_max])``
    """
    import h5py
    import pandas as pd

    groups = groups or {}
    jet_frames, const_parts = [], {g: [] for g in groups}
    remaining = n_jets
    for i, f in enumerate(files):
        if remaining is not None and remaining <= 0:
            break
        with h5py.File(f, "r") as h:
            ds = h["jets"]
            n = len(ds) if remaining is None else min(len(ds), remaining)
            if n_jets_per_file is not None:
                n = min(n, n_jets_per_file)
            evn = ds.fields(["eventNumber"])[:n]["eventNumber"]
            if complete_events and n < len(ds) and n > 0:
                # drop the trailing, partially read event
                last = evn[-1]
                n = int(np.flatnonzero(evn != last)[-1] + 1) if np.any(evn != last) else 0
                evn = evn[:n]
            if n == 0:
                # the first event of this file alone exceeds the requested number of jets: skip the file
                continue
            names = list(ds.dtype.names) if jet_fields is None else list(jet_fields)
            cols = _read_fields(ds, names, n)
            df = pd.DataFrame(cols)
            df["file_idx"] = i
            df["jz"] = _jz_of(f)
            df["_evn"] = evn
            jet_frames.append(df)
            for g, gfields in groups.items():
                gds = h[g]
                gnames = list(gds.dtype.names) if gfields is None else list(dict.fromkeys(list(gfields) + ["valid"]))
                const_parts[g].append(_read_fields(gds, gnames, n))
            if remaining is not None:
                remaining -= n
    if not jet_frames:
        raise RuntimeError("No jets read")
    jets = pd.concat(jet_frames, ignore_index=True)
    jets["event_id"] = event_ids(jets["file_idx"].to_numpy(), jets.pop("_evn").to_numpy())
    consts = {g: {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} for g, parts in const_parts.items()}
    for g in consts:
        consts[g]["valid"] = consts[g]["valid"].astype(bool)
    if gev:
        for c in set(jets.columns) & MEV_FIELDS["jets"]:
            jets[c] = jets[c] / 1000.0
        for g, d in consts.items():
            for k in set(d) & MEV_FIELDS.get(g, set()):
                d[k] = d[k] / 1000.0
    return jets, consts


def event_ids(file_idx: np.ndarray, event_number: np.ndarray) -> np.ndarray:
    """Unique, contiguous event index per jet row (jets of one event are stored consecutively)."""
    file_idx, event_number = np.asarray(file_idx), np.asarray(event_number)
    new = np.ones(len(event_number), dtype=bool)
    new[1:] = (event_number[1:] != event_number[:-1]) | (file_idx[1:] != file_idx[:-1])
    return np.cumsum(new) - 1


def event_slices(event_id: np.ndarray):
    """(starts, stops) row ranges of each event, for contiguous ``event_id`` (as returned by load_h5)."""
    event_id = np.asarray(event_id)
    starts = np.flatnonzero(np.r_[True, event_id[1:] != event_id[:-1]])
    stops = np.r_[starts[1:], len(event_id)]
    return starts, stops


# =============================================================================
# ML hygiene
# =============================================================================
def split_by_event_number(event_number) -> np.ndarray:
    """'train' (eventNumber % 10 <= 6), 'val' (== 7) or 'test' (>= 8): the standard split used for the
    foundation samples. Splitting by event keeps all jets of one event in the same subset."""
    r = np.asarray(event_number) % 10
    return np.where(r <= 6, "train", np.where(r == 7, "val", "test"))


# Anything matching these patterns is truth-level information and must never be a model input.
TRUTH_PATTERNS = [
    r"(?i)truth",                      # Truth*, *_truth*, truthWZ_*, truthInTime_*, truthOrigin, PV0_isTruthHS ...
    r"isJvt(HS|PU)",                   # truth-based HS / PU labels
    r"Ghost(BHadrons|CHadrons|Taus|Truth)",
    r"Hadron(Cone|Ghost)",             # flavour labels
    r"PartonTruthLabel",
    r"closestVtx",                     # truthHS_closestVtxRank / AbsDz
    r"(?i)(^|_)response$",             # SuperNtuple *_response = reco / truth
    r"^(?!RecoVtx_).*(?i:is_?hs)$",    # AntiKt4*Jets_isHS (= truthHSJet_idx >= 0), pv0_is_hs, ... (RecoVtx_isHS = PV0 is fine)
]


def assert_no_truth(feature_names: Iterable[str]) -> None:
    """Raise if any model input name looks like truth information (call it right before training)."""
    bad = [f for f in feature_names if any(re.search(p, f) for p in TRUTH_PATTERNS)]
    if bad:
        raise ValueError(f"Truth-level information must not be used as model input: {bad}")


def set_seed(seed: int = 1234) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def torch_device(n_threads: int | None = None):
    """CUDA device if available, else CPU. Limits CPU threads to ``n_threads``, else ``$HFSF_THREADS``, else 4.

    Small models train *faster* with few threads on shared nodes (thread synchronisation dominates);
    use 1-2 threads for tiny MLPs and more only for bigger models / batches.
    """
    import torch

    n = n_threads if n_threads is not None else int(os.environ.get("HFSF_THREADS", 4))
    torch.set_num_threads(max(1, int(n)))
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Plotting & statistics
# =============================================================================
# Colour-blind safe categorical sequence (Okabe-Ito), used in this fixed order. Keep a given
# category on the same colour in all plots (e.g. HS = COLORS[0], pile-up = COLORS[1]) and always
# draw a legend when more than one series is shown.
COLORS = ["#0072b2", "#e69f00", "#009e73", "#d55e00", "#cc79a7", "#56b4e9"]


def set_style() -> None:
    """ATLAS-like matplotlib style via mplhep, with the colour-blind safe ``COLORS`` cycle."""
    import matplotlib.pyplot as plt
    import mplhep as hep
    from cycler import cycler

    plt.style.use(hep.style.ATLAS)
    plt.rcParams.update({
        "figure.figsize": (7.0, 5.0),
        "savefig.bbox": "tight",
        "legend.frameon": False,
        "axes.prop_cycle": cycler(color=COLORS),
        "lines.linewidth": 2.0,
    })


def atlas_label(ax=None, label: str = "Internal", sample: str | None = None,
                com: str = r"$\sqrt{s}=14$ TeV", loc: int = 1):
    """'ATLAS Simulation Internal' inside the frame (top left, mplhep ``loc=1``) and e.g.
    '√s=14 TeV, tt̄, <mu>=200' above the top-right corner (``sample`` may contain mathtext,
    e.g. r"$t\\bar{t}$"). ``loc=0`` puts the ATLAS label above the frame, where it can collide with the
    right-hand text. These plots are ATLAS internal: keep them on S3DF, do not post them publicly."""
    import matplotlib.pyplot as plt
    import mplhep as hep

    ax = ax if ax is not None else plt.gca()
    hep.atlas.label(text=label, data=False, rlabel="", loc=loc, ax=ax)
    right = com + (f", {sample}" if sample else "")
    ax.text(1.0, 1.01, right, transform=ax.transAxes, ha="right", va="bottom", fontsize="medium")
    return ax


def savefig(fig, name: str, plot_dir: str | os.PathLike | None = None, formats=("png",), dpi: int = 150):
    """Save ``fig`` as ``<plot_dir>/<name>.<fmt>`` (default plot_dir: $HFSF_PLOT_DIR or ./plots)."""
    out = Path(plot_dir) if plot_dir else PLOT_DIR
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out / f"{name}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        paths.append(p)
    return paths


def binned_stats(x, y, bins, min_count: int = 20) -> dict:
    """Median and robust width of ``y`` in bins of ``x`` (e.g. jet response vs truth pT).

    Returns arrays: center (arithmetic), center_geom (geometric, for log-spaced bins), n, median, q16, q84,
    resolution = (q84 - q16) / 2 / median, and approximate statistical uncertainties median_err
    (1.2533 * sigma68 / sqrt(n)) and resolution_err (resolution / sqrt(2 n)).
    Bins with fewer than ``min_count`` entries are NaN.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    bins = np.asarray(bins, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    which = np.digitize(x, bins) - 1
    nb = len(bins) - 1
    res = {k: np.full(nb, np.nan) for k in ("median", "q16", "q84", "resolution", "median_err", "resolution_err")}
    res["n"] = np.zeros(nb, dtype=int)
    res["center"] = 0.5 * (bins[1:] + bins[:-1])
    with np.errstate(invalid="ignore"):
        res["center_geom"] = np.where((bins[1:] > 0) & (bins[:-1] > 0), np.sqrt(np.abs(bins[1:] * bins[:-1])), np.nan)
    for b in range(nb):
        yb = y[which == b]
        res["n"][b] = len(yb)
        if len(yb) < min_count:
            continue
        q16, med, q84 = np.percentile(yb, [16, 50, 84])
        res["median"][b], res["q16"][b], res["q84"][b] = med, q16, q84
        res["resolution"][b] = (q84 - q16) / 2 / med if med != 0 else np.nan
        res["median_err"][b] = 1.2533 * (q84 - q16) / 2 / np.sqrt(len(yb))
        res["resolution_err"][b] = res["resolution"][b] / np.sqrt(2 * len(yb))
    return res


def roc_rejection(y_true, score, sample_weight=None):
    """Signal efficiency, background rejection (1/eff_bkg) and thresholds. Signal = label 1, high score = signal."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(np.asarray(y_true), np.asarray(score), sample_weight=sample_weight)
    with np.errstate(divide="ignore"):
        rej = np.where(fpr > 0, 1.0 / np.maximum(fpr, 1e-300), np.inf)
    return tpr, rej, thr


def rejection_at(sig_eff: float, y_true, score, sample_weight=None) -> float:
    """Background rejection at a fixed signal efficiency (e.g. 0.9)."""
    tpr, rej, _ = roc_rejection(y_true, score, sample_weight)
    ok = np.isfinite(rej)
    return float(np.interp(sig_eff, tpr[ok], rej[ok]))


def plot_rocs(ax, curves: dict, sig_label: str = "Signal efficiency", bkg_label: str = "Background rejection",
              xmin: float = 0.5, logy: bool = True, colors: dict | None = None, linestyles: dict | None = None,
              show_random: bool = False):
    """Plot background rejection vs signal efficiency for ``{label: (y_true, score)}``.

    ``colors`` / ``linestyles``: optional ``{label: value}`` to keep a method on the same colour across plots.
    ``show_random``: draw the rejection of a random classifier (1 / efficiency) for reference.
    """
    for label, (y_true, score) in curves.items():
        tpr, rej, _ = roc_rejection(y_true, score)
        ok = np.isfinite(rej) & (tpr >= xmin)
        kw = {}
        if colors and label in colors:
            kw["color"] = colors[label]
        if linestyles and label in linestyles:
            kw["linestyle"] = linestyles[label]
        ax.plot(tpr[ok], rej[ok], label=label, **kw)
    if show_random:
        eff = np.linspace(max(xmin, 1e-3), 1.0, 200)
        ax.plot(eff, 1.0 / eff, color="grey", linestyle=":", label="random")
    ax.set_xlabel(sig_label)
    ax.set_ylabel(bkg_label)
    ax.set_xlim(xmin, 1.0)
    if logy:
        ax.set_yscale("log")
    ax.legend()
    return ax
