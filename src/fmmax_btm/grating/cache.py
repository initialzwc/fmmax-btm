"""In-memory and HDF5 persistent cache for 1D RCWA Jones matrices."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Literal, Optional, Sequence, Tuple, Union

import h5py
import numpy as np

from fmmax_btm.geometry.frames import to_grating_frame
from fmmax_btm.grating.profiles import build_stack
from fmmax_btm.grating.rcwa1d import OrderResponse, solve_1d
from fmmax_btm.materials import Material

if TYPE_CHECKING:
    from fmmax_btm.config.loader import Coupler

CacheKey = Tuple[str, str, float, float, float, str]


def make_param_key(params: Optional[Dict[str, float]]) -> str:
    """Create a canonical string key from a dictionary of quantized grating parameters."""
    if not params:
        return "default"
    items = sorted((str(k), round(float(v), 8)) for k, v in params.items())
    return json.dumps(items, separators=(",", ":"))


def _key_hash(key: CacheKey) -> str:
    raw = json.dumps(key, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


class JonesCache:
    """Cache mapping ``(coupler, param_key, wavelength, k_local, incidence)`` to ``OrderResponse``."""

    def __init__(self, k_decimals: int = 6, wl_decimals: int = 6) -> None:
        self.k_decimals = k_decimals
        self.wl_decimals = wl_decimals
        self._store: Dict[CacheKey, Dict[str, Dict[int, OrderResponse]]] = {}
        self.hits = 0
        self.misses = 0

    def _make_key(
        self,
        coupler_name: str,
        param_key: str,
        wavelength_um: float,
        k_xy_local: Tuple[float, float] | np.ndarray,
        incidence: Literal["substrate", "ambient"],
    ) -> CacheKey:
        return (
            coupler_name,
            param_key,
            round(float(wavelength_um), self.wl_decimals),
            round(float(k_xy_local[0]), self.k_decimals),
            round(float(k_xy_local[1]), self.k_decimals),
            str(incidence),
        )

    def __len__(self) -> int:
        return len(self._store)

    def get_or_solve(
        self,
        coupler: Coupler,
        wavelength_um: float,
        k_xy_global: Tuple[float, float] | np.ndarray,
        incidence: Literal["substrate", "ambient"],
        n_substrate: float,
        n_ambient: float = 1.0,
        params: Optional[Dict[str, float]] = None,
        param_key: Optional[str] = None,
        orders: Optional[Sequence[int]] = None,
        n_terms: int = 21,
        nx: int = 128,
        base_dir: Optional[Union[str, Path]] = None,
        registry: Optional[Dict[str, Material]] = None,
    ) -> Dict[str, Dict[int, OrderResponse]]:
        """Look up or compute the 1D RCWA response for ``coupler`` at global ``k_xy_global``."""
        k_loc = to_grating_frame(np.asarray(k_xy_global, dtype=np.float64), coupler.orientation_deg)
        pkey = param_key if param_key is not None else make_param_key(params)
        key = self._make_key(coupler.name, pkey, wavelength_um, k_loc, incidence)

        if key in self._store:
            self.hits += 1
            return self._store[key]

        self.misses += 1
        stack = build_stack(
            profile=coupler.spec.profile,
            period_um=coupler.period_um,
            wavelength_um=wavelength_um,
            params=params,
            n_ambient=n_ambient,
            nx=nx,
            base_dir=base_dir,
            registry=registry,
        )
        resp = solve_1d(
            stack=stack,
            period_um=coupler.period_um,
            wavelength_um=wavelength_um,
            k_xy_local=(float(k_loc[0]), float(k_loc[1])),
            n_substrate=n_substrate,
            n_ambient=n_ambient,
            incidence=incidence,
            orders=orders,
            n_terms=n_terms,
        )
        self._store[key] = resp
        return resp

    def save(self, path: Union[str, Path]) -> None:
        """Persist all cached RCWA responses to an HDF5 file."""
        with h5py.File(str(path), "w") as f:
            f.attrs["k_decimals"] = self.k_decimals
            f.attrs["wl_decimals"] = self.wl_decimals
            entries = f.create_group("entries")

            for key, resp in self._store.items():
                grp = entries.create_group(_key_hash(key))
                grp.attrs["coupler_name"] = key[0]
                grp.attrs["param_key"] = key[1]
                grp.attrs["wavelength_um"] = key[2]
                grp.attrs["kx_local"] = key[3]
                grp.attrs["ky_local"] = key[4]
                grp.attrs["incidence"] = key[5]

                for mode in ("R", "T"):
                    m_grp = grp.create_group(mode)
                    items = sorted(resp[mode].items(), key=lambda kv: kv[0])
                    orders_arr = np.array([m for m, _ in items], dtype=np.int32)
                    k_xy_arr = np.array([r.k_xy_local for _, r in items], dtype=np.float64)
                    kz_arr = np.array([r.kz for _, r in items], dtype=np.float64)
                    prop_arr = np.array([r.propagating for _, r in items], dtype=bool)
                    j_arr = np.array([r.J_sp for _, r in items], dtype=np.complex128)
                    m_grp.create_dataset("orders", data=orders_arr)
                    m_grp.create_dataset("k_xy_local", data=k_xy_arr)
                    m_grp.create_dataset("kz", data=kz_arr)
                    m_grp.create_dataset("propagating", data=prop_arr)
                    m_grp.create_dataset("J_sp", data=j_arr)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "JonesCache":
        """Load a previously saved ``JonesCache`` from an HDF5 file."""
        with h5py.File(str(path), "r") as f:
            cache = cls(
                k_decimals=int(f.attrs.get("k_decimals", 6)),
                wl_decimals=int(f.attrs.get("wl_decimals", 6)),
            )
            entries = f["entries"]
            for name in entries:
                grp = entries[name]
                key: CacheKey = (
                    str(grp.attrs["coupler_name"]),
                    str(grp.attrs["param_key"]),
                    float(grp.attrs["wavelength_um"]),
                    float(grp.attrs["kx_local"]),
                    float(grp.attrs["ky_local"]),
                    str(grp.attrs["incidence"]),
                )
                resp: Dict[str, Dict[int, OrderResponse]] = {"R": {}, "T": {}}
                for mode in ("R", "T"):
                    m_grp = grp[mode]
                    orders_arr = np.asarray(m_grp["orders"])
                    k_xy_arr = np.asarray(m_grp["k_xy_local"])
                    kz_arr = np.asarray(m_grp["kz"])
                    prop_arr = np.asarray(m_grp["propagating"])
                    j_arr = np.asarray(m_grp["J_sp"])
                    for i, m in enumerate(orders_arr):
                        j_sp = np.asarray(j_arr[i], dtype=np.complex128)
                        resp[mode][int(m)] = OrderResponse(
                            m=int(m),
                            k_xy_local=np.asarray(k_xy_arr[i], dtype=np.float64),
                            kz=float(kz_arr[i]),
                            propagating=bool(prop_arr[i]),
                            J_sp=j_sp,
                            eff=np.abs(j_sp) ** 2,
                        )
                cache._store[key] = resp
        return cache
