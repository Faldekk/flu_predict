"""Modele przedziałowe we frakcjach populacji i obserwacja nowych zakażeń."""

from dataclasses import dataclass, asdict, replace
from importlib.resources import files
import json
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from .base import ForecastModel

CONFIG_FILES = {
    "Grypa": "influenza.yaml",
    "COVID-19": "covid19.yaml",
    "RSV": "rsv.yaml",
}


@dataclass(frozen=True)
class Biology:
    latent_days: float = 2.0
    infectious_days: float = 5.0
    immunity_days: float = 365.0
    susceptible: float = 0.6
    reporting: float = 0.15
    amplitude: float = 0.2
    peak_day: float = 15.0
    beta_trend: float = 0.0

    def __post_init__(self):
        if min(self.latent_days, self.infectious_days, self.immunity_days) <= 0:
            raise ValueError("Czasy biologiczne muszą być dodatnie.")
        if not (
            0 < self.susceptible < 1
            and 0 < self.reporting <= 1
            and 0 <= self.amplitude < 1
        ):
            raise ValueError("Niepoprawna podatność, wykrywalność lub amplituda.")
        if abs(self.beta_trend) > 0.01:
            raise ValueError("Zbyt duża dzienna zmiana beta.")


def biology_for(disease: str) -> Biology:
    """JSON jest podzbiorem YAML 1.2; konfiguracje nie wymagają parsera YAML."""
    config = json.loads(
        files("epidemiologia.configs")
        .joinpath(CONFIG_FILES[disease])
        .read_text(encoding="utf-8")
    )
    return Biology(**config["assumptions"])


def simulate(
    kind: str,
    biology: Biology,
    beta: float,
    infected: float,
    start_day: float,
    weeks: int,
    state=None,
):
    """Całkuj S,E,I,R,C; różnice C to tygodniowe nowe zakażenia /100k * rho.

    S,E,I,R to frakcje N (sumują się do 1). C jest licznikiem zakażeń,
    nie piątym przedziałem populacji. E jest nieaktywny dla SIR/SIRS.
    """
    if kind not in ("sir", "seir", "sirs", "seirs") or beta < 0 or weeks < 1:
        raise ValueError("Niepoprawny model, beta lub liczba tygodni.")
    exposed_model = kind in ("seir", "seirs")
    omega = 1 / biology.immunity_days if kind in ("sirs", "seirs") else 0.0
    sigma, gamma = 1 / biology.latent_days, 1 / biology.infectious_days
    if state is None:
        exposed = infected * gamma / sigma if exposed_model else 0.0
        state = [
            biology.susceptible,
            exposed,
            infected,
            1 - biology.susceptible - exposed - infected,
            0.0,
        ]
    initial = np.asarray(state, dtype=float)
    if initial.shape != (5,) or not np.isfinite(initial).all() or (initial < 0).any():
        raise ValueError("Niepoprawne warunki początkowe.")
    if abs(initial[:4].sum() - 1) > 1e-8:
        raise ValueError("Suma frakcji populacji musi wynosić 1.")

    def derivative(t, y):
        s, e, i, recovered, _ = y
        seasonal = 1 + biology.amplitude * np.cos(
            2 * np.pi * (start_day + t - biology.peak_day) / 365.25
        )
        transmission = beta * seasonal * np.exp(np.clip(biology.beta_trend * t, -1, 1))
        new = transmission * max(s, 0) * max(i, 0)
        progression = sigma * e if exposed_model else new
        return [
            -new + omega * recovered,
            new - progression if exposed_model else 0,
            progression - gamma * i,
            gamma * i - omega * recovered,
            new,
        ]

    solution = solve_ivp(
        derivative,
        (0, 7 * weeks),
        initial,
        t_eval=np.arange(weeks + 1) * 7,
        rtol=1e-7,
        atol=1e-10,
        max_step=1.0,
    )
    if not solution.success or not np.isfinite(solution.y).all():
        raise RuntimeError("Całkowanie modelu nie powiodło się.")
    if (
        solution.y[:4].min() < -1e-7
        or np.max(np.abs(solution.y[:4].sum(axis=0) - 1)) > 1e-6
    ):
        raise RuntimeError("Rozwiązanie narusza ograniczenia populacji.")
    incidence = np.maximum(0, np.diff(solution.y[4])) * 100000 * biology.reporting
    return incidence, solution.y


class CompartmentalModel(ForecastModel):
    """Kalibruje beta i I0; rho, S0 i okresy pozostają jawnymi założeniami.

    Nie interpretuje dopasowanego beta jako zidentyfikowanego parametru biologicznego.
    Niepowodzenia regionalne zwracają NaN i trafiają do diagnostics.
    """

    def __init__(self, kind="seirs", window=16, max_nfev=35, overrides=None):
        self.kind, self.window, self.max_nfev = kind, window, max_nfev
        self.overrides = overrides or {}
        self.diagnostics = []
        self.cache = {}

    def configuration(self):
        return {
            "model": self.kind,
            "window": self.window,
            "max_nfev": self.max_nfev,
            "overrides": self.overrides,
            "estimated": ["beta", "initial_infected"],
            "fixed_assumptions": {d: asdict(biology_for(d)) for d in CONFIG_FILES},
        }

    def fit(self, samples, history=None):
        if history is None:
            raise ValueError("Model mechanistyczny wymaga historii zapadalności.")
        self.history = history.copy()
        self.cache, self.diagnostics = {}, []
        return self

    def _forecast(self, disease, region, origin):
        observations = self.history[
            (self.history.disease == disease)
            & (self.history.region == region)
            & (self.history.date <= origin)
        ]
        series = (
            observations.set_index("date")
            .incidence.sort_index()
            .asfreq("W-MON")
            .tail(self.window)
        )
        if series.empty or series.index[-1] != origin or series.notna().sum() < 8:
            raise ValueError(
                "Mniej niż 8 obserwacji do kalibracji lub brak aktualnego tygodnia."
            )
        biology = replace(biology_for(disease), **self.overrides)
        if self.kind in ("sir", "seir", "sirs"):
            biology = replace(biology, amplitude=0.0)
        observed = series.to_numpy(float)
        mask = np.isfinite(observed)
        start_day = series.index[0].day_of_year - 1
        i0 = np.clip(
            np.nanmean(observed[:4])
            / (100000 * biology.reporting)
            * biology.infectious_days
            / 7,
            1e-8,
            0.02,
        )
        beta0 = 1 / (biology.infectious_days * biology.susceptible)

        def residual(parameters):
            try:
                fitted, _ = simulate(
                    self.kind, biology, *np.exp(parameters), start_day, len(series)
                )
                return (np.log1p(fitted) - np.log1p(observed))[mask]
            except (RuntimeError, ValueError):
                return np.full(mask.sum(), 1e6)

        result = least_squares(
            residual,
            np.log([beta0, i0]),
            bounds=(np.log([0.01, 1e-10]), np.log([2.0, 0.05])),
            max_nfev=self.max_nfev,
            ftol=1e-5,
            xtol=1e-5,
            gtol=1e-5,
        )
        if not result.success or np.max(np.abs(result.fun)) >= 1e5:
            raise RuntimeError(f"Nieudana kalibracja: {result.message}")
        beta, initial_infected = np.exp(result.x)
        values, states = simulate(
            self.kind, biology, beta, initial_infected, start_day, len(series) + 8
        )
        singular = np.linalg.svd(result.jac, compute_uv=False)
        condition = (
            float(singular[0] / singular[-1]) if singular[-1] > 1e-12 else float("inf")
        )
        self.diagnostics.append(
            {
                "disease": disease,
                "region": region,
                "origin": str(origin),
                "status": "ok",
                "beta": beta,
                "initial_infected": initial_infected,
                "jacobian_condition": condition,
                "weak_identification": condition > 1e4,
                "cost": float(result.cost),
                "observations": int(mask.sum()),
                "at_parameter_bound": bool(np.any(result.active_mask)),
            }
        )
        self.last_states = states
        return values[-8:]

    def predict(self, samples):
        prediction = np.full(len(samples), np.nan)
        for (disease, region, origin), positions in samples.groupby(
            ["disease", "region", "origin"]
        ).indices.items():
            key = (disease, region, origin)
            if key not in self.cache:
                try:
                    self.cache[key] = self._forecast(*key)
                except (ValueError, RuntimeError, FloatingPointError) as error:
                    self.cache[key] = np.full(8, np.nan)
                    self.diagnostics.append(
                        {
                            "disease": disease,
                            "region": region,
                            "origin": str(origin),
                            "status": "failed",
                            "reason": str(error),
                        }
                    )
            horizons = samples.iloc[positions].horizon.to_numpy(int)
            prediction[positions] = self.cache[key][horizons - 1]
        return prediction
