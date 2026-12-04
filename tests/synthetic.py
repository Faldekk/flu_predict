"""Sztuczny panel do testów kontraktów, nie do oceny epidemiologicznej."""

import numpy as np
import pandas as pd
from epidemiologia.data import DISEASES, REGIONS


def synthetic_panel(weeks=104):
    dates = pd.date_range("2024-01-01", periods=weeks, freq="W-MON")
    rows = []
    for d, disease in enumerate(DISEASES):
        for r, region in enumerate(REGIONS):
            values = (
                (d + 1) * (r + 4) * (1.1 + np.sin(np.arange(weeks) * 2 * np.pi / 52))
            )
            for date, value in zip(dates, values):
                rows.append(
                    {
                        "disease": disease,
                        "region": region,
                        "date": date,
                        "incidence": value,
                    }
                )
    return pd.DataFrame(rows)
