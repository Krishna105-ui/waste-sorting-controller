"""Sustainability and operational impact of the objects counted: low-high ESTIMATES from assumed item masses and the
published EPA WARM v15 factors (configs/impact.yaml). The camera counts objects and never weighs them.

    recovered mass   = sum over target-stream classes of count x assumed mass        (= avoided disposal)
    CO2e saved       = sum of recovered mass x (landfill - recycling factor)          WARM, per short ton
    energy saved     = sum of recovered mass x (landfill - recycling energy factor)   WARM, per short ton

low = lowest mass x smallest saving of the class's WARM materials; high = highest mass x largest saving.
"""
from __future__ import annotations

from functools import lru_cache

import yaml

from ..core import REPO

SHORT_TON_KG = 907.18474
MJ_PER_MMBTU = 1055.05585


@lru_cache(maxsize=1)
def assumptions():
    return yaml.safe_load((REPO / "configs" / "impact.yaml").read_text(encoding="utf-8"))


def per_kg(material):
    """(kg CO2e, MJ) saved per kg recycled instead of landfilled."""
    m = assumptions()["materials"][material]
    return ((m["landfill_co2e"] - m["recycle_co2e"]) * 1000.0 / SHORT_TON_KG,
            (m["landfill_mmbtu"] - m["recycle_mmbtu"]) * MJ_PER_MMBTU / SHORT_TON_KG)


def class_ranges(name):
    """Assumed mass (kg) and savings per kg, each as [low, high], for one class."""
    c = assumptions()["classes"][name]
    co2, mj = zip(*(per_kg(m) for m in c["materials"]))
    return {"mass_kg": [c["mass_g"][0] / 1000.0, c["mass_g"][1] / 1000.0], "co2e_per_kg": [min(co2), max(co2)],
            "mj_per_kg": [min(mj), max(mj)], "note": c["note"]}


def estimate(counts, class_names, target_ids, stream_seconds=None):
    """Ranges for the objects counted so far (counts[i] objects of class_names[i]); `per_hour` scales them to one
    hour of belt at the rate of this run when the stream time is known."""
    target = {int(i) for i in target_ids}
    total = {"recovered_kg": [0.0, 0.0], "co2e_kg": [0.0, 0.0], "energy_mj": [0.0, 0.0]}
    rows = []
    for i, name in enumerate(class_names):
        r = class_ranges(name)
        n = int(counts[i]) if counts is not None else 0
        recovered = i in target
        row = {"class": name, "counted": n, "recovered": recovered, **r}
        if recovered:
            kg = [n * r["mass_kg"][0], n * r["mass_kg"][1]]
            row.update(recovered_kg=kg, co2e_kg=[kg[0] * r["co2e_per_kg"][0], kg[1] * r["co2e_per_kg"][1]],
                       energy_mj=[kg[0] * r["mj_per_kg"][0], kg[1] * r["mj_per_kg"][1]])
            for key in total:
                total[key] = [total[key][0] + row[key][0], total[key][1] + row[key][1]]
        rows.append(row)
    hours = stream_seconds / 3600.0 if stream_seconds else None
    cfg = assumptions()
    return {**total, "objects_recovered": int(sum(r["counted"] for r in rows if r["recovered"])),
            "per_hour": {k: [v[0] / hours, v[1] / hours] for k, v in total.items()} if hours else None,
            "classes": rows, "source": " ".join(cfg["source"].split()), "limits": " ".join(cfg["limits"].split()),
            "note": "Estimate from objects counted x assumed item mass; the camera does not measure mass."}


CSV_FIELDS = ["est_recovered_kg_low", "est_recovered_kg_high", "est_co2e_saved_kg_low", "est_co2e_saved_kg_high",
              "est_energy_saved_mj_low", "est_energy_saved_mj_high"]


def csv_columns(row):
    """The estimate's columns for one class row of estimate(); empty for contaminants (not recovered)."""
    if not row["recovered"]:
        return dict.fromkeys(CSV_FIELDS, "")
    vals = row["recovered_kg"] + row["co2e_kg"] + row["energy_mj"]
    return {k: round(v, 4) for k, v in zip(CSV_FIELDS, vals)}
