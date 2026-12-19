"""Mars relative humidity prediction | Dhruv Pandya, Marwadi University.

Run python mars_ml.py for 300 sols or python mars_ml.py --sols 6 for a quick check.
"""
import argparse
import concurrent.futures
import re
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

TARGET = "LOCAL_RELATIVE_HUMIDITY"
WEATHER = ["AMBIENT_TEMP", "BRIGHTNESS_TEMP", "PRESSURE"]
FEATURES = WEATHER + ["TIME_SIN", "TIME_COS"]
BASE = "https://atmos.nmsu.edu/PDS/data/PDS4/msl_rems_bundle/data_calibrated/"

NUM_SOLS = 300


def get(url):
    for i in range(3):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "REMS academic research downloader"}
            )
            with urllib.request.urlopen(request, timeout=60) as r:
                return r.read()
        except Exception:
            if i == 2:
                raise
            time.sleep(2)

def links(url):
    return re.findall(
        r"""href=["']([^"']+)["']""",
        get(url).decode("utf-8", "replace"),
        re.I
    )


def download(sol, groups, out):
    group = next(
        (
            g for g in groups
            if int(g.split("_")[1]) <= sol
            <= int(g.split("_")[2].strip("/"))
        ),
        None
    )

    if not group:
        raise RuntimeError("No archive group")

    url = BASE + group + f"SOL{sol:05d}/"
    names = links(url)

    tabs = [
        n for n in names
        if re.fullmatch(r"RME_[^/]*RMD[^/]*\.TAB", n, re.I)
    ]

    if not tabs:
        raise RuntimeError("No RMD data")


    for tab in tabs:
        stem = tab[:-4]

        labels = [n for n in names if n.lower() == stem.lower() + ".xml"]

        if not labels:
            raise RuntimeError("Missing metadata")

        for name in [tab] + labels:
            path = out / name
            source = urllib.parse.urljoin(url, name)

            if not path.exists():
                data = get(source)
                tmp = path.with_suffix(path.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(path)


def read_sol(folder, sol):
    # Each XML label gives the column order of its companion table.
    frames = []
    for tab in sorted(folder.glob("*")):
        if tab.suffix.lower() != ".tab":
            continue
        label = next(p for p in folder.iterdir() if p.name.lower() == tab.stem.lower() + ".xml")
        root = ET.parse(label).getroot()
        names = [f.findtext("{*}name") for f in root.findall(".//{*}Field_Character")]
        frames.append(pd.read_csv(tab, names=names, header=None, skipinitialspace=True,
                                  usecols=WEATHER + [TARGET, "LMST", "HS_CONFIDENCE_LEVEL"]))
    data = pd.concat(frames, ignore_index=True)
    for column in WEATHER + [TARGET]:
        data[column] = pd.to_numeric(data[column], errors="coerce").replace(-999, np.nan)

    clock = data.LMST.astype(str).str.extract(r"M(\d{2}):(\d{2}):(\d{2})").astype(float)
    valid = (
        data[TARGET].between(0, 100)
        & data.AMBIENT_TEMP.between(100, 350)
        & data.BRIGHTNESS_TEMP.between(100, 350)
        & data.PRESSURE.between(100, 1500)
        & data.HS_CONFIDENCE_LEVEL.astype(str).str.strip().str.upper().isin(["0X0", "0X1"])
        & clock[0].between(0, 23) & clock[1].between(0, 59) & clock[2].between(0, 59)
    )
    data["MINUTE"] = clock[0] * 60 + clock[1]
    minutes = data[valid].groupby("MINUTE")[WEATHER + [TARGET]].mean().reset_index()
    if minutes.empty:
        raise ValueError("No usable measurements")
    minutes["SOL"] = sol
    angle = 2 * np.pi * (minutes.MINUTE + 0.5) / 1440
    minutes["TIME_SIN"] = np.sin(angle)
    minutes["TIME_COS"] = np.cos(angle)
    return minutes


def collect(count, cache, output):
    # Try nearby days only when a sampled day is unavailable or fails quality checks.
    targets = np.linspace(100, 2800, count).round().astype(int)
    groups = []
    records = []
    used = set()

    def load(sol):
        folder = cache / str(sol)
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / "minutes.csv"
        if saved.exists():
            return pd.read_csv(saved)
        download(sol, groups, folder)
        table = read_sol(folder, sol)
        temporary = saved.with_suffix(".tmp")
        table.to_csv(temporary, index=False)
        temporary.replace(saved)
        return table

    tables = []
    for offset in [0, 1, -1, 2, -2, 3, -3, 4, -4]:
        candidates = [int(s + offset) for s in targets
                      if 100 <= s + offset <= 2800 and s + offset not in used]
        if not groups and any(not (cache / str(s) / "minutes.csv").exists() for s in candidates):
            groups = [g for g in links(BASE) if re.fullmatch(r"SOL_\d+_\d+/", g)]
            if not groups:
                raise RuntimeError("Archive directory unavailable")
        missing = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {int(s): pool.submit(load, int(s + offset)) for s in targets
                    if s + offset in candidates}
            for target in targets:
                sol = int(target + offset)
                if target not in jobs:
                    missing.append(target)
                    continue
                try:
                    table = jobs[target].result()
                except Exception as error:
                    print(f"Sol {sol}: {error}", flush=True)
                    records.append((target, sol, 0, str(error)))
                    missing.append(target)
                    continue
                used.add(sol)
                tables.append(table)
                records.append((target, sol, len(table), "OK"))
                print(f"{len(used)}/{count} | Sol {sol}: {len(table)} minutes", flush=True)
        pd.DataFrame(records, columns=["requested", "sol", "minutes", "status"]).to_csv(
            output / "downloads.csv", index=False)
        if not missing:
            return pd.concat(tables, ignore_index=True).sort_values(["SOL", "MINUTE"])
        targets = missing
        if not used:
            break
    raise RuntimeError(f"Only {len(used)} of {count} sols loaded. Check downloads.csv and retry.")


def train(data, output):
    sols = np.sort(data.SOL.unique())
    first, second = round(len(sols) * .70), round(len(sols) * .85)
    # Keep all readings from the same Martian day together.
    parts = {"Train": sols[:first], "Validation": sols[first:second], "Test": sols[second:]}
    sets = {name: data[data.SOL.isin(days)] for name, days in parts.items()}
    pd.DataFrame([(s, name) for name, days in parts.items() for s in days],
                 columns=["SOL", "split"]).to_csv(output / "splits.csv", index=False)
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=15,
                                              min_samples_leaf=10, random_state=42, n_jobs=2)
    }
    scores = []
    importance = pd.DataFrame(index=FEATURES)
    predictions = sets["Test"][["SOL", "MINUTE", TARGET]].copy()
    for name, model in models.items():
        print("Training", name, flush=True)
        model.fit(sets["Train"][FEATURES], sets["Train"][TARGET])
        joblib.dump(model, output / (name.lower().replace(" ", "_") + ".joblib"), compress=3)
        if hasattr(model, "feature_importances_"):
            importance[name] = model.feature_importances_
        for split, frame in sets.items():
            actual = frame[TARGET]
            predicted = model.predict(frame[FEATURES])
            if split == "Test":
                predictions[name] = predicted
            scores.append([name, split, len(frame), mean_absolute_error(actual, predicted),
                           np.sqrt(mean_squared_error(actual, predicted)), r2_score(actual, predicted)])
    metrics = pd.DataFrame(scores, columns=["Model", "Split", "Rows", "MAE", "RMSE", "R2"])
    print(metrics.round(4).to_string(index=False))
    metrics.to_csv(output / "metrics.csv", index=False)
    importance.to_csv(output / "importance.csv", index_label="Feature")
    predictions.to_csv(output / "test_predictions.csv", index=False)

    def save_plot(filename, ylabel):
        plt.ylabel(ylabel)
        plt.tight_layout()
        plt.savefig(output / filename, dpi=160)
        plt.close()

    data[TARGET].plot.hist(bins=40, title="Relative humidity across sampled sols")
    plt.xlabel("Relative humidity (%)")
    save_plot("humidity.png", "Observed minutes")
    metrics.pivot(index="Model", columns="Split", values="R2")[list(parts)].plot.bar(
        rot=0, title="Performance on separate Martian days")
    plt.axhline(0, color="black", lw=.7)
    save_plot("comparison.png", "R squared")
    importance.plot.barh(title="Tree feature importance")
    plt.xlabel("Share of impurity reduction")
    save_plot("importance.png", "Input")
    predictions.iloc[:150].set_index(["SOL", "MINUTE"]).plot(
        figsize=(10, 5), title="First 150 observed test minutes")
    plt.xlabel("Sol and local minute")
    save_plot("predictions.png", "Relative humidity (%)")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sols", type=int, default=NUM_SOLS)
    args = parser.parse_args()
    if not 6 <= args.sols <= 300:
        parser.error("Choose between 6 and 300 sols.")
    output = Path("results") / f"{args.sols}_sols"
    output.mkdir(parents=True, exist_ok=True)
    data = collect(args.sols, Path("cache"), output)
    if data.SOL.nunique() != args.sols or data.duplicated(["SOL", "MINUTE"]).any():
        raise ValueError("Unexpected sol count or repeated minute.")
    data.to_csv(output / "observations.csv", index=False)
    train(data, output)
    print("Results saved in", output.resolve())


if __name__ == "__main__":
    main()
