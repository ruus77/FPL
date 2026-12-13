"""Wykresy do pracy inżynierskiej (LaTeX). Tylko wczytuje gotowe wyniki - niczego nie trenuje.

Źródła: MLflow (krzywe uczenia), results/preds_test.parquet, trained_models/xgboost_*.joblib.
Wyjście: results/figures/*.pdf, *.png (300 dpi), waznosc_xgb*.csv.

Uruchomienie z korzenia repozytorium:
    PYTHONPATH=src python -m fpl_project.scripts.make_thesis_figures
"""

import sys
import urllib.request

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mlflow.tracking import MlflowClient

from fpl_project.scripts import config

SEED = 77
np.random.seed(SEED)

OUT_DIR = config.RESULTS_DIR / "figures"
WIDTH_IN = 15 / 2.54  # 15 cm

# Spójne kolory (paleta Okabe-Ito) + style linii/markery czytelne w druku czarno-białym
STYLE = {
    "NNLS": dict(color="#0072B2", marker="o", ls="-"),
    "średnia prognoz": dict(color="#D55E00", marker="s", ls="--"),
    "XGBoost": dict(color="#009E73", marker="^", ls=":"),
}
TRAIN_STYLE = dict(color="#0072B2", ls="-", label="zbiór treningowy")
VAL_STYLE = dict(color="#D55E00", ls="--", label="zbiór walidacyjny (wczesne zatrzymanie)")

VARIANT_LABEL = {"mse": "MSE", "fplloss": "MSE z wagami"}
MODEL_LABEL = {"mlp": "perceptron wielowarstwowy", "conv1d": "sieć konwolucyjna"}

# Nazwy zmiennych (po preprocesorze) -> polskie nazwy do wykresu
POLSKIE_NAZWY = {  # DO SPRAWDZENIA
    "col__position_GK": "pozycja: bramkarz",
    "num__clean_sheets_ema_3": "czyste konto, średnia ruchoma z 3 kolejek",
    "num__creativity_std_3": "kreatywność, odch. std. z 3 kolejek",
    "num__goals_conceded_ema_3": "stracone gole, średnia ruchoma z 3 kolejek",
    "num__goals_conceded_lagged_1": "stracone gole w poprzedniej kolejce",
    "num__ict_index_ema_3": "indeks ICT, średnia ruchoma z 3 kolejek",
    "num__ict_index_std_3": "indeks ICT, odch. std. z 3 kolejek",
    "num__minutes_ema_3": "minuty, średnia ruchoma z 3 kolejek",
    "num__prob_win": "prawdopodobieństwo wygranej drużyny",
    "num__selected_ema_3": "popularność zawodnika, średnia ruchoma z 3 kolejek",
    "num__threat_ema_3": "zagrożenie, średnia ruchoma z 3 kolejek",
    "num__total_points_ema_3": "punkty, średnia ruchoma z 3 kolejek",
    "num__transfers_in_ema_3": "transfery do, średnia ruchoma z 3 kolejek",
    "num__transfers_out_ema_3": "transfery z, średnia ruchoma z 3 kolejek",
    "num__value_ema_3": "cena, średnia ruchoma z 3 kolejek",
    "num__value_lagged_3": "cena sprzed 3 kolejek",
    "num__xg_conceded_per_90_lagged_1": "oczekiwane stracone gole na 90 min (poprzednia kolejka)",
    "num__xg_involvements_per_90_lagged_1": "oczekiwany udział w golach na 90 min (poprzednia kolejka)",
    "num__xp_ema_3": "oczekiwane punkty, średnia ruchoma z 3 kolejek",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.fontsize": 9, "font.family": "DejaVu Sans", "axes.grid": True,
        "grid.alpha": 0.3, "pdf.fonttype": 42, "axes.axisbelow": True,
    })


def _fmt_pl(x: float, _pos=None) -> str:
    return f"{x:g}".replace(".", ",")


def pl_axis(ax, axis: str = "both") -> None:
    f = FuncFormatter(_fmt_pl)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(f)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(f)


def pl(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def save(fig, name: str) -> list:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        p = OUT_DIR / f"{name}.{ext}"
        fig.savefig(p, bbox_inches="tight", **kw)
        paths.append(p)
    plt.close(fig)
    return paths


# ------------------------------------------------------------------ wykres 1
def _tracking_uri() -> str:
    uri = "http://localhost:5000"  # jak w mlflow_tracker.MlflowTracker.set_tracking
    try:
        urllib.request.urlopen(uri, timeout=1.5)
    except Exception:
        uri = f"sqlite:///{(config.ROOT_DIR / 'mlflow.db').as_posix()}"
    return uri


def _find_runs(client: MlflowClient) -> dict:
    """Najnowszy run dla każdej pary (model, wariant); nazwa runu: {model}_{wariant}_{level}."""
    wanted = {f"{m}_{v}" for m in ("mlp", "conv1d") for v in ("mse", "fplloss")}
    found: dict = {}
    for exp in client.search_experiments():
        for r in client.search_runs([exp.experiment_id], max_results=1000):
            parts = (r.info.run_name or "").split("_")
            if len(parts) < 3:
                continue
            key = f"{parts[0]}_{parts[1]}"
            if key in wanted and (key not in found or r.info.start_time > found[key].info.start_time):
                found[key] = r
    return found


def fig_krzywe_uczenia() -> list:
    mlflow.set_tracking_uri(_tracking_uri())
    client = MlflowClient()
    runs = _find_runs(client)
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 5.6))
    print("\n[Wykres 1] Krzywe uczenia")
    for i, model in enumerate(("mlp", "conv1d")):
        for j, variant in enumerate(("mse", "fplloss")):
            ax = axes[i, j]
            run = runs[f"{model}_{variant}"]
            hist = {k: sorted(client.get_metric_history(run.info.run_id, k), key=lambda m: m.step)
                    for k in ("train_loss", "es_val_loss")}
            ep_tr = np.array([m.step + 1 for m in hist["train_loss"]])  # epoki od 1
            tr = np.array([m.value for m in hist["train_loss"]])
            ep_va = np.array([m.step + 1 for m in hist["es_val_loss"]])
            va = np.array([m.value for m in hist["es_val_loss"]])
            ax.plot(ep_tr, tr, **TRAIN_STYLE)
            ax.plot(ep_va, va, **VAL_STYLE)
            best = int(ep_va[np.argmin(va)])
            ax.axvline(best, color="gray", ls="-.", lw=1)
            # współczynnik uczenia: zaznacz zmniejszenia, jeśli zalogowany
            lr_hist = client.get_metric_history(run.info.run_id, "lr") if "lr" in run.data.metrics else []
            for prev, cur in zip(lr_hist, lr_hist[1:]):
                if cur.value < prev.value:
                    ax.axvline(cur.step + 1, color="purple", ls=":", lw=0.8)
            if i == 0:
                ax.set_title(VARIANT_LABEL[variant], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{MODEL_LABEL[model]}\nstrata")
            else:
                ax.set_ylabel("strata")
            if i == 1:
                ax.set_xlabel("Epoka")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            pl_axis(ax)
            still_falling = bool(best < ep_tr.max() and tr[ep_tr == ep_tr.max()][0] < tr[ep_tr == best][0])
            print(f"  {MODEL_LABEL[model]} / {VARIANT_LABEL[variant]}: epok={len(ep_va)}, "
                  f"min straty walidacyjnej w epoce {best}, "
                  f"strata treningowa po niej dalej spada: {'tak' if still_falling else 'nie'}"
                  f"{'' if lr_hist else ' (brak zalogowanego współczynnika uczenia)'}")
    h, l = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="gray", ls="-.", lw=1))
    l.append("minimum straty walidacyjnej")
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, "krzywe_uczenia")


# ------------------------------------------------------------------ wykres 2
def _load_test() -> pd.DataFrame:
    return pd.read_parquet(config.PREDS_TEST_PATH)


def fig_mse_kolejki(df: pd.DataFrame) -> list:
    cols = {"NNLS": "meta_nnls_mse", "średnia prognoz": "mean_ensemble_mse", "XGBoost": "best_single_mse"}
    gws = sorted(int(g) for g in df["gw"].unique())
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.4))
    print("\n[Wykres 2] MSE w kolejkach")
    mse = {}
    for name, col in cols.items():
        mse[name] = [float(((df.loc[df.gw == g, "y"] - df.loc[df.gw == g, col]) ** 2).mean()) for g in gws]
        ax.plot(gws, mse[name], label=name, lw=1.5, ms=5, **STYLE[name])
    ax.set_xticks(gws)
    ax.set_xlabel("Kolejka")
    ax.set_ylabel("Błąd średniokwadratowy")
    pl_axis(ax, "y")
    ax.legend(frameon=False)
    print(f"  kolejka 1: NNLS={mse['NNLS'][0]:.2f} (oczekiwane ~7,14), "
          f"XGBoost={mse['XGBoost'][0]:.2f} (oczekiwane ~7,92), średnia prognoz={mse['średnia prognoz'][0]:.2f}")
    fig.tight_layout()
    return save(fig, "mse_kolejki")


# ------------------------------------------------------------------ wykres 3
def fig_kalibracja(df: pd.DataFrame) -> list:
    edges = [-np.inf, 0, 1, 2, 3, 4, 6, np.inf]
    labels = ["(-∞; 0]", "(0; 1]", "(1; 2]", "(2; 3]", "(3; 4]", "(4; 6]", "(6; ∞)"]
    pred, y = df["meta_nnls_mse"], df["y"]
    b = pd.cut(pred, edges, right=True)
    g = pd.DataFrame({"p": pred, "y": y, "b": b}).groupby("b", observed=True)
    mp, my, n, se = g["p"].mean(), g["y"].mean(), g["y"].size(), g["y"].sem()
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.2))
    lim = max(mp.max(), my.max()) * 1.1
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="kalibracja idealna")
    ax.errorbar(mp, my, yerr=1.96 * se, fmt="o-", color=STYLE["NNLS"]["color"], capsize=3, ms=5,
                lw=1, label="metamodel (średnia w przedziale ±1,96·SE)")
    offsets = [(-4, 22), (22, -8), (6, -22), (6, -22), (6, -22), (6, -22), (6, -22)]
    for (x, yy, k, lab), off in zip(zip(mp, my, n, labels), offsets):
        ax.annotate(f"{lab}\nn = {k}", (x, yy), textcoords="offset points", xytext=off, fontsize=7)
    ax.set_title("Kalibracja metamodelu na zbiorze testowym\n"
                 "(regresja liniowa z nieujemnymi wagami, uczona na prognozach modeli bazowych)", fontsize=10)
    ax.set_xlabel("Średnia prognoza")
    ax.set_ylabel("Średnia liczba punktów")
    pl_axis(ax)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    print("\n[Wykres 3] Kalibracja (przedział: średnia prognoza, średnia obserwowana, n)")
    for lab, a, c, k in zip(labels, mp, my, n):
        print(f"  {lab}: {a:.2f}, {c:.2f}, n={k}")
    return save(fig, "kalibracja")


# ------------------------------------------------------------------ wykres 4
# Krótkie nazwy do wykresu pionowego (6,5 cm); objaśnienie skrótów w podpisie rysunku w pracy:
# "śr. ruchoma 3" = średnia ruchoma z 3 kolejek, "odch. std. 3" = odchylenie standardowe z 3 kolejek.
NAZWY_KROTKIE = {
    "num__xp_ema_3": "oczekiwane punkty, śr. ruchoma 3",
    "num__minutes_ema_3": "minuty, śr. ruchoma 3",
    "num__total_points_ema_3": "punkty, śr. ruchoma 3",
    "num__ict_index_std_3": "indeks ICT, odch. std. 3",
    "num__creativity_std_3": "kreatywność, odch. std. 3",
    "num__ict_index_ema_3": "indeks ICT, śr. ruchoma 3",
    "num__transfers_in_ema_3": "transfery do, śr. ruchoma 3",
    "num__threat_ema_3": "zagrożenie, śr. ruchoma 3",
    "num__selected_ema_3": "popularność, śr. ruchoma 3",
    "num__goals_conceded_lagged_1": "stracone gole, sprzed 1 kolejki",
}  # DO SPRAWDZENIA dla zmiennych spoza listy powyżej


def _waznosc_pionowy(tab: pd.DataFrame, suffix: str) -> list:
    """Słupki pionowe, 10 zmiennych, 15 x 6,5 cm (PNG 768 px), bez bbox_inches='tight'."""
    top = tab.head(10)
    missing = [n for n in top["zmienna"] if n not in NAZWY_KROTKIE]
    if missing:
        raise KeyError(f"Brak krótkich nazw w NAZWY_KROTKIE: {missing}")
    fig = plt.figure(figsize=(15 / 2.54, 768 / 300 + 1e-9), constrained_layout=True)
    ax = fig.add_subplot()
    x = np.arange(len(top))
    vals = top["waznosc"].to_numpy()
    ax.bar(x, vals, color="#0072B2", hatch="//", edgecolor="white", width=0.7, zorder=3)
    for xi, v in zip(x, vals):
        ax.annotate(pl(v, 3), (xi, v), textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([NAZWY_KROTKIE[n] for n in top["zmienna"]], rotation=40, ha="right",
                       rotation_mode="anchor", fontsize=7)
    ax.set_title("Ważność zmiennych w modelu XGBoost (10 najważniejszych)", fontsize=9)
    ax.set_ylabel("ważność zmiennej", fontsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(0, vals.max() * 1.15)
    pl_axis(ax, "y")
    ax.grid(axis="x", visible=False)
    paths = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        pth = OUT_DIR / f"{suffix}.{ext}"
        fig.savefig(pth, **kw)
        paths.append(pth)
    plt.close(fig)
    print(f"  suma ważności 10 pokazanych zmiennych: {vals.sum():.4f}; suma 5 największych: {vals[:5].sum():.4f}")
    return paths


def fig_waznosc(variant: str, suffix: str, feature_names: np.ndarray, pionowy: bool = False) -> list:
    model = joblib.load(config.TRAINED_MODELS_DIR / f"xgboost_{variant}.joblib")
    booster = model.get_booster()
    imp_type = "gain"
    # importance_type=None w sklearn API XGBoost oznacza domyślnie 'gain' dla gbtree; liczymy wprost
    gain = booster.get_score(importance_type=imp_type)
    imp = np.zeros(len(feature_names))
    for f, v in gain.items():
        imp[int(f[1:])] = v  # booster bez nazw: f0, f1, ...
    imp /= imp.sum()
    assert np.allclose(imp, model.feature_importances_ / model.feature_importances_.sum(), atol=1e-4)
    print(f"\n[Wykres 4] xgboost_{variant}: model.importance_type={model.importance_type!r}, "
          f"użyto '{imp_type}' (zgodne z feature_importances_), zmiennych: {len(imp)}, suma={imp.sum():.3f}")
    tab = pd.DataFrame({"zmienna": feature_names, "nazwa_polska": [POLSKIE_NAZWY.get(n, "") for n in feature_names],
                        "waznosc": imp}).sort_values("waznosc", ascending=False)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT_DIR / f"{suffix}.csv", index=False, encoding="utf-8")
    if pionowy:
        return _waznosc_pionowy(tab, suffix) + [OUT_DIR / f"{suffix}.csv"]
    top = tab.head(15)
    missing = [n for n in top["zmienna"] if n not in POLSKIE_NAZWY]
    if missing:
        raise KeyError(f"Brak polskich nazw w POLSKIE_NAZWY: {missing}")
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.8))
    ax.barh(top["nazwa_polska"][::-1], top["waznosc"][::-1], color="#0072B2", hatch="//", edgecolor="white")
    ax.set_xlabel("Ważność zmiennej (gain)")
    pl_axis(ax, "x")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    for _, r in top.iterrows():
        print(f"  {r['waznosc']:.3f}  {r['zmienna']}")
    return save(fig, suffix) + [OUT_DIR / f"{suffix}.csv"]


# ------------------------------------------------------------------ wykres 5
def fig_wagi() -> list:
    w = pd.read_csv(config.META_WEIGHTS_PATH)
    w = w[(w["meta_model"] == "meta_nnls") & (w["feature"] != "intercept")]
    models = ["glm", "xgboost", "mlp", "conv1d"]
    labels = ["uogólniony\nmodel liniowy", "XGBoost", "perceptron\nwielowarstwowy", "sieć\nkonwolucyjna"]
    variants = [("mse", "MSE", "#0072B2", ""), ("fplloss", "MSE z wagami", "#9CCBE8", "//")]
    x = np.arange(len(models))
    bw = 0.38
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.2))
    print("\n[Wykres 5] Wagi metamodelu")
    for k, (var, lab, color, hatch) in enumerate(variants):
        vals = [float(w[(w["variant"] == var) & (w["feature"] == m)]["weight"].iloc[0]) for m in models]
        bars = ax.bar(x + (k - 0.5) * bw, vals, bw, label=lab, color=color, edgecolor="black",
                      linewidth=0.6, hatch=hatch)
        for b, v in zip(bars, vals):
            ax.annotate(pl(v, 3), (b.get_x() + b.get_width() / 2, v), textcoords="offset points",
                        xytext=(0, 3), ha="center", fontsize=9)
        print(f"  {lab}: " + ", ".join(f"{m}={v:.3f}" for m, v in zip(models, vals)))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("waga w metamodelu")
    ax.set_ylim(0, 0.7)
    ax.grid(axis="x", visible=False)
    pl_axis(ax, "y")
    ax.set_title("Wagi metamodelu wyznaczone na zbiorze walidacyjnym\n"
                 "(regresja liniowa z nieujemnymi wagami, uczona na prognozach modeli bazowych)", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    fig.tight_layout()
    return save(fig, "wagi_metamodelu")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    setup_style()
    files = []
    df = _load_test()
    files += fig_krzywe_uczenia()
    files += fig_mse_kolejki(df)
    files += fig_kalibracja(df)
    names = joblib.load(config.TRAINED_MODELS_DIR / "preprocessing.joblib")["tabular_preprocessor"].get_feature_names_out()
    files += fig_waznosc("mse", "waznosc_xgb", names, pionowy=True)
    files += fig_waznosc("fplloss", "waznosc_xgb_wagi", names)
    files += fig_wagi()
    print("\nWygenerowane pliki:")
    for p in files:
        print(" ", p)


if __name__ == "__main__":
    main()
