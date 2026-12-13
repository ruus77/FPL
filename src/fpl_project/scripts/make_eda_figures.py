"""Wykresy i liczby do rozdziałów 4 i 5 pracy (EDA i inżynieria cech) na pełnych danych.

Dane wczytywane tak jak w notebookach eda.ipynb i features_engineering.ipynb (config.EDA, FeatureEngineer);
analizowane są tylko rozegrane mecze (is_played == True). Niczego nie trenuje.

Wyjście: results/figures/{rozklad_total_points,top10_korelacja,gospodarz_wyjazd,kruskal_ceny,haaland_ema,
mapy_korelacji}.{png,pdf} oraz results/eda_numbers.csv.

Uruchomienie z korzenia repozytorium:
    PYTHONPATH=src python -m fpl_project.scripts.make_eda_figures
"""

import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image
from scipy import stats

from fpl_project.scripts import config
from fpl_project.scripts.data_utils.features_processing import FeatureEngineer, sort_data
from fpl_project.scripts.make_thesis_figures import pl, pl_axis, setup_style

HEIGHT_IN = 768 / 300 + 1e-9  # 6,5 cm (6,502 cm), aby PNG miał dokładnie 768 px przy 300 dpi
OUT_DIR = config.RESULTS_DIR / "figures"
NUMBERS_PATH = config.RESULTS_DIR / "eda_numbers.csv"

# Paleta Okabe-Ito
BLUE, ORANGE, GREEN, SKY, VERMILION = "#0072B2", "#E69F00", "#009E73", "#56B4E9", "#D55E00"
LIGHT_BLUE = "#9CCBE8"

# ----------------------------------------------------------------- polskie nazwy
BASE_NAMES_GIVEN = {  # słownik z zadania
    "minutes": "minuty", "bps": "wskaźnik bonusowy BPS", "ict_index": "indeks ICT", "influence": "wpływ",
    "creativity": "kreatywność", "threat": "zagrożenie", "xg_conceded": "oczekiwane stracone gole",
    "xg_conceded_per_90": "oczekiwane stracone gole na 90 min", "starts": "występy w pierwszym składzie",
    "xg_involvements": "oczekiwany udział w golach", "xg_involvements_per_90": "oczekiwany udział w golach na 90 min",
    "total_points": "punkty", "bonus": "punkty bonusowe", "goals_scored": "gole", "xp": "oczekiwane punkty",
}
BASE_NAMES_EXTRA = {  # dopisane
    "assists": "asysty", "clean_sheets": "czyste konta", "goals_conceded": "stracone gole",
    "saves": "obronione strzały", "xg": "oczekiwane gole", "xa": "oczekiwane asysty",
    "xg_per_90": "oczekiwane gole na 90 min", "xa_per_90": "oczekiwane asysty na 90 min",
    "value": "cena", "selected": "popularność zawodnika", "transfers_in": "transfery do",
    "transfers_out": "transfery z", "transfers_balance": "bilans transferów", "transfers_trend": "trend transferów",
    "yellow_cards": "żółte kartki", "red_cards": "czerwone kartki", "own_goals": "gole samobójcze",
    "penalties_missed": "niewykorzystane rzuty karne", "penalties_saved": "obronione rzuty karne",
    "team_h_score": "gole gospodarzy", "team_a_score": "gole gości", "prob_win": "prawdopodobieństwo wygranej",
    "prob_draw": "prawdopodobieństwo remisu", "prob_lose": "prawdopodobieństwo porażki",
    "ahh": "handicap azjatycki", "prob_over_2.5": "prawdopodobieństwo powyżej 2,5 gola",
    "prob_under_2.5": "prawdopodobieństwo poniżej 2,5 gola", "was_home": "mecz u siebie",
    "gw": "kolejka", "round": "kolejka", "fixture": "numer meczu", "element": "identyfikator zawodnika",
}
BASE_NAMES = {**BASE_NAMES_GIVEN, **BASE_NAMES_EXTRA}
USED_EXTRA: set = set()  # nazwy użyte na wykresach, których nie było w słowniku z zadania


def pl_name(code: str) -> str:
    """Polska nazwa zmiennej z nazwy w kodzie (z przyrostkami średniej ruchomej, odch. std., opóźnienia)."""
    suffix = ""
    base = code
    m = re.match(r"^(.*)_(ema|std)_(\d+)$", code)
    m2 = re.match(r"^(.*)_lagged_(\d+)$", code)
    if m:
        base = m.group(1)
        suffix = (f", średnia ruchoma z {m.group(3)} kolejek" if m.group(2) == "ema"
                  else f", odch. std. z {m.group(3)} kolejek")
    elif m2:
        base = m2.group(1)
        suffix = f", sprzed {m2.group(2)} kolejek" if m2.group(2) != "1" else ", sprzed 1 kolejki"
    if base not in BASE_NAMES:
        raise KeyError(f"brak polskiej nazwy dla zmiennej: {code}")
    if base not in BASE_NAMES_GIVEN:
        USED_EXTRA.add(f"{base} -> {BASE_NAMES[base]}")
    return BASE_NAMES[base] + suffix


def short_name(code: str) -> str:
    """Skrócona, łamana w dwóch liniach nazwa do osi map korelacji."""
    full = pl_name(code)
    full = re.sub(r", średnia ruchoma z (\d+) kolejek", r",\nśr. ruchoma \1", full)
    full = re.sub(r", odch. std. z (\d+) kolejek", r",\nodch. std. \1", full)
    full = re.sub(r", sprzed (\d+) kolej(?:ki|ek)", r",\nsprzed \1", full)
    full = full.replace("wskaźnik bonusowy BPS", "wskaźnik\nBPS")
    full = full.replace("występy w pierwszym składzie", "pierwszy\nskład")
    full = full.replace("oczekiwane stracone gole", "oczek. strac.\ngole")
    full = full.replace("oczekiwany udział w golach", "oczek. udział\nw golach")
    if "\n" not in full and len(full) > 13:
        parts = full.split(" ")
        k = len(parts) // 2
        full = " ".join(parts[:k]) + "\n" + " ".join(parts[k:])
    return full


# ----------------------------------------------------------------- dane
ID_COLS = {"element", "code", "season", "gw", "round", "fixture"}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Zwraca (dane surowe jak w eda.ipynb, dane po inżynierii cech jak w features_engineering.ipynb);
    tylko rozegrane mecze, total_points nieobcięte."""
    if not config.EDA.exists():
        from fpl_project.data_processing.data_import import fetch_and_save_eda_data
        fetch_and_save_eda_data()
    raw = pd.read_parquet(config.EDA)
    raw = raw[raw["is_played"].astype(bool)].reset_index(drop=True)
    raw.columns = raw.columns.str.lower()
    num = raw.select_dtypes(include=np.number).columns
    raw[num] = raw[num].fillna(raw[num].median())
    raw["transfers_trend"] = (raw.transfers_balance / raw.selected).replace([np.inf, -np.inf], np.nan).fillna(0)
    raw = raw.loc[raw.position != "AM", :]
    raw = sort_data(raw).reset_index(drop=True)

    # features_engineering.ipynb
    fe_in = raw.copy()
    num_fe = fe_in.select_dtypes(include=np.number).columns
    fe_in[num_fe] = fe_in[num_fe].astype(np.float64)
    lag = FeatureEngineer(df=fe_in).features_integration(lag_size=[1, 3, 5], window_size=[3, 5], std_size=[3, 5])
    return raw, lag


def drop_correlated(lag: pd.DataFrame, threshold: float = 0.9) -> tuple[pd.DataFrame, list[str]]:
    corr = lag.drop(columns=["total_points"], errors="ignore").select_dtypes(include=np.number).corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if (upper[c] > threshold).any()]
    return lag.drop(columns=to_drop), to_drop


def spearman_with_target(df: pd.DataFrame, target: pd.Series, exclude=()) -> pd.Series:
    cand = df.select_dtypes(include=[np.number, bool]).drop(columns=list(exclude) + ["total_points"], errors="ignore")
    cand = cand.astype(float)
    return cand.rank().corrwith(target.rank())


# ----------------------------------------------------------------- rysowanie
def new_fig(width_cm: float, **kw):
    return plt.figure(figsize=(width_cm / 2.54, HEIGHT_IN), constrained_layout=True, **kw)


def save_fig(fig, name: str) -> list:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    png_path = OUT_DIR / f"{name}.png"
    pdf_path = OUT_DIR / f"{name}.pdf"
    fig.savefig(png_path, dpi=300)  # bez bbox_inches="tight": stała wysokość 768 px
    Image.open(png_path).convert("RGB").save(png_path)  # 8-bitowy RGB bez alfa (Overleaf / libpng)
    fig.savefig(pdf_path)
    out.extend([png_path, pdf_path])
    plt.close(fig)
    return out


def thousands(x, _pos=None) -> str:
    return f"{int(round(x)):,}".replace(",", "\u00a0")


def _fmt_minus(x, _pos=None) -> str:
    return f"{x:g}".replace(".", ",").replace("-", "−")


def style_eda() -> None:
    setup_style()
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.titlesize": 9, "legend.fontsize": 7.5, "axes.titlepad": 4,
    })


def fig_rozklad(pts: pd.Series) -> list:
    fig = new_fig(11)
    ax = fig.add_subplot()
    vals = pts.to_numpy()
    top = int(vals.max())
    ax.hist(vals, bins=np.arange(0, top + 2, 1), color=LIGHT_BLUE, edgecolor="black", linewidth=0.4, zorder=3)
    ax.axvline(vals.mean(), color=VERMILION, ls="--", lw=1.2, zorder=4, label=f"średnia: {pl(vals.mean())}")
    ax.axvline(np.median(vals), color="black", ls=":", lw=1.4, zorder=4, label=f"mediana: {pl(np.median(vals), 0)}")
    ax.set_xlim(0, top + 1)
    ax.set_title("Rozkład liczby punktów w kolejce", fontsize=9)
    ax.set_xlabel("liczba punktów")
    ax.set_ylabel("liczba obserwacji")
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(frameon=False, loc="upper right")
    return save_fig(fig, "rozklad_total_points")


def fig_top10(rho: pd.Series) -> tuple[list, pd.Series]:
    s = rho.reindex(rho.abs().nlargest(10).index).sort_values(ascending=False)
    names = [pl_name(c) for c in s.index]
    fig = new_fig(13)
    ax = fig.add_subplot()
    y = np.arange(len(s))
    colors = [BLUE if v >= 0 else VERMILION for v in s.values]
    ax.barh(y, s.values, color=colors, edgecolor="black", linewidth=0.5, zorder=3)
    for b, v in zip(ax.patches, s.values):
        if v < 0:
            b.set_hatch("//")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.5)
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    lo, hi = min(0, s.min()) - 0.05, max(s.max(), 0) + 0.14
    ax.set_xlim(lo, hi)
    for i, v in enumerate(s.values):
        ax.text(v + (0.015 if v >= 0 else -0.015), i, pl(v), va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
    fig.suptitle("10 zmiennych najsilniej skorelowanych z liczbą punktów", fontsize=9)
    ax.set_xlabel("współczynnik korelacji rangowej Spearmana")
    pl_axis(ax, "x")
    ax.grid(axis="y", visible=False)
    return save_fig(fig, "top10_korelacja"), s


def fig_gospodarz(raw: pd.DataFrame, pts: pd.Series) -> tuple[list, pd.Series]:
    m = pts.groupby(raw["was_home"].astype(bool)).mean()
    fig = new_fig(11)
    ax = fig.add_subplot()
    labs, vals = ["Wyjazd", "Gospodarz"], [m[False], m[True]]
    ax.barh(labs, vals, color=[LIGHT_BLUE, BLUE], edgecolor="black", linewidth=0.5, zorder=3, height=0.55)
    ax.patches[0].set_hatch("//")
    for i, v in enumerate(vals):
        ax.text(v + 0.02, i, pl(v), va="center", fontsize=8)
    ax.set_xlim(0, max(vals) * 1.25)
    fig.suptitle("Średnia liczba punktów u siebie i na wyjeździe", fontsize=9)
    ax.set_xlabel("średnia liczba punktów")
    pl_axis(ax, "x")
    ax.grid(axis="y", visible=False)
    return save_fig(fig, "gospodarz_wyjazd"), m


def fig_ceny(value: pd.Series, p_low: float, p_high: float) -> list:
    fig = new_fig(11)
    ax = fig.add_subplot()
    ax.hist(value, bins=15, color=LIGHT_BLUE, edgecolor="black", linewidth=0.4, zorder=3)
    ax.axvline(p_low, color=VERMILION, ls="--", lw=1.2, zorder=4, label=f"mediana: {pl(p_low, 1)} mln")
    ax.axvline(p_high, color="black", ls=":", lw=1.4, zorder=4, label=f"kwantyl 0,955: {pl(p_high, 1)} mln")
    ax.set_title("Rozkład cen zawodników i progi klas cenowych", fontsize=9)
    ax.set_xlabel("cena zawodnika [mln funtów]")
    ax.set_ylabel("liczba obserwacji")
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    pl_axis(ax, "x")
    ax.legend(frameon=False, loc="upper right")
    return save_fig(fig, "kruskal_ceny")


def fig_haaland(raw: pd.DataFrame) -> tuple[list, tuple]:
    h = raw[(raw["name"] == "Erling Haaland") & (raw["season"] == 2526)].sort_values("kickoff_time").reset_index(drop=True)
    pts = h["total_points"].clip(lower=0)
    e3, e5 = pts.ewm(span=3, adjust=False).mean(), pts.ewm(span=5, adjust=False).mean()
    gw = h["gw"].astype(int)
    fig = new_fig(14)
    ax = fig.add_subplot()
    ax.bar(gw, pts, color=LIGHT_BLUE, edgecolor="black", linewidth=0.4, label="punkty w kolejce", zorder=2)
    ax.plot(gw, e3, color=ORANGE, ls="-", marker="o", ms=3, lw=1.4, label="średnia ruchoma z 3 kolejek", zorder=3)
    ax.plot(gw, e5, color=BLUE, ls="--", marker="s", ms=3, lw=1.4, label="średnia ruchoma z 5 kolejek", zorder=4)
    ax.set_xticks(range(2, int(gw.max()) + 1, 2))
    ax.set_title("Punkty i średnie ruchome Erlinga Haalanda (sezon 2025/26)", fontsize=9)
    ax.set_xlabel("kolejka")
    ax.set_ylabel("liczba punktów")
    pl_axis(ax, "y")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")
    return save_fig(fig, "haaland_ema"), (len(h), int(gw.min()), int(gw.max()))


def _heat(ax, corr: pd.DataFrame, codes: list):
    labels = [short_name(c) for c in codes]
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    n = len(codes)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=40, ha="right", rotation_mode="anchor", fontsize=5.8)
    ax.set_yticklabels(labels, fontsize=5.8)
    ax.tick_params(length=0, pad=2)
    ax.grid(False)
    for i in range(n):
        for j in range(n):
            v = corr.values[i, j]
            ax.text(j, i, pl(v), ha="center", va="center", fontsize=6, color="white" if abs(v) > 0.6 else "black")
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def fig_mapy(raw: pd.DataFrame, lag: pd.DataFrame, pts_raw: pd.Series, pts_lag: pd.Series, n_vars: int = 8) -> tuple[list, dict]:
    rho_lag = spearman_with_target(lag, pts_lag, exclude=ID_COLS)
    rho_raw = spearman_with_target(raw, pts_raw, exclude=ID_COLS)
    panels = []
    chosen = {}
    for title, df, rho, pts in (("zmienne historyczne", lag, rho_lag, pts_lag),
                                ("surowe statystyki pomeczowe", raw, rho_raw, pts_raw)):
        codes = ["total_points"] + list(rho.abs().nlargest(n_vars - 1).index)
        sub = df[codes].astype(float).copy()
        sub["total_points"] = pts.values
        corr = sub.rank().corr()  # Spearman
        panels.append((title, corr, codes))
        chosen[title] = codes
    fig = new_fig(15)
    axes = fig.subplots(1, 2)
    im = None
    for ax, (title, corr, codes) in zip(axes, panels):
        im = _heat(ax, corr, codes)
        ax.set_title(title, fontsize=8.5)
    fig.suptitle("Macierze korelacji rangowej Spearmana", fontsize=9)
    cb = fig.colorbar(im, ax=axes, shrink=0.9, aspect=18, pad=0.02)
    cb.set_label("korelacja Spearmana", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(_fmt_minus))
    return save_fig(fig, "mapy_korelacji"), chosen


# ----------------------------------------------------------------- liczby do tekstu
def dunn(values: pd.Series, groups: pd.Series, order: list) -> dict:
    """Test Dunna z poprawką na pary wiązane i korektą Bonferroniego (3 porównania)."""
    n = len(values)
    ranks = values.rank()
    _, counts = np.unique(values, return_counts=True)
    tie = (counts**3 - counts).sum()
    sigma2 = (n * (n + 1) / 12) - tie / (12 * (n - 1))
    mr = ranks.groupby(groups, observed=True).mean()
    ng = groups.value_counts()
    res = {}
    pairs = [(order[0], order[1]), (order[0], order[2]), (order[1], order[2])]
    for a, b in pairs:
        z = (mr[a] - mr[b]) / np.sqrt(sigma2 * (1 / ng[a] + 1 / ng[b]))
        p_raw = 2 * stats.norm.sf(abs(z))
        res[(a, b)] = (z, min(1.0, 3 * p_raw))
    return res


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    style_eda()
    raw, lag_full = load_data()
    print(f"Wiersze (rozegrane): {len(raw)}; po inżynierii cech: {len(lag_full)}")
    num: list = []

    def add(k, v):
        num.append((k, v))

    # --- cechy po usunięciu skorelowanych (features_engineering.ipynb)
    lag, dropped = drop_correlated(lag_full, 0.9)
    pts_raw = raw["total_points"].clip(lower=0)
    pts_lag = lag["total_points"].clip(lower=0)
    num_cols_lag = lag.select_dtypes(include=np.number).columns.drop("total_points")
    features_no_id = [c for c in num_cols_lag if c not in ID_COLS]

    # --- liczebności
    add("liczba_wierszy", len(raw))
    for s, n in raw.groupby("season").size().items():
        add(f"liczba_wierszy_sezon_{int(s) // 100:02d}/{int(s) % 100:02d}", int(n))

    # --- punkty
    add("punkty_srednia", pts_raw.mean())
    add("punkty_wariancja", pts_raw.var())
    add("punkty_skosnosc", pts_raw.skew())
    add("punkty_kurtoza_nadwyzkowa", pts_raw.kurtosis())
    add("punkty_skosnosc_bez_obciecia", raw["total_points"].skew())
    add("punkty_kurtoza_nadwyzkowa_bez_obciecia", raw["total_points"].kurtosis())
    add("punkty_mediana", pts_raw.median())

    # --- wykresy 1-4
    files = []
    files += fig_rozklad(pts_raw)
    rho = spearman_with_target(raw, pts_raw, exclude=ID_COLS)
    f, top10 = fig_top10(rho)
    files += f
    for c, v in top10.items():
        add(f"spearman_{pl_name(c)}", v)
    f, home = fig_gospodarz(raw, pts_raw)
    files += f
    add("punkty_srednia_u_siebie", home[True])
    add("punkty_srednia_na_wyjezdzie", home[False])

    value = raw["value"]
    p_low, p_high = value.quantile([0.5, 0.955])
    train = raw["season"].isin([2223, 2324, 2425])
    add("cena_kwantyl_0_5_caly_zbior", p_low)
    add("cena_kwantyl_0_955_caly_zbior", p_high)
    add("cena_kwantyl_0_5_zbior_treningowy", value[train].quantile(0.5))
    add("cena_kwantyl_0_955_zbior_treningowy", value[train].quantile(0.955))
    files += fig_ceny(value, p_low, p_high)

    # --- klasy cenowe, Kruskal-Wallis, Dunn
    order = ["budget", "mid", "premium"]
    tier = pd.Series(np.select([value >= p_high, value >= p_low], ["premium", "mid"], default="budget"),
                     index=raw.index)
    tier = pd.Categorical(tier, categories=order, ordered=True)
    df = pd.DataFrame({"pts": pts_raw.values, "tier": tier})
    df["rank"] = df["pts"].rank()
    for t, g in df.groupby("tier", observed=True):
        add(f"klasa_{t}_liczba_obserwacji", len(g))
        add(f"klasa_{t}_srednia_ranga", g["rank"].mean())
        add(f"klasa_{t}_mediana_rangi", g["rank"].median())
        add(f"klasa_{t}_odch_std_rangi", g["rank"].std())
        add(f"klasa_{t}_srednia_punktow", g["pts"].mean())
    H, p_kw = stats.kruskal(*[df.loc[df.tier == t, "pts"] for t in order])
    n = len(df)
    add("kruskal_H", H)
    add("kruskal_df", 2)
    add("kruskal_N", n)
    add("kruskal_p", p_kw)
    add("kruskal_epsilon2", H / (n - 1))
    d = dunn(df["pts"], df["tier"], order)
    for (a, b), (z, p) in d.items():
        add(f"dunn_{a}_{b}_z", z)
        add(f"dunn_{a}_{b}_p_bonferroni", p)

    # --- inżynieria cech
    add("cechy_kolumny_przed_usunieciem_skorelowanych", len(lag_full.select_dtypes(include=np.number).columns) - 1)
    add("cechy_usuniete_skorelowane_prog_0_9", len(dropped))
    add("cechy_zmienne_numeryczne_po_usunieciu_bez_celu", len(num_cols_lag))
    add("cechy_zmienne_numeryczne_po_usunieciu_bez_celu_i_identyfikatorow", len(features_no_id))

    # --- wykresy 5-6
    f, (n_h, g0, g1) = fig_haaland(raw)
    files += f
    add("haaland_2526_liczba_meczow", n_h)
    f, chosen = fig_mapy(raw, lag, pts_raw, pts_lag, n_vars=6)
    files += f

    out = pd.DataFrame(num, columns=["wielkosc", "wartosc"])
    out.to_csv(NUMBERS_PATH, index=False, encoding="utf-8")
    pd.set_option("display.width", 200, "display.max_rows", 300, "display.float_format", lambda x: f"{x:.6g}")
    print("\n=== results/eda_numbers.csv ===")
    print(out.to_string(index=False))
    print("\n=== zmienne na mapach korelacji ===")
    for k, v in chosen.items():
        print(k, "->", [pl_name(c) for c in v])
    print("\n=== nowe polskie nazwy spoza słownika ===")
    for s in sorted(USED_EXTRA):
        print(" ", s)
    print("\n=== pliki i wymiary PNG ===")
    for p in files:
        extra = ""
        if p.suffix == ".png":
            im = Image.open(p)
            extra = f"  size={im.size} (wysokość={im.size[1]} px), mode={im.mode}"
        print(" ", p, extra)


if __name__ == "__main__":
    main()
