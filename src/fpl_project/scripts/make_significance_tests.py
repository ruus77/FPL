"""Testy istotności statystycznej (Diebold-Mariano) oraz stacjonarności (KPSS, ADF).

Nie trenuje modeli, nie modyfikuje istniejących predykcji ani nie generuje wykresów.

Wyjście:
- results/dm_tests.csv
- results/stationarity_tests.csv
- results/stationarity_summary.csv
- results/autocorrelation.csv
- results/autocorrelation_summary.csv
- dopisana sekcja w results/README.md

Uruchomienie z korzenia repozytorium:
    PYTHONPATH=src python -m fpl_project.scripts.make_significance_tests
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, diebold_mariano_test, kpss

from fpl_project.scripts import config
from fpl_project.scripts.data_utils.features_processing import sort_data
from fpl_project.scripts.model_utils.data import train_test_split

MODELS_ORDER = ["glm", "xgboost", "mlp", "conv1d", "meta_nnls", "mean_ensemble"]
GROUP_A_BASELINES = ["mean_ensemble", "glm", "xgboost", "mlp", "conv1d"]
EDA_SEASONS = [2223, 2324, 2425, 2526]
MIN_PLAYED_GWS = 30
EXPECTED_N_SERIES = 639
ACF_NLAGS = 5

DM_PATH = config.RESULTS_DIR / "dm_tests.csv"
STATIONARITY_PATH = config.RESULTS_DIR / "stationarity_tests.csv"
STATIONARITY_SUMMARY_PATH = config.RESULTS_DIR / "stationarity_summary.csv"
AUTOCORR_PATH = config.RESULTS_DIR / "autocorrelation.csv"
AUTOCORR_SUMMARY_PATH = config.RESULTS_DIR / "autocorrelation_summary.csv"
README_SECTION_HEADER = "## Statistical tests"


def get_train_premium_threshold() -> float:
    """Wyznacza próg klasy premium (kwantyl 0.955 ceny ze zbioru treningowego)."""
    df_fe = sort_data(pd.read_parquet(config.FEATURES_ENGINEERING))
    splits = train_test_split(df_fe)
    price_train = splits["X_train"]["value_ema_3"].to_numpy(dtype=np.float64)
    return float(np.quantile(price_train, config.PRICE_QUANTILE_HIGH))


def _compare_forecast_pair(
    df_sub: pd.DataFrame,
    col_a: str,
    col_b: str,
    grupa: str,
    wariant_lub_klasa: str,
    model_a: str,
    model_b: str,
    n_bonferroni: int | None = None,
) -> dict:
    """Porównuje parę prognoz testem DM-HLN (po kolejkach) i testem t z klastrowaniem po zawodniku."""
    y = df_sub["y"].to_numpy(dtype=np.float64)
    pred_a = df_sub[col_a].to_numpy(dtype=np.float64)
    pred_b = df_sub[col_b].to_numpy(dtype=np.float64)

    loss_a = (y - pred_a) ** 2
    loss_b = (y - pred_b) ** 2
    d_obs = loss_a - loss_b

    mse_a = float(np.mean(loss_a))
    mse_b = float(np.mean(loss_b))
    roznica_wzgl_proc = 100.0 * (mse_a / mse_b - 1.0)

    # Agregacja do średnich strat w kolejkach w porządku chronologicznym
    gw_series = (
        pd.DataFrame({"gw": df_sub["gw"].to_numpy(), "loss_a": loss_a, "loss_b": loss_b})
        .groupby("gw", sort=True)
        .mean()
    )
    mse_a_gw = gw_series["loss_a"].to_numpy(dtype=np.float64)
    mse_b_gw = gw_series["loss_b"].to_numpy(dtype=np.float64)
    t_len = int(len(gw_series))
    dbar = float(np.mean(mse_a_gw - mse_b_gw))

    dm_res = diebold_mariano_test(
        np.zeros(t_len, dtype=np.float64),
        mse_a_gw,
        mse_b_gw,
        lags=0,
        criterion=lambda _y, f: f,
        harvey_adj=True,
        horizon=1,
    )
    dm_hln = float(dm_res.statistic)
    p_hln = float(dm_res.pvalue)
    p_hln_bonf = float(min(p_hln * n_bonferroni, 1.0)) if n_bonferroni is not None else np.nan

    # Metoda pomocnicza: średnia d_i z błędem standardowym klastrowanym po zawodniku (code)
    groups = df_sub["code"].to_numpy()
    n_clusters = int(len(np.unique(groups)))
    ols_res = sm.OLS(d_obs, np.ones_like(d_obs)).fit(
        cov_type="cluster",
        cov_kwds={"groups": groups},
        use_t=True,
    )
    t_klaster = float(ols_res.tvalues[0])
    p_klaster = float(ols_res.pvalues[0])

    return {
        "grupa": grupa,
        "wariant_lub_klasa": wariant_lub_klasa,
        "model_A": model_a,
        "model_B": model_b,
        "n_obs": int(len(df_sub)),
        "T": t_len,
        "mse_A": mse_a,
        "mse_B": mse_b,
        "roznica_wzgl_proc": roznica_wzgl_proc,
        "dbar": dbar,
        "DM_HLN": dm_hln,
        "p_HLN": p_hln,
        "p_HLN_bonferroni": p_hln_bonf,
        "t_klaster": t_klaster,
        "p_klaster": p_klaster,
        "G": n_clusters,
    }


def run_diebold_mariano_tests() -> pd.DataFrame:
    """Przeprowadza testy Diebolda-Mariano dla grup A i B i zapisuje results/dm_tests.csv."""
    preds_df = pd.read_parquet(config.PREDS_TEST_PATH)
    p_high = get_train_premium_threshold()
    premium_df = preds_df[preds_df["value_ema_3"] >= p_high].copy()

    rows: list[dict] = []

    # Grupa A: meta_nnls vs pozostale modele bazowe i mean_ensemble (osobno dla mse i fplloss)
    n_bonf = len(GROUP_A_BASELINES)
    for variant in ["mse", "fplloss"]:
        for baseline in GROUP_A_BASELINES:
            rows.append(
                _compare_forecast_pair(
                    df_sub=preds_df,
                    col_a=f"meta_nnls_{variant}",
                    col_b=f"{baseline}_{variant}",
                    grupa="A",
                    wariant_lub_klasa=variant,
                    model_a="meta_nnls",
                    model_b=baseline,
                    n_bonferroni=n_bonf,
                )
            )

    # Grupa B: {model}_fplloss vs {model}_mse (wszystkie obserwacje oraz klasa premium)
    for klasa, df_sub in [("all", preds_df), ("premium", premium_df)]:
        for model in MODELS_ORDER:
            rows.append(
                _compare_forecast_pair(
                    df_sub=df_sub,
                    col_a=f"{model}_fplloss",
                    col_b=f"{model}_mse",
                    grupa="B",
                    wariant_lub_klasa=klasa,
                    model_a=f"{model}_fplloss",
                    model_b=f"{model}_mse",
                    n_bonferroni=None,
                )
            )

    columns = [
        "grupa",
        "wariant_lub_klasa",
        "model_A",
        "model_B",
        "n_obs",
        "T",
        "mse_A",
        "mse_B",
        "roznica_wzgl_proc",
        "dbar",
        "DM_HLN",
        "p_HLN",
        "p_HLN_bonferroni",
        "t_klaster",
        "p_klaster",
        "G",
    ]
    dm_df = pd.DataFrame(rows, columns=columns)
    dm_df.to_csv(DM_PATH, index=False)

    print("=" * 100)
    print(f"CZĘŚĆ 1. TEST DIEBOLDA-MARIANO (próg premium p_high = {p_high:.3f} mln £)")
    print("=" * 100)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    print(dm_df.round(3).to_string(index=False))
    return dm_df


def prepare_player_series() -> list[tuple[int, int, np.ndarray]]:
    """Przygotowuje szeregi total_points dla par (code, season) spełniających kryteria EDA."""
    raw = pd.read_parquet(config.EDA)
    raw = raw[raw["is_played"].astype(bool)].reset_index(drop=True)
    raw.columns = raw.columns.str.lower()
    raw = raw.loc[raw["position"] != "AM", :]
    raw = sort_data(raw).reset_index(drop=True)

    raw_sub = raw[raw["season"].isin(EDA_SEASONS)].copy()
    raw_sub["total_points"] = raw_sub["total_points"].clip(lower=0.0)

    series_list: list[tuple[int, int, np.ndarray]] = []
    for (code, season), grp in raw_sub.groupby(["code", "season"], sort=True):
        grp_sorted = grp.sort_values("gw", kind="mergesort")
        if int((grp_sorted["minutes"] > 0).sum()) < MIN_PLAYED_GWS:
            continue
        pts = grp_sorted["total_points"].to_numpy(dtype=np.float64)
        series_list.append((int(code), int(season), pts))

    if len(series_list) != EXPECTED_N_SERIES:
        raise ValueError(
            f"Oczekiwano {EXPECTED_N_SERIES} szeregów, otrzymano {len(series_list)}"
        )
    return series_list


def run_stationarity_tests(
    series_list: list[tuple[int, int, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Liczy testy KPSS i ADF dla szeregów punktów zawodników w sezonach 2022/23–2025/26."""
    rows: list[dict] = []
    for code, season, pts in series_list:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", InterpolationWarning)
            kpss_stat, kpss_p, _, _ = kpss(pts, regression="c", nlags="auto")
            kpss_truncated = any(issubclass(w.category, InterpolationWarning) for w in caught)

        adf_stat, adf_p, _, _, _, _ = adfuller(
            pts,
            regression="c",
            autolag="AIC",
            result_object=False,
        )

        rows.append({
            "code": code,
            "season": season,
            "n": int(len(pts)),
            "kpss_stat": float(kpss_stat),
            "kpss_p": float(kpss_p),
            "kpss_p_truncated": bool(kpss_truncated),
            "adf_stat": float(adf_stat),
            "adf_p": float(adf_p),
        })

    stat_df = pd.DataFrame(rows)
    stat_df.to_csv(STATIONARITY_PATH, index=False)

    n_series = int(len(stat_df))
    n_kpss_rej = int((stat_df["kpss_p"] < 0.05).sum())
    n_adf_rej = int((stat_df["adf_p"] < 0.05).sum())
    n_kpss_trunc = int(stat_df["kpss_p_truncated"].sum())

    summary_df = pd.DataFrame([{
        "n_series": n_series,
        "n_kpss_p_lt_005": n_kpss_rej,
        "pct_kpss_p_lt_005": 100.0 * n_kpss_rej / n_series if n_series else 0.0,
        "n_adf_p_lt_005": n_adf_rej,
        "pct_adf_p_lt_005": 100.0 * n_adf_rej / n_series if n_series else 0.0,
        "n_kpss_p_truncated": n_kpss_trunc,
        "pct_kpss_p_truncated": 100.0 * n_kpss_trunc / n_series if n_series else 0.0,
    }])
    summary_df.to_csv(STATIONARITY_SUMMARY_PATH, index=False)

    print("\n" + "=" * 100)
    print("CZĘŚĆ 2. TESTY STACJONARNOŚCI PUNKTÓW ZAWODNIKÓW (sezony 2022/23–2025/26, >= 30 kolejek z min > 0)")
    print("=" * 100)
    print(f"Liczba szeregów: {n_series}")
    print(f"KPSS (H0: stacjonarność), p < 0.05: {n_kpss_rej} ({summary_df['pct_kpss_p_lt_005'].iloc[0]:.2f}%)")
    print(f"ADF  (H0: pierwiastek jednostkowy), p < 0.05: {n_adf_rej} ({summary_df['pct_adf_p_lt_005'].iloc[0]:.2f}%)")
    print(f"KPSS p-value obcięte do [0.01, 0.1]: {n_kpss_trunc} ({summary_df['pct_kpss_p_truncated'].iloc[0]:.2f}%)")
    return stat_df, summary_df


def _summarize_acf_group(df_group: pd.DataFrame, season_label: str | int) -> list[dict]:
    """Agreguje statystyki autokorelacji dla h=1..ACF_NLAGS w ramach jednej grupy sezonowej."""
    n_vals = df_group["n"].to_numpy(dtype=np.float64)
    crit = 1.96 / np.sqrt(n_vals)
    n_series = int(len(df_group))
    rows: list[dict] = []
    for h in range(1, ACF_NLAGS + 1):
        vals = df_group[f"acf_{h}"].to_numpy(dtype=np.float64)
        abs_vals = np.abs(vals)
        rows.append({
            "season": season_label,
            "h": h,
            "n_series": n_series,
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "median_abs": float(np.median(abs_vals)),
            "q90_abs": float(np.quantile(abs_vals, 0.90)),
            "q95_abs": float(np.quantile(abs_vals, 0.95)),
            "max_abs": float(np.max(abs_vals)),
            "pct_significant": float(100.0 * np.mean(abs_vals > crit)),
        })
    return rows


def run_autocorrelation_tests(
    series_list: list[tuple[int, int, np.ndarray]],
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Liczy próbkową autokorelację (h=1..5) dla szeregów punktów zawodników."""
    rows: list[dict] = []
    n_zero_var = 0

    for code, season, pts in series_list:
        mean_pts = float(np.mean(pts))
        centered = pts - mean_pts
        denom = float(np.sum(centered ** 2))
        if denom == 0.0:
            n_zero_var += 1
            continue

        manual_acf = np.array(
            [np.sum(centered[h:] * centered[:-h]) / denom for h in range(1, ACF_NLAGS + 1)],
            dtype=np.float64,
        )
        sm_acf = acf(pts, nlags=ACF_NLAGS, adjusted=False, fft=False)[1 : ACF_NLAGS + 1]
        assert np.allclose(sm_acf, manual_acf, atol=1e-10, rtol=0.0), (
            f"Niezgodność ACF dla code={code}, season={season}: "
            f"max_diff={np.max(np.abs(sm_acf - manual_acf))}"
        )

        row = {"code": code, "season": season, "n": int(len(pts))}
        for h in range(1, ACF_NLAGS + 1):
            row[f"acf_{h}"] = float(sm_acf[h - 1])
        rows.append(row)

    acf_df = pd.DataFrame(rows)
    acf_df.to_csv(AUTOCORR_PATH, index=False)

    summary_rows: list[dict] = []
    for season in EDA_SEASONS:
        sub = acf_df[acf_df["season"] == season]
        summary_rows.extend(_summarize_acf_group(sub, season))
    summary_rows.extend(_summarize_acf_group(acf_df, "all"))

    acf_summary_df = pd.DataFrame(summary_rows)
    acf_summary_df.to_csv(AUTOCORR_SUMMARY_PATH, index=False)

    print("\n" + "=" * 100)
    print("CZĘŚĆ 3. AUTOKORELACJA PUNKTÓW ZAWODNIKÓW (h = 1..5, sezony 2022/23–2025/26)")
    print("=" * 100)
    print(f"Liczba szeregów wejściowych: {len(series_list)}, pominięto o zerowej wariancji: {n_zero_var}")
    print(acf_summary_df.round(3).to_string(index=False))
    return acf_df, acf_summary_df, n_zero_var


def append_readme_section(
    dm_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    acf_summary_df: pd.DataFrame,
    n_zero_var: int,
) -> None:
    """Dopisuje lub aktualizuje sekcję o testach statystycznych w results/README.md."""
    readme_path = config.RESULTS_README_PATH
    existing = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    if README_SECTION_HEADER in existing:
        existing = existing.split(README_SECTION_HEADER)[0].rstrip()

    s = summary_df.iloc[0]
    n_t_all = int(dm_df.loc[dm_df["grupa"] == "A", "T"].iloc[0])
    n_t_prem = int(dm_df.loc[dm_df["wariant_lub_klasa"] == "premium", "T"].iloc[0])
    n_acf_all = int(acf_summary_df.loc[acf_summary_df["season"] == "all", "n_series"].iloc[0])

    section = f"""{README_SECTION_HEADER}

Generated by `PYTHONPATH=src python -m fpl_project.scripts.make_significance_tests` without modifying models or predictions (`statsmodels=={statsmodels.__version__}`).

- `dm_tests.csv`: Diebold–Mariano tests with the Harvey–Leybourne–Newbold small-sample adjustment (`horizon=1`, `lags=0` in `statsmodels.tsa.stattools.diebold_mariano_test`) computed on gameweek-averaged squared-error loss differentials ($T={n_t_all}$ for all rows; $T={n_t_prem}$ for `premium`, skipping GW 1 which has no premium rows). Group A compares `meta_nnls` against each base model and `mean_ensemble` (with 5-test Bonferroni adjustment); Group B compares `FPLLoss` vs `MSE` training for each model on all rows and on `premium` (`value_ema_3 >= 6.925`). Auxiliary `t_klaster` and `p_klaster` come from an intercept-only OLS on observation-level loss differentials with standard errors clustered by player `code` ($G-1$ degrees of freedom).
- `stationarity_tests.csv` and `stationarity_summary.csv`: KPSS (`regression="c"`, `nlags="auto"`) and ADF (`regression="c"`, `autolag="AIC"`) stationarity tests on clipped `total_points` series for all `{int(s['n_series'])}` player-seasons in `2022/23`–`2025/26` with at least 30 played gameweeks (`minutes > 0`). KPSS rejects stationarity ($p < 0.05$) in `{s['pct_kpss_p_lt_005']:.2f}%` of series (with `{int(s['n_kpss_p_truncated'])}` series having p-values truncated to `[0.01, 0.1]`), while ADF rejects a unit root ($p < 0.05$) in `{s['pct_adf_p_lt_005']:.2f}%` of series.
- `autocorrelation.csv` and `autocorrelation_summary.csv`: Sample autocorrelation $r(h)$ for lags $h = 1, \\dots, 5$ computed with `statsmodels.tsa.stattools.acf(x, nlags=5, adjusted=False, fft=False)` on the same `{int(s['n_series'])}` clipped `total_points` series (`{n_zero_var}` zero-variance series skipped, leaving `{n_acf_all}` series). `autocorrelation.csv` stores per-series `acf_1`..`acf_5` and series length `n`; `autocorrelation_summary.csv` aggregates per season and overall (`season="all"`) with `mean`, `median`, `median_abs`, `q90_abs`, `q95_abs`, `max_abs` of $|r(h)|$, and `pct_significant` (share of series with $|r(h)| > 1.96 / \\sqrt{{n}}$).
"""
    readme_path.write_text(existing.rstrip() + "\n\n" + section, encoding="utf-8")


def main() -> None:
    """Uruchamia testy Diebolda-Mariano, stacjonarności i autokorelacji oraz aktualizuje results/README.md."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dm_df = run_diebold_mariano_tests()
    series_list = prepare_player_series()
    _, summary_df = run_stationarity_tests(series_list)
    _, acf_summary_df, n_zero_var = run_autocorrelation_tests(series_list)
    append_readme_section(dm_df, summary_df, acf_summary_df, n_zero_var)


if __name__ == "__main__":
    main()
