"""
Religion in Europe, 2036: believing, belonging, practice by birth cohort and wave.
Data: joint EVS/WVS Trend file 1981-2022 (GESIS). Run: python analysis.py

1. Cohort x wave tables (weighted shares + 95% CI)
2. Forecast to 2036 with a range (3 scenarios x bootstrap)
3. Back-cast self-test (rolling: train on earlier waves, predict the next wave)

!! Check every variable name and coding against the codebook of YOUR file version.
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ CONFIG
FILE = "../data/ZA7503_v3-0-0.dta"   # EVS Trend File 1981-2017 (GESIS ZA7503). Do NOT commit raw data (licence)
COUNTRY = "NL"           # <- your country (ISO alpha-2 in S009; not Poland!), 3+ waves
COUNTRY_VAR = "S009"      # ZA7503 has no COUNTRY_ALPHA; S009 = ISO alpha-2, S003 = numeric code
WAVE = "S002EVS"         # EVS wave (1=1981 ... 5=2017). Use "S002VS" if you prefer WVS numbering
YEAR, BIRTH, AGE, WGT = "S020", "X002", "X003", "S017"
TARGET = 2036
MIN_N = 30               # minimum n for a cohort x wave cell
B_FORECAST, B_BACKCAST = 500, 300
POP_FILE = "../data/wpp_age_shares_2036.csv"   # optional: columns age,share (UN WPP). Else uniform.
OUT = "../results"
rng = np.random.default_rng(2036)
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------------ LOAD
def load():
    if FILE.endswith(".dta"):
        cols = [COUNTRY_VAR, WAVE, YEAR, BIRTH, AGE, WGT, "F050", "F025", "F028"]
        df = pd.read_stata(FILE, convert_categoricals=False, columns=cols)
    elif FILE.endswith(".sav"):
        import pyreadstat
        df, _ = pyreadstat.read_sav(FILE, apply_value_formats=False)
    else:
        df = pd.read_csv(FILE, low_memory=False)
    return df[df[COUNTRY_VAR] == COUNTRY].copy()


def clean(df):
    d = pd.DataFrame({
        "wave": df[WAVE], "year": df[YEAR], "birth": df[BIRTH],
        "age": df[AGE], "w": df[WGT],
    })
    for c in ["birth", "age", "w", "year"]:
        d.loc[d[c] < 0, c] = np.nan                     # missing-value codes are negative
    # --- indicators (CHECK CODING in the codebook!) ---
    f050, f025, f028 = df["F050"], df["F025"], df["F028"]
    # Codebook ZA7503: F050 0=no, 1=yes | F025 0=none, 1-9=denomination | F028 1-3 = monthly or more, 4-8 = less
    d["believing"] = np.where(f050 == 1, 1.0, np.where(f050 == 0, 0.0, np.nan))   # believes in God
    d["belonging"] = np.where(f025 > 0, 1.0, np.where(f025 == 0, 0.0, np.nan))    # belongs to a denomination
    d["practice"] = np.where(f028.between(1, 3), 1.0, np.where(f028.between(4, 8), 0.0, np.nan))  # >= monthly
    d = d.dropna(subset=["wave", "birth", "age", "w", "year"])
    d["w"] = d["w"] / d.groupby("wave")["w"].transform("mean")   # normalise weights per wave
    d["cohort"] = (d["birth"] // 10 * 10).clip(lower=1920, upper=2000).astype(int)
    return d


INDICATORS = ["believing", "belonging", "practice"]


def wshare(g, y):
    g = g.dropna(subset=[y])
    if len(g) == 0:
        return np.nan, 0, np.nan
    p = np.average(g[y], weights=g["w"])
    neff = g["w"].sum() ** 2 / (g["w"] ** 2).sum()
    se = np.sqrt(p * (1 - p) / neff)
    return p, len(g), 1.96 * se


# ------------------------------------------------------------------ 1. TABLES
def tables(d):
    rows = []
    for (wave, coh), g in d.groupby(["wave", "cohort"]):
        for y in INDICATORS:
            p, n, ci = wshare(g, y)
            if n >= MIN_N:
                rows.append(dict(wave=wave, year=int(g["year"].median()), cohort=coh,
                                 indicator=y, share=p, n=n, ci95=ci))
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/cohort_wave_table.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, y in zip(axes, INDICATORS):
        for coh, g in t[t.indicator == y].groupby("cohort"):
            g = g.sort_values("year")
            ax.errorbar(g["year"], g["share"], yerr=g["ci95"], marker="o", label=f"{coh}s", capsize=2)
        ax.set_title(y.capitalize()); ax.set_xlabel("Survey year"); ax.set_ylim(0, 1)
    axes[0].set_ylabel("Weighted share"); axes[-1].legend(title="Birth cohort", fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/cohort_lines.png", dpi=150); plt.close(fig)
    return t


# ------------------------------------------------------------------ MODEL
def design(birth, age):
    b = (np.asarray(birth, float) - 1960) / 10
    a = (np.asarray(age, float) - 45) / 10
    return np.column_stack([np.ones_like(b), b, a, a ** 2])


def fit(d, y):
    g = d.dropna(subset=[y])
    m = sm.GLM(g[y], design(g["birth"], g["age"]), family=sm.families.Binomial(),
               freq_weights=g["w"]).fit()
    return m.params.values


def predict(params, birth, age):
    return 1 / (1 + np.exp(-design(birth, age) @ params))


# ------------------------------------------------------------------ 2. FORECAST
def pop_weights(ages):
    if os.path.exists(POP_FILE):
        p = pd.read_csv(POP_FILE).set_index("age")["share"]
        w = p.reindex(ages).fillna(0).values
    else:
        w = np.ones(len(ages))        # simplification: uniform across ages 18-79
    return w / w.sum()


def forecast_once(params, last_obs_birth, ages):
    births = TARGET - ages
    w = pop_weights(ages)
    over = np.clip(births - last_obs_birth, 0, None)
    scen = {
        "low (new cohorts keep falling faster)": births + 0.5 * over,
        "base (cohort trend continues)": births.astype(float),
        "high (decline stops at last observed cohort)": np.minimum(births, last_obs_birth).astype(float),
    }
    return {k: float(np.sum(w * predict(params, b, ages))) for k, b in scen.items()}


def forecast(d, margin=None):
    margin = margin or {}
    ages = np.arange(18, 80)
    cnt = d.groupby("birth").size()
    last_obs = int(cnt[cnt >= 10].index.max())
    rows = []
    for y in INDICATORS:
        g = d.dropna(subset=[y])
        pt = forecast_once(fit(d, y), last_obs, ages)
        boots = {k: [] for k in pt}
        for _ in range(B_FORECAST):
            s = g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
            try:
                r = forecast_once(fit(s, y), last_obs, ages)
            except Exception:
                continue
            for k in r:
                boots[k].append(r[k])
        keys = list(pt)
        lo = np.percentile(boots[keys[0]], 5)
        hi = np.percentile(boots[keys[2]], 95)
        last_wave = d[d.wave == d.wave.max()]
        rows.append(dict(indicator=y, last_observed=wshare(last_wave, y)[0],
                         low=pt[keys[0]], base=pt[keys[1]], high=pt[keys[2]],
                         range_low_p5=lo, range_high_p95=hi,
                         backcast_mae=margin.get(y, 0.0),
                         range_low_wide=lo - margin.get(y, 0.0),
                         range_high_wide=hi + margin.get(y, 0.0)))
    f = pd.DataFrame(rows)
    f.to_csv(f"{OUT}/forecast_2036.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for y in INDICATORS:
        s = [(int(g.year.median()), wshare(g, y)[0]) for _, g in d.groupby("wave")]
        xs, ys = zip(*s)
        line, = ax.plot(xs, ys, marker="o", label=y)
        r = f[f.indicator == y].iloc[0]
        ax.errorbar([TARGET], [r.base], yerr=[[r.base - r.range_low_wide], [r.range_high_wide - r.base]],
                    fmt="s", color=line.get_color(), capsize=4)
    ax.set_ylim(0, 1); ax.set_xlabel("Year"); ax.set_ylabel("Share"); ax.legend()
    ax.set_title(f"{COUNTRY}: observed and forecast {TARGET} (range)")
    fig.tight_layout(); fig.savefig(f"{OUT}/forecast_2036.png", dpi=150); plt.close(fig)
    return f


# ------------------------------------------------------------------ 3. BACK-CAST
def backcast(d):
    waves = sorted(d.wave.unique())
    rows = []
    for i in range(2, len(waves)):          # need >= 2 training waves
        test_w, prev_w = waves[i], waves[i - 1]
        train, test = d[d.wave < test_w], d[d.wave == test_w]
        for y in INDICATORS:
            te = test.dropna(subset=[y])
            obs = np.average(te[y], weights=te["w"])
            naive = wshare(d[d.wave == prev_w], y)[0]

            def pred(p):
                return np.average(predict(p, te["birth"], te["age"]), weights=te["w"])
            model = pred(fit(train, y))
            g = train.dropna(subset=[y]); bs = []
            for _ in range(B_BACKCAST):
                s = g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
                try:
                    bs.append(pred(fit(s, y)))
                except Exception:
                    pass
            lo, hi = np.percentile(bs, [5, 95])
            rows.append(dict(test_wave=test_w, year=int(test.year.median()), indicator=y,
                             observed=obs, model=model, model_lo=lo, model_hi=hi,
                             naive_prev_wave=naive,
                             err_model_pp=100 * (model - obs), err_naive_pp=100 * (naive - obs),
                             inside_range=bool(lo <= obs <= hi)))
    b = pd.DataFrame(rows)
    b.to_csv(f"{OUT}/backcast.csv", index=False)
    return b


# ------------------------------------------------------------------ MAIN
if __name__ == "__main__":
    raw = load()
    d = clean(raw)
    print("Waves available:", sorted(d.wave.unique()), "| n =", len(d))
    # sanity checks against the codebook:
    for v in ["F050", "F025", "F028"]:
        print(v, raw[v].value_counts(dropna=False).sort_index().to_dict())
    if d.wave.nunique() < 3:
        raise SystemExit("Need at least 3 waves for this country!")
    print(tables(d).head())
    bc = backcast(d)
    print(bc.round(3).to_string())
    # bootstrap range only captures sampling error; widen it by the model's typical back-cast miss (MAE, in share units)
    mae = (bc.groupby("indicator")["err_model_pp"].apply(lambda x: x.abs().mean()) / 100).to_dict()
    print("Back-cast MAE (share):", {k: round(v, 3) for k, v in mae.items()})
    print(forecast(d, mae).round(3).to_string())
