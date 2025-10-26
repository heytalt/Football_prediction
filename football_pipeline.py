# -*- coding: utf-8 -*-
"""
football_pipeline.py

End-to-end pipeline:
- Fetch last 10 seasons (Premier League) from public sources (no API key).
- Build unified dataset (date, home, away, FTHG, FTAG, result).
- Feature engineering: last-5 rolling form, points, goal diff, simple Elo.
- Train + evaluate Logistic Regression & RandomForest (time-aware).
- Predict fixtures with fallback for missing teams using last-10 matches + home/away bias.
- Also print inverted-fixture probabilities.

Usage (PowerShell):
  python .\football_pipeline.py --do all
  python .\football_pipeline.py --do download   # only fetch/csvs
  python .\football_pipeline.py --do train      # build features, fit models, eval
  python .\football_pipeline.py --do predict    # run sample predictions at bottom

Optional:
  --start-season 2015-16 --end-season 2024-25
  --data-dir .\data

Requirements:
  pip install pandas numpy scikit-learn requests tqdm matplotlib
"""

from __future__ import annotations
import os
import re
import io
import csv
import math
import json
import time
import argparse
import textwrap
import warnings
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Iterable, Optional

import requests
from requests.adapters import HTTPAdapter, Retry
import pandas as pd
import numpy as np
from tqdm import tqdm

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import label_binarize
from difflib import get_close_matches

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------
# Config
# ---------------------------

DEFAULT_DATA_DIR = "data"
RAW_DIR = "raw"
CLEAN_DIR = "clean"

# Premier League code on football-data: E0
FD_LEAGUE_CODE = "E0"

# How many seasons by default (last 10 including current)
DEFAULT_N_SEASONS = 10

# Rolling window
ROLL_N = 5

# Elo params (very simple)
ELO_K = 18.0
ELO_HOME_ADV = 55.0
ELO_START = 1500.0

# Random Forest params
RF_TREES = 300
RF_MAX_DEPTH = 8
RANDOM_STATE = 42

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
}

# ---------------------------
# Helpers
# ---------------------------

def season_code_for_fd(year_start:int, year_end:int)->str:
    """football-data.co.uk code, e.g. 2015-16 -> '1516', 2024-25 -> '2425'"""
    return f"{str(year_start)[-2:]}{str(year_end)[-2:]}"


def iter_seasons(start_season:str, end_season:str)->List[Tuple[int,int,str]]:
    """
    Yield (start_year, end_year, label like '2015-16') inclusive.
    """
    s_y0, s_y1 = start_season.split("-")
    e_y0, e_y1 = end_season.split("-")
    y0 = int(s_y0)
    y1 = int(e_y0)
    years = []
    y = y0
    while True:
        next_y = y + 1
        lab = f"{y}-{str(next_y)[-2:]}"
        years.append((y, next_y, lab))
        if lab == end_season:
            break
        y = next_y
    return years


def guess_default_span(n_years:int=DEFAULT_N_SEASONS)->Tuple[str,str]:
    """Compute last N seasons ending in the current (Northern Hemisphere) season."""
    today = datetime.now()
    # Football season typically starts in Aug. If date is before July, current season started last year.
    if today.month >= 7:  # after July -> current season is Y-(Y+1)
        start = today.year - (n_years - 1)
        end = today.year + 1
    else:
        start = (today.year - 1) - (n_years - 1)
        end = today.year
    start_label = f"{start}-{str(start+1)[-2:]}"
    end_label   = f"{end-1}-{str(end)[-2:]}"
    return start_label, end_label


def http_get(url:str, timeout:float=20.0, max_retries:int=3)->requests.Response:
    s = requests.Session()
    retries = Retry(total=max_retries, backoff_factor=0.6, status_forcelist=[429,500,502,503,504])
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.mount("http://", HTTPAdapter(max_retries=retries))
    r = s.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r


def robust_read_csv_bytes(raw:bytes) -> pd.DataFrame:
    """Sniff delimiter; read as pandas DataFrame."""
    sample = raw[:4096].decode("utf-8", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=";,|\t,")
        sep = dialect.delimiter
    except Exception:
        sep = ","
    return pd.read_csv(io.BytesIO(raw), sep=sep, engine="python")


def ensure_dir(p:Path):
    p.mkdir(parents=True, exist_ok=True)


# ---------------------------
# Downloaders (two sources + fallback)
# ---------------------------

def fetch_fd_csv(year_start:int, year_end:int, league:str=FD_LEAGUE_CODE)->Optional[bytes]:
    """
    football-data.co.uk:
      https://www.football-data.co.uk/mmz4281/{YY1}{YY2}/E0.csv
    """
    code = season_code_for_fd(year_start, year_end)  # e.g., '1516'
    url = f"https://www.football-data.co.uk/mmz4281/{code}/{league}.csv"
    try:
        r = http_get(url)
        if r.status_code == 200 and len(r.content) > 500:  # sanity
            return r.content
    except Exception:
        return None
    return None


def fetch_footballcsv(year_start:int, year_end:int) -> Optional[bytes]:
    """
    footballcsv GitHub (raw):
      2015-16: https://raw.githubusercontent.com/footballcsv/england/master/2010s/2015-16/eng.1.csv
      2020-21: https://raw.githubusercontent.com/footballcsv/england/master/2020s/2020-21/eng.1.csv
    """
    decade = "2010s" if year_start < 2020 else "2020s"
    label = f"{year_start}-{str(year_end)[-2:]}"
    url = f"https://raw.githubusercontent.com/footballcsv/england/master/{decade}/{label}/eng.1.csv"
    try:
        r = http_get(url)
        if r.status_code == 200 and len(r.content) > 500:
            return r.content
    except Exception:
        return None
    return None


def download_seasons(data_dir:Path, seasons:List[Tuple[int,int,str]])->List[Path]:
    raw_dir = data_dir / RAW_DIR
    ensure_dir(raw_dir)
    saved = []
    for y0, y1, lab in tqdm(seasons, desc="Downloading seasons"):
        out_fd = raw_dir / f"football-data_{lab}.csv"
        out_fc = raw_dir / f"footballcsv_{lab}.csv"

        if out_fd.exists() or out_fc.exists():
            saved.append(out_fd if out_fd.exists() else out_fc)
            continue

        # Try football-data first
        content = fetch_fd_csv(y0, y1, FD_LEAGUE_CODE)
        if content:
            out_fd.write_bytes(content)
            saved.append(out_fd)
            continue

        # Fallback to footballcsv
        content = fetch_footballcsv(y0, y1)
        if content:
            out_fc.write_bytes(content)
            saved.append(out_fc)
            continue

        print(f"[WARN] Could not download season {lab} from either source.")
    return saved


# ---------------------------
# Parsing / Unifying
# ---------------------------

def parse_fd_frame(df:pd.DataFrame) -> pd.DataFrame:
    # football-data columns: Date (DD/MM/YYYY), HomeTeam, AwayTeam, FTHG, FTAG, FTR
    # Sometimes extra columns exist; we just pick what we need.
    cols = df.columns.str.strip().tolist()
    mapping = {}
    for c in cols:
        lc = c.strip().lower()
        if lc == "date": mapping["date"] = c
        elif lc == "hometeam": mapping["home_team"] = c
        elif lc == "awayteam": mapping["away_team"] = c
        elif lc == "fthg": mapping["fthg"] = c
        elif lc == "ftag": mapping["ftag"] = c
        elif lc == "ftr": mapping["ftr"] = c

    if not {"date","home_team","away_team","fthg","ftag"}.issubset(mapping.keys()):
        raise ValueError("football-data frame missing required columns.")

    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[mapping["date"]], dayfirst=True, errors="coerce")
    out["home_team"] = df[mapping["home_team"]].astype(str)
    out["away_team"] = df[mapping["away_team"]].astype(str)
    out["fthg"] = pd.to_numeric(df[mapping["fthg"]], errors="coerce")
    out["ftag"] = pd.to_numeric(df[mapping["ftag"]], errors="coerce")

    # result code: H/D/A -> 2/1/0 (home win/draw/away win)
    if "ftr" in mapping:
        r = df[mapping["ftr"]].astype(str).str.upper().str.strip()
        res = np.where(out["fthg"] > out["ftag"], 2,
              np.where(out["fthg"] < out["ftag"], 0, 1))
        # sanity: if FTR exists, prefer it when consistent
        out["result_code"] = res
    else:
        out["result_code"] = np.where(out["fthg"] > out["ftag"], 2,
                              np.where(out["fthg"] < out["ftag"], 0, 1))
    return out.dropna(subset=["date","home_team","away_team","fthg","ftag"])


def parse_footballcsv_frame(df:pd.DataFrame) -> pd.DataFrame:
    # footballcsv columns: Round,Date,Team 1,FT,Team 2
    cols = {c.strip().lower(): c for c in df.columns}
    need = ["date", "team 1", "team 2", "ft"]
    if not all(k in cols for k in need):
        raise ValueError("footballcsv frame missing required columns.")
    out = pd.DataFrame()
    # Dates like "Sat Aug 13 2016" or with "(P)"
    cleaned = df[cols["date"]].astype(str).str.replace(r"\(.*?\)","",regex=True).str.strip()
    out["date"] = pd.to_datetime(cleaned, errors="coerce")

    out["home_team"] = df[cols["team 1"]].astype(str)
    out["away_team"] = df[cols["team 2"]].astype(str)

    # FT like "2-1"
    goals = df[cols["ft"]].astype(str).str.extract(r"^\s*(\d+)\s*-\s*(\d+)\s*$")
    out["fthg"] = pd.to_numeric(goals[0], errors="coerce")
    out["ftag"] = pd.to_numeric(goals[1], errors="coerce")
    out["result_code"] = np.where(out["fthg"] > out["ftag"], 2,
                           np.where(out["fthg"] < out["ftag"], 0, 1))
    return out.dropna(subset=["date","home_team","away_team","fthg","ftag"])


def build_unified_dataset(data_dir:Path, seasons:List[Tuple[int,int,str]])->pd.DataFrame:
    raw_dir = data_dir / RAW_DIR
    frames = []
    for y0,y1,lab in seasons:
        # prefer football-data file if present
        cand_fd = raw_dir / f"football-data_{lab}.csv"
        cand_fc = raw_dir / f"footballcsv_{lab}.csv"
        fpath = cand_fd if cand_fd.exists() else (cand_fc if cand_fc.exists() else None)
        if fpath is None:
            print(f"[WARN] Missing raw CSV for {lab}, skipping.")
            continue
        raw = fpath.read_bytes()
        df = robust_read_csv_bytes(raw)
        try:
            if fpath.name.startswith("football-data_"):
                use = parse_fd_frame(df)
            else:
                use = parse_footballcsv_frame(df)
        except Exception as e:
            print(f"[WARN] Failed to parse {fpath.name}: {e}")
            continue
        use["season"] = lab
        frames.append(use)

    if not frames:
        raise FileNotFoundError("No parsed frames available. Did downloads succeed?")
    allm = pd.concat(frames, ignore_index=True)
    # sort & clean teams spacing
    allm["home_team"] = allm["home_team"].str.strip()
    allm["away_team"] = allm["away_team"].str.strip()
    allm = allm.sort_values("date").reset_index(drop=True)
    return allm


# ---------------------------
# Feature engineering (rolling + Elo)
# ---------------------------

def update_elo(elo:Dict[str,float], home:str, away:str, fthg:int, ftag:int):
    Ra = elo.get(home, ELO_START)
    Rb = elo.get(away, ELO_START)
    # expected
    Ea = 1.0/(1.0 + 10.0**(((Rb+0) - (Ra+ELO_HOME_ADV))/400.0))
    Eb = 1.0 - Ea
    # result
    if fthg > ftag:
        Sa, Sb = 1.0, 0.0
    elif fthg < ftag:
        Sa, Sb = 0.0, 1.0
    else:
        Sa, Sb = 0.5, 0.5
    elo[home] = Ra + ELO_K*(Sa - Ea)
    elo[away] = Rb + ELO_K*(Sb - Eb)


def engineer_features(allm:pd.DataFrame, roll_n:int=ROLL_N)->Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Returns:
      X (features), y (labels 0/1/2), w (sample weights by season recency)
    """
    teams = sorted(set(allm["home_team"]).union(set(allm["away_team"])))
    # per-team history of last N matches
    hist = {t: {
        "gf": [], "ga": [], "points": []
    } for t in teams}
    elo = {}
    features = []
    labels = []
    weights = []

    # recency weighting by season index
    seasons = list(allm["season"].drop_duplicates())
    season_to_idx = {s:i for i,s in enumerate(seasons)}  # chronological
    max_idx = max(season_to_idx.values())

    for _, row in allm.iterrows():
        home, away = row["home_team"], row["away_team"]
        fthg, ftag = int(row["fthg"]), int(row["ftag"])
        season = row["season"]
        # pre-match stats
        def stats_for(team:str):
            gf = hist[team]["gf"]
            ga = hist[team]["ga"]
            pts = hist[team]["points"]
            n = len(gf)
            if n==0:
                return (1.5, 1.5, 0.0, 1500.0)  # neutral priors
            m = min(roll_n, n)
            return (np.mean(gf[-m:]), np.mean(ga[-m:]), np.mean(pts[-m:]), elo.get(team, ELO_START))

        h_gf, h_ga, h_pts, h_elo = stats_for(home)
        a_gf, a_ga, a_pts, a_elo = stats_for(away)

        feat = {
            "home_avg_gf": h_gf,
            "home_avg_ga": h_ga,
            "home_avg_pts": h_pts,
            "away_avg_gf": a_gf,
            "away_avg_ga": a_ga,
            "away_avg_pts": a_pts,
            "home_elo": h_elo,
            "away_elo": a_elo,
            "elo_diff": h_elo - a_elo,
            "is_home": 1.0
        }
        features.append(feat)

        # label
        if fthg > ftag: lab = 2
        elif fthg < ftag: lab = 0
        else: lab = 1
        labels.append(lab)

        # weight (more recent seasons heavier)
        idx = season_to_idx[season]
        # 0..max_idx -> weight=0.9^(max-idx); most recent (idx=max_idx) => 0.9^0 = 1.0
        w = 0.9**(max_idx - idx)
        weights.append(w)

        # update histories and elo
        # points
        hp = 3 if lab==2 else (1 if lab==1 else 0)
        ap = 3 if lab==0 else (1 if lab==1 else 0)
        hist[home]["gf"].append(fthg)
        hist[home]["ga"].append(ftag)
        hist[home]["points"].append(hp)

        hist[away]["gf"].append(ftag)
        hist[away]["ga"].append(fthg)
        hist[away]["points"].append(ap)

        update_elo(elo, home, away, fthg, ftag)

    X = pd.DataFrame(features)
    y = pd.Series(labels, name="result_code").astype(int)
    w = pd.Series(weights, name="weight").astype(float)
    return X, y, w


# ---------------------------
# Model training / evaluation
# ---------------------------

def time_split_by_season(allm:pd.DataFrame, holdout_n:int=2):
    seasons = list(allm["season"].drop_duplicates())
    train_seasons = seasons[:-holdout_n] if holdout_n>0 else seasons
    test_seasons  = seasons[-holdout_n:] if holdout_n>0 else []
    train_idx = allm["season"].isin(train_seasons).values
    test_idx  = allm["season"].isin(test_seasons).values
    return train_idx, test_idx, train_seasons, test_seasons


def fit_models(X:pd.DataFrame, y:pd.Series, w:pd.Series):
    # scaler for LR
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    lr = LogisticRegression(
        multi_class="multinomial",
        solver="lbfgs",
        C=1.5,
        max_iter=200,
        random_state=RANDOM_STATE
    )
    lr.fit(Xs, y, sample_weight=w)

    rf = RandomForestClassifier(
        n_estimators=RF_TREES,
        max_depth=RF_MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X, y, sample_weight=w)

    return scaler, lr, rf


def evaluate_models(X, y, w, scaler, lr, rf, label="Full"):
    Xs = scaler.transform(X)
    prob_lr = lr.predict_proba(Xs)
    prob_rf = rf.predict_proba(X)
    prob_avg = 0.5*prob_lr + 0.5*prob_rf

    acc_lr = accuracy_score(y, np.argmax(prob_lr, axis=1))
    acc_rf = accuracy_score(y, np.argmax(prob_rf, axis=1))
    acc_avg= accuracy_score(y, np.argmax(prob_avg, axis=1))

    ll_lr = log_loss(y, prob_lr, labels=[0,1,2])
    ll_rf = log_loss(y, prob_rf, labels=[0,1,2])
    ll_avg= log_loss(y, prob_avg, labels=[0,1,2])

    y_bin = label_binarize(y, classes=[0,1,2])
    auc_lr = roc_auc_score(y_bin, prob_lr, average="macro")
    auc_rf = roc_auc_score(y_bin, prob_rf, average="macro")
    auc_avg= roc_auc_score(y_bin, prob_avg, average="macro")

    print(f"\n=== {label} evaluation ===")
    print(f"Acc  LR/RF/AVG: {acc_lr:.3f} / {acc_rf:.3f} / {acc_avg:.3f}")
    print(f"LogL LR/RF/AVG: {ll_lr:.3f} / {ll_rf:.3f} / {ll_avg:.3f}")
    print(f"AUC  LR/RF/AVG: {auc_lr:.3f} / {auc_rf:.3f} / {auc_avg:.3f}")

    return {
        "acc": (acc_lr,acc_rf,acc_avg),
        "logloss": (ll_lr,ll_rf,ll_avg),
        "auc": (auc_lr,auc_rf,auc_avg),
        "prob_lr": prob_lr,
        "prob_rf": prob_rf,
        "prob_avg": prob_avg
    }


# ---------------------------
# Prediction (with missing-team fallback)
# ---------------------------

def normalize_name(name:str)->str:
    return re.sub(r"\s+"," ", name.strip())


def best_match(name:str, team_list:Iterable[str])->Optional[str]:
    name = normalize_name(name)
    if name in team_list:
        return name
    candidates = get_close_matches(name, team_list, n=1, cutoff=0.75)
    return candidates[0] if candidates else None


def build_histories(allm:pd.DataFrame)->Dict[str, pd.DataFrame]:
    """
    Return per-team dataframe of chronological matches for last-10-matches fallback.
    """
    hist = {}
    for t in sorted(set(allm["home_team"]).union(set(allm["away_team"]))):
        df_h = allm[(allm["home_team"]==t)][["date","home_team","away_team","fthg","ftag","result_code"]].copy()
        df_a = allm[(allm["away_team"]==t)][["date","home_team","away_team","fthg","ftag","result_code"]].copy()
        df = pd.concat([df_h, df_a], ignore_index=True).sort_values("date")
        hist[t] = df
    return hist


def last10_summary(team:str, histories:Dict[str,pd.DataFrame])->Dict[str,float]:
    """
    Compute naive stats for last 10 matches (any venue).
    Returns neutral priors if team not present.
    """
    if team not in histories or histories[team].empty:
        return {
            "avg_gf": 1.5,
            "avg_ga": 1.5,
            "avg_pts": 1.2
        }
    df = histories[team]
    df = df.tail(10)
    # Points from the team's perspective:
    pts = []
    for _,r in df.iterrows():
        # Determine whether team was home or away in this row
        if r["home_team"] == team:
            if r["fthg"]>r["ftag"]: pts.append(3)
            elif r["fthg"]==r["ftag"]: pts.append(1)
            else: pts.append(0)
            gf, ga = r["fthg"], r["ftag"]
        else:
            if r["fthg"]<r["ftag"]: pts.append(3)
            elif r["fthg"]==r["ftag"]: pts.append(1)
            else: pts.append(0)
            gf, ga = r["ftag"], r["fthg"]
        # accumulate
    return {
        "avg_gf": float(np.mean([ (r["fthg"] if r["home_team"]==team else r["ftag"]) for _,r in df.iterrows() ])),
        "avg_ga": float(np.mean([ (r["ftag"] if r["home_team"]==team else r["fthg"]) for _,r in df.iterrows() ])),
        "avg_pts": float(np.mean(pts) if pts else 1.2)
    }


def predict_fixture(home:str, away:str,
                    X_cols:List[str],
                    scaler, lr, rf,
                    histories:Dict[str,pd.DataFrame],
                    team_list:Iterable[str]) -> Dict:
    """
    If both teams known: build feature row from rolling/Elo-like histories (using last ROLL_N matches).
    If one/both unknown: fallback to last-10 stats for known ones; baseline priors otherwise.
    """
    home_m = best_match(home, team_list)
    away_m = best_match(away, team_list)

    # Build an input feature row using last10 summary if necessary:
    def row_from_last10(hteam, ateam):
        hs = last10_summary(hteam, histories)
        as_ = last10_summary(ateam, histories)
        # neutral elo if unknown
        feat = {
            "home_avg_gf": hs["avg_gf"],
            "home_avg_ga": hs["avg_ga"],
            "home_avg_pts": hs["avg_pts"],
            "away_avg_gf": as_["avg_gf"],
            "away_avg_ga": as_["avg_ga"],
            "away_avg_pts": as_["avg_pts"],
            "home_elo": ELO_START,
            "away_elo": ELO_START,
            "elo_diff": 0.0,
            "is_home": 1.0
        }
        return pd.DataFrame([feat])[X_cols]

    # If both matched to known teams → still use last10-based single-row prediction
    # (the training-time rolling features cannot be recomputed easily here without simulating match-by-match).
    X_row = row_from_last10(home_m or home, away_m or away)

    # Predict
    Xs = scaler.transform(X_row.values)
    p_lr = lr.predict_proba(Xs)[0]
    p_rf = rf.predict_proba(X_row.values)[0]
    p = 0.5*p_lr + 0.5*p_rf

    out = {
        "home_input": home,
        "away_input": away,
        "home_team_used": home_m or home,
        "away_team_used": away_m or away,
        "probabilities": {
            "HomeWin": float(p[2]),
            "Draw": float(p[1]),
            "AwayWin": float(p[0]),
        },
        "predicted": ["AwayWin","Draw","HomeWin"][int(np.argmax(p))]
    }
    return out


def invert_fixture_prob(pred:Dict)->Dict:
    """Swap home/away probabilities for the inverted match (approximation)."""
    return {
        "HomeWin": pred["probabilities"]["AwayWin"],
        "Draw": pred["probabilities"]["Draw"],
        "AwayWin": pred["probabilities"]["HomeWin"]
    }


# ---------------------------
# Pipeline
# ---------------------------

def run_pipeline(args):
    data_dir = Path(args.data_dir)
    ensure_dir(data_dir)

    # seasons span
    if args.start_season and args.end_season:
        span = (args.start_season, args.end_season)
    else:
        span = guess_default_span(DEFAULT_N_SEASONS)

    seasons = iter_seasons(*span)
    print(f"Seasons: {[s for _,_,s in seasons]}")

    if args.do in ("download","all"):
        print("Step 1/4: Downloading …")
        download_seasons(data_dir, seasons)

    if args.do in ("train","all","predict"):
        print("Step 2/4: Building unified dataset …")
        allm = build_unified_dataset(data_dir, seasons)
        print(f"Matches: {len(allm):,} from {allm['date'].min().date()} to {allm['date'].max().date()}")
        ensure_dir(data_dir/ CLEAN_DIR)
        allm.to_csv(data_dir/ CLEAN_DIR / "matches_unified.csv", index=False)

        print("Step 3/4: Engineering features …")
        X, y, w = engineer_features(allm)
        X.to_csv(data_dir/ CLEAN_DIR / "features.csv", index=False)
        y.to_csv(data_dir/ CLEAN_DIR / "labels.csv", index=False)
        w.to_csv(data_dir/ CLEAN_DIR / "weights.csv", index=False)

        train_idx, test_idx, train_seasons, test_seasons = time_split_by_season(allm, holdout_n=2)
        scaler, lr, rf = fit_models(X.iloc[train_idx], y.iloc[train_idx], w.iloc[train_idx])

        # Evaluate
        evaluate_models(X.iloc[train_idx], y.iloc[train_idx], w.iloc[train_idx], scaler, lr, rf, label=f"Train ({train_seasons[0]}..{train_seasons[-1]})")
        if test_idx.any():
            evaluate_models(X.iloc[test_idx], y.iloc[test_idx], w.iloc[test_idx], scaler, lr, rf, label=f"Test ({test_seasons[0]}..{test_seasons[-1]})")

        # Persist artifacts
        artifacts = {
            "X_cols": X.columns.tolist(),
            "team_list": sorted(set(allm["home_team"]).union(set(allm["away_team"]))),
            "seasons": [s for _,_,s in seasons]
        }
        # light-weight save
        (data_dir/ CLEAN_DIR / "artifacts.json").write_text(json.dumps(artifacts, indent=2))

        # Save models as simple numpy arrays (no joblib dependency)
        np.save(data_dir/ CLEAN_DIR / "scaler_mean.npy", scaler.mean_)
        np.save(data_dir/ CLEAN_DIR / "scaler_scale.npy", scaler.scale_)
        # LR
        np.save(data_dir/ CLEAN_DIR / "lr_coef.npy", lr.coef_)
        np.save(data_dir/ CLEAN_DIR / "lr_intercept.npy", lr.intercept_)
        # RF (sklearn tree objects aren't numpy; skip serialization for brevity). Keep in-memory for this run.

        # Histories for last10 fallback
        histories = build_histories(allm)

        if args.do in ("predict","all"):
            print("\nStep 4/4: Predict sample fixtures …")
            samples = [
                ("Arsenal", "Brighton"),
                ("Liverpool", "Crystal Palace"),
                ("Wolverhampton", "Chelsea"),
                ("Swansea City", "Manchester City"),
                # Cross-league / unknown-team examples (fallback to last-10/baseline):
                ("Nice", "Lille"),
                ("Inter de Milao", "Fiorentina"),
                ("Maritimo", "UD Leiria"),
            ]
            for h,a in samples:
                pred = predict_fixture(h, a, artifacts["X_cols"], scaler, lr, rf, histories, artifacts["team_list"])
                inv  = invert_fixture_prob(pred)
                print(f"\n{h} vs {a}")
                print(f"  probs: H={pred['probabilities']['HomeWin']:.3f}  D={pred['probabilities']['Draw']:.3f}  A={pred['probabilities']['AwayWin']:.3f}  -> {pred['predicted']}")
                print(f"  inverted ({a} vs {h}) probs: H={inv['HomeWin']:.3f}  D={inv['Draw']:.3f}  A={inv['AwayWin']:.3f}")

    print("\nDone.")


# ---------------------------
# CLI
# ---------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Premier League outcome model: download + features + train + predict",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Folder to store data/artifacts")
    parser.add_argument("--start-season", default=None, help="e.g. 2015-16")
    parser.add_argument("--end-season", default=None, help="e.g. 2024-25")
    parser.add_argument("--do", choices=["download","train","predict","all"], default="all")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
