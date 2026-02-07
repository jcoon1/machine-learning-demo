import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
from sklearn.linear_model import LinearRegression
import math

st.set_page_config(page_title="Interactive ML Demo: Minutes Prediction", layout="wide")

# -----------------------------
# Data loading and prep
# -----------------------------
def load_and_prepare():
    df = pd.read_csv("CollegeBasketballPlayers2022.csv")
    keep_cols = ["conf", "treb", "ast", "stl", "blk", "pts", "mp"]
    missing_cols = [c for c in keep_cols if c not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns in CSV: {missing_cols}")
        st.stop()
    df = df[keep_cols].copy()
    df_clean = df.dropna(subset=keep_cols).reset_index(drop=True)

    grand_mean = float(df_clean["mp"].mean())
    grand_sd = float(df_clean["mp"].std(ddof=1))

    if len(df_clean) < 120:
        st.error("Cleaned dataset has fewer than 120 rows. Please provide a larger dataset.")
        st.stop()
    selected = df_clean.sample(n=120, random_state=42).reset_index(drop=True)
    return df_clean, selected, grand_mean, grand_sd

def init_state():
    if "initialized" not in st.session_state:
        df_clean, selected, grand_mean, grand_sd = load_and_prepare()
        st.session_state.CollegeBasketballPlayers2022_clean = df_clean
        st.session_state.SelectedPlayers = selected
        st.session_state.GrandMean = grand_mean
        st.session_state.GrandSD = grand_sd

        # Mean residuals for phases (2 Avg, 4 Info)
        st.session_state.MeanResidual_AvgPhase1 = None
        st.session_state.MeanResidual_AvgPhase2 = None
        st.session_state.MeanResidual_InfoPhase1 = None
        st.session_state.MeanResidual_InfoPhase2 = None
        st.session_state.MeanResidual_InfoPhase3 = None
        st.session_state.MeanResidual_InfoPhase4 = None

        # Store per-row guesses and residuals (for final tables)
        st.session_state.Guesses_AvgPhase1 = None
        st.session_state.Residuals_AvgPhase1 = None
        st.session_state.Guesses_AvgPhase2 = None
        st.session_state.Residuals_AvgPhase2 = None
        st.session_state.Guesses_InfoPhase1 = None
        st.session_state.Residuals_InfoPhase1 = None
        st.session_state.Guesses_InfoPhase2 = None
        st.session_state.Residuals_InfoPhase2 = None
        st.session_state.Guesses_InfoPhase3 = None
        st.session_state.Residuals_InfoPhase3 = None
        st.session_state.Guesses_InfoPhase4 = None
        st.session_state.Residuals_InfoPhase4 = None

        # Linear regression results (n=20, 40, 60)
        st.session_state.beta_InfoPhase2 = None
        st.session_state.beta_InfoPhase3 = None
        st.session_state.beta_InfoPhase4 = None
        st.session_state.LinRegMeanResidual_InfoPhase2 = None  # train 41-60, predict 61-80
        st.session_state.LinRegMeanResidual_InfoPhase3 = None  # train 41-80, predict 81-100
        st.session_state.LinRegMeanResidual_InfoPhase4 = None  # train 41-100, predict 101-120
        st.session_state.LinRegPred_InfoPhase2 = None  # predictions for 61-80
        st.session_state.LinRegPred_InfoPhase3 = None  # predictions for 81-100
        st.session_state.LinRegPred_InfoPhase4 = None  # predictions for 101-120

        st.session_state.step = 1
        st.session_state.initialized = True

def header_text():
    st.markdown(
        f"The average minutes played for all players is {st.session_state.GrandMean:.2f}. "
        f"The standard deviation is {st.session_state.GrandSD:.2f}. "
        "College basketball games last 40 minutes."
    )

# -----------------------------
# Plot helpers
# -----------------------------
def integer_ticks_ylim(values):
    max_val = max(values) if values else 1.0
    upper = int(np.ceil(max(1.5 * max_val, 1.0)))
    return 0, upper

def nice_step(ymax: int, target_ticks: int = 10):
    raw = max(1, int(math.ceil(ymax / max(1, target_ticks))))
    magnitude = 10 ** int(math.floor(math.log10(raw)))
    for m in [1, 2, 5, 10]:
        step = m * magnitude
        if raw <= step:
            return step
    return 10 * magnitude

def choose_tick_params(ymax: int):
    if ymax > 300:
        return 5, 4  # ticks every 5; label every 20
    step = nice_step(ymax, target_ticks=10)
    tick_count = max(1, int(math.ceil(ymax / step)))
    label_every = max(1, int(math.ceil(tick_count / 10)))
    return step, label_every

def label_every_kth(step: int, label_every: int):
    spacing = step * label_every
    def _fmt(y, pos):
        try:
            y_int = int(y)
        except Exception:
            return ""
        return f"{y_int}" if (y_int % spacing == 0) else ""
    return FuncFormatter(_fmt)

def plot_progress():
    xs, ys, colors = [], [], []

    # Blue: Avg phases at x=1..2
    if st.session_state.MeanResidual_AvgPhase1 is not None:
        xs.append(1); ys.append(st.session_state.MeanResidual_AvgPhase1); colors.append("blue")
    if st.session_state.MeanResidual_AvgPhase2 is not None:
        xs.append(2); ys.append(st.session_state.MeanResidual_AvgPhase2); colors.append("blue")

    # Red: Info phases at x=3..6
    if st.session_state.MeanResidual_InfoPhase1 is not None:
        xs.append(3); ys.append(st.session_state.MeanResidual_InfoPhase1); colors.append("red")
    if st.session_state.MeanResidual_InfoPhase2 is not None:
        xs.append(4); ys.append(st.session_state.MeanResidual_InfoPhase2); colors.append("red")
    if st.session_state.MeanResidual_InfoPhase3 is not None:
        xs.append(5); ys.append(st.session_state.MeanResidual_InfoPhase3); colors.append("red")
    if st.session_state.MeanResidual_InfoPhase4 is not None:
        xs.append(6); ys.append(st.session_state.MeanResidual_InfoPhase4); colors.append("red")

    # Black: LinReg baselines at x=4..6
    if st.session_state.LinRegMeanResidual_InfoPhase2 is not None:
        xs.append(4); ys.append(st.session_state.LinRegMeanResidual_InfoPhase2); colors.append("black")
    if st.session_state.LinRegMeanResidual_InfoPhase3 is not None:
        xs.append(5); ys.append(st.session_state.LinRegMeanResidual_InfoPhase3); colors.append("black")
    if st.session_state.LinRegMeanResidual_InfoPhase4 is not None:
        xs.append(6); ys.append(st.session_state.LinRegMeanResidual_InfoPhase4); colors.append("black")

    if not xs:
        return

    ymin, ymax = integer_ticks_ylim(ys)
    tick_step, label_every = choose_tick_params(ymax)

    fig, ax = plt.subplots(figsize=(8, 5))

    # Connect lines by color groups
    avg_points = [(1, st.session_state.MeanResidual_AvgPhase1),
                  (2, st.session_state.MeanResidual_AvgPhase2)]
    avg_points = [(x, y) for x, y in avg_points if y is not None]
    if len(avg_points) >= 2:
        ax.plot([p[0] for p in avg_points], [p[1] for p in avg_points], color="blue")

    info_points = [(3, st.session_state.MeanResidual_InfoPhase1),
                   (4, st.session_state.MeanResidual_InfoPhase2),
                   (5, st.session_state.MeanResidual_InfoPhase3),
                   (6, st.session_state.MeanResidual_InfoPhase4)]
    info_points = [(x, y) for x, y in info_points if y is not None]
    if len(info_points) >= 2:
        ax.plot([p[0] for p in info_points], [p[1] for p in info_points], color="red")

    lin_points = []
    if st.session_state.LinRegMeanResidual_InfoPhase2 is not None:
        lin_points.append((4, st.session_state.LinRegMeanResidual_InfoPhase2))
    if st.session_state.LinRegMeanResidual_InfoPhase3 is not None:
        lin_points.append((5, st.session_state.LinRegMeanResidual_InfoPhase3))
    if st.session_state.LinRegMeanResidual_InfoPhase4 is not None:
        lin_points.append((6, st.session_state.LinRegMeanResidual_InfoPhase4))
    if len(lin_points) >= 2:
        ax.plot([p[0] for p in lin_points], [p[1] for p in lin_points], color="black")

    ax.scatter(xs, ys, c=colors)
    ax.set_xlabel("Trial")
    ax.set_xlim(0.5, 6.5)
    ax.set_xticks([1, 2, 3, 4, 5, 6])

    ax.set_ylabel("Average Residuals")
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.yaxis.set_major_formatter(label_every_kth(tick_step, label_every))

    st.pyplot(fig)

# -----------------------------
# Table helpers
# -----------------------------
def narrow_table_container():
    left, right = st.columns([3, 2])  # constrain table width
    return left

def column_configs(show_info_cols: bool, read_only: bool):
    if not read_only:
        minutes_cfg = st.column_config.TextColumn("Minutes Played", width=110)
    else:
        minutes_cfg = st.column_config.NumberColumn("Minutes Played", width=110, disabled=True, format="%.2f")

    cfg = {
        "Player": st.column_config.NumberColumn("Player", width=70, disabled=True),
        "Minutes Played": minutes_cfg,
        "Answer": st.column_config.NumberColumn("Answer", width=90, disabled=True, format="%.2f"),
        # Residuals and LinReg Pred are added via Styler for display formatting
    }
    if show_info_cols:
        cfg.update({
            "Conference": st.column_config.TextColumn("Conference", width=110, disabled=True),
            "Rebounds": st.column_config.NumberColumn("Rebounds", width=90, disabled=True, format="%.2f"),
            "Assists": st.column_config.NumberColumn("Assists", width=90, disabled=True, format="%.2f"),
            "Steals": st.column_config.NumberColumn("Steals", width=90, disabled=True, format="%.2f"),
            "Blocks": st.column_config.NumberColumn("Blocks", width=90, disabled=True, format="%.2f"),
            "Points": st.column_config.NumberColumn("Points", width=90, disabled=True, format="%.2f"),
        })
    return cfg

# Exact-fit height so 20 rows show with no scroll/blank space (tuned conservatively)
HEADER_H = 40
ROW_H = 35
PAD_H = 8
def calc_table_height(rows: int):
    return int(HEADER_H + rows * ROW_H + PAD_H)

def residual_to_color(val):
    # 0 -> white; 200+ -> bright red; linear scale in-between
    try:
        v = float(val)
    except Exception:
        v = 0.0
    f = max(0.0, min(v / 200.0, 1.0))
    g = int(round(255 * (1.0 - f)))
    b = int(round(255 * (1.0 - f)))
    return f"background-color: rgb(255, {g}, {b})"

def style_residuals(df):
    styles = pd.DataFrame("", index=df.index, columns=df.columns)
    if "Residuals" in df.columns:
        styles["Residuals"] = [residual_to_color(v) for v in df["Residuals"].values]
    return styles

def style_two_decimals(df, extra_numeric_cols=None):
    fmt_cols = ["Rebounds","Assists","Steals","Blocks","Points","Minutes Played","Answer","Residuals","LinReg Pred"]
    if extra_numeric_cols:
        fmt_cols.extend(extra_numeric_cols)
    fmt = {c: "{:.2f}" for c in fmt_cols if c in df.columns}
    return df.style.format(fmt).apply(style_residuals, axis=None)

def draw_guess_table(indices, show_info_cols=False):
    selected = st.session_state.SelectedPlayers
    display_df = pd.DataFrame({"Player": indices})

    if show_info_cols:
        sub = selected.loc[[i - 1 for i in indices], ["conf", "treb", "ast", "stl", "blk", "pts"]].reset_index(drop=True)
        sub.columns = ["Conference", "Rebounds", "Assists", "Steals", "Blocks", "Points"]
        display_df = pd.concat([display_df, sub], axis=1)

    display_df["Minutes Played"] = [""] * len(indices)

    container = narrow_table_container()
    with container:
        edited = st.data_editor(
            display_df,
            num_rows="fixed",
            use_container_width=False,
            width=900,
            hide_index=True,
            column_config=column_configs(show_info_cols, read_only=False),
            height=calc_table_height(len(indices)),
        )

    mins = edited["Minutes Played"].tolist()
    if any((str(x).strip() == "") for x in mins):
        return None, "Please fill in all blanks in the table with numbers.", edited
    try:
        mins_num = [float(str(x).strip()) for x in mins]
    except Exception:
        return None, "Please fill in all blanks in the table with numbers.", edited
    return mins_num, None, edited

def draw_answers_table(indices, show_info_cols, guesses, residuals):
    selected = st.session_state.SelectedPlayers
    base = pd.DataFrame({"Player": indices})
    if show_info_cols:
        sub = selected.loc[[i - 1 for i in indices], ["conf", "treb", "ast", "stl", "blk", "pts"]].reset_index(drop=True)
        sub.columns = ["Conference", "Rebounds", "Assists", "Steals", "Blocks", "Points"]
        base = pd.concat([base, sub], axis=1)
    base["Minutes Played"] = guesses
    answers = selected.loc[[i - 1 for i in indices], "mp"].reset_index(drop=True)
    base["Answer"] = answers
    base["Residuals"] = residuals

    container = narrow_table_container()
    with container:
        st.dataframe(
            style_two_decimals(base),
            use_container_width=False,
            width=900,
            hide_index=True,
            height=calc_table_height(len(indices)),
        )

# -----------------------------
# Core logic
# -----------------------------
def compute_residuals(indices, guesses):
    sel = st.session_state.SelectedPlayers
    true_mp = sel.loc[[i - 1 for i in indices], "mp"].to_numpy(dtype=float)
    diffs = np.array(guesses, dtype=float) - true_mp
    residuals = diffs ** 2
    return true_mp, diffs, residuals

def compute_mean_residual_from_residuals(residuals):
    return float(np.mean(residuals))

def advance_step():
    st.session_state.step += 1

def phase_screen(phase_name, start_idx, end_idx, show_info_cols, store_key):
    st.subheader(phase_name)
    header_text()
    indices = list(range(start_idx, end_idx + 1))
    guesses, err, _edited = draw_guess_table(indices, show_info_cols=show_info_cols)

    if st.button("Submit Guesses", type="primary"):
        if err is not None:
            st.error(err)
            st.stop()

        true_mp, diffs, residuals = compute_residuals(indices, guesses)
        mean_resid = compute_mean_residual_from_residuals(residuals)
        st.session_state[store_key] = mean_resid

        # Persist guesses/residuals for final screen when relevant
        key_suffix = phase_name.replace(" ", "")
        st.session_state[f"Guesses_{key_suffix}"] = list(map(float, guesses))
        st.session_state[f"Residuals_{key_suffix}"] = list(map(float, residuals))

        # Show answers table with residuals and color scale (2-decimal display)
        draw_answers_table(indices, show_info_cols=show_info_cols, guesses=guesses, residuals=residuals)

        # Plot and summary (ticks recalibrated each time)
        plot_progress()
        st.markdown(f"Average residuals = {mean_resid:.2f}")
        st.button("Continue", on_click=advance_step)

def run_linear_regressions():
    # mp ~ treb + ast + stl + blk + pts
    X_cols = ["treb", "ast", "stl", "blk", "pts"]
    sel = st.session_state.SelectedPlayers

    # n=20: train on 41..60, predict 61..80 → black at x=4
    train_20 = sel.iloc[40:60]
    test_20 = sel.iloc[60:80]
    lr20 = LinearRegression().fit(train_20[X_cols], train_20["mp"])
    preds_20 = lr20.predict(test_20[X_cols])
    resid_20 = (preds_20 - test_20["mp"].to_numpy()) ** 2
    st.session_state.LinRegMeanResidual_InfoPhase2 = float(resid_20.mean())
    st.session_state.LinRegPred_InfoPhase2 = preds_20.tolist()
    st.session_state.beta_InfoPhase2 = {
        "beta_0_InfoPhase2": float(lr20.intercept_),
        **{f"beta_{c}_InfoPhase2": float(coef) for c, coef in zip(X_cols, lr20.coef_)}
    }

    # n=40: train on 41..80, predict 81..100 → black at x=5
    train_40 = sel.iloc[40:80]
    test_40 = sel.iloc[80:100]
    lr40 = LinearRegression().fit(train_40[X_cols], train_40["mp"])
    preds_40 = lr40.predict(test_40[X_cols])
    resid_40 = (preds_40 - test_40["mp"].to_numpy()) ** 2
    st.session_state.LinRegMeanResidual_InfoPhase3 = float(resid_40.mean())
    st.session_state.LinRegPred_InfoPhase3 = preds_40.tolist()
    st.session_state.beta_InfoPhase3 = {
        "beta_0_InfoPhase3": float(lr40.intercept_),
        **{f"beta_{c}_InfoPhase3": float(coef) for c, coef in zip(X_cols, lr40.coef_)}
    }

    # n=60: train on 41..100, predict 101..120 → black at x=6
    train_60 = sel.iloc[40:100]
    test_60 = sel.iloc[100:120]
    lr60 = LinearRegression().fit(train_60[X_cols], train_60["mp"])
    preds_60 = lr60.predict(test_60[X_cols])
    resid_60 = (preds_60 - test_60["mp"].to_numpy()) ** 2
    st.session_state.LinRegMeanResidual_InfoPhase4 = float(resid_60.mean())
    st.session_state.LinRegPred_InfoPhase4 = preds_60.tolist()
    st.session_state.beta_InfoPhase4 = {
        "beta_0_InfoPhase4": float(lr60.intercept_),
        **{f"beta_{c}_InfoPhase4": float(coef) for c, coef in zip(X_cols, lr60.coef_)}
    }

def build_info_phase_df(start_idx, end_idx, guesses, residuals, linpred):
    indices = list(range(start_idx, end_idx + 1))
    sel = st.session_state.SelectedPlayers
    base = pd.DataFrame({"Player": indices})
    sub = sel.loc[[i - 1 for i in indices], ["conf", "treb", "ast", "stl", "blk", "pts"]].reset_index(drop=True)
    sub.columns = ["Conference", "Rebounds", "Assists", "Steals", "Blocks", "Points"]
    base = pd.concat([base, sub], axis=1)
    if guesses is None or residuals is None:
        guesses = [np.nan] * len(indices)
        residuals = [np.nan] * len(indices)
    base["Minutes Played"] = guesses
    answers = sel.loc[[i - 1 for i in indices], "mp"].reset_index(drop=True)
    base["Answer"] = answers
    base["Residuals"] = residuals
    if linpred is not None:
        base["LinReg Pred"] = linpred
    else:
        base["LinReg Pred"] = [np.nan] * len(indices)
    return base

def final_screen():
    st.subheader("Final Screen")
    if any(v is None for v in [
        st.session_state.LinRegMeanResidual_InfoPhase2,
        st.session_state.LinRegMeanResidual_InfoPhase3,
        st.session_state.LinRegMeanResidual_InfoPhase4
    ]):
        run_linear_regressions()

    # Always recalibrate ticks on final plot
    plot_progress()

    left = ["baseline", "rebounds", "assists", "steals", "blocks", "points"]

    # n = 20 block (train 41–60, predict 61–80)
    st.markdown(f"Lin Reg Predictions, n = 20: {st.session_state.LinRegMeanResidual_InfoPhase2:.2f}")
    b20 = st.session_state.beta_InfoPhase2 or {}
    right20 = [
        b20.get("beta_0_InfoPhase2", np.nan),
        b20.get("beta_treb_InfoPhase2", np.nan),
        b20.get("beta_ast_InfoPhase2", np.nan),
        b20.get("beta_stl_InfoPhase2", np.nan),
        b20.get("beta_blk_InfoPhase2", np.nan),
        b20.get("beta_pts_InfoPhase2", np.nan),
    ]
    coef20 = pd.DataFrame({"Predictor Variable": left, "Value": right20})
    st.table(coef20.style.format({"Value": "{:.2f}"}))

    df20 = build_info_phase_df(
        61, 80,
        st.session_state.Guesses_InfoPhase2,
        st.session_state.Residuals_InfoPhase2,
        st.session_state.LinRegPred_InfoPhase2,
    )
    st.dataframe(
        style_two_decimals(df20),
        use_container_width=False, width=900, hide_index=True, height=calc_table_height(20)
    )

    # n = 40 block (train 41–80, predict 81–100)
    st.markdown(f"Lin Reg Predictions, n = 40: {st.session_state.LinRegMeanResidual_InfoPhase3:.2f}")
    b40 = st.session_state.beta_InfoPhase3 or {}
    right40 = [
        b40.get("beta_0_InfoPhase3", np.nan),
        b40.get("beta_treb_InfoPhase3", np.nan),
        b40.get("beta_ast_InfoPhase3", np.nan),
        b40.get("beta_stl_InfoPhase3", np.nan),
        b40.get("beta_blk_InfoPhase3", np.nan),
        b40.get("beta_pts_InfoPhase3", np.nan),
    ]
    coef40 = pd.DataFrame({"Predictor Variable": left, "Value": right40})
    st.table(coef40.style.format({"Value": "{:.2f}"}))

    df40 = build_info_phase_df(
        81, 100,
        st.session_state.Guesses_InfoPhase3,
        st.session_state.Residuals_InfoPhase3,
        st.session_state.LinRegPred_InfoPhase3,
    )
    st.dataframe(
        style_two_decimals(df40),
        use_container_width=False, width=900, hide_index=True, height=calc_table_height(20)
    )

    # n = 60 block (train 41–100, predict 101–120)
    st.markdown(f"Lin Reg Predictions, n = 60: {st.session_state.LinRegMeanResidual_InfoPhase4:.2f}")
    b60 = st.session_state.beta_InfoPhase4 or {}
    right60 = [
        b60.get("beta_0_InfoPhase4", np.nan),
        b60.get("beta_treb_InfoPhase4", np.nan),
        b60.get("beta_ast_InfoPhase4", np.nan),
        b60.get("beta_stl_InfoPhase4", np.nan),
        b60.get("beta_blk_InfoPhase4", np.nan),
        b60.get("beta_pts_InfoPhase4", np.nan),
    ]
    coef60 = pd.DataFrame({"Predictor Variable": left, "Value": right60})
    st.table(coef60.style.format({"Value": "{:.2f}"}))

    df60 = build_info_phase_df(
        101, 120,
        st.session_state.Guesses_InfoPhase4,
        st.session_state.Residuals_InfoPhase4,
        st.session_state.LinRegPred_InfoPhase4,
    )
    st.dataframe(
        style_two_decimals(df60),
        use_container_width=False, width=900, hide_index=True, height=calc_table_height(20)
    )

# -----------------------------
# App flow
# -----------------------------
def main():
    init_state()
    st.title("Interactive Minutes Prediction Demo")

    step = st.session_state.step
    if step == 1:
        phase_screen("No Info Phase 1", 1, 20, show_info_cols=False, store_key="MeanResidual_AvgPhase1")
    elif step == 2:
        phase_screen("No Info Phase 2", 21, 40, show_info_cols=False, store_key="MeanResidual_AvgPhase2")
    elif step == 3:
        phase_screen("Info Phase 1", 41, 60, show_info_cols=True, store_key="MeanResidual_InfoPhase1")
    elif step == 4:
        phase_screen("Info Phase 2", 61, 80, show_info_cols=True, store_key="MeanResidual_InfoPhase2")
    elif step == 5:
        phase_screen("Info Phase 3", 81, 100, show_info_cols=True, store_key="MeanResidual_InfoPhase3")
    elif step == 6:
        phase_screen("Info Phase 4", 101, 120, show_info_cols=True, store_key="MeanResidual_InfoPhase4")
    else:
        final_screen()

if __name__ == "__main__":
    main()