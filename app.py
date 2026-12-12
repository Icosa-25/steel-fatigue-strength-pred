import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Steel Fatigue Strength Predictor", page_icon="🔩")


@st.cache_resource
def load_bundle():
    return joblib.load("fatigue_model.joblib")


b = load_bundle()
cols, routes, ranges, presets = b["columns"], b["routes"], b["ranges"], b["presets"]

st.title("Steel fatigue strength predictor")
st.caption("ML model trained on the NIMS steel fatigue dataset (437 samples). "
           "A learning project, not for real design decisions.")

# ---- Sidebar inputs ----
st.sidebar.header("Inputs")
start = st.sidebar.selectbox("Start from", ["Typical values"] + list(presets["name"]))
p = None if start == "Typical values" else presets[presets["name"] == start].iloc[0]

labels = [
    f"#{i + 1}: NT {r.NT:.0f} | THT {r.THT:.0f} | CT {r.CT:.0f} | "
    f"Ct {r.Ct:.0f} | TT {r.TT:.0f} | Tt {r.Tt:.0f}"
    for i, r in enumerate(routes.itertuples())
]
default_route = 0
if p is not None:
    same = (routes.astype(float).values == p[routes.columns].astype(float).values).all(axis=1)
    if same.any():
        default_route = int(np.where(same)[0][0])
choice = st.sidebar.selectbox("Process route (from training data)",
                              range(len(routes)), index=default_route,
                              key=f"route_{start}", format_func=lambda i: labels[i])
route = routes.iloc[choice]

st.sidebar.subheader("Composition (wt%)")
comp = {}
for c in ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo"]:
    lo, med, hi = ranges.loc["min", c], ranges.loc["median", c], ranges.loc["max", c]
    default = float(p[c]) if p is not None else float(med)
    comp[c] = st.sidebar.number_input(f"{c}  (training range {lo:g} to {hi:g})",
                                      value=default, format="%.3f", key=f"{c}_{start}")

# ---- Range check and input row ----
outside = [c for c in comp if not (ranges.loc["min", c] <= comp[c] <= ranges.loc["max", c])]
if outside:
    st.error("Outside the training range for: " + ", ".join(outside) +
             ". The model has never seen such steels, so no prediction is shown.")
    st.stop()

row = {**route.to_dict(), **comp}
for c in ["RedRatio", "dA", "dB", "dC"]:
    row[c] = float(p[c]) if p is not None else float(ranges.loc["median", c])
row["carburized"] = int(route["CT"] > 30)
x = pd.DataFrame([row])[cols].astype(float)

# ---- Prediction, trust check, display ----
P = np.array([m.predict(x)[0] for m in b["models"]])
mu, sd = P.mean(), P.std()
half = b["q"] * (sd + 1.0)

d = b["nov_nn"].kneighbors(b["nov_scaler"].transform(x))[0][0][0]
if d > b["hard"]:
    st.error(f"Input is far from anything in the training data (distance {d:.1f}). "
             "No prediction is shown because it would not be trustworthy.")
    st.stop()

c1, c2 = st.columns(2)
c1.metric("Predicted fatigue strength", f"{mu:.0f} MPa")
c2.metric("Lower end of 90% range", f"{mu - half:.0f} MPa")
st.write(f"**90% range:** {mu - half:.0f} to {mu + half:.0f} MPa")

if d > b["soft"]:
    st.warning(f"Few similar samples in the training data (distance {d:.1f}). "
               "The real error may be larger than the range shows.")
else:
    st.success(f"Input resembles the training data (distance {d:.1f}).")

if p is not None:
    st.caption(f"Measured value for the unedited steel: {p['actual_fatigue']:.0f} MPa. "
               "This steel was in the training data, so a close match is expected "
               "and is not a fair test of the model.")

with st.expander("Limitations"):
    st.markdown(
        "- Trained on 437 samples from the NIMS dataset; process routes are limited to 42.\n"
        "- When starting from typical values, RedRatio, dA, dB and dC are set to medians.\n"
        "- The 90% range was calibrated with random cross-validation. "
        "It does not cover process routes the model never saw.\n"
        "- Starting steels are taken from the training data, so matching them is not a test.\n"
        "- This is a learning project, not a design allowable."
    )
