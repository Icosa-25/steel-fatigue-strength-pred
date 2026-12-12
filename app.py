import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Steel Fatigue Strength Predictor", page_icon="🔩")


@st.cache_resource
def load_bundle():
    return joblib.load("fatigue_model.joblib")


b = load_bundle()
cols, routes, ranges = b["columns"], b["routes"], b["ranges"]

st.title("Steel fatigue strength predictor")
st.caption("ML model trained on the NIMS steel fatigue dataset (437 samples). "
           "A learning project, not for real design decisions.")

# ---- Sidebar inputs ----
st.sidebar.header("Inputs")
labels = [
    f"#{i + 1}: NT {r.NT:.0f} | THT {r.THT:.0f} | CT {r.CT:.0f} | "
    f"Ct {r.Ct:.0f} | TT {r.TT:.0f} | Tt {r.Tt:.0f}"
    for i, r in enumerate(routes.itertuples())
]
choice = st.sidebar.selectbox("Process route (from training data)",
                              range(len(routes)), format_func=lambda i: labels[i])
route = routes.iloc[choice]

st.sidebar.subheader("Composition (wt%)")
comp = {}
for c in ["C", "Si", "Mn", "P", "S", "Ni", "Cr", "Cu", "Mo"]:
    lo, med, hi = ranges.loc["min", c], ranges.loc["median", c], ranges.loc["max", c]
    comp[c] = st.sidebar.number_input(f"{c}  (training range {lo:g} to {hi:g})",
                                      value=float(med), format="%.3f")

# ---- Range check and input row ----
outside = [c for c in comp if not (ranges.loc["min", c] <= comp[c] <= ranges.loc["max", c])]
if outside:
    st.error("Outside the training range for: " + ", ".join(outside) +
             ". The model has never seen such steels, so no prediction is shown.")
    st.stop()

row = {**route.to_dict(), **comp}
for c in ["RedRatio", "dA", "dB", "dC"]:
    row[c] = float(ranges.loc["median", c])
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

with st.expander("Limitations"):
    st.markdown(
        "- Trained on 437 samples from the NIMS dataset; process routes are limited to 42.\n"
        "- RedRatio, dA, dB and dC are fixed at typical (median) values.\n"
        "- The 90% range was calibrated with random cross-validation. "
        "It does not cover process routes the model never saw.\n"
        "- This is a learning project, not a design allowable."
    )
