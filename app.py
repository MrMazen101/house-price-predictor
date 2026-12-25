import pandas as pd
import streamlit as st

from model import FEATURES, complexity_curve, evaluate, fit_best_tree, load_homes, repeated_predictions

st.set_page_config(page_title="House Price Predictor", page_icon="🏡", layout="wide")


@st.cache_resource
def prepare():
    features, prices = load_homes()
    return features, prices, fit_best_tree(features, prices), evaluate(features, prices), complexity_curve(features, prices)


features, prices, model, scores, curve = prepare()

st.title("🏡 House Price Predictor")
st.write("Estimates the price of a home in the Boston suburbs from three facts about its neighbourhood.")

st.sidebar.header("Home details")
home = pd.DataFrame([{
    # The ranges come from the data, because a tree cannot predict outside what it has seen.
    name: st.sidebar.slider(label, float(features[name].min()), float(features[name].max()),
                            float(features[name].median()), 0.1)
    for name, label in FEATURES.items()
}])

price = float(model.predict(home)[0])
trials = repeated_predictions(features, prices, home, model.get_params()["max_depth"])
cells = st.columns(3)
cells[0].metric("Predicted price", f"${price:,.0f}")
cells[1].metric("Range over 10 training runs", f"${min(trials) / 1000:,.0f}k to ${max(trials) / 1000:,.0f}k")
cells[2].metric("Average error on unseen homes", f"${scores['mean_error']:,.0f}")

left, right = st.columns(2)
with left:
    st.subheader("Tree depth and accuracy")
    st.line_chart(curve, x="depth", y=["Training", "Validation"], x_label="Tree depth", y_label="R²", color=["#94a3b8", "#2563eb"])
    st.caption("Validation stops improving while training keeps rising. Deeper trees memorise the training homes.")
with right:
    st.subheader("Rooms and price")
    st.scatter_chart(features.assign(Price=prices), x="RM", y="Price", x_label=FEATURES["RM"], y_label="Price ($)", color="#2563eb")
    st.caption("Homes with more rooms cost more.")
