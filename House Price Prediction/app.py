import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="PrimeEstate - House Price Prediction", page_icon="🏠", layout="wide")

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.metric-card {
    background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
    padding: 20px; border-radius: 12px; text-align: center; color: white;
    box-shadow: 0 4px 15px rgba(30,58,138,0.3); margin-bottom: 10px;
}
.metric-card h3 { margin: 0; font-size: 2rem; font-weight: 800; color: white !important; }
.metric-card p { margin: 0; font-size: 0.9rem; opacity: 0.85; color: white !important; }
.model-card {
    background: white; padding: 15px; border-radius: 10px;
    border: 1px solid #E2E8F0; box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}
.price-result {
    background: linear-gradient(135deg, #059669 0%, #10B981 100%);
    padding: 30px; border-radius: 15px; text-align: center; color: white;
    box-shadow: 0 10px 25px rgba(5,150,105,0.3); margin: 20px 0;
}
.price-result h1 { margin: 0; font-size: 2.8rem; font-weight: 800; color: white !important; }
.price-result p { margin: 0; font-size: 1rem; opacity: 0.9; color: white !important; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] {
    background-color: #F1F5F9; border-radius: 8px; padding: 8px 16px;
}
.stTabs [aria-selected="true"] {
    background-color: #1E3A8A !important; color: white !important;
}
</style>
""", unsafe_allow_html=True)

# -------------------- LOAD ARTIFACTS --------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("best_model.joblib")
    features = joblib.load("model_columns.joblib")
    comparison = joblib.load("model_comparison.joblib")
    importance = joblib.load("feature_importance.joblib")
    best_name = joblib.load("best_model_name.joblib")
    pred_data = joblib.load("prediction_data.joblib")
    df = pd.read_csv("cleaned_df.csv")
    return model, features, comparison, importance, best_name, pred_data, df

model, model_features, comparison, feature_imp, best_model_name, pred_data, df = load_artifacts()

locations = sorted(df["location"].unique().tolist())
best_metrics = comparison[best_model_name]

# -------------------- HEADER --------------------
st.markdown("""
<h1 style="text-align:center;font-weight:800;color:#1E3A8A;margin-bottom:0;">🏠 PrimeEstate</h1>
<p style="text-align:center;font-size:18px;color:#475569;margin-top:0;">
Premium AI-Powered Real Estate Price Estimator</p>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
with st.sidebar:
    st.image("house_logo.png", width=180)
    st.title("🏠 PrimeEstate")
    st.markdown("---")
    st.markdown(f"**Best Model:** {best_model_name}")
    st.markdown(f"**Accuracy (R²):** {best_metrics['test_r2']*100:.1f}%")
    st.markdown(f"**Dataset:** {len(df):,} properties")
    st.markdown(f"**Features:** {len(model_features)}")
    st.markdown("---")
    st.markdown("### How to Use")
    st.markdown("1. Enter property details\n2. Click Predict\n3. View results & insights")

# -------------------- TABS --------------------
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Predict Price", "📊 Model Performance", "📈 Analytics", "💰 EMI Calculator"])

# ==================== TAB 1: PREDICTION ====================
with tab1:
    col1, col2 = st.columns(2)
    with col1:
        location = st.selectbox("📍 Location", locations)
        sqft = st.number_input("📐 Total Sq.Ft", min_value=300, max_value=30000, value=1200)
        area_type = st.selectbox("🏗️ Area Type", ["Super built-up Area", "Built-up Area", "Plot Area", "Carpet Area"])
    with col2:
        bhk = st.selectbox("🏠 BHK", sorted(df["bhk"].unique()))
        bath = st.selectbox("🛁 Bathrooms", sorted(df["bath"].unique()))
        balcony = st.selectbox("🌿 Balcony", sorted(df["balcony"].unique()))
        is_ready = st.selectbox("📅 Availability", ["Ready To Move", "Under Construction"])

    area_map = {"Super built-up Area": 3, "Built-up Area": 2, "Plot Area": 1, "Carpet Area": 0}

    def prepare_input():
        d = {col: 0 for col in model_features}
        d["total_sqft"] = sqft
        d["bath"] = bath
        d["bhk"] = bhk
        d["balcony"] = balcony
        d["sqft_per_bhk"] = sqft / max(bhk, 1)
        d["bath_to_bhk_ratio"] = bath / max(bhk, 1)
        d["is_ready"] = 1 if is_ready == "Ready To Move" else 0
        d["area_type_encoded"] = area_map.get(area_type, 1)
        loc_col = f"location_{location}"
        if loc_col in d:
            d[loc_col] = 1
        return pd.DataFrame([d])

    if st.button("💰 Predict Price", use_container_width=True):
        input_df = prepare_input()
        prediction = model.predict(input_df)
        price = float(f"{prediction[0]:.2f}")
        price_inr = price * 100000

        st.markdown(f"""
        <div class="price-result">
            <p>Estimated Market Value</p>
            <h1>₹ {price_inr:,.0f}</h1>
            <p>{price:.2f} Lakhs</p>
        </div>
        """, unsafe_allow_html=True)

        # Confidence range
        rmse = best_metrics["test_rmse"]
        st.info(f"🎯 **Prediction Range:** ₹ {(price - rmse)*100000:,.0f} — ₹ {(price + rmse)*100000:,.0f} (±{rmse:.1f} Lakhs based on model RMSE)")

        # Price insight
        similar = df[(df["total_sqft"].between(sqft*0.8, sqft*1.2)) & (df["bhk"] == bhk) & (df["bath"].between(bath-1, bath+1))]
        if len(similar) > 5:
            avg = similar["price"].mean()
            diff = ((price - avg) / avg) * 100
            if diff < -10:
                st.success(f"🟢 Underpriced by {abs(diff):.1f}% vs similar homes")
            elif diff <= 10:
                st.info("🟡 Fairly priced (close to market average)")
            else:
                st.warning(f"🔴 Overpriced by {diff:.1f}% vs similar homes")
            st.caption(f"Based on {len(similar)} similar properties")

            fig, ax = plt.subplots(figsize=(6, 3))
            ax.hist(similar["price"], bins=15, color="#3B82F6", alpha=0.7, edgecolor="white")
            ax.axvline(price, color="#EF4444", linestyle="dashed", linewidth=2, label="Your Price")
            ax.set_xlabel("Price (Lakhs)")
            ax.set_ylabel("Count")
            ax.set_title("Your Price vs Similar Properties")
            ax.legend()
            fig.tight_layout()
            st.pyplot(fig)

        # Property report
        with st.expander("📋 Property Report Card"):
            r1, r2 = st.columns(2)
            with r1:
                st.markdown(f"**Location:** {location}")
                st.markdown(f"**Area:** {sqft} sq.ft")
                st.markdown(f"**BHK:** {bhk}")
                st.markdown(f"**Bathrooms:** {bath}")
            with r2:
                st.markdown(f"**Balcony:** {balcony}")
                st.markdown(f"**Type:** {area_type}")
                st.markdown(f"**Status:** {is_ready}")
                st.markdown(f"**Price/sq.ft:** ₹ {price_inr/sqft:,.0f}")

# ==================== TAB 2: MODEL PERFORMANCE ====================
with tab2:
    st.subheader("📊 Model Accuracy Dashboard")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f'<div class="metric-card"><p>R² Score</p><h3>{best_metrics["test_r2"]*100:.1f}%</h3></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="metric-card"><p>MAE</p><h3>₹{best_metrics["test_mae"]:.1f}L</h3></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="metric-card"><p>RMSE</p><h3>₹{best_metrics["test_rmse"]:.1f}L</h3></div>', unsafe_allow_html=True)
    with m4:
        st.markdown(f'<div class="metric-card"><p>CV Score</p><h3>{best_metrics["cv_r2_mean"]*100:.1f}%</h3></div>', unsafe_allow_html=True)

    st.markdown(f"**Selected Model:** {best_model_name}")

    # Model comparison table
    st.subheader("🔍 All Models Comparison")
    comp_df = pd.DataFrame(comparison).T
    comp_df.index.name = "Model"
    comp_df = comp_df.rename(columns={"train_r2": "Train R²", "test_r2": "Test R²", "test_mae": "MAE (Lakhs)", "test_rmse": "RMSE (Lakhs)", "cv_r2_mean": "CV R² Mean", "cv_r2_std": "CV R² Std", "training_time": "Time (s)"})
    comp_df = comp_df.sort_values("Test R²", ascending=False)
    st.dataframe(comp_df.style.highlight_max(subset=["Test R²", "CV R² Mean"], color="#BBF7D0").highlight_min(subset=["MAE (Lakhs)", "RMSE (Lakhs)"], color="#BBF7D0"), use_container_width=True)

    # Model comparison chart
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        names = list(comparison.keys())
        r2_vals = [comparison[n]["test_r2"]*100 for n in names]
        colors = ["#059669" if n == best_model_name else "#3B82F6" for n in names]
        bars = ax.barh(names, r2_vals, color=colors, edgecolor="white", height=0.5)
        ax.set_xlabel("Test R² Score (%)")
        ax.set_title("Model Accuracy Comparison")
        for bar, val in zip(bars, r2_vals):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, f"{val:.1f}%", va="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)

    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        mae_vals = [comparison[n]["test_mae"] for n in names]
        colors2 = ["#059669" if n == best_model_name else "#F59E0B" for n in names]
        bars = ax.barh(names, mae_vals, color=colors2, edgecolor="white", height=0.5)
        ax.set_xlabel("MAE (Lakhs)")
        ax.set_title("Prediction Error Comparison")
        for bar, val in zip(bars, mae_vals):
            ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, f"₹{val:.1f}L", va="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)

    # Actual vs Predicted
    st.subheader("🎯 Actual vs Predicted Prices")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    y_t = np.array(pred_data["y_test"])
    y_p = np.array(pred_data["y_pred"])
    ax1.scatter(y_t, y_p, alpha=0.4, s=15, color="#3B82F6")
    lim = max(y_t.max(), y_p.max())
    ax1.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Perfect Prediction")
    ax1.set_xlabel("Actual Price (Lakhs)")
    ax1.set_ylabel("Predicted Price (Lakhs)")
    ax1.set_title("Actual vs Predicted")
    ax1.legend()
    residuals = y_t - y_p
    ax2.hist(residuals, bins=30, color="#8B5CF6", alpha=0.7, edgecolor="white")
    ax2.axvline(0, color="red", linestyle="dashed")
    ax2.set_xlabel("Residual (Actual - Predicted)")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Residual Distribution")
    fig.tight_layout()
    st.pyplot(fig)

    # Feature Importance
    st.subheader("⚡ Top 15 Feature Importance")
    top15 = feature_imp.head(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top15["feature"][::-1], top15["importance"][::-1], color="#3B82F6", edgecolor="white")
    ax.set_xlabel("Importance")
    ax.set_title("Top 15 Most Important Features")
    fig.tight_layout()
    st.pyplot(fig)

# ==================== TAB 3: ANALYTICS ====================
with tab3:
    st.subheader("📈 Property Analytics Dashboard")

    a1, a2 = st.columns(2)
    with a1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df["price"], bins=50, color="#3B82F6", alpha=0.7, edgecolor="white")
        ax.set_xlabel("Price (Lakhs)")
        ax.set_ylabel("Count")
        ax.set_title("Price Distribution")
        fig.tight_layout()
        st.pyplot(fig)

    with a2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(df["total_sqft"], df["price"], alpha=0.3, s=8, color="#8B5CF6")
        ax.set_xlabel("Total Sq.Ft")
        ax.set_ylabel("Price (Lakhs)")
        ax.set_title("Area vs Price")
        fig.tight_layout()
        st.pyplot(fig)

    # Top locations
    st.subheader("🏘️ Price Trends by Location")
    top_locs = df.groupby("location")["price"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    top_locs = top_locs[top_locs["count"] >= 10].head(20)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top_locs.index[::-1], top_locs["mean"][::-1], color="#059669", edgecolor="white")
    ax.set_xlabel("Average Price (Lakhs)")
    ax.set_title("Top 20 Locations by Average Price")
    fig.tight_layout()
    st.pyplot(fig)

    # BHK analysis
    b1, b2 = st.columns(2)
    with b1:
        fig, ax = plt.subplots(figsize=(6, 4))
        bhk_prices = df.groupby("bhk")["price"].mean()
        ax.bar(bhk_prices.index, bhk_prices.values, color="#F59E0B", edgecolor="white")
        ax.set_xlabel("BHK")
        ax.set_ylabel("Avg Price (Lakhs)")
        ax.set_title("Average Price by BHK")
        fig.tight_layout()
        st.pyplot(fig)
    with b2:
        fig, ax = plt.subplots(figsize=(6, 4))
        bhk_counts = df["bhk"].value_counts().sort_index()
        ax.bar(bhk_counts.index, bhk_counts.values, color="#EF4444", edgecolor="white")
        ax.set_xlabel("BHK")
        ax.set_ylabel("Count")
        ax.set_title("Number of Properties by BHK")
        fig.tight_layout()
        st.pyplot(fig)

    # Correlation heatmap
    st.subheader("🔗 Feature Correlation")
    num_cols = ["total_sqft", "bath", "bhk", "balcony", "price", "sqft_per_bhk"]
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, cmap="RdYlBu_r", center=0, fmt=".2f", ax=ax, square=True)
    ax.set_title("Feature Correlation Heatmap")
    fig.tight_layout()
    st.pyplot(fig)

# ==================== TAB 4: EMI CALCULATOR ====================
with tab4:
    st.subheader("💰 Home Loan EMI Calculator")
    st.markdown("Calculate your monthly EMI based on the predicted or custom price.")

    e1, e2, e3 = st.columns(3)
    with e1:
        loan_amt = st.number_input("Loan Amount (₹ Lakhs)", min_value=1.0, max_value=5000.0, value=80.0, step=5.0)
    with e2:
        rate = st.number_input("Interest Rate (%)", min_value=1.0, max_value=20.0, value=8.5, step=0.1)
    with e3:
        tenure = st.number_input("Tenure (Years)", min_value=1, max_value=30, value=20)

    if st.button("Calculate EMI", use_container_width=True):
        P = loan_amt * 100000
        r = rate / (12 * 100)
        n = tenure * 12
        emi = P * r * (1 + r)**n / ((1 + r)**n - 1)
        total = emi * n
        interest = total - P

        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown(f'<div class="metric-card"><p>Monthly EMI</p><h3>₹{emi:,.0f}</h3></div>', unsafe_allow_html=True)
        with e2:
            st.markdown(f'<div class="metric-card"><p>Total Payment</p><h3>₹{total/100000:,.1f}L</h3></div>', unsafe_allow_html=True)
        with e3:
            st.markdown(f'<div class="metric-card"><p>Total Interest</p><h3>₹{interest/100000:,.1f}L</h3></div>', unsafe_allow_html=True)

        # EMI breakdown chart
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.pie([P, interest], labels=["Principal", "Interest"], colors=["#3B82F6", "#EF4444"], autopct="%1.1f%%", startangle=90)
        ax1.set_title("Payment Breakdown")

        months = list(range(1, int(n) + 1))
        balance = []
        b = P
        for m in months:
            i_part = b * r
            p_part = emi - i_part
            b -= p_part
            balance.append(max(b, 0))
        ax2.fill_between(months, balance, color="#3B82F6", alpha=0.3)
        ax2.plot(months, balance, color="#1E3A8A", linewidth=1.5)
        ax2.set_xlabel("Month")
        ax2.set_ylabel("Outstanding Balance (₹)")
        ax2.set_title("Loan Amortization")
        fig.tight_layout()
        st.pyplot(fig)

# -------------------- FOOTER --------------------
st.markdown("---")
st.markdown("<center>Developed as part of Machine Learning (Data Science) Project | CS Engineering</center>", unsafe_allow_html=True)