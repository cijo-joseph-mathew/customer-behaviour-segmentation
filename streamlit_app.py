# ================================
# streamlit_app.py
# ================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from model import run_segmentation

# ---------------- UI ----------------
st.set_page_config(page_title="Customer Segmentation", layout="wide")
st.title("🛍️ Customer Segmentation App")

# Upload CSV file
uploaded_file = st.file_uploader("ecommerce_behaviour.csv", type="csv")

if uploaded_file:
    # Run segmentation
    df = run_segmentation(uploaded_file)

    # Show raw data
    st.subheader("Raw Data")
    st.dataframe(df.head(10))

    # Show segmented data
    st.subheader("Customer Segmentation Output")
    st.dataframe(df[['Customer ID', 'Segment', 'Marketing_Strategy']])

    # ---------------- Scatter Plot ----------------
    st.subheader("Customer Segmentation Visualization")
    fig, ax = plt.subplots(figsize=(10,6))
    sns.scatterplot(
        data=df,
        x='Annual Income',
        y='Time on Site',
        hue='Segment',
        palette='Set2',
        s=100,
        ax=ax
    )
    ax.set_title("Customer Segmentation using VoC")
    ax.set_xlabel("Annual Income")
    ax.set_ylabel("Time on Site")
    st.pyplot(fig)

    # Optionally download segmented CSV
    st.subheader("Download Segmented Data")
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download CSV",
        data=csv,
        file_name='segmented_customers.csv',
        mime='text/csv',
    )

else:
    st.info("Please upload a CSV file to get started.")
