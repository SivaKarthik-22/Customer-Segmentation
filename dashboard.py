import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Page configuration
st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")
st.title("📊 Customer Segmentation Dashboard")

# Load and prepare data
@st.cache_data
def load_and_segment_data():
    df = pd.read_csv('data/customers.csv')
    
    # Feature selection and preprocessing
    selected_features = ['age', 'income', 'purchase_frequency', 'average_order_value', 'recency_days', 'annual_spend', 'gender', 'product_interest', 'loyalty_tier']
    numeric_features = ['age', 'income', 'purchase_frequency', 'average_order_value', 'recency_days', 'annual_spend']
    categorical_features = ['gender', 'product_interest', 'loyalty_tier']
    
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(drop='first', sparse_output=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ],
        remainder='drop'
    )
    
    pipeline = Pipeline(steps=[('preprocessor', preprocessor)])
    X = pipeline.fit_transform(df[selected_features])
    
    # Optimal clustering
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['segment'] = kmeans.fit_predict(X)
    
    return df, X, kmeans, pipeline

df, X, kmeans, pipeline = load_and_segment_data()

# Sidebar filters
st.sidebar.header("Filters")
selected_segment = st.sidebar.multiselect(
    "Select Customer Segments",
    options=sorted(df['segment'].unique()),
    default=sorted(df['segment'].unique())
)
filtered_df = df[df['segment'].isin(selected_segment)]

# Key metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Customers", len(filtered_df))
with col2:
    st.metric("Avg Annual Spend", f"${filtered_df['annual_spend'].mean():,.0f}")
with col3:
    st.metric("Avg Purchase Frequency", f"{filtered_df['purchase_frequency'].mean():.1f}")
with col4:
    st.metric("Avg Customer Age", f"{filtered_df['age'].mean():.0f}")

# Segment distribution
st.subheader("📈 Segment Distribution")
col1, col2 = st.columns(2)

with col1:
    segment_counts = df['segment'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = sns.color_palette("husl", len(segment_counts))
    ax.bar(segment_counts.index, segment_counts.values, color=colors)
    ax.set_xlabel("Segment")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Count by Segment")
    st.pyplot(fig)

with col2:
    fig, ax = plt.subplots(figsize=(8, 5))
    segment_spend = filtered_df.groupby('segment')['annual_spend'].mean().sort_index()
    colors_spend = sns.color_palette("husl", len(segment_spend))
    ax.bar(segment_spend.index, segment_spend.values, color=colors_spend)
    ax.set_xlabel("Segment")
    ax.set_ylabel("Average Annual Spend ($)")
    ax.set_title("Average Spend by Segment")
    st.pyplot(fig)

# PCA visualization
st.subheader("🎯 Customer Segments (PCA Visualization)")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
df['pca_1'] = X_pca[:, 0]
df['pca_2'] = X_pca[:, 1]

fig, ax = plt.subplots(figsize=(10, 7))
colors_map = {0: '#FF6B6B', 1: '#4ECDC4', 2: '#45B7D1', 3: '#FFA07A'}
for segment in sorted(df['segment'].unique()):
    mask = df['segment'] == segment
    ax.scatter(df[mask]['pca_1'], df[mask]['pca_2'], 
              label=f'Segment {segment}', s=100, alpha=0.7, 
              color=colors_map.get(segment, '#999999'), edgecolors='white', linewidth=0.5)
ax.set_xlabel(f"PCA 1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
ax.set_ylabel(f"PCA 2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
ax.set_title("Customer Segments - PCA Projection")
ax.legend()
ax.grid(True, alpha=0.3)
st.pyplot(fig)

# Segment profiles
st.subheader("👥 Segment Profiles")
profile_metrics = ['age', 'income', 'purchase_frequency', 'average_order_value', 'annual_spend', 'recency_days']
segment_profile = df.groupby('segment')[profile_metrics].mean().round(2)

st.dataframe(segment_profile, use_container_width=True)

# Behavior analysis
st.subheader("💡 Behavioral Insights")
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots(figsize=(9, 5))
    purchase_data = filtered_df.groupby('segment')['purchase_frequency'].mean().sort_index()
    ax.barh(purchase_data.index, purchase_data.values, color=sns.color_palette("husl", len(purchase_data)))
    ax.set_xlabel("Average Purchase Frequency")
    ax.set_ylabel("Segment")
    ax.set_title("Purchase Frequency by Segment")
    st.pyplot(fig)

with col2:
    fig, ax = plt.subplots(figsize=(9, 5))
    recency_data = filtered_df.groupby('segment')['recency_days'].mean().sort_index()
    ax.barh(recency_data.index, recency_data.values, color=sns.color_palette("husl", len(recency_data)))
    ax.set_xlabel("Average Days Since Last Purchase")
    ax.set_ylabel("Segment")
    ax.set_title("Recency by Segment")
    st.pyplot(fig)

# Product interest distribution
st.subheader("🛍️ Product Interest by Segment")
product_segment = pd.crosstab(df['segment'], df['product_interest'])
fig, ax = plt.subplots(figsize=(10, 5))
product_segment.plot(kind='bar', ax=ax, color=sns.color_palette("Set2"))
ax.set_xlabel("Segment")
ax.set_ylabel("Customer Count")
ax.set_title("Product Interest Distribution by Segment")
ax.legend(title="Product Interest", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
st.pyplot(fig)

# Loyalty tier distribution
st.subheader("⭐ Loyalty Tier Distribution")
loyalty_segment = pd.crosstab(df['segment'], df['loyalty_tier'])
fig, ax = plt.subplots(figsize=(10, 5))
loyalty_segment.plot(kind='bar', ax=ax, color=sns.color_palette("Set1"))
ax.set_xlabel("Segment")
ax.set_ylabel("Customer Count")
ax.set_title("Loyalty Tier Distribution by Segment")
ax.legend(title="Loyalty Tier", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
st.pyplot(fig)

# Data explorer
st.subheader("🔍 Data Explorer")
st.write(f"Showing {len(filtered_df)} customers")
st.dataframe(filtered_df, use_container_width=True)

# Summary statistics
st.subheader("📊 Summary Statistics")
st.write(filtered_df[profile_metrics].describe().round(2))
