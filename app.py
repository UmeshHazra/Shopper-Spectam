import streamlit as st
import pandas as pd
import plotly.express as px
from mlxtend.frequent_patterns import apriori, association_rules

# -----------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------
st.set_page_config(
    page_title="Shopper Spectrum Dashboard",
    page_icon="🛒",
    layout="wide"
)

# -----------------------------------------------------
# LOAD DATA
# -----------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("cleaned_data.csv")
    return df

df = load_data()

# -----------------------------------------------------
# COLUMN CHECK
# -----------------------------------------------------
required_columns = [
    'InvoiceNo',
    'Description',
    'Quantity',
    'InvoiceDate',
    'UnitPrice',
    'CustomerID',
    'Country'
]

missing_cols = [col for col in required_columns if col not in df.columns]

if len(missing_cols) > 0:
    st.error(f"Missing Columns: {missing_cols}")
    st.write("Available Columns:")
    st.write(df.columns.tolist())
    st.stop()

# -----------------------------------------------------
# DATA PREPARATION
# -----------------------------------------------------
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['Sales'] = df['Quantity'] * df['UnitPrice']

# Sidebar Filters
st.sidebar.header("Filters")

country_filter = st.sidebar.multiselect(
    "Select Country",
    options=df['Country'].unique(),
    default=df['Country'].unique()
)

df_filtered = df[df['Country'].isin(country_filter)]

# -----------------------------------------------------
# TITLE
# -----------------------------------------------------
st.title("🛒 Shopper Spectrum Dashboard")
st.markdown("### Customer Segmentation and Product Recommendation System")

# -----------------------------------------------------
# KPI SECTION
# -----------------------------------------------------
total_sales = round(df_filtered['Sales'].sum(), 2)
total_orders = df_filtered['InvoiceNo'].nunique()
total_customers = df_filtered['CustomerID'].nunique()
total_products = df_filtered['Description'].nunique()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"${total_sales:,.2f}")
col2.metric("Total Orders", total_orders)
col3.metric("Total Customers", total_customers)
col4.metric("Total Products", total_products)

st.divider()

# -----------------------------------------------------
# MONTHLY SALES TREND
# -----------------------------------------------------
st.subheader("📈 Monthly Sales Trend")

df_filtered['Month'] = df_filtered['InvoiceDate'].dt.to_period('M').astype(str)

monthly_sales = (
    df_filtered.groupby('Month')['Sales']
    .sum()
    .reset_index()
)

fig1 = px.line(
    monthly_sales,
    x='Month',
    y='Sales',
    markers=True,
    title="Monthly Sales Trend"
)

st.plotly_chart(fig1, use_container_width=True)

# -----------------------------------------------------
# TOP PRODUCTS
# -----------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("🏆 Top Selling Products")

    top_products = (
        df_filtered.groupby('Description')['Quantity']
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig2 = px.bar(
        top_products,
        x='Quantity',
        y='Description',
        orientation='h',
        title='Top 10 Products'
    )

    st.plotly_chart(fig2, use_container_width=True)

with col2:
    st.subheader("🌍 Country Wise Sales")

    country_sales = (
        df_filtered.groupby('Country')['Sales']
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig3 = px.bar(
        country_sales,
        x='Country',
        y='Sales',
        title='Top Countries by Sales'
    )

    st.plotly_chart(fig3, use_container_width=True)

# -----------------------------------------------------
# CUSTOMER SEGMENTATION
# -----------------------------------------------------
st.subheader("👥 Customer Segmentation (RFM Analysis)")

snapshot_date = df_filtered['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df_filtered.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'Sales': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

rfm['Segment'] = "Occasional"

rfm.loc[
    (rfm['Monetary'] >= rfm['Monetary'].quantile(.75)) &
    (rfm['Frequency'] >= rfm['Frequency'].quantile(.75)),
    'Segment'
] = 'High Value'

rfm.loc[
    (rfm['Frequency'] >= rfm['Frequency'].quantile(.50)),
    'Segment'
] = 'Regular'

rfm.loc[
    (rfm['Recency'] >= rfm['Recency'].quantile(.75)),
    'Segment'
] = 'At Risk'

segment_counts = (
    rfm['Segment']
    .value_counts()
    .reset_index()
)

segment_counts.columns = ['Segment', 'Count']

fig4 = px.pie(
    segment_counts,
    names='Segment',
    values='Count',
    title='Customer Segments Distribution'
)

st.plotly_chart(fig4, use_container_width=True)

# -----------------------------------------------------
# CUSTOMER SEGMENT FINDER
# -----------------------------------------------------
st.subheader("🔍 Customer Segment Finder")

col1, col2, col3 = st.columns(3)

with col1:
    recency = st.number_input("Recency", min_value=0, value=30)

with col2:
    frequency = st.number_input("Frequency", min_value=1, value=5)

with col3:
    monetary = st.number_input("Monetary", min_value=0.0, value=500.0)

if st.button("Find Segment"):

    if monetary > 1000 and frequency > 10:
        st.success("⭐ High Value Customer")

    elif recency > 150:
        st.warning("⚠️ At Risk Customer")

    elif frequency > 5:
        st.info("✅ Regular Customer")

    else:
        st.write("🛒 Occasional Customer")

# -----------------------------------------------------
# PRODUCT RECOMMENDATION
# -----------------------------------------------------
st.subheader("🎯 Product Recommendation System")

basket = (
    df_filtered.groupby(['InvoiceNo', 'Description'])['Quantity']
    .sum()
    .unstack()
    .fillna(0)
)

basket = basket.apply(lambda x: x > 0).astype(int)

frequent_items = apriori(
    basket,
    min_support=0.02,
    use_colnames=True
)

rules = association_rules(
    frequent_items,
    metric='lift',
    min_threshold=1
)

product_name = st.text_input(
    "Enter Product Name"
)

if product_name:

    recommendations = rules[
        rules['antecedents'].apply(
            lambda x: product_name in list(x)
        )
    ]

    if len(recommendations) > 0:
        st.success("Recommended Products")

        recommended_products = set()

        for items in recommendations['consequents']:
            for item in items:
                recommended_products.add(item)

        for item in recommended_products:
            st.write("✅", item)

    else:
        st.warning("No recommendations found.")

# -----------------------------------------------------
# RAW DATA
# -----------------------------------------------------
with st.expander("View Dataset"):
    st.dataframe(df_filtered)

# -----------------------------------------------------
# FOOTER
# -----------------------------------------------------
st.markdown("---")
st.markdown(
    "Developed for Shopper Spectrum Project | Customer Segmentation & Product Recommendation"
)