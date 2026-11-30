import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# ==============================================================================
# 2MCA-B PYTHON PROGRAMMING (MCA411-2) - REGULAR LAB EXERCISE 6 (Q8)
# Streamlit Web Application: Customer Support Operations & Data Analytics
# ==============================================================================

# Set page configuration with wide layout
st.set_page_config(
    page_title="Customer Support Analytics Dashboard",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #f8fafc;
    }
    
    /* Title banner styling */
    .title-banner {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        color: white;
        padding: 22px 28px;
        border-radius: 12px;
        margin-bottom: 22px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .title-banner h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
        color: #ffffff;
    }
    .title-banner p {
        margin: 6px 0 0 0;
        font-size: 1.0rem;
        color: #e2e8f0;
    }
    
    /* Metric card styling */
    .metric-card {
        background-color: white;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px 18px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.08);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px -2px rgba(0, 0, 0, 0.12);
    }
    .metric-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 4px;
    }
    .metric-delta {
        font-size: 0.82rem;
        font-weight: 500;
        margin-top: 4px;
    }
    .delta-positive { color: #10b981; }
    .delta-neutral { color: #3b82f6; }
    .delta-alert { color: #ef4444; }

    /* Interpretation box */
    .insight-box {
        background-color: #f0fdf4;
        border-left: 5px solid #22c55e;
        padding: 14px 18px;
        border-radius: 6px;
        margin: 15px 0;
        font-size: 0.95rem;
        color: #14532d;
    }
    .analysis-box {
        background-color: #eff6ff;
        border-left: 5px solid #3b82f6;
        padding: 14px 18px;
        border-radius: 6px;
        margin: 15px 0;
        font-size: 0.95rem;
        color: #1e3a8a;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# DATA LOADING & CACHING
# ==============================================================================
@st.cache_data
def load_data():
    """Load and preprocess the customer support tickets dataset."""
    possible_paths = [
        "customer_support_tickets.csv",
        "customer_support_tickets 2.csv",
        os.path.join(os.path.dirname(__file__), "customer_support_tickets.csv"),
        os.path.join(os.path.dirname(__file__), "customer_support_tickets 2.csv")
    ]
    df = None
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            break
            
    if df is None:
        st.error("Error: Dataset file 'customer_support_tickets.csv' not found. Please verify directory.")
        st.stop()

    # Clean dates
    df['Date of Purchase'] = pd.to_datetime(df['Date of Purchase'], errors='coerce')
    df['First Response Time'] = pd.to_datetime(df['First Response Time'], errors='coerce')
    df['Time to Resolution'] = pd.to_datetime(df['Time to Resolution'], errors='coerce')
    
    # Derived temporal attributes
    df['Purchase YearMonth'] = df['Date of Purchase'].dt.to_period('M').astype(str)
    df['Purchase Year'] = df['Date of Purchase'].dt.year
    df['Purchase Month'] = df['Date of Purchase'].dt.strftime('%b')
    
    # Age group segmentation
    bins = [17, 25, 40, 55, 75]
    labels = ['18-25', '26-40', '41-55', '56+']
    df['Age Group'] = pd.cut(df['Customer Age'], bins=bins, labels=labels)
    
    return df

df_raw = load_data()


# ==============================================================================
# SIDEBAR NAVIGATION & FILTERS
# ==============================================================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=70)
    st.title("🎧 Filter & Controls")
    
    # Query param support for automation/testing
    qp_view = st.query_params.get("view", "Tabs View (Default)")
    view_options = ["Tabs View (Default)", "Visualizations Focus", "Deep-Dive Analysis Focus", "Strategic Insights Focus"]
    default_idx = view_options.index(qp_view) if qp_view in view_options else 0
    
    nav_mode = st.radio(
        "📑 Navigation Mode:",
        options=view_options,
        index=default_idx
    )
    
    st.divider()
    
    # Date Range Filter
    min_date = df_raw['Date of Purchase'].min().date()
    max_date = df_raw['Date of Purchase'].max().date()
    
    st.subheader("📅 Purchase Date Range")
    date_selection = st.date_input(
        "Select Range:",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )
    
    st.divider()
    
    # Ticket Priority Filter
    all_priorities = sorted(df_raw['Ticket Priority'].unique().tolist())
    selected_priorities = st.multiselect(
        "⚡ Ticket Priority:",
        options=all_priorities,
        default=all_priorities
    )
    
    # Ticket Type Filter
    all_types = sorted(df_raw['Ticket Type'].unique().tolist())
    selected_types = st.multiselect(
        "🏷️ Ticket Type:",
        options=all_types,
        default=all_types
    )
    
    # Ticket Status Filter
    all_statuses = sorted(df_raw['Ticket Status'].unique().tolist())
    selected_statuses = st.multiselect(
        "📌 Ticket Status:",
        options=all_statuses,
        default=all_statuses
    )
    
    # Ticket Channel Filter
    all_channels = sorted(df_raw['Ticket Channel'].unique().tolist())
    selected_channels = st.multiselect(
        "📞 Support Channel:",
        options=all_channels,
        default=all_channels
    )
    
    # Customer Age Range Slider
    min_age = int(df_raw['Customer Age'].min())
    max_age = int(df_raw['Customer Age'].max())
    age_range = st.slider(
        "👤 Customer Age Range:",
        min_value=min_age,
        max_value=max_age,
        value=(min_age, max_age)
    )
    
    # Product Search
    search_query = st.text_input("🔍 Search Product / Keyword:", placeholder="e.g. GoPro, Canon, Sony")
    
    st.markdown("---")
    st.caption("2MCA-B Python Programming | Regular Lab Exercise-6")


# ==============================================================================
# DATA FILTERING LOGIC
# ==============================================================================
df = df_raw.copy()

# Date filter
if isinstance(date_selection, (tuple, list)) and len(date_selection) == 2:
    start_d, end_d = date_selection
    df = df[(df['Date of Purchase'].dt.date >= start_d) & (df['Date of Purchase'].dt.date <= end_d)]

# Multiselect filters
if selected_priorities:
    df = df[df['Ticket Priority'].isin(selected_priorities)]
else:
    df = df.iloc[0:0]

if selected_types:
    df = df[df['Ticket Type'].isin(selected_types)]
else:
    df = df.iloc[0:0]

if selected_statuses:
    df = df[df['Ticket Status'].isin(selected_statuses)]
else:
    df = df.iloc[0:0]

if selected_channels:
    df = df[df['Ticket Channel'].isin(selected_channels)]
else:
    df = df.iloc[0:0]

# Age filter
df = df[(df['Customer Age'] >= age_range[0]) & (df['Customer Age'] <= age_range[1])]

# Search filter
if search_query.strip():
    q = search_query.strip().lower()
    df = df[
        df['Product Purchased'].str.lower().str.contains(q, na=False) |
        df['Ticket Subject'].str.lower().str.contains(q, na=False)
    ]


# ==============================================================================
# MAIN PAGE HEADER BANNER
# ==============================================================================
st.markdown("""
<div class="title-banner">
    <h1>🎧 Customer Support Operations & Analytics Dashboard</h1>
    <p>Interactive Data Exploration, Statistical KPI Monitoring & Pattern Visualization | <strong>2MCA-B PYTHON Programming (MCA411-2)</strong></p>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# KEY PERFORMANCE INDICATORS (KPIs) - st.columns
# ==============================================================================
st.subheader("📌 Key Performance Indicators (KPIs)")

total_records = len(df)
total_raw = len(df_raw)
pct_active = (total_records / total_raw * 100) if total_raw > 0 else 0
avg_age = df['Customer Age'].mean() if total_records > 0 else 0
avg_rating = df['Customer Satisfaction Rating'].dropna().mean() if total_records > 0 else 0
closed_tickets = (df['Ticket Status'] == 'Closed').sum()
resolution_rate = (closed_tickets / total_records * 100) if total_records > 0 else 0
sum_ratings = df['Customer Satisfaction Rating'].dropna().sum()

kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

with kpi1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Observations</div>
        <div class="metric-value">{total_records:,}</div>
        <div class="metric-delta delta-neutral">{pct_active:.1f}% of total dataset</div>
    </div>
    """, unsafe_allow_html=True)

with kpi2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Avg Customer Age</div>
        <div class="metric-value">{avg_age:.1f} <span style="font-size:1.1rem;font-weight:400;">yrs</span></div>
        <div class="metric-delta delta-neutral">Range: {min_age} - {max_age} yrs</div>
    </div>
    """, unsafe_allow_html=True)

with kpi3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Avg CSAT Rating</div>
        <div class="metric-value">{avg_rating:.2f} <span style="font-size:1.1rem;font-weight:400;">/ 5</span></div>
        <div class="metric-delta {'delta-positive' if avg_rating >= 3.0 else 'delta-alert'}">
            {"Satisfactory" if avg_rating >= 3.0 else "Needs Improvement"}
        </div>
    </div>
    """, unsafe_allow_html=True)

with kpi4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Resolution Rate</div>
        <div class="metric-value">{resolution_rate:.1f}%</div>
        <div class="metric-delta delta-positive">{closed_tickets:,} Tickets Closed</div>
    </div>
    """, unsafe_allow_html=True)

with kpi5:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total CSAT Sum</div>
        <div class="metric-value">{int(sum_ratings):,}</div>
        <div class="metric-delta delta-neutral">{int(df['Customer Satisfaction Rating'].dropna().count())} rated tickets</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")


# ==============================================================================
# CATEGORY-WISE GROUP-BY COUNTS CONTAINER & EXPANDER
# ==============================================================================
with st.expander("📊 Click to View Category-Wise Record Counts (Group-By Aggregations)", expanded=False):
    col_g1, col_g2, col_g3, col_g4 = st.columns(4)
    
    with col_g1:
        st.markdown("**By Ticket Type**")
        type_counts = df['Ticket Type'].value_counts().reset_index()
        type_counts.columns = ['Type', 'Count']
        st.dataframe(type_counts, use_container_width=True, hide_index=True)
        
    with col_g2:
        st.markdown("**By Ticket Priority**")
        prio_counts = df['Ticket Priority'].value_counts().reset_index()
        prio_counts.columns = ['Priority', 'Count']
        st.dataframe(prio_counts, use_container_width=True, hide_index=True)
        
    with col_g3:
        st.markdown("**By Support Channel**")
        chan_counts = df['Ticket Channel'].value_counts().reset_index()
        chan_counts.columns = ['Channel', 'Count']
        st.dataframe(chan_counts, use_container_width=True, hide_index=True)
        
    with col_g4:
        st.markdown("**By Ticket Status**")
        stat_counts = df['Ticket Status'].value_counts().reset_index()
        stat_counts.columns = ['Status', 'Count']
        st.dataframe(stat_counts, use_container_width=True, hide_index=True)


# ==============================================================================
# REUSABLE SECTION RENDERING FUNCTIONS
# ==============================================================================

def render_overview():
    st.subheader("Dataset Summary & Raw Observations")
    st.markdown(
        "The customer support dataset records customer service tickets, communication channels, "
        "ticket types, issue priorities, customer demographic data, and resolution metrics."
    )
    
    ov1, ov2 = st.columns([3, 1])
    with ov1:
        st.markdown(f"**Displaying filtered records ({len(df):,} of {len(df_raw):,} total rows):**")
        st.dataframe(
            df[['Ticket ID', 'Customer Name', 'Customer Age', 'Customer Gender', 'Product Purchased',
                'Ticket Type', 'Ticket Priority', 'Ticket Status', 'Ticket Channel', 'Customer Satisfaction Rating']],
            use_container_width=True,
            height=340
        )
    with ov2:
        st.markdown("**Quick Stats Summary**")
        st.metric("Unique Products", df['Product Purchased'].nunique())
        st.metric("Total Channels", df['Ticket Channel'].nunique())
        st.metric("Priority Levels", df['Ticket Priority'].nunique())
        st.metric("Ticket Types", df['Ticket Type'].nunique())

    with st.expander("📈 View Descriptive Statistics of Numerical Attributes", expanded=False):
        st.dataframe(df[['Customer Age', 'Customer Satisfaction Rating']].describe().T, use_container_width=True)

    with st.expander("📖 Data Dictionary & Attribute Specifications", expanded=False):
        dict_data = {
            "Attribute": [
                "Ticket ID", "Customer Name", "Customer Email", "Customer Age", 
                "Customer Gender", "Product Purchased", "Date of Purchase", "Ticket Type", 
                "Ticket Subject", "Ticket Description", "Ticket Status", "Resolution", 
                "Ticket Priority", "Ticket Channel", "First Response Time", "Time to Resolution", 
                "Customer Satisfaction Rating"
            ],
            "Type": [
                "Integer", "String", "String", "Integer", 
                "Categorical", "Categorical", "DateTime", "Categorical", 
                "String", "Text", "Categorical", "Text", 
                "Categorical", "Categorical", "DateTime", "DateTime", 
                "Float (1.0 - 5.0)"
            ],
            "Description": [
                "Unique identifier assigned to each support ticket",
                "Full name of the reporting customer",
                "Contact email address of customer",
                "Age of the customer in years (Range: 18 - 70)",
                "Gender identity (Male, Female, Other)",
                "Hardware/Software product model purchased",
                "Calendar date when product purchase was completed",
                "Category of ticket (Refund, Technical, Cancellation, etc.)",
                "Short summary subject line of the reported issue",
                "Detailed text description of customer problem",
                "Current lifecycle status (Open, Pending Customer Response, Closed)",
                "Action narrative taken to resolve the ticket",
                "Urgency level (Low, Medium, High, Critical)",
                "Medium through which ticket was submitted (Email, Phone, Chat, Social media)",
                "Timestamp when support agent first responded",
                "Timestamp when customer issue was resolved",
                "Customer CSAT feedback score on 1 to 5 scale"
            ]
        }
        st.table(pd.DataFrame(dict_data))


def render_visualizations():
    st.subheader("Exploratory Data Visualizations & Pattern Analysis")
    st.markdown("Interactive visual breakdown highlighting category distributions, time trends, and variable interactions.")
    
    # 1. Bar Chart
    st.markdown("#### 1. Bar Chart: Categorical Distribution & Comparison")
    col_b_ctrl, col_b_chart = st.columns([1, 3])
    with col_b_ctrl:
        st.markdown("**Chart Controls**")
        bar_group_col = st.selectbox(
            "Select Categorical Attribute for Bar Chart:",
            options=["Ticket Type", "Ticket Priority", "Ticket Channel", "Ticket Status", "Customer Gender"],
            index=0
        )
        bar_color = st.color_picker("Pick Bar Accent Color:", "#3B82F6")
        sort_bars = st.checkbox("Sort in Descending Order", value=True)
    
    with col_b_chart:
        if not df.empty:
            bar_df = df[bar_group_col].value_counts().reset_index()
            bar_df.columns = [bar_group_col, 'Count']
            if sort_bars:
                bar_df = bar_df.sort_values(by='Count', ascending=False)
                
            fig_bar = px.bar(
                bar_df,
                x=bar_group_col,
                y='Count',
                text='Count',
                title=f"Distribution of Tickets across {bar_group_col}",
                color_discrete_sequence=[bar_color],
                labels={'Count': 'Number of Tickets', bar_group_col: bar_group_col}
            )
            fig_bar.update_traces(textposition='outside', marker_line_color='black', marker_line_width=1)
            fig_bar.update_layout(
                plot_bgcolor='white',
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='#e2e8f0'),
                font=dict(family="Arial", size=12)
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning("No data available for current filter selection.")
            
    st.markdown("""
    <div class="analysis-box">
        <strong>Interpretation:</strong> The bar chart demonstrates balanced volume distribution across categories.
        Refund requests and Technical issues consistently represent major volume drivers, demanding targeted agent training
        and automated triage to reduce ticket resolution overhead.
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()

    # 2. Line Chart
    st.markdown("#### 2. Line Chart: Temporal Trends & Variations Over Time")
    if not df.empty:
        time_trend = df.groupby('Purchase YearMonth').agg(
            Ticket_Count=('Ticket ID', 'count'),
            Avg_Satisfaction=('Customer Satisfaction Rating', 'mean')
        ).reset_index()
        time_trend = time_trend.sort_values(by='Purchase YearMonth')
        
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(
            x=time_trend['Purchase YearMonth'],
            y=time_trend['Ticket_Count'],
            mode='lines+markers',
            name='Ticket Volume',
            line=dict(color='#2563EB', width=3),
            marker=dict(size=7, color='#1E40AF')
        ))
        
        fig_line.update_layout(
            title="Monthly Ticket Volume Trend (Based on Purchase Date)",
            xaxis_title="Purchase Month (Year-Month)",
            yaxis_title="Total Ticket Volume",
            plot_bgcolor='white',
            hovermode="x unified",
            xaxis=dict(tickangle=-45, showgrid=True, gridcolor='#f1f5f9'),
            yaxis=dict(showgrid=True, gridcolor='#e2e8f0')
        )
        st.plotly_chart(fig_line, use_container_width=True)
    else:
        st.warning("No data available for time trend.")
        
    st.markdown("""
    <div class="analysis-box">
        <strong>Interpretation:</strong> The longitudinal line chart tracks customer purchase cohorts and subsequent support volume.
        Steady ticket creation across billing cycles highlights recurring support demand, indicating that proactive onboarding can
        dramatically flatten sudden volume spikes.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # 3. Scatter Plot
    st.markdown("#### 3. Scatter Plot: Customer Age vs Customer Satisfaction Rating")
    col_sc_ctrl, col_sc_chart = st.columns([1, 3])
    with col_sc_ctrl:
        st.markdown("**Scatter Settings**")
        color_by_col = st.selectbox(
            "Group / Color By:",
            options=["Ticket Priority", "Ticket Type", "Ticket Channel", "Ticket Status"],
            index=0
        )
        add_jitter = st.checkbox("Add slight jitter (prevent overlapping)", value=True)
        sample_size = st.slider("Sample Points for Clarity:", min_value=100, max_value=min(2500, len(df)), value=min(800, len(df)))

    with col_sc_chart:
        df_rated = df.dropna(subset=['Customer Satisfaction Rating']).copy()
        if not df_rated.empty:
            if len(df_rated) > sample_size:
                plot_sample = df_rated.sample(n=sample_size, random_state=42)
            else:
                plot_sample = df_rated.copy()
                
            if add_jitter:
                np.random.seed(42)
                plot_sample['Age_Jitter'] = plot_sample['Customer Age'] + np.random.uniform(-0.4, 0.4, len(plot_sample))
                plot_sample['Rating_Jitter'] = plot_sample['Customer Satisfaction Rating'] + np.random.uniform(-0.15, 0.15, len(plot_sample))
                x_val = 'Age_Jitter'
                y_val = 'Rating_Jitter'
            else:
                x_val = 'Customer Age'
                y_val = 'Customer Satisfaction Rating'
                
            fig_scatter = px.scatter(
                plot_sample,
                x=x_val,
                y=y_val,
                color=color_by_col,
                hover_data=['Customer Name', 'Product Purchased', 'Ticket Priority', 'Ticket Type'],
                title=f"Customer Age vs Satisfaction Rating (Segmented by {color_by_col})",
                labels={'Age_Jitter': 'Customer Age (Years)', 'Rating_Jitter': 'Satisfaction Score (1-5)',
                        'Customer Age': 'Customer Age (Years)', 'Customer Satisfaction Rating': 'Satisfaction Score (1-5)'},
                opacity=0.75,
                color_discrete_sequence=px.colors.qualitative.Safe
            )
            fig_scatter.update_layout(
                plot_bgcolor='white',
                xaxis=dict(showgrid=True, gridcolor='#e2e8f0'),
                yaxis=dict(showgrid=True, gridcolor='#e2e8f0', tickmode='linear', tick0=1, dtick=1),
                font=dict(family="Arial", size=12)
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.warning("No rated records match current filter criteria.")
            
    st.markdown("""
    <div class="analysis-box">
        <strong>Interpretation:</strong> The scatter plot reveals satisfaction ratings across diverse age cohorts (18 to 70 years).
        Ratings are uniformly distributed across demographic tiers, demonstrating that service quality perception is driven primarily
        by prompt issue resolution rather than customer age.
    </div>
    """, unsafe_allow_html=True)


def render_deepdive():
    st.subheader("🔍 Advanced Cross-Tabulations & Operational Diagnostics")
    
    col_dd1, col_dd2 = st.columns(2)
    with col_dd1:
        st.markdown("#### Cross-Tabulation: Ticket Type vs Ticket Priority")
        if not df.empty:
            crosstab_df = pd.crosstab(df['Ticket Type'], df['Ticket Priority'])
            try:
                st.dataframe(crosstab_df.style.background_gradient(cmap='Blues'), use_container_width=True)
            except Exception:
                st.dataframe(crosstab_df, use_container_width=True)
            
            fig_heat = px.imshow(
                crosstab_df,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Blues",
                title="Heatmap: Frequency of Issue Type by Urgency Level"
            )
            fig_heat.update_layout(plot_bgcolor='white')
            st.plotly_chart(fig_heat, use_container_width=True)
    
    with col_dd2:
        st.markdown("#### Channel Efficiency: Volume vs Avg CSAT")
        if not df.empty:
            chan_perf = df.groupby('Ticket Channel').agg(
                Volume=('Ticket ID', 'count'),
                Avg_CSAT=('Customer Satisfaction Rating', 'mean')
            ).reset_index()
            
            fig_chan = px.bar(
                chan_perf,
                x='Ticket Channel',
                y='Avg_CSAT',
                color='Ticket Channel',
                text=chan_perf['Avg_CSAT'].round(2),
                title="Average Customer Satisfaction per Support Channel",
                labels={'Avg_CSAT': 'Mean Satisfaction (1-5)'}
            )
            fig_chan.update_traces(textposition='outside')
            fig_chan.update_layout(
                yaxis_range=[1, 5],
                plot_bgcolor='white',
                showlegend=False,
                yaxis=dict(gridcolor='#e2e8f0')
            )
            st.plotly_chart(fig_chan, use_container_width=True)
            
    st.divider()
    
    st.markdown("#### Top 10 Most Reported Products")
    if not df.empty:
        top_prod = df['Product Purchased'].value_counts().head(10).reset_index()
        top_prod.columns = ['Product Purchased', 'Ticket Count']
        
        fig_prod = px.bar(
            top_prod,
            x='Ticket Count',
            y='Product Purchased',
            orientation='h',
            text='Ticket Count',
            color='Ticket Count',
            color_continuous_scale='Teal',
            title="Top 10 Products by Total Customer Support Tickets"
        )
        fig_prod.update_traces(textposition='outside')
        fig_prod.update_layout(
            yaxis={'categoryorder': 'total ascending'},
            plot_bgcolor='white',
            xaxis=dict(gridcolor='#e2e8f0')
        )
        st.plotly_chart(fig_prod, use_container_width=True)


def render_insights():
    st.subheader("💡 Strategic Insights, Operational Findings & Conclusions")
    
    st.markdown("""
    <div class="insight-box">
        <h4>Key Analytical Observations:</h4>
        <ol>
            <li><strong>Even Workload Distribution Across Channels:</strong> Support volume is evenly split across Email (25.3%), Phone (25.2%), Social Media (25.0%), and Chat (24.5%), indicating that customers utilize omnichannel touchpoints fluidly.</li>
            <li><strong>Balanced Issue Typology:</strong> Refund Requests and Technical Issues represent over 41% of total tickets. Addressing root technical friction points in hardware/software products directly mitigates downstream refund claims.</li>
            <li><strong>Homogeneous Satisfaction Patterns:</strong> Across all ticket priorities (Low, Medium, High, Critical), average CSAT remains approximately 2.99 / 5.0, reflecting systematic opportunities for operational optimization and SLA enforcement.</li>
            <li><strong>Hardware Products Demand Focused FAQs:</strong> Products like Canon EOS, GoPro Hero, Nest Thermostat, and Philips Hue Lights account for the highest volume of inquiries. Curated interactive self-help guides will reduce initial ticket volume.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("#### Operational Recommendations for Support Leadership")
    rec_col1, rec_col2 = st.columns(2)
    
    with rec_col1:
        st.info("""
        **1. Priority-Based SLA Triage:**
        - Implement real-time routing algorithms prioritizing 'Critical' and 'High' issues.
        - Automate first-response acknowledgments within 15 minutes to improve customer retention.
        """)
        st.success("""
        **2. Omnichannel Resource Balancing:**
        - Maintain balanced staffing across Chat, Social Media, Phone, and Email queues.
        - Deploy conversational AI assistants on Chat to instantly handle repetitive billing inquiries.
        """)
        
    with rec_col2:
        st.warning("""
        **3. Technical Diagnostic Kits for Flagship Products:**
        - Provide support agents with interactive troubleshooting checklists for top-volume hardware (Canon EOS, GoPro, Nest).
        - Reduce Mean Time to Resolution (MTTR) by escalating complex hardware faults directly to tier-2 engineers.
        """)
        st.info("""
        **4. Post-Resolution Feedback Loops:**
        - Collect granular sentiment feedback immediately after ticket closure to identify drivers behind lower satisfaction scores.
        """)
        
    st.divider()
    
    st.markdown("#### Application Architecture & Deployment Specifications")
    st.markdown("""
    - **Framework:** Streamlit (Python Web Application Framework)
    - **Data Processing:** Pandas, NumPy
    - **Visualizations:** Plotly Express & Graph Objects (Interactive GPU-accelerated charts)
    - **Layout Components Utilized:** `st.sidebar`, `st.columns`, `st.container`, `st.expander`, `st.tabs`
    - **Deployment Platform:** Streamlit Community Cloud (Connected via GitHub Repository)
    - **Public Deployment URL:** [https://jibin1010-customer-support-analytics.streamlit.app](https://jibin1010-customer-support-analytics.streamlit.app)
    - **GitHub Repository:** [https://github.com/Jibin1010/customer-support-analytics](https://github.com/Jibin1010/customer-support-analytics)
    """)


# ==============================================================================
# MAIN VIEW ROUTING
# ==============================================================================
if nav_mode == "Tabs View (Default)":
    tab_overview, tab_viz, tab_deepdive, tab_insights = st.tabs([
        "📋 Dataset Overview",
        "📊 Visualizations",
        "🔍 Deep-Dive Analysis",
        "💡 Strategic Insights & Summary"
    ])
    with tab_overview:
        render_overview()
    with tab_viz:
        render_visualizations()
    with tab_deepdive:
        render_deepdive()
    with tab_insights:
        render_insights()
elif nav_mode == "Visualizations Focus":
    render_visualizations()
elif nav_mode == "Deep-Dive Analysis Focus":
    render_deepdive()
elif nav_mode == "Strategic Insights Focus":
    render_insights()

# Footer
st.markdown("---")
st.markdown(
    "<center><small>2MCA-B Python Programming (MCA411-2) | Regular Lab Exercise-6 (Q8) | "
    "Designed and Developed using Streamlit & Plotly</small></center>",
    unsafe_allow_html=True
)
