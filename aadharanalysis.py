import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import glob
import os
warnings.filterwarnings('ignore')

# Base directory: folder where this script lives
# Using this ensures CSV paths work correctly regardless of the
# working directory from which the script is executed.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Dataset folder paths
DEMO_FOLDER  = os.path.join(DATA_DIR, "api_data_aadhar_demographic")
ENROL_FOLDER = os.path.join(DATA_DIR, "api_data_aadhar_enrolment")
BIO_FOLDER   = os.path.join(DATA_DIR, "api_data_aadhar_biometric")

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 8)
plt.rcParams['font.size'] = 10

print("="*80)
print("COMPREHENSIVE AADHAAR ANALYSIS")
print("Demographic Updates | Enrolments | Biometric Updates")
print("="*80)

# ============================================================================
# SECTION 1: DATA LOADING - HANDLE MULTIPLE FILES
# ============================================================================

def load_multiple_files(file_pattern, dataset_name):
    """
    Load multiple CSV files and combine them
    
    Parameters:
    file_pattern (str): Pattern like "data/folder/*.csv"
    dataset_name (str): Name for logging
    
    Returns:
    pd.DataFrame: Combined dataset
    """
    print(f"\n{'='*80}")
    print(f"LOADING {dataset_name.upper()} DATA")
    print(f"{'='*80}")
    
    files = glob.glob(file_pattern)
    if not files:
        print(f"⚠️  No files found matching pattern: {file_pattern}")
        return None
    
    print(f"Found {len(files)} files:")
    for f in files:
        print(f"  • {os.path.basename(f)}")
    
    dfs = []
    total_rows = 0
    
    for file in files:
        try:
            df_chunk = pd.read_csv(file)
            rows = len(df_chunk)
            total_rows += rows
            dfs.append(df_chunk)
            print(f"  ✓ Loaded {os.path.basename(file)}: {rows:,} rows")
        except Exception as e:
            print(f"  ✗ Error loading {os.path.basename(file)}: {str(e)}")
    
    if not dfs:
        print(f"❌ No data loaded for {dataset_name}")
        return None
    
    combined_df = pd.concat(dfs, ignore_index=True)
    print(f"\n✅ Combined {dataset_name}: {len(combined_df):,} rows, {len(combined_df.columns)} columns")
    print(f"   Columns: {list(combined_df.columns)}")
    
    return combined_df

def load_all_datasets():
    """
    Load all three datasets: demographic, enrolment, biometric
    """
    print("\n" + "="*80)
    print("STEP 1: LOADING ALL DATASETS")
    print("="*80)
    
    # Load demographic data  (api_data_aadhar_demographic/)
    demo_df = load_multiple_files(
        os.path.join(DEMO_FOLDER, "api_data_aadhar_demographic_*.csv"),
        "Demographic Updates"
    )

    # Load enrolment data  (api_data_aadhar_enrolment/)
    enrol_df = load_multiple_files(
        os.path.join(ENROL_FOLDER, "api_data_aadhar_enrolment_*.csv"),
        "Enrolments"
    )

    # Load biometric data  (api_data_aadhar_biometric/)
    bio_df = load_multiple_files(
        os.path.join(BIO_FOLDER, "api_data_aadhar_biometric_*.csv"),
        "Biometric Updates"
    )
    
    return demo_df, enrol_df, bio_df

# ============================================================================
# SECTION 2: DATA EXPLORATION
# ============================================================================

def explore_dataset(df, dataset_name):
    """
    Comprehensive exploration of a single dataset
    """
    if df is None:
        print(f"\n⚠️  {dataset_name} not available for exploration")
        return
    
    print(f"\n{'='*80}")
    print(f"EXPLORING {dataset_name.upper()}")
    print(f"{'='*80}")
    
    # Basic info
    print(f"\n📊 Dataset Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    
    print(f"\n📋 Column Information:")
    print(df.dtypes)
    
    # Missing values
    print(f"\n🔍 Missing Values:")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({
        'Missing': missing,
        'Percentage': missing_pct
    })
    print(missing_df[missing_df['Missing'] > 0])
    
    # Date range
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y', errors='coerce')
        print(f"\n📅 Date Range:")
        print(f"   From: {df['date'].min()}")
        print(f"   To: {df['date'].max()}")
        print(f"   Duration: {(df['date'].max() - df['date'].min()).days} days")
    
    # Geographic coverage
    if 'state' in df.columns:
        print(f"\n🗺️  Geographic Coverage:")
        print(f"   States: {df['state'].nunique()}")
        if 'district' in df.columns:
            print(f"   Districts: {df['district'].nunique()}")
        if 'pincode' in df.columns:
            print(f"   Pincodes: {df['pincode'].nunique()}")
    
    # Age columns summary
    age_cols = [col for col in df.columns if 'age' in col.lower()]
    if age_cols:
        print(f"\n👥 Age-Related Columns: {age_cols}")
        for col in age_cols:
            if df[col].dtype in ['int64', 'float64']:
                total = df[col].sum()
                print(f"   {col}: {total:,.0f} total")
    
    # Sample data
    print(f"\n📄 Sample Records (First 3):")
    print(df.head(3))
    
    return df

# ============================================================================
# SECTION 3: DATA CLEANING AND PREPROCESSING
# ============================================================================

def clean_dataset(df, dataset_name):
    """
    Clean and preprocess a single dataset
    """
    if df is None:
        return None
    
    print(f"\n{'='*80}")
    print(f"CLEANING {dataset_name.upper()}")
    print(f"{'='*80}")
    
    df_clean = df.copy()
    initial_rows = len(df_clean)
    
    # Convert date
    if 'date' in df_clean.columns:
        df_clean['date'] = pd.to_datetime(df_clean['date'], errors='coerce')
        date_nulls = df_clean['date'].isnull().sum()
        if date_nulls > 0:
            print(f"⚠️  Removed {date_nulls} records with invalid dates")
            df_clean = df_clean.dropna(subset=['date'])
    
    # Handle missing geographic data
    for col in ['state', 'district']:
        if col in df_clean.columns:
            before = df_clean[col].isnull().sum()
            df_clean = df_clean.dropna(subset=[col])
            removed = before - df_clean[col].isnull().sum()
            if removed > 0:
                print(f"✓ Removed {removed} rows with missing {col}")
    
    # Fill missing pincodes
    if 'pincode' in df_clean.columns:
        nulls = df_clean['pincode'].isnull().sum()
        if nulls > 0:
            df_clean['pincode'] = df_clean['pincode'].fillna('Unknown')
            print(f"✓ Filled {nulls} missing pincodes")
    
    # Clean age columns
    age_cols = [col for col in df_clean.columns if 'age' in col.lower()]
    for col in age_cols:
        if col in df_clean.columns:
            # Fill nulls and handle negatives
            nulls = df_clean[col].isnull().sum()
            if nulls > 0:
                df_clean[col] = df_clean[col].fillna(0)
            
            # Convert to numeric
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0)
            df_clean[col] = df_clean[col].clip(lower=0).astype(int)
    
    # Standardize text columns
    if 'state' in df_clean.columns:
        df_clean['state'] = df_clean['state'].str.strip().str.title()
    if 'district' in df_clean.columns:
        df_clean['district'] = df_clean['district'].str.strip().str.title()
    
    # Remove duplicates
    duplicates = df_clean.duplicated().sum()
    if duplicates > 0:
        df_clean = df_clean.drop_duplicates()
        print(f"✓ Removed {duplicates} duplicates")
    
    # Calculate total for age columns
    age_cols = [col for col in df_clean.columns if 'age' in col.lower()]
    if len(age_cols) >= 2:
        df_clean['total_records'] = df_clean[age_cols].sum(axis=1)
        # Remove zero records
        zeros = (df_clean['total_records'] == 0).sum()
        if zeros > 0:
            df_clean = df_clean[df_clean['total_records'] > 0]
            print(f"✓ Removed {zeros} zero-record entries")
    
    # Add temporal features
    if 'date' in df_clean.columns:
        df_clean['year'] = df_clean['date'].dt.year
        df_clean['month'] = df_clean['date'].dt.month
        df_clean['quarter'] = df_clean['date'].dt.quarter
        df_clean['month_name'] = df_clean['date'].dt.month_name()
        df_clean['day_name'] = df_clean['date'].dt.day_name()
        df_clean['day_of_week'] = df_clean['date'].dt.dayofweek
        df_clean['is_weekend'] = df_clean['day_of_week'].isin([5, 6])
        print(f"✓ Added temporal features")
    
    print(f"\n📊 Cleaning Summary:")
    print(f"   Initial: {initial_rows:,} rows")
    print(f"   Final: {len(df_clean):,} rows")
    print(f"   Removed: {initial_rows - len(df_clean):,} ({(initial_rows - len(df_clean))/initial_rows*100:.2f}%)")
    
    return df_clean

# ============================================================================
# SECTION 4: COMPARATIVE ANALYSIS - DEMO VS ENROL VS BIO
# ============================================================================

def comparative_analysis(demo_df, enrol_df, bio_df):
    """Compare patterns across demographic, enrolment, and biometric datasets"""
    print(f"\n{'='*80}")
    print("COMPARATIVE ANALYSIS: DEMOGRAPHIC vs ENROLMENT vs BIOMETRIC")
    print(f"{'='*80}")
    
    # Create comparison summary
    datasets = {
        'Demographic Updates': demo_df,
        'Enrolments': enrol_df,
        'Biometric Updates': bio_df
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    
    # 1. Total Volume Comparison
    ax1 = axes[0, 0]
    volumes = {}
    for name, df in datasets.items():
        if df is not None and 'total_records' in df.columns:
            volumes[name] = df['total_records'].sum()
    
    if volumes:
        bars = ax1.bar(range(len(volumes)), volumes.values(), 
                       color=['#2E86AB', '#A23B72', '#F18F01'], alpha=0.8)
        ax1.set_xticks(range(len(volumes)))
        ax1.set_xticklabels(volumes.keys(), rotation=15, ha='right')
        ax1.set_ylabel('Total Records', fontsize=12)
        ax1.set_title('Total Volume Comparison', fontsize=14, fontweight='bold')
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, (name, val) in enumerate(volumes.items()):
            ax1.text(i, val, f'{val:,.0f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Temporal Trends Comparison
    ax2 = axes[0, 1]
    for name, df in datasets.items():
        if df is not None and 'date' in df.columns and 'total_records' in df.columns:
            monthly = df.groupby(df['date'].dt.to_period('M'))['total_records'].sum()
            monthly.index = monthly.index.to_timestamp()
            ax2.plot(monthly.index, monthly.values, marker='o', 
                    linewidth=2, label=name, alpha=0.7)
    
    ax2.set_xlabel('Date', fontsize=11)
    ax2.set_ylabel('Monthly Records', fontsize=11)
    ax2.set_title('Temporal Trends Comparison', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 3. Top States Comparison
    ax3 = axes[1, 0]
    state_data = {}
    for name, df in datasets.items():
        if df is not None and 'state' in df.columns and 'total_records' in df.columns:
            top_states = df.groupby('state')['total_records'].sum().nlargest(10)
            state_data[name] = top_states
    
    if state_data:
        # Get union of top states
        all_states = set()
        for states in state_data.values():
            all_states.update(states.index[:5])  # Top 5 from each
        all_states = sorted(list(all_states))[:10]
        
        x = np.arange(len(all_states))
        width = 0.25
        
        for i, (name, states) in enumerate(state_data.items()):
            values = [states.get(state, 0) for state in all_states]
            ax3.barh([j + i*width for j in x], values, width, 
                    label=name, alpha=0.8)
        
        ax3.set_yticks([j + width for j in x])
        ax3.set_yticklabels(all_states, fontsize=9)
        ax3.set_xlabel('Total Records', fontsize=11)
        ax3.set_title('Top States Comparison', fontsize=14, fontweight='bold')
        ax3.legend(fontsize=9)
        ax3.grid(axis='x', alpha=0.3)
    
    # 4. Age Group Distribution Comparison (FIXED)
    ax4 = axes[1, 1]
    
    # Create standardized age categories for comparison
    age_data = {}
    
    # For Demographic Updates: demo_age_5_17, demo_age_17_
    if demo_df is not None:
        age_data['Demographic Updates'] = {
            '5-17': demo_df['demo_age_5_17'].sum() if 'demo_age_5_17' in demo_df.columns else 0,
            '18+': demo_df['demo_age_17_'].sum() if 'demo_age_17_' in demo_df.columns else 0
        }
    
    # For Enrolments: age_0_5, age_5_17, age_18_greater
    if enrol_df is not None:
        age_data['Enrolments'] = {
            '0-5': enrol_df['age_0_5'].sum() if 'age_0_5' in enrol_df.columns else 0,
            '5-17': enrol_df['age_5_17'].sum() if 'age_5_17' in enrol_df.columns else 0,
            '18+': enrol_df['age_18_greater'].sum() if 'age_18_greater' in enrol_df.columns else 0
        }
    
    # For Biometric Updates: bio_age_5_17, bio_age_17_
    if bio_df is not None:
        age_data['Biometric Updates'] = {
            '5-17': bio_df['bio_age_5_17'].sum() if 'bio_age_5_17' in bio_df.columns else 0,
            '18+': bio_df['bio_age_17_'].sum() if 'bio_age_17_' in bio_df.columns else 0
        }
    
    if age_data:
        # Get all unique age groups
        all_age_groups = set()
        for dataset_ages in age_data.values():
            all_age_groups.update(dataset_ages.keys())
        all_age_groups = sorted(list(all_age_groups))
        
        x = np.arange(len(all_age_groups))
        width = 0.25
        colors = ['#2E86AB', '#A23B72', '#F18F01']
        
        for i, (name, ages) in enumerate(age_data.items()):
            values = [ages.get(age_group, 0) for age_group in all_age_groups]
            ax4.bar(x + i*width, values, width, label=name, 
                   color=colors[i], alpha=0.8)
        
        ax4.set_xticks(x + width)
        ax4.set_xticklabels(all_age_groups, fontsize=10)
        ax4.set_ylabel('Total Records', fontsize=11)
        ax4.set_title('Age Group Distribution Comparison', fontsize=14, fontweight='bold')
        ax4.legend(fontsize=9)
        ax4.grid(axis='y', alpha=0.3)
    
    plt.suptitle('Comparative Analysis: Demographic vs Enrolment vs Biometric', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('comparative_analysis.png', dpi=300, bbox_inches='tight')
    print("\n✅ Comparative analysis saved as 'comparative_analysis.png'")
    plt.show()
    
    # Print summary statistics
    print(f"\n📊 Summary Statistics:")
    for name, df in datasets.items():
        if df is not None:
            print(f"\n{name}:")
            print(f"   Total records: {len(df):,}")
            if 'total_records' in df.columns:
                print(f"   Sum of all entries: {df['total_records'].sum():,.0f}")
            if 'date' in df.columns:
                print(f"   Date range: {df['date'].min().date()} to {df['date'].max().date()}")
            if 'state' in df.columns:
                print(f"   States covered: {df['state'].nunique()}")

# ============================================================================
# SECTION 5: DETAILED ANALYSIS FOR EACH DATASET
# ============================================================================

def analyze_single_dataset(df, dataset_name, color_primary='#2E86AB'):
    """
    Detailed analysis for a single dataset
    """
    if df is None:
        print(f"\n⚠️  {dataset_name} not available for analysis")
        return
    
    print(f"\n{'='*80}")
    print(f"DETAILED ANALYSIS: {dataset_name.upper()}")
    print(f"{'='*80}")
    
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)
    
    # 1. Temporal Trend
    if 'date' in df.columns and 'total_records' in df.columns:
        ax1 = fig.add_subplot(gs[0, :])
        daily = df.groupby('date')['total_records'].sum().reset_index()
        daily['MA_7'] = daily['total_records'].rolling(window=7).mean()
        
        ax1.plot(daily['date'], daily['total_records'], linewidth=1, 
                alpha=0.6, color=color_primary, label='Daily')
        ax1.plot(daily['date'], daily['MA_7'], linewidth=2.5, 
                color='#C73E1D', label='7-Day MA')
        ax1.set_title(f'{dataset_name} - Daily Trends', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Records', fontsize=11)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
    
    # 2. Top States
    if 'state' in df.columns and 'total_records' in df.columns:
        ax2 = fig.add_subplot(gs[1, 0])
        top_states = df.groupby('state')['total_records'].sum().nlargest(15).sort_values()
        ax2.barh(range(len(top_states)), top_states.values, color=color_primary, alpha=0.8)
        ax2.set_yticks(range(len(top_states)))
        ax2.set_yticklabels(top_states.index, fontsize=8)
        ax2.set_xlabel('Records', fontsize=10)
        ax2.set_title('Top 15 States', fontsize=12, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
    
    # 3. Monthly Pattern
    if 'month_name' in df.columns and 'total_records' in df.columns:
        ax3 = fig.add_subplot(gs[1, 1])
        month_order = ['January', 'February', 'March', 'April', 'May', 'June',
                      'July', 'August', 'September', 'October', 'November', 'December']
        monthly = df.groupby('month_name')['total_records'].sum().reindex(month_order, fill_value=0)
        ax3.bar(range(12), monthly.values, color=color_primary, alpha=0.8)
        ax3.set_xticks(range(12))
        ax3.set_xticklabels([m[:3] for m in month_order], fontsize=9, rotation=45)
        ax3.set_ylabel('Records', fontsize=10)
        ax3.set_title('Monthly Pattern', fontsize=12, fontweight='bold')
        ax3.grid(axis='y', alpha=0.3)
    
    # 4. Age Distribution (if applicable)
    age_cols = [col for col in df.columns if 'age' in col.lower() and col != 'total_records']
    if len(age_cols) >= 2:
        ax4 = fig.add_subplot(gs[1, 2])
        age_totals = {col.replace('_', ' ').title(): df[col].sum() for col in age_cols}
        colors = ['#F18F01', '#C73E1D', color_primary][:len(age_totals)]
        wedges, texts, autotexts = ax4.pie(age_totals.values(), labels=age_totals.keys(),
                                            autopct='%1.1f%%', startangle=90, colors=colors)
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        ax4.set_title('Age Distribution', fontsize=12, fontweight='bold')
    
    # 5. Top Districts
    if 'district' in df.columns and 'total_records' in df.columns:
        ax5 = fig.add_subplot(gs[2, 0])
        top_districts = df.groupby('district')['total_records'].sum().nlargest(20).sort_values()
        ax5.barh(range(len(top_districts)), top_districts.values, color='#A23B72', alpha=0.8)
        ax5.set_yticks(range(len(top_districts)))
        ax5.set_yticklabels(top_districts.index, fontsize=7)
        ax5.set_xlabel('Records', fontsize=10)
        ax5.set_title('Top 20 Districts', fontsize=12, fontweight='bold')
        ax5.grid(axis='x', alpha=0.3)
    
    # 6. Day of Week Pattern
    if 'day_name' in df.columns and 'total_records' in df.columns:
        ax6 = fig.add_subplot(gs[2, 1])
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        daily_pattern = df.groupby('day_name')['total_records'].sum().reindex(day_order, fill_value=0)
        colors_dow = [color_primary if day not in ['Saturday', 'Sunday'] else '#F18F01' 
                     for day in day_order]
        ax6.bar(range(7), daily_pattern.values, color=colors_dow, alpha=0.8)
        ax6.set_xticks(range(7))
        ax6.set_xticklabels([d[:3] for d in day_order], fontsize=9)
        ax6.set_ylabel('Records', fontsize=10)
        ax6.set_title('Day of Week Pattern', fontsize=12, fontweight='bold')
        ax6.grid(axis='y', alpha=0.3)
    
    # 7. Quarterly Trends
    if 'quarter' in df.columns and 'total_records' in df.columns:
        ax7 = fig.add_subplot(gs[2, 2])
        quarterly = df.groupby('quarter')['total_records'].sum()
        ax7.bar(quarterly.index, quarterly.values, color='#C73E1D', alpha=0.8)
        ax7.set_xlabel('Quarter', fontsize=10)
        ax7.set_ylabel('Records', fontsize=10)
        ax7.set_title('Quarterly Distribution', fontsize=12, fontweight='bold')
        ax7.set_xticks(quarterly.index)
        ax7.set_xticklabels([f'Q{q}' for q in quarterly.index])
        ax7.grid(axis='y', alpha=0.3)
    
    plt.suptitle(f'Detailed Analysis - {dataset_name}', fontsize=16, fontweight='bold')
    plt.savefig(f'{dataset_name.lower().replace(" ", "_")}_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved {dataset_name.lower().replace(' ', '_')}_analysis.png")
    plt.show()

# ============================================================================
# SECTION 6: KEY INSIGHTS GENERATION
# ============================================================================

def generate_comprehensive_insights(demo_df, enrol_df, bio_df):
    """
    Generate insights from all three datasets
    """
    print(f"\n{'='*80}")
    print("KEY INSIGHTS & RECOMMENDATIONS")
    print(f"{'='*80}")
    
    insights = []
    recommendations = []
    
    # Insight 1: Dataset volumes
    volumes = {}
    if demo_df is not None and 'total_records' in demo_df.columns:
        volumes['Demographic'] = demo_df['total_records'].sum()
    if enrol_df is not None and 'total_records' in enrol_df.columns:
        volumes['Enrolment'] = enrol_df['total_records'].sum()
    if bio_df is not None and 'total_records' in bio_df.columns:
        volumes['Biometric'] = bio_df['total_records'].sum()
    
    if len(volumes) > 1:
        insights.append(f"📊 Volume Comparison:")
        for name, vol in volumes.items():
            insights.append(f"   • {name}: {vol:,.0f} records")
        
        # Compare enrolment vs updates
        if 'Enrolment' in volumes and 'Demographic' in volumes:
            update_rate = (volumes['Demographic'] / volumes['Enrolment'] * 100)
            insights.append(f"   • Update Rate: {update_rate:.1f}% of enrolments have demographic updates")
            if update_rate < 30:
                recommendations.append("⚠️ Low update rate - Launch awareness campaign on importance of keeping Aadhaar current")
    
    # Insight 2: Temporal patterns
    for name, df in [('Demographic', demo_df), ('Enrolment', enrol_df), ('Biometric', bio_df)]:
        if df is not None and 'month' in df.columns:
            monthly = df.groupby('month')['total_records'].sum()
            peak_month = monthly.idxmax()
            low_month = monthly.idxmin()
            variation = ((monthly.max() - monthly.min()) / monthly.mean() * 100)
            
            month_names = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May', 6:'Jun',
                          7:'Jul', 8:'Aug', 9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'}
            
            insights.append(f"📅 {name} Seasonality: Peak in {month_names[peak_month]}, Low in {month_names[low_month]} ({variation:.0f}% variation)")
    
    # Insight 3: Geographic concentration
    for name, df in [('Demographic', demo_df), ('Enrolment', enrol_df), ('Biometric', bio_df)]:
        if df is not None and 'state' in df.columns:
            state_totals = df.groupby('state')['total_records'].sum()
            top_5_pct = (state_totals.nlargest(5).sum() / state_totals.sum() * 100)
            insights.append(f"🗺️ {name} Concentration: Top 5 states = {top_5_pct:.1f}%")
            
            if top_5_pct > 60:
                recommendations.append(f"🎯 {name} highly concentrated - Target bottom 15 states for expansion")
    
    # Insight 4: Age group patterns (if available)
    for name, df in [('Demographic', demo_df), ('Enrolment', enrol_df), ('Biometric', bio_df)]:
        if df is not None:
            age_cols = [col for col in df.columns if 'age' in col.lower() and col != 'total_records']
            if len(age_cols) >= 2:
                age_totals = {col: df[col].sum() for col in age_cols}
                total = sum(age_totals.values())
                insights.append(f"👥 {name} Age Distribution:")
                for col, val in age_totals.items():
                    insights.append(f"   • {col}: {val/total*100:.1f}%")
    
# Print insights
    print("\n🎯 KEY FINDINGS:\n")
    for i, insight in enumerate(insights, 1):
        print(f"{insight}")
    
    print("\n" + "="*80)
    print("💡 STRATEGIC RECOMMENDATIONS:")
    print("="*80 + "\n")
    
    if recommendations:
        for i, rec in enumerate(recommendations, 1):
            print(f"{i}. {rec}")
    else:
        print("✅ All metrics within acceptable ranges!")
    
# ============================================================================
# SECTION 7: ADVANCED ANALYSIS - UPDATE BEHAVIOR
# ============================================================================

def update_behavior_analysis(demo_df, enrol_df, bio_df):
    """
    Analyze patterns in how people update their Aadhaar
    """
    print(f"\n{'='*80}")
    print("ADVANCED ANALYSIS: UPDATE BEHAVIOR PATTERNS")
    print(f"{'='*80}")
    
    if demo_df is None or bio_df is None:
        print("⚠️  Need both demographic and biometric data for this analysis")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # 1. Demographic vs Biometric Updates Over Time
    ax1 = axes[0, 0]
    if 'date' in demo_df.columns and 'date' in bio_df.columns:
        demo_monthly = demo_df.groupby(demo_df['date'].dt.to_period('M'))['total_records'].sum()
        bio_monthly = bio_df.groupby(bio_df['date'].dt.to_period('M'))['total_records'].sum()
        
        demo_monthly.index = demo_monthly.index.to_timestamp()
        bio_monthly.index = bio_monthly.index.to_timestamp()
        
        ax1.plot(demo_monthly.index, demo_monthly.values, marker='o', 
                linewidth=2, label='Demographic Updates', color='#2E86AB')
        ax1.plot(bio_monthly.index, bio_monthly.values, marker='s', 
                linewidth=2, label='Biometric Updates', color='#F18F01')
        ax1.set_xlabel('Date', fontsize=11)
        ax1.set_ylabel('Updates', fontsize=11)
        ax1.set_title('Update Types Over Time', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.tick_params(axis='x', rotation=45)
        
        print(f"\n✓ Temporal Update Patterns:")
        print(f"   Demographic Updates: {demo_df['total_records'].sum():,.0f}")
        print(f"   Biometric Updates: {bio_df['total_records'].sum():,.0f}")
        ratio = bio_df['total_records'].sum() / demo_df['total_records'].sum()
        print(f"   Biometric/Demographic Ratio: {ratio:.2f}")
    
    # 2. State-wise Update Preferences
    ax2 = axes[0, 1]
    if 'state' in demo_df.columns and 'state' in bio_df.columns:
        demo_states = demo_df.groupby('state')['total_records'].sum().nlargest(10)
        bio_states = bio_df.groupby('state')['total_records'].sum().nlargest(10)
        
        # Get union of top states
        all_states = sorted(list(set(demo_states.index) | set(bio_states.index)))[:10]
        
        x = np.arange(len(all_states))
        width = 0.35
        
        demo_vals = [demo_states.get(s, 0) for s in all_states]
        bio_vals = [bio_states.get(s, 0) for s in all_states]
        
        ax2.bar(x - width/2, demo_vals, width, label='Demographic', 
               color='#2E86AB', alpha=0.8)
        ax2.bar(x + width/2, bio_vals, width, label='Biometric', 
               color='#F18F01', alpha=0.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(all_states, fontsize=8, rotation=45, ha='right')
        ax2.set_ylabel('Updates', fontsize=11)
        ax2.set_title('Update Types by State (Top 10)', fontsize=13, fontweight='bold')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
    
    # 3. Age Group Update Preferences
    ax3 = axes[1, 0]
    demo_age_cols = [col for col in demo_df.columns if 'age' in col.lower() and col != 'total_records']
    bio_age_cols = [col for col in bio_df.columns if 'age' in col.lower() and col != 'total_records']
    
    if demo_age_cols and bio_age_cols:
        demo_ages = {col.replace('demo_', '').replace('bio_', ''): demo_df[col].sum() 
                    for col in demo_age_cols}
        bio_ages = {col.replace('demo_', '').replace('bio_', ''): bio_df[col].sum() 
                   for col in bio_age_cols}
        
        age_groups = list(demo_ages.keys())
        x = np.arange(len(age_groups))
        width = 0.35
        
        ax3.bar(x - width/2, list(demo_ages.values()), width, 
               label='Demographic', color='#2E86AB', alpha=0.8)
        ax3.bar(x + width/2, list(bio_ages.values()), width, 
               label='Biometric', color='#F18F01', alpha=0.8)
        ax3.set_xticks(x)
        ax3.set_xticklabels([ag.replace('_', ' ').title() for ag in age_groups], 
                           fontsize=9, rotation=15, ha='right')
        ax3.set_ylabel('Updates', fontsize=11)
        ax3.set_title('Age Group Preferences for Update Types', 
                     fontsize=13, fontweight='bold')
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        
        print(f"\n✓ Age Group Update Preferences:")
        for age in age_groups:
            demo_val = demo_ages.get(age, 0)
            bio_val = bio_ages.get(age, 0)
            total = demo_val + bio_val
            if total > 0:
                demo_pct = demo_val / total * 100
                bio_pct = bio_val / total * 100
                print(f"   {age.replace('_', ' ').title()}: Demo {demo_pct:.1f}%, Bio {bio_pct:.1f}%")
    
    # 4. Update Intensity Heatmap (Day of Week × Update Type)
    ax4 = axes[1, 1]
    if 'day_name' in demo_df.columns and 'day_name' in bio_df.columns:
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        demo_days = demo_df.groupby('day_name')['total_records'].sum().reindex(day_order, fill_value=0)
        bio_days = bio_df.groupby('day_name')['total_records'].sum().reindex(day_order, fill_value=0)
        
        heatmap_data = np.array([demo_days.values, bio_days.values])
        
        im = ax4.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
        ax4.set_yticks([0, 1])
        ax4.set_yticklabels(['Demographic', 'Biometric'])
        ax4.set_xticks(range(7))
        ax4.set_xticklabels([d[:3] for d in day_order], fontsize=9)
        ax4.set_title('Update Pattern by Day of Week', fontsize=13, fontweight='bold')
        
        # Add value annotations
        for i in range(2):
            for j in range(7):
                text = ax4.text(j, i, f'{heatmap_data[i, j]:,.0f}',
                               ha="center", va="center", color="black", fontsize=8)
        
        plt.colorbar(im, ax=ax4, label='Updates')
    
    plt.suptitle('Update Behavior Analysis: Demographic vs Biometric', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('update_behavior_analysis.png', dpi=300, bbox_inches='tight')
    print("\n✅ Update behavior analysis saved as 'update_behavior_analysis.png'")
    plt.show()

# ============================================================================
# SECTION 8: MERGED ANALYSIS - GEOGRAPHIC HOTSPOTS
# ============================================================================

def geographic_hotspot_analysis(demo_df, enrol_df, bio_df):
    """
    Identify geographic hotspots for each type of activity
    """
    print(f"\n{'='*80}")
    print("GEOGRAPHIC HOTSPOT ANALYSIS")
    print(f"{'='*80}")
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # 1. State-level comprehensive view
    ax1 = axes[0, 0]
    state_summary = pd.DataFrame()
    
    if demo_df is not None and 'state' in demo_df.columns:
        demo_states = demo_df.groupby('state')['total_records'].sum()
        state_summary['Demographic'] = demo_states
    
    if enrol_df is not None and 'state' in enrol_df.columns:
        enrol_states = enrol_df.groupby('state')['total_records'].sum()
        state_summary['Enrolment'] = enrol_states
    
    if bio_df is not None and 'state' in bio_df.columns:
        bio_states = bio_df.groupby('state')['total_records'].sum()
        state_summary['Biometric'] = bio_states
    
    if not state_summary.empty:
        state_summary = state_summary.fillna(0)
        state_summary['Total'] = state_summary.sum(axis=1)
        top_15 = state_summary.nlargest(15, 'Total')
        
        top_15[['Demographic', 'Enrolment', 'Biometric']].plot(
            kind='barh', stacked=False, ax=ax1, 
            color=['#2E86AB', '#A23B72', '#F18F01'], alpha=0.8
        )
        ax1.set_xlabel('Records', fontsize=11)
        ax1.set_title('Top 15 States - All Activities', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(axis='x', alpha=0.3)
        
        print(f"\n✓ Top 5 States (Combined):")
        for idx, (state, row) in enumerate(state_summary.nlargest(5, 'Total').iterrows(), 1):
            print(f"   {idx}. {state}: {row['Total']:,.0f} total records")
    
    # 2. District-level hotspots for enrolments
    ax2 = axes[0, 1]
    if enrol_df is not None and 'district' in enrol_df.columns:
        top_districts = enrol_df.groupby('district')['total_records'].sum().nlargest(20)
        ax2.barh(range(len(top_districts)), top_districts.values, 
                color='#A23B72', alpha=0.8)
        ax2.set_yticks(range(len(top_districts)))
        ax2.set_yticklabels(top_districts.index, fontsize=8)
        ax2.set_xlabel('Enrolments', fontsize=11)
        ax2.set_title('Enrolment Hotspots - Top 20 Districts', 
                     fontsize=13, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        ax2.invert_yaxis()
    
    # 3. District-level update intensity
    ax3 = axes[1, 0]
    district_updates = pd.DataFrame()
    
    if demo_df is not None and 'district' in demo_df.columns:
        demo_dist = demo_df.groupby('district')['total_records'].sum()
        district_updates['Demographic'] = demo_dist
    
    if bio_df is not None and 'district' in bio_df.columns:
        bio_dist = bio_df.groupby('district')['total_records'].sum()
        district_updates['Biometric'] = bio_dist
    
    if not district_updates.empty:
        district_updates = district_updates.fillna(0)
        district_updates['Total_Updates'] = district_updates.sum(axis=1)
        top_15_dist = district_updates.nlargest(15, 'Total_Updates')
        
        top_15_dist[['Demographic', 'Biometric']].plot(
            kind='barh', stacked=True, ax=ax3,
            color=['#2E86AB', '#F18F01'], alpha=0.8
        )
        ax3.set_xlabel('Updates', fontsize=11)
        ax3.set_title('Update Hotspots - Top 15 Districts', 
                     fontsize=13, fontweight='bold')
        ax3.legend(fontsize=9)
        ax3.grid(axis='x', alpha=0.3)
    
    # 4. Service coverage gaps (districts with high enrolment but low updates)
    ax4 = axes[1, 1]
    if enrol_df is not None and (demo_df is not None or bio_df is not None):
        if 'district' in enrol_df.columns:
            coverage_analysis = pd.DataFrame()
            coverage_analysis['Enrolment'] = enrol_df.groupby('district')['total_records'].sum()
            
            if demo_df is not None and 'district' in demo_df.columns:
                coverage_analysis['Updates'] = demo_df.groupby('district')['total_records'].sum()
            elif bio_df is not None and 'district' in bio_df.columns:
                coverage_analysis['Updates'] = bio_df.groupby('district')['total_records'].sum()
            
            coverage_analysis = coverage_analysis.fillna(0)
            coverage_analysis['Update_Rate'] = (coverage_analysis['Updates'] / 
                                                coverage_analysis['Enrolment'] * 100)
            
            # Identify gaps: high enrolment but low update rate
            high_enrolment = coverage_analysis[coverage_analysis['Enrolment'] > 
                                               coverage_analysis['Enrolment'].quantile(0.75)]
            gaps = high_enrolment.nsmallest(15, 'Update_Rate')
            
            ax4.barh(range(len(gaps)), gaps['Update_Rate'], color='#C73E1D', alpha=0.8)
            ax4.set_yticks(range(len(gaps)))
            ax4.set_yticklabels(gaps.index, fontsize=8)
            ax4.set_xlabel('Update Rate (%)', fontsize=11)
            ax4.set_title('Service Gaps - Low Update Rate Districts', 
                         fontsize=13, fontweight='bold')
            ax4.axvline(30, color='green', linestyle='--', label='Target: 30%')
            ax4.legend(fontsize=9)
            ax4.grid(axis='x', alpha=0.3)
            ax4.invert_yaxis()
            
            print(f"\n✓ Districts Needing Update Campaign (High enrolment, Low updates):")
            for idx, (district, row) in enumerate(gaps.head(10).iterrows(), 1):
                print(f"   {idx}. {district}: {row['Update_Rate']:.1f}% update rate")
    
    plt.suptitle('Geographic Hotspot Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('geographic_hotspots.png', dpi=300, bbox_inches='tight')
    print("\n✅ Geographic hotspot analysis saved as 'geographic_hotspots.png'")
    plt.show()

# ============================================================================
# MAIN EXECUTION FUNCTION
# ============================================================================

def main():
    """
    Main execution function - runs complete analysis pipeline
    """
    print("\n" + "="*80)
    print("COMPREHENSIVE AADHAAR ANALYSIS")
    print("Datasets: Demographic Updates | Enrolments | Biometric Updates")
    print("="*80)
    
    try:
        # Step 1: Load all datasets
        demo_df, enrol_df, bio_df = load_all_datasets()
        
        # Step 2: Explore each dataset
        print("\n" + "="*80)
        print("STEP 2: DATA EXPLORATION")
        print("="*80)
        demo_df = explore_dataset(demo_df, "Demographic Updates")
        enrol_df = explore_dataset(enrol_df, "Enrolments")
        bio_df = explore_dataset(bio_df, "Biometric Updates")
        
        # Step 3: Clean datasets
        print("\n" + "="*80)
        print("STEP 3: DATA CLEANING")
        print("="*80)
        demo_clean = clean_dataset(demo_df, "Demographic Updates")
        enrol_clean = clean_dataset(enrol_df, "Enrolments")
        bio_clean = clean_dataset(bio_df, "Biometric Updates")
        
        # Step 4: Comparative analysis
        print("\n" + "="*80)
        print("STEP 4: COMPARATIVE ANALYSIS")
        print("="*80)
        comparative_analysis(demo_clean, enrol_clean, bio_clean)
        
        # Step 5: Individual dataset analysis
        print("\n" + "="*80)
        print("STEP 5: DETAILED ANALYSIS")
        print("="*80)
        analyze_single_dataset(demo_clean, "Demographic Updates", '#2E86AB')
        analyze_single_dataset(enrol_clean, "Enrolments", '#A23B72')
        analyze_single_dataset(bio_clean, "Biometric Updates", '#F18F01')
        
        # Step 6: Update behavior analysis
        print("\n" + "="*80)
        print("STEP 6: UPDATE BEHAVIOR ANALYSIS")
        print("="*80)
        update_behavior_analysis(demo_clean, enrol_clean, bio_clean)
        
        # Step 7: Geographic hotspot analysis
        print("\n" + "="*80)
        print("STEP 7: GEOGRAPHIC HOTSPOT ANALYSIS")
        print("="*80)
        geographic_hotspot_analysis(demo_clean, enrol_clean, bio_clean)
        
        # Step 8: Generate insights
        print("\n" + "="*80)
        print("STEP 8: GENERATING INSIGHTS")
        print("="*80)
        generate_comprehensive_insights(demo_clean, enrol_clean, bio_clean)
        
        print("\n" + "="*80)
        print("✅ ANALYSIS COMPLETE!")
        print("="*80)
        print("\n📁 Generated Files:")
        print("   1. comparative_analysis.png")
        print("   2. demographic_updates_analysis.png")
        print("   3. enrolments_analysis.png")
        print("   4. biometric_updates_analysis.png")
        print("   5. update_behavior_analysis.png")
        print("   6. geographic_hotspots.png")
        
        return demo_clean, enrol_clean, bio_clean
        
    except Exception as e:
        print(f"\n❌ Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        print("\nPlease check:")
        print("  1. File paths are correct")
        print("  2. CSV files have expected columns")
        print("  3. Data format matches specifications")
        raise

# ============================================================================
# USAGE INSTRUCTIONS
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("📋 USAGE INSTRUCTIONS")
    print("="*80)
    print("\nYour data structure:")
    print("  📂 data/")
    print("     ├─ api_data_aadhar_enrolment/")
    print("     │  ├─ api_data_aadhar_demographic_*.csv")
    print("     │  └─ api_data_aadhar_enrolment_*.csv")
    print("     └─ api_data_aadhar_biometric/")
    print("        └─ api_data_aadhar_biometric_*.csv")
    
    print("\nExpected columns:")
    print("  • Demographic: date, state, district, pincode, demo_age_5_17, demo_age_17_...")
    print("  • Enrolment: date, state, district, pincode, (age columns)")
    print("  • Biometric: date, state, district, pincode, bio_age_5_17, bio_age_17_...")
    print("="*80)
    
    demo_result, enrol_result, bio_result = main()
    
    print("script ran succesfully")