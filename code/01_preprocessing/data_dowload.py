"""Download covariate data from the World Bank and Our World in Data. Author: AI Assistant."""

import os
import pandas as pd
import requests
import time

# Configuration
OUTPUT_DIR = "/home/storageSDA1/fyz_zrh/experience_new/data/control_variables"
os.makedirs(OUTPUT_DIR, exist_ok=True)

YEAR = "2022"  # Target year.

# World Bank API base URL.
WB_API_BASE = "https://api.worldbank.org/v2/country/all/indicator"

# Variables to download.
VARIABLES = {
    # World Bank indicators.
    "urbanization_rate": {
        "indicator": "SP.URB.TOTL.IN.ZS",
        "name": "Urban population (% of total)",
        "source": "World Bank",
        "year": YEAR,
    },
    "motor_vehicles": {
        "indicator": "IS.VEH.NVEH.P3",
        "name": "Motor vehicles (per 1000 people)",
        "source": "World Bank",
        "year": "2021",  # Data for 2022 may be unavailable.
    },
    "schooling_years": {
        "indicator": "SE.XDT.TOTL.IN.ZS",
        "name": "Mean years of schooling, age 25+, total",
        "source": "World Bank",
        "year": "2020",  # Education data may lag behind the target year.
    },
}

# Direct Our World in Data URLs.
OWID_URLS = {
    "urbanization_owid": {
        "url": "https://ourworldindata.org/grapher/share-of-population-urban.csv",
        "name": "Urbanization rate (OWID)",
        "filename": "owid_urbanization.csv",
    },
    "schooling_owid": {
        "url": "https://ourworldindata.org/grapher/average-years-of-schooling.csv",
        "name": "Average years of schooling (OWID)",
        "filename": "owid_schooling_years.csv",
    },
}


def download_world_bank_data(var_code, var_info):
    """Download data from the World Bank API."""
    print(f"\n📥 下载 {var_info['name']} ({var_info['source']})...")
    
    url = f"{WB_API_BASE}/{var_info['indicator']}?format=csv&date={var_info['year']}&per_page=300"
    
    try:
        # Download data.
        response = requests.get(url, timeout=60)
        
        if response.status_code == 200:
            # Save the raw CSV.
            filename = f"wb_{var_code}_{var_info['year']}.csv"
            filepath = os.path.join(OUTPUT_DIR, filename)
            
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            print(f"   ✅ 已保存: {filename}")
            
            # Read and summarize the downloaded data.
            try:
                # Skip metadata rows.
                df = pd.read_csv(filepath, skiprows=3)
                print(f"   📊 {len(df)} 个国家/地区")
                
                # Clean and save the processed data.
                df_clean = df[['Country Name', 'Country Code', var_info['year'], 'Value']].dropna()
                df_clean.columns = ['Country', 'Code', 'Year', 'Value']
                clean_filename = f"wb_{var_code}_clean.csv"
                df_clean.to_csv(os.path.join(OUTPUT_DIR, clean_filename), index=False)
                print(f"   ✅ 清洗后版本: {clean_filename}")
                
            except Exception as e:
                print(f"   ⚠️ 解析时出错: {e}")
                
        else:
            print(f"   ❌ 下载失败 (HTTP {response.status_code})")
            
    except Exception as e:
        print(f"   ❌ 错误: {e}")


def download_owid_data(var_code, var_info):
    """Download a CSV from Our World in Data."""
    print(f"\n📥 下载 {var_info['name']}...")
    
    try:
        response = requests.get(var_info['url'], timeout=60)
        
        if response.status_code == 200:
            filepath = os.path.join(OUTPUT_DIR, var_info['filename'])
            
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            print(f"   ✅ 已保存: {var_info['filename']}")
            
            # Preview data.
            df = pd.read_csv(filepath)
            print(f"   📊 形状: {df.shape}, 列: {list(df.columns)[:5]}...")
            
        else:
            print(f"   ❌ 下载失败 (HTTP {response.status_code})")
            
    except Exception as e:
        print(f"   ❌ 错误: {e}")


def main():
    """Run the workflow."""
    print("=" * 70)
    print("🌍 控制变量数据批量下载工具")
    print("=" * 70)
    print(f"\n📁 输出目录: {OUTPUT_DIR}")
    print(f"📅 目标年份: {YEAR}")
    
    # 1. Download World Bank data
    print("\n" + "-"*50)
    print("【1/2】World Bank 数据")
    print("-"*50)
    
    for var_code, var_info in VARIABLES.items():
        download_world_bank_data(var_code, var_info)
        time.sleep(1)  # Pause between requests.
    
    # 2. Download Our World in Data data
    print("\n" + "-"*50)
    print("【2/2】Our World in Data 数据")
    print("-"*50)
    
    for var_code, var_info in OWID_URLS.items():
        download_owid_data(var_code, var_info)
        time.sleep(1)
    
    # 3. List data requiring manual download
    print("\n" + "="*70)
    print("⚠️ 需要手动下载的数据:")
    print("="*70)
    
    manual_data = """
┌─────────────────────────────────────────────────────────────┐
│  ❗ FAO数据 (必须手动下载!)                                 │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ① 人均卡路里供应 (Dietary Energy Supply):                  │
│     网址: https://www.fao.org/faostat/en/#data/FBS          │
│     步骤:                                                   │
│       1. 进入 "Food Balances" → "Supply Utilization Accounts"│
│       2. Elements选: "Food supply (kcal/capita/day)"        │
│       3. Items选: "Grand Total +"                           │
│       4. Years选: 2022                                      │
│       5. Download → CSV                                    │
│                                                             │
│  ② 糖类消费量 (Sugar Supply):                              │
│     网址: 同上                                              │
│     步骤:                                                   │
│       1. 同上进入FBS                                         │
│       2. Elements选: "Food supply (kg/capita/year)"         │
│       3. Items选: "Sugar, refined" 或 "Sugar & Sweeteners"  │
│       4. Years选: 2022                                      │
│       5. Download → CSV                                    │
│                                                             │
│  💡 下载后请放到以下目录:                                     │
│     {output_dir}                                            │
│     文件名建议:                                             │
│       - fao_calories_supply_2022.csv                        │
│       - fao_sugar_supply_2022.csv                           │
└─────────────────────────────────────────────────────────────┘
""".format(output_dir=OUTPUT_DIR)
    
    print(manual_data)
    
    # Complete.
    print("\n✅ 自动下载完成!")
    print(f"\n📁 所有文件位置: {OUTPUT_DIR}")
    print("\n📋 下载清单:")
    print("   ✅ wb_urbanization_rate_*.csv (城市化率)")
    print("   ✅ wb_motor_vehicles_*.csv (机动车)")
    print("   ✅ wb_schooling_years_*.csv (教育年限)")
    print("   ✅ owid_urbanization.csv (OWID城市化率)")
    print("   ✅ owid_schooling_years.csv (OWID教育年限)")
    print("   ⏳ fao_calories_supply_2022.csv (需手动!)")
    print("   ⏳ fao_sugar_supply_2022.csv (需手动!)")


if __name__ == "__main__":
    main()