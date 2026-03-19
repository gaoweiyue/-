# -*- coding: utf-8 -*-
"""
Created on Thu Mar 19 08:34:56 2026

@author: 余葵
"""

# -*- coding: utf-8 -*-
"""
基于中债官网Excel文件构建月度数据集（仅收益率+宏观，忽略交易数据）
"""
import pandas as pd
import numpy as np
import akshare as ak
import os
import glob

# ========== 1. 读取中债Excel并合并日度收益率 ==========
def load_chinabond_daily_yield(folder='.'):
    all_data = []
    file_pattern = os.path.join(folder, '*中债国债收益率曲线标准期限信息*.xlsx')
    files = sorted(glob.glob(file_pattern))
    if not files:
        raise FileNotFoundError("未找到匹配的中债Excel文件")

    for file in files:
        print(f"处理文件: {os.path.basename(file)}")
        try:
            df = pd.read_excel(file, skiprows=2, header=None)
            if df.shape[1] < 4:
                print(f"  文件列数不足4，跳过")
                continue
            # 第一列为日期，第四列为10年期收益率
            df = df.iloc[:, [0, 3]].copy()
            df.columns = ['date', 'yield_10y']
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            df['yield_10y'] = pd.to_numeric(df['yield_10y'], errors='coerce')
            df = df.dropna(subset=['date', 'yield_10y'])
            df.set_index('date', inplace=True)
            df = df[~df.index.duplicated(keep='first')]
            all_data.append(df)
            print(f"  提取 {len(df)} 条日度记录，收益率范围 {df['yield_10y'].min():.4f} - {df['yield_10y'].max():.4f}")
        except Exception as e:
            print(f"  处理失败: {e}")

    if not all_data:
        raise ValueError("未成功读取任何收益率数据")
    yield_daily = pd.concat(all_data).sort_index()
    yield_daily.index = yield_daily.index.normalize()
    yield_daily.to_csv('treasury_yield_daily_2021_2025.csv')
    print(f"\n合并完成：共 {len(yield_daily)} 条日度收益率，时间范围 {yield_daily.index.min()} 至 {yield_daily.index.max()}")
    return yield_daily

# ========== 2. 获取宏观数据（月度） ==========
def fetch_macro_monthly():
    macro_data = {}
    
    # CPI
    cpi = ak.macro_china_cpi()
    cpi['月份'] = cpi['月份'].str.replace('年', '-').str.replace('月份', '')
    cpi['date'] = pd.to_datetime(cpi['月份'], format='%Y-%m')
    cpi.set_index('date', inplace=True)
    cpi = cpi[~cpi.index.duplicated(keep='last')]
    cpi_col = '全国-当月' if '全国-当月' in cpi.columns else cpi.columns[0]
    macro_data['cpi'] = cpi[cpi_col]

    # PPI
    ppi = ak.macro_china_ppi()
    ppi['月份'] = ppi['月份'].str.replace('年', '-').str.replace('月份', '')
    ppi['date'] = pd.to_datetime(ppi['月份'], format='%Y-%m')
    ppi.set_index('date', inplace=True)
    ppi = ppi[~ppi.index.duplicated(keep='last')]
    ppi_col = '当月' if '当月' in ppi.columns else ppi.columns[0]
    macro_data['ppi'] = ppi[ppi_col]

    # M2
    m2 = ak.macro_china_money_supply()
    m2['月份'] = m2['月份'].str.replace('年', '-').str.replace('月份', '')
    m2['date'] = pd.to_datetime(m2['月份'], format='%Y-%m')
    m2.set_index('date', inplace=True)
    m2 = m2[~m2.index.duplicated(keep='last')]
    m2_col = [col for col in m2.columns if 'M2' in col and '数量' in col][0]
    macro_data['m2'] = m2[m2_col]

    # GDP（季度转月度）
    gdp = ak.macro_china_gdp()
    def convert_quarter(q):
        import re
        q = str(q)
        if '年第1-4季度' in q:
            year = int(re.search(r'(\d{4})', q).group(1))
            return pd.Timestamp(year=year, month=12, day=31)
        match = re.search(r'(\d{4})年[第]?(\d+)季度', q)
        if match:
            year = int(match.group(1))
            quarter = int(match.group(2))
            return pd.Timestamp(year=year, month=1, day=1) + pd.offsets.QuarterEnd(quarter)
        return pd.NaT
    gdp['date'] = gdp['季度'].apply(convert_quarter)
    gdp.set_index('date', inplace=True)
    gdp = gdp[~gdp.index.duplicated(keep='last')]
    gdp_col = '国内生产总值-绝对值' if '国内生产总值-绝对值' in gdp.columns else gdp.columns[0]
    macro_data['gdp'] = gdp[gdp_col]

    # LPR（修正列名）
    lpr = ak.macro_china_lpr()
    lpr['date'] = pd.to_datetime(lpr['TRADE_DATE'])  # 注意列名是 TRADE_DATE
    lpr.set_index('date', inplace=True)
    lpr = lpr.resample('M').last()
    lpr_col = 'LPR1Y' if 'LPR1Y' in lpr.columns else lpr.columns[0]
    macro_data['lpr'] = lpr[lpr_col]

    macro_monthly = pd.DataFrame(macro_data).sort_index()
    macro_monthly = macro_monthly.resample('M').last().fillna(method='ffill')
    macro_monthly.to_csv('macro_monthly.csv')
    print(f"宏观数据月度化完成，共 {len(macro_monthly)} 条")
    return macro_monthly

# ========== 3. 合并收益率和宏观数据 ==========
def merge_monthly():
    yield_daily = load_chinabond_daily_yield()
    yield_monthly = yield_daily.resample('M').last()
    print(f"收益率月度化：{len(yield_monthly)} 条")
    
    macro_monthly = fetch_macro_monthly()
    
    # 合并（使用内连接，确保收益率和宏观时间范围一致）
    merged = yield_monthly.join(macro_monthly, how='inner')
    merged = merged.sort_index().fillna(method='ffill').dropna()
    
    merged.to_csv('raw_bond_data_monthly.csv')
    print(f"\n最终月度数据集：{len(merged)} 条，时间范围 {merged.index.min()} 至 {merged.index.max()}")
    return merged

if __name__ == "__main__":
    df = merge_monthly()
    print("\n数据集生成完毕！")
    print("可用于后续预处理的文件：raw_bond_data_monthly.csv")