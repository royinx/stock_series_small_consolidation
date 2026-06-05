import rust_indicator
rust_indicator.run_indicator("NVDA_raw.csv","out2.csv")
# rust_indicator.run_indicator("ARM_raw.csv")

import pandas as pd
df1 = pd.read_csv('output.csv').tail(100)
df2 = pd.read_csv('NVDA.csv').tail(100)

# check diff
# print(df1)
# print(df2)

# output a mask , diff <= 0.0001 then True else False
df1["Date"] = df1["Date"].astype(str)
df2["Date"] = df2["Date"].astype(str)
df1["vol_color"] = df1["vol_color"].astype(str)
df2["vol_color"] = df2["vol_color"].astype(str)
df1["bull_pivot"] = df1["bull_pivot"].astype(bool)
df2["bull_pivot"] = df2["bull_pivot"].astype(bool)
df1["bear_pivot"] = df1["bear_pivot"].astype(bool)
df2["bear_pivot"] = df2["bear_pivot"].astype(bool)
for col in df1.columns:
    # print(col)
    if col in ['Date',"vol_color", "bull_pivot", "bear_pivot"]:
        # continue
        mask = (df1[col] == df2[col])
    else:
        import numpy as np
        mask = ((df1[col] - df2[col]).abs()/df1[col]) <= 0.001

    if col in ["diff"]:
        continue # skip

    if col == "vol_ema20+2stdev":
        idx = mask.index[~mask]
        for i in idx:
            print(i, df1.loc[i,col], df2.loc[i, col])


    if mask.all():
        # print(f"{col} is the same")
        pass
    else:
        # pass
        print()
        print(f"{col} is different, \n index: {list(df1.index[~mask])}")
        print(df1.index[mask])
# print(mask)