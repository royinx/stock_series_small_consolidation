import pandas as pd

def darvas_box(df, pivot_len):
    """
    darvas box:

    ph, pl
        # 1. 有ph 即有new box
            如果 ph 同上一個box 有overlap , merge
            # 尾3支low 要<70% ph-pl (not implemented)
        # 2. 無ph , check for new low?
            if new low -> update low
            # make sure no lower low / higher High

           |--------------------------|--------------------------|
    idx-pivot_len*2             idx-pivot_len                   idx
          -4                         -2                         -0
           0                          2                          4
    """
    pair = []
    high = df["High"]
    low = df["Low"]
    for idx, row in df.iterrows():
        if idx < pivot_len * 2: # *2: Left is n , Right is n , +1 : pivot take place
            continue

        # 1. 有ph 即有new box
        # init pair
        if high[idx-pivot_len] == max(high[idx-pivot_len*2: idx+1]): # including idx to do max
            ph = idx - pivot_len  # pivot high index
            if pair and ph <= pair[-1][1]:
                # merge
                pair[-1][1] = idx  # update pair high index
                continue
            pair.append([ph,idx])
        # 2. 無ph , check for new low?
        elif pair and low[idx] == min(low[pair[-1][0]: idx+1]): # not empty and new low
            l, r = pair[-1]
            # make sure no lower low / higher High
            if high[l] == max(high[l:idx+1]) and low[idx] == min(low[l:idx+1]):
                pair[-1][1] = idx  # update pair low index

    return pair

pivot_len = 2

df = pd.read_csv("NVDA_raw.csv")
# df = df[3:]
df = df.reset_index(drop=True, inplace=False)

from time import perf_counter
tic = perf_counter()
pair1 = darvas_box(df, pivot_len)
print(perf_counter() - tic)
print(pair1) # [[11, 30], [45, 58], [72, 81], [91, 101], [128, 135], [146, 153], [157, 176], [186, 193], [217, 248], [263, 271], [275, 282], [285, 292], [303, 310], [316, 323], [325, 332], [334, 342], [355, 373], [382, 397], [401, 416], [418, 425]]


from rust_indicator import darvas_box as db
tic = perf_counter()
pair2 = db(list(df['High']), list(df['Low']), pivot_len)
print(perf_counter() - tic)
print(pair2) # [[11, 30], [45, 58], [72, 81], [91, 101], [128, 135], [146, 153], [157, 176], [186, 193], [217, 248], [263, 271], [275, 282], [285, 292], [303, 310], [316, 323], [325, 332], [334, 342], [355, 373], [382, 397], [401, 416], [418, 425]]

# compare
for x,y in zip(pair1,pair2):
    print(x[0]==y[0] and x[1]==y[1])
