import pandas as pd
import numpy as np
import plotly.graph_objects as go

def read_data():
    df = pd.read_csv('SP_SPX, 1D_baed8.csv')
    df['time'] = pd.to_datetime(df['time'], unit='s').dt.strftime('%Y-%m-%d')
    return df

def run_consolidation(opens, highs, lows, closes, window=5, price_range_threshold=0.02, slope_threshold=0.001):
    assert len(opens) == len(highs) == len(lows) == len(closes)

    range_ok = []
    slope_ok = []
    atr_ok = []

    # 預先計算標準的 True Range (TR)
    true_range = [0] * len(opens)
    for i in range(len(opens)):
        if i == 0:
            true_range[i] = highs[i] - lows[i]
        else:
            high_low = highs[i] - lows[i]
            high_close = abs(highs[i] - closes[i-1])
            low_close = abs(lows[i] - closes[i-1])
            true_range[i] = max(high_low, high_close, low_close)

    # 預先計算 14 週期的 ATR
    atr_period = 14
    atr = [0] * len(opens)
    for i in range(len(opens)):
        if i < atr_period - 1:
            atr[i] = sum(true_range[:i+1]) / (i + 1) if (i + 1) > 0 else 0
        else:
            atr[i] = sum(true_range[i - atr_period + 1 : i + 1]) / atr_period
    consolidation = []

    for i in range(len(opens)):
        if i < window:
                range_ok.append(False)
                slope_ok.append(False)
                atr_ok.append(False)
                consolidation.append((False, False, False))
                continue

        # include i , [i-window+1 , i]
        # window = 5, [ i-4 , i-3 , i-2 , i-1 , i ]
        l = i - window + 1
        r = i + 1 # python slicing excluded right side

        # 條件 1. 價格範圍小
        window_high = max(highs[l:r])
        window_low = min(lows[l:r])
        price_range_ratio = (window_high - window_low) / window_high
        range_ok.append(price_range_ratio <= price_range_threshold)

        # 條件 2: 均線斜率小
        ma = sum(closes[l:r]) / window
        x = np.arange(window)
        y = np.array(closes[l:r])

        slope = np.polyfit(x, y, 1)[0] / ma
        slope_ok.append(abs(slope) <= slope_threshold)  # 或是你要的 abs(slope)

        # 條件 3: ATR 縮小（波動收斂）
        historical_atr = sum(atr[l:r]) / window
        atr_ok.append(atr[i] <= historical_atr)

        consolidation.append((range_ok[i], slope_ok[i], atr_ok[i]))

    bool_list = [all(con) for con in consolidation]

    # 傳入 transform 轉換為區間
    consolidation_ranges = transform(bool_list, highs, lows, window=window)
    consolidation_ranges = nms(consolidation_ranges, iou_threshold=1e-3)
    return consolidation_ranges

def plot(df, consolidation, file_name):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=df.index,
                                 open=df['open'],
                                 high=df['high'],
                                 low=df['low'],
                                 close=df['close'],
                                 name='df'))

    for l, r, h_, l_ in consolidation:
        fig.add_shape(type='rect',
                      x0=l, y0=min(df['low'].loc[l:r]),
                      x1=r, y1=max(df['high'].loc[l:r])
                      )

    fig.update_layout(title='SPX Consolidation', xaxis_rangeslider_visible=False)
    fig.update_xaxes(rangeslider=dict(visible=False))
    fig.write_image(file_name, height=1080, width=1920)

def transform(bool_list, highs, lows, window):
    """
    將布林值訊號列表轉換為盤整期區間（Consolidation Periods / Bounding Boxes）。
    - ranges: List[List[int, int, float, float]], 格式為 [x0, x1, y_max, y_min] 的邊界框列表
    """
    ranges = []
    start = None  # 用於記錄連續 True 區間的起點索引

    for i in range(len(bool_list)):
        # 狀態 A: 訊號剛開始觸發 (當前為 True 且之前沒有記錄起點)
        if bool_list[i] and start is None:
            start = i

        # 狀態 B: 訊號剛好結束 (當前為 False 且之前有記錄起點)
        elif not bool_list[i] and start is not None:
            x0 = start - window + 1 # 向前還原 K 線起點：start - window + 1
            x1 = i - 1

            # 取出該 True 區間內對應價格的最高與最低值
            y_max = max(highs[start:i])
            y_min = min(lows[start:i])

            # 存入結果陣列 [x0, x1, y_max, y_min]
            ranges.append([x0, x1, y_max, y_min])
            start = None  # 重置起點，等待下一個區間

    # 狀態 C: 遍歷結束，但最後一個區間尚未閉合 (直到最後一個點都是 True)
    if start is not None:
        x0 = start - window + 1
        x1 = len(bool_list) - 1
        y_max = max(highs[start:])
        y_min = min(lows[start:])
        ranges.append([x0, x1, y_max, y_min])

    return ranges

def calculate_iou(box1, box2):
    x0_1, x1_1, high_1, low_1 = box1
    x0_2, x1_2, high_2, low_2 = box2

    x_left = max(x0_1, x0_2)
    x_right = min(x1_1, x1_2)
    x_intersection = max(0, x_right - x_left + 1)

    price_top = min(high_1, high_2)
    price_bottom = max(low_1, low_2)
    price_intersection = max(0, price_top - price_bottom)

    intersection = x_intersection * price_intersection

    area_1 = (x1_1 - x0_1 + 1) * (high_1 - low_1)
    area_2 = (x1_2 - x0_2 + 1) * (high_2 - low_2)
    union = area_1 + area_2 - intersection

    return intersection / union if union > 0 else 0

def merge_boxes(box1, box2):
    return [
        min(box1[0], box2[0]),
        max(box1[1], box2[1]),
        max(box1[2], box2[2]),
        min(box1[3], box2[3])
    ]

def nms(boxes, iou_threshold=0.5):
    if not boxes:
        return []

    boxes = sorted(boxes, key=lambda b: (b[1] - b[0] + 1) * (b[2] - b[3]), reverse=True)
    merged_boxes = []
    while boxes:
        current_box = boxes.pop(0)
        remaining_boxes = []
        merged = False

        for box in boxes:
            iou = calculate_iou(current_box, box)
            if iou >= iou_threshold:
                current_box = merge_boxes(current_box, box)
                merged = True
            else:
                remaining_boxes.append(box)

        boxes = remaining_boxes
        if merged:
            boxes.append(current_box)
            boxes.sort(key=lambda b: (b[1] - b[0] + 1) * (b[2] - b[3]), reverse=True)
        else:
            merged_boxes.append(current_box)

    merged_boxes = sorted(merged_boxes, key=lambda b: b[0])
    return merged_boxes

def main():
    df = read_data()

    # 執行修正後的純 Python 迴圈邏輯
    consolidation = run_consolidation(
        df["open"].tolist(),
        df["high"].tolist(),
        df["low"].tolist(),
        df["close"].tolist(),
        window=7,
        price_range_threshold=0.02,
        slope_threshold=0.001
    )

    consolidation = sorted(consolidation, key=lambda x: x[1])
    print(consolidation)

    # 裁切回繪圖需要的 DataFrame 範圍
    df_slice = df[-2200:-2000]
    consolidation = [x for x in consolidation if df_slice.index[0] <= x[0] <= df_slice.index[-1]]

    print(sorted(consolidation, key=lambda x: x[1]))

    plot(df_slice, consolidation, 'plot_python.png')

if __name__ == "__main__":
    main()
