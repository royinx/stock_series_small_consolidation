import pandas as pd
import numpy as np
import plotly.graph_objects as go

def read_data():
    df = pd.read_csv('SP_SPX, 1D_baed8.csv')
    df['time'] = pd.to_datetime(df['time'], unit='s').dt.strftime('%Y-%m-%d')
    return df

def calculate_atr(df, period=14):
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    return true_range.rolling(period).mean()

def process_data(df):
    # reset index
    df.reset_index(drop=True, inplace=True)
    # unix time to date
    df['ATR'] = calculate_atr(df)
    return df

def is_consolidating(df, window=5,
                     price_range_threshold=0.02,
                     slope_threshold=0.001,
                     ):
    # 條件 1. 價格範圍小 ( y axis 差距不大 )
    high = df['high'].rolling(window).max()
    low = df['low'].rolling(window).min()
    price_range_ratio = (high - low) / high
    range_ok = price_range_ratio < price_range_threshold

    # 條件 2: 均線斜率小
    def check_slope(row, window, slope_threshold):
        idx = row.name
        if idx < window:  # Ensure enough data
            return False
        recent = df.iloc[idx-window+1:idx+1]
        ma = recent['close'].mean()
        x = np.arange(window)
        y = recent['close'].values
        if idx == 24932:
            # print(y, idx-window, idx)
            print(row)
        slope = np.polyfit(x, y, 1)[0] / ma
        return abs(slope) < slope_threshold

    slope_ok = df.apply(lambda row: check_slope(row, window, slope_threshold), axis=1)


    # 條件 3: ATR 縮小（波動收斂）
    historical_atr = df['ATR'].rolling(window).mean()
    atr_ok = df['ATR'] < historical_atr

    return range_ok, slope_ok, atr_ok


def plot(df, consolidation,file_name):
    fig = go.Figure()
    # candlestick
    fig.add_trace(go.Candlestick(x=df.index,
                                    open=df['open'],
                                    high=df['high'],
                                    low=df['low'],
                                    close=df['close'],
                                    name='df'))

    for l, r, h_, l_ in consolidation:
        fig.add_shape(type='rect',
                        x0=l, y0=min(df['low'].loc[l:r]),
                        x1=r, y1=max(df['high'].loc[l:r]))


    fig.update_layout(title='SPX Consolidation', xaxis_rangeslider_visible=False)
    # remove range slider
    fig.update_xaxes(rangeslider=dict(visible=False))
    # write img 'consolidation_plot.png'
    fig.write_image(file_name, height=1080, width=1920)


def transform(bool_list, df, window):
    """
    Transform a boolean list into a list of consolidation periods.
    """

    ranges = []
    start = None  # 用於記錄連續 True 區間的起點索引
    highs = df["high"]
    lows = df["low"]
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
    # ranges = []
    # start = None

    # for i in range(len(bool_list)):
    #     if bool_list[i] == 1 and start is None:
    #         # 發現新的連續1段的開始
    #         start = i
    #     elif bool_list[i] == 0 and start is not None:
    #         # 連續1段結束，記錄範圍
    #         ranges.append([start-window, i - 1, df['high'][start:i].max(), df['low'][start:i].min()])
    #         start = None

    # # 檢查是否在列表末尾有未結束的1段
    # if start is not None:
    #     ranges.append([start-window, len(bool_list) - 1,df['high'][start:i].max(), df['low'][start:i].min()])

    # return ranges

def calculate_iou(box1, box2):
    """
    計算兩個邊界框的 IoU。
    box: [x0, x1, high, low]
    """
    x0_1, x1_1, high_1, low_1 = box1
    x0_2, x1_2, high_2, low_2 = box2

    # 計算索引範圍的交集
    x_left = max(x0_1, x0_2)
    x_right = min(x1_1, x1_2)
    x_intersection = max(0, x_right - x_left + 1)

    # 計算價格範圍的交集
    price_top = min(high_1, high_2)
    price_bottom = max(low_1, low_2)
    price_intersection = max(0, price_top - price_bottom)

    # 交集面積
    intersection = x_intersection * price_intersection

    # 計算並集面積
    area_1 = (x1_1 - x0_1 + 1) * (high_1 - low_1)
    area_2 = (x1_2 - x0_2 + 1) * (high_2 - low_2)
    union = area_1 + area_2 - intersection

    # 計算 IoU
    return intersection / union if union > 0 else 0

def merge_boxes(box1, box2):
    """
    合併兩個邊界框。
    返回: [min_x0, max_x1, max_high, min_low]
    """
    return [
        min(box1[0], box2[0]),  # min x0
        max(box1[1], box2[1]),  # max x1
        max(box1[2], box2[2]),  # max high
        min(box1[3], box2[3])   # min low
    ]

def nms(boxes, iou_threshold=0.5):
    """
    應用非極大值抑制（NMS）合併邊界框。

    參數:
    - boxes: 邊界框列表，每個框為 [x0, x1, high, low]
    - iou_threshold: IoU 閾值（例如 0.5 表示 50%）

    返回:
    - 合併後的邊界框列表
    """
    if not boxes:
        return []

    # 按面積排序（降序）
    boxes = sorted(boxes, key=lambda b: (b[1] - b[0] + 1) * (b[2] - b[3]), reverse=True)
    merged_boxes = []

    while boxes:
        # 選擇面積最大的框
        current_box = boxes.pop(0)
        remaining_boxes = []
        merged = False

        # 與其他框比較 IoU
        for box in boxes:
            iou = calculate_iou(current_box, box)
            if iou!=0:
                print(current_box, box, iou)
            if iou >= iou_threshold:
                # IoU 超過閾值，合併框
                current_box = merge_boxes(current_box, box)
                merged = True
            else:
                remaining_boxes.append(box)

        # 更新 boxes 列表
        boxes = remaining_boxes
        # 如果有合併，重新加入 current_box 以繼續檢查
        if merged:
            boxes.append(current_box)
            boxes.sort(key=lambda b: (b[1] - b[0] + 1) * (b[2] - b[3]), reverse=True)
        else:
            merged_boxes.append(current_box)

    return merged_boxes

def main():
    df = read_data()

    def run_consolidation(df):
        df = process_data(df)
        window = 7
        range_ok, slope_ok, atr_ok = is_consolidating(df, window=window)
        consolidation = range_ok & slope_ok & atr_ok
        consolidation = transform(consolidation,df , window=window)
        consolidation = nms(consolidation, iou_threshold=1e-3)
        return consolidation

    consolidation = run_consolidation(df)
    consolidation = sorted(consolidation, key=lambda x: x[1])
    df = df[-2200:-2000]
    # filter consolidation , only df start index to end index
    consolidation = [x for x in consolidation if df.index[0] <= x[0] <= df.index[-1]]

    plot(df, consolidation, 'plot_pandas.png')


if __name__ == "__main__":
    main()
