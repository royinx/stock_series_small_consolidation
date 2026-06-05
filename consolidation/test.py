import pandas as pd
import numpy as np
import plotly.graph_objects as go

def read_data():
    df = pd.read_csv('SP_SPX, 1D_baed8.csv')
    df['time'] = pd.to_datetime(df['time'], unit='s').dt.strftime('%Y-%m-%d')
    return df



def transform(bool_list, highs, lows, window):
    """
    Transform a boolean list into a list of consolidation periods.
    """
    ranges = []
    l = None

    for r in range(len(bool_list)):
        if bool_list[r] and l is None:
            # 發現新的連續1段的開始
            l = r - (window - 1) # includ current index, r take 1 bar already
        elif bool_list[r] == False and l is not None:
            # 連續1段結束，記錄範圍
            ranges.append([l, r-1, max(highs[l:r]), min(lows[l:r])])
            l = None

    # 檢查是否在列表末尾有未結束的1段
    if l is not None:
        ranges.append([l, len(bool_list) - 1 - 1, max(highs[l:r]), min(lows[l:r])])

    return ranges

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
                print("IOU:", current_box, box, iou)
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


def run_consolidation(opens, highs, lows, closes, window, price_range_threshold, slope_threshold, atr_ratio_threshold):
    assert len(opens) == len(highs) == len(lows) == len(closes)
    range_ok = []
    slope_ok = []
    true_range = [0]*len(opens)
    atr = [0]*len(opens)
    atr_ok = []
    consolidation = []
    for i in range(len(opens)):
        # 條件 1. 價格範圍小
        l = 0 if i < window - 1 else i - (window -1)
        # print(i, l, len(highs[l:i+1]), highs[l:i+1])

        high = max(highs[l:i+1])
        low = min(lows[l:i+1])
        price_range_ratio = (high - low) / high
        range_ok.append(price_range_ratio < price_range_threshold)

        # 條件 2: 均線斜率小
        if l < window:  # Ensure enough data
            slope_ok.append(False)
        else:
            ma = sum(closes[l:i+1])/window
            x = np.arange(window) # [0 1 2 3 4]
            y = np.array(closes[l:i+1])
            slope = np.polyfit(x, y, 1)[0] / ma
            slope_ok.append(bool(abs(slope) < slope_threshold))

        # 條件 3: ATR 縮小（波動收斂）
        high_low = max(highs[l:i+1]) - min(lows[l:i+1])
        high_close = abs(highs[i] - closes[i-1])
        low_close = abs(lows[i] - closes[i-1])
        true_range[i] = max(high_low, high_close, low_close)
        atr[i] = sum(true_range[l:i+1])/window
        historical_atr = sum(atr[l:i+1])/window
        atr_ok.append(atr[i] < historical_atr)

        consolidation.append((range_ok[i], slope_ok[i], atr_ok[i]))
        if i >= 22734 and i <= 22933:
            con = (range_ok[i], slope_ok[i], atr_ok[i])
            print(i, highs[l:i+1], all(con), con, range_ok[i], slope_ok[i], atr_ok[i], price_range_ratio, slope, atr[i], historical_atr)

    consolidation = [all(con) for con in consolidation]
    consolidation = transform(consolidation , highs, lows, window=window)
    consolidation = nms(consolidation, iou_threshold=1e-3)
    return consolidation


def plot(df, consolidation,file_name):
    fig = go.Figure()
    # candlestick
    fig.add_trace(go.Candlestick(x=df.index,
                                    open=df['open'],
                                    high=df['high'],
                                    low=df['low'],
                                    close=df['close'],
                                    name='df'))
    # print(consolidation)

    # # add rect for consolidation
    # print(df)
    for l, r, high, low in consolidation:
        # print(df['low'][l])
        # print(df)
        print(l,r)
        fig.add_shape(type='rect',
                        # x0=l, y0=min(df['low'].loc[l:r]),
                        # x1=r, y1=max(df['high'].loc[l:r]))
                        x0=l, y0=low,
                        x1=r, y1=high,
                        line=dict(color='rgba(0, 0, 0, 0.8)',
                                  width=2),
                        )


    fig.update_layout(title='SPX Consolidation', xaxis_rangeslider_visible=False,
                    height=1000, width=1400)
    # remove range slider
    fig.update_xaxes(rangeslider=dict(visible=False))
    # x unified
    fig.update_layout(hovermode="x unified")

    # write img 'consolidation_plot.png'
    fig.write_image(file_name, height=1080, width=1920)
    # return fig

def main():
    df = read_data()

    consolidation = run_consolidation(
        df["open"].tolist(),
        df["high"].tolist(),
        df["low"].tolist(),
        df["close"].tolist(),
        window=5,
        price_range_threshold=0.01,
        slope_threshold=0.001,
        atr_ratio_threshold=0.7
    )
    consolidation = sorted(consolidation, key=lambda x: x[1])
    # print(consolidation)


    from consolidation import run_consolidation as rust_consolidation
    rs_consolidation = rust_consolidation(
        df["open"].tolist(),
        df["high"].tolist(),
        df["low"].tolist(),
        df["close"].tolist(),
        window=5,
        price_range_threshold=0.01,
        slope_threshold=0.001,
        atr_ratio_threshold=0.7
    )
    rs_consolidation = sorted(rs_consolidation, key=lambda x: x[1])
    # print(rs_consolidation)

    df = df[-2000:-1800]
    # filter consolidation , only df start index to end index
    consolidation = [x for x in consolidation if df.index[0] <= x[0] <= df.index[-1]]
    rs_consolidation = [x for x in rs_consolidation if df.index[0] <= x[0] <= df.index[-1]]
    plot(df, consolidation, 'main_consolidation_plot.png')
    plot(df, rs_consolidation, 'rs_consolidation_plot.png')
    


if __name__ == "__main__":
    main()

# docker run --rm -it -v $PWD:/py -w /py royinx/tv bash
# uv pip install plotly kaleido --system
# python3 main.py