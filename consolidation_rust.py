import pandas as pd
import numpy as np
import plotly.graph_objects as go
from consolidation import run_consolidation

def read_data():
    df = pd.read_csv('SP_SPX, 1D_baed8.csv')
    df['time'] = pd.to_datetime(df['time'], unit='s').dt.strftime('%Y-%m-%d')
    return df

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


def main():
    df = read_data()
    consolidation = run_consolidation(
        df["open"].tolist(),
        df["high"].tolist(),
        df["low"].tolist(),
        df["close"].tolist(),
        window=7,
        price_range_threshold=0.02,
        slope_threshold=0.001,
        iou_threshold=1e-3
    )

    consolidation = sorted(consolidation, key=lambda x: x[1])
    print(consolidation)
    df = df[-2200:-2000]
    # filter consolidation , only df start index to end index
    consolidation = [x for x in consolidation if df.index[0] <= x[0] <= df.index[-1]]
    print(sorted(consolidation, key=lambda x: x[1]))


    plot(df, consolidation, 'plot_rust.png')


if __name__ == "__main__":
    main()
