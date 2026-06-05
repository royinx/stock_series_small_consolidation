use pyo3::prelude::*;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::str::FromStr;
use std::cmp::{max, min};

// Struct to hold CSV row data with all required fields
#[derive(Debug, Clone)]
struct StockData {
    date: String,
    close: f64,
    high: f64,
    low: f64,
    open: f64,
    volume: f64,
    ma10: f64,
    ma20: f64,
    ma50: f64,
    ma100: f64,
    ma200: f64,
    kc_ub32: f64,
    kc_ub2: f64,
    kc_lb: f64,
    kc_sl32: f64,
    kc_sl2: f64,
    kc_tsl: f64,
    vol_ema20: f64,
    vol_ema20_2stdev: f64,
    diff: f64,
    vol_color: String,
    macd: f64,
    signal: f64,
    histogram: f64,
    bull_pivot: bool,
    bear_pivot: bool,
    bull_div: usize,
    bear_div: usize,
}

// Calculate Exponential Moving Average (EMA)
fn calculate_ema(data: &[f64], span: usize) -> Vec<f64> {
    let mut ema = vec![0.0; data.len()];
    if data.is_empty() || span == 0 {
        return ema;
    }
    let k = 2.0 / (span as f64 + 1.0);
    // Set first span-1 values to 0
    if data.len() >= span {
        ema[span - 1] = data[0..span].iter().sum::<f64>() / span as f64; // Initial SMA for span-th value
        for i in span..data.len() {
            ema[i] = data[i] * k + ema[i - 1] * (1.0 - k);
        }
    }
    ema
}

// Calculate True Range
fn calculate_true_range(high: &[f64], low: &[f64], close: &[f64]) -> Vec<f64> {
    let mut tr = vec![0.0; close.len()];
    for i in 0..close.len() {
        if i == 0 {
            tr[i] = high[i] - low[i];
        } else {
            let h_l = high[i] - low[i];
            let h_c = (high[i] - close[i - 1]).abs();
            let l_c = (low[i] - close[i - 1]).abs();
            tr[i] = h_l.max(h_c).max(l_c);
        }
    }
    tr
}

// Calculate Average True Range (ATR)
fn calculate_atr(high: &[f64], low: &[f64], close: &[f64], period: usize) -> Vec<f64> {
    let mut atr = vec![0.0; close.len()];
    if close.is_empty() || period == 0 {
        return atr;
    }
    let tr = calculate_true_range(high, low, close);
    for i in 0..close.len() {
        if i < period - 1 {
            continue;
        } else if i == period - 1 {
            atr[i] = tr[0..=i].iter().sum::<f64>() / period as f64;
        } else {
            atr[i] = ((period as f64 - 1.0) * atr[i - 1] + tr[i]) / period as f64;
        }
    }
    atr
}

// Calculate standard deviation of volume (EMA-based)
fn calculate_vol_ema_stddev(volume: &[f64], span: usize) -> Vec<f64> {
    let mut stddev = vec![0.0; volume.len()];
    if volume.len() < span {
        return stddev;
    }
    let k = 2.0 / (span as f64 + 1.0);
    let mut mean = vec![0.0; volume.len()];
    let mut variance = vec![0.0; volume.len()];
    mean[0] = volume[0];
    variance[0] = 0.0;
    for i in 1..volume.len() {
        mean[i] = volume[i] * k + mean[i - 1] * (1.0 - k);
        let diff = volume[i] - mean[i];
        variance[i] = diff * diff * k + variance[i - 1] * (1.0 - k);
        stddev[i] = variance[i].sqrt();
    }
    stddev
}

// MACD Divergence
fn macd_divergence(data: &[StockData], bull_threshold: f64, bear_threshold: f64) -> (bool, usize, bool, usize) {
    let mut is_last_bar_bull_pivot = false;
    let mut bull_div = 0;
    let mut is_last_bar_bear_pivot = false;
    let mut bear_div = 0;

    if data.len() < 4 {
        return (false, 0, false, 0);
    }

    // Get last 4 histogram values
    // let histo: Vec<f64> = data.iter().rev().take(4).map(|d| d.histogram).collect::<Vec<_>>();
    // let histo: Vec<f64> = data.iter().rev().take(4).map(|d| d.histogram).collect::<Vec<_>>().into_iter().rev().collect();
    let histo: Vec<f64> = data.iter().rev().take(4).map(|d| d.histogram).collect::<Vec<_>>();
    // Diagnostic: Print indices and dates for histo
    if histo.len() == 4 {
        let indices: Vec<usize> = (0..4).map(|i| data.len() - 1 - i).collect();
        let dates: Vec<&str> = data.iter().rev().take(4).map(|d| d.date.as_str()).collect();
        // Bullish Pivot
        is_last_bar_bull_pivot = histo[2] < 0.0 && // histo[-3]
                                 histo[3] > histo[1] && // histo[-4] > histo[-2]
                                 histo[2] > histo[1] && // histo[-3] > histo[-2]
                                 histo[1] < histo[0]; // histo[-2] < histo[-1]
        // Bearish Pivot
        is_last_bar_bear_pivot = histo[1] > 0.0 && // histo[-2]
                                 histo[3] < histo[2] && // histo[-4] < histo[-3]
                                 histo[2] < histo[1] && // histo[-3] < histo[-2]
                                 histo[1] > histo[0]; // histo[-2] > histo[-1]
    }
    // print is_last_bar_bull_pivot with index
    // println!("index: {}, is_last_bar_bull_pivot: {}", histo[0], is_last_bar_bull_pivot);
    // println!("{}, histo: {:?}", data.len(), histo);

    // Bullish Divergence
    if is_last_bar_bull_pivot {
        let cur_idx = data.len() - 2;
        let cur_pivot = &data[cur_idx];
        // Get last 10 bull pivots before cur_idx
        let bull_pivots: Vec<(usize, &StockData)> = data
            .iter()
            .enumerate()
            .filter(|(i, d)| d.bull_pivot && *i < cur_idx)
            .rev()
            .take(10)
            .collect();
        let mut last_slope = f64::NEG_INFINITY;

        for (prev_idx, prev_pivot) in bull_pivots {
            if prev_pivot.close * bull_threshold > cur_pivot.close && prev_pivot.histogram < cur_pivot.histogram {
                let slope = (cur_pivot.histogram - prev_pivot.histogram) / (cur_idx - prev_idx) as f64;
                if slope > last_slope {
                    let line_array: Vec<f64> = (0..=cur_idx - prev_idx)
                        .map(|i| slope * i as f64 + prev_pivot.histogram)
                        .collect();
                    let mut valid = true;
                    for (i, &line_val) in line_array.iter().enumerate() {
                        if data[prev_idx + i].histogram < line_val {
                            valid = false;
                            break;
                        }
                    }
                    if valid {
                        last_slope = slope;
                        bull_div = prev_idx;
                    }
                }
            }
        }
    }

    // Bearish Divergence
    if is_last_bar_bear_pivot {
        let cur_idx = data.len() - 2;
        let cur_pivot = &data[cur_idx];
        // Get last 10 bear pivots before cur_idx
        let bear_pivots: Vec<(usize, &StockData)> = data
            .iter()
            .enumerate()
            .filter(|(i, d)| d.bear_pivot && *i < cur_idx)
            .rev()
            .take(10)
            .collect();
        let mut last_slope = f64::INFINITY;

        for (prev_idx, prev_pivot) in bear_pivots {
            if prev_pivot.close < cur_pivot.close * bear_threshold && prev_pivot.histogram > cur_pivot.histogram {
                let slope = (cur_pivot.histogram - prev_pivot.histogram) / (cur_idx - prev_idx) as f64;
                if slope < last_slope {
                    let line_array: Vec<f64> = (0..=cur_idx - prev_idx)
                        .map(|i| slope * i as f64 + prev_pivot.histogram)
                        .collect();
                    let mut valid = true;
                    for (i, &line_val) in line_array.iter().enumerate() {
                        if data[prev_idx + i].histogram > line_val {
                            valid = false;
                            break;
                        }
                    }
                    if valid {
                        last_slope = slope;
                        bear_div = prev_idx;
                    }
                }
            }
        }
    }

    (is_last_bar_bull_pivot, bull_div, is_last_bar_bear_pivot, bear_div)
}

// Calculate all indicators
fn calculate_indicators(data: &mut Vec<StockData>) {
    let closes: Vec<f64> = data.iter().map(|d| d.close).collect();
    let highs: Vec<f64> = data.iter().map(|d| d.high).collect();
    let lows: Vec<f64> = data.iter().map(|d| d.low).collect();
    let opens: Vec<f64> = data.iter().map(|d| d.open).collect();
    let volumes: Vec<f64> = data.iter().map(|d| d.volume).collect();

    // Moving Averages (EMAs)
    let ma10 = calculate_ema(&closes, 10);
    let ma20 = calculate_ema(&closes, 20);
    let ma50 = calculate_ema(&closes, 50);
    let ma100 = calculate_ema(&closes, 100);
    let ma200 = calculate_ema(&closes, 200);

    // MACD
    let ema12 = calculate_ema(&closes, 12);
    let ema26 = calculate_ema(&closes, 26);
    let mut macd: Vec<f64> = vec![0.0; closes.len()];
    for i in 0..closes.len() {
        macd[i] = ema12[i] - ema26[i];
    }
    let signal = calculate_ema(&macd, 9);
    let mut histo: Vec<f64> = vec![0.0; closes.len()];
    for i in 0..closes.len() {
        histo[i] = macd[i] - signal[i];
        data[i].histogram = histo[i];
    }

    // Keltner Channels (10-period ATR)
    let atr = calculate_atr(&highs, &lows, &closes, 10);

    // Volume Indicators
    let vol_ema20 = calculate_ema(&volumes, 20);
    let vol_ema_stddev = calculate_vol_ema_stddev(&volumes, 20);

    // Stop-Loss Calculations
    let mut kc_sl32 = vec![0.0; data.len()];
    let mut kc_sl2 = vec![0.0; data.len()];
    let mut kc_tsl = vec![0.0; data.len()];
    for i in 0..data.len() {
        if i > 0 && closes[i - 1] > (ma20[i - 1] + 3.2 * atr[i - 1]) && closes[i] < (ma20[i] + 3.2 * atr[i]) {
            kc_sl32[i] = (opens[i] + closes[i]) / 2.0 * 0.97;
        }
        let min_open_close = opens[i].min(closes[i]);
        if min_open_close > (ma20[i] + 2.0 * atr[i]) && min_open_close < (ma20[i] + 3.2 * atr[i]) {
            kc_sl2[i] = lows[i] * 0.97;
        }
    }
    for i in 0..data.len() {
        let kc_sl = kc_sl32[i].max(kc_sl2[i]);
        if i == 0 {
            kc_tsl[i] = kc_sl;
        } else if kc_sl > kc_tsl[i - 1] && kc_sl > 0.0 {
            kc_tsl[i] = kc_sl;
        } else if kc_sl == 0.0 {
            kc_tsl[i] = 0.0;
        } else {
            kc_tsl[i] = kc_tsl[i - 1];
        }
    }

    // MACD Divergence (row-by-row processing)
    for i in 0..data.len() {
        // Compute divergence for data[0..=i]
        let subset = &data[0..=i];
        let (is_last_bull_pivot, bull_div, is_last_bear_pivot, bear_div) = macd_divergence(subset, 1.01, 1.01);

        // Store bull_pivot and bear_pivot at idx-1
        if i >= 1 {
            data[i - 1].bull_pivot = is_last_bull_pivot;
            data[i - 1].bear_pivot = is_last_bear_pivot;
        }
        // Store bull_div and bear_div at idx
        data[i].bull_div = bull_div;
        data[i].bear_div = bear_div;
    }

    // Assign values to data
    for i in 0..data.len() {
        data[i].ma10 = ma10[i];
        data[i].ma20 = ma20[i];
        data[i].ma50 = ma50[i];
        data[i].ma100 = ma100[i];
        data[i].ma200 = ma200[i];
        data[i].macd = macd[i];
        data[i].signal = signal[i];
        data[i].histogram = histo[i];
        data[i].kc_ub32 = ma20[i] + 3.2 * atr[i];
        data[i].kc_ub2 = ma20[i] + 2.0 * atr[i];
        data[i].kc_lb = ma20[i] - 2.0 * atr[i];
        data[i].kc_sl32 = kc_sl32[i];
        data[i].kc_sl2 = kc_sl2[i];
        data[i].kc_tsl = kc_tsl[i];
        data[i].vol_ema20 = vol_ema20[i];
        data[i].vol_ema20_2stdev = vol_ema20[i] + 2.0 * vol_ema_stddev[i];
        data[i].diff = if i == 0 { 0.0 } else { closes[i] - closes[i - 1] };
        data[i].vol_color = if data[i].diff > 0.0 {
            if volumes[i] >= vol_ema20[i] { "#26A69A".to_string() } else { "#B2DFDB".to_string() }
        } else {
            if volumes[i] >= vol_ema20[i] { "#FF5252".to_string() } else { "#FFCDD2".to_string() }
        };
    }
}

// Parse CSV
fn read_csv(file_path: &str) -> Result<Vec<StockData>, String> {
    let file = File::open(file_path).map_err(|e| e.to_string())?;
    let reader = BufReader::new(file);
    let mut data = Vec::new();
    let mut lines = reader.lines();

    // Skip header
    lines.next();

    for line in lines {
        let line = line.map_err(|e| e.to_string())?;
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() != 6 {
            return Err("Invalid CSV format".to_string());
        }
        data.push(StockData {
            date: parts[0].to_string(),
            close: f64::from_str(parts[1]).map_err(|e| e.to_string())?,
            high: f64::from_str(parts[2]).map_err(|e| e.to_string())?,
            low: f64::from_str(parts[3]).map_err(|e| e.to_string())?,
            open: f64::from_str(parts[4]).map_err(|e| e.to_string())?,
            volume: f64::from_str(parts[5]).map_err(|e| e.to_string())?,
            ma10: 0.0,
            ma20: 0.0,
            ma50: 0.0,
            ma100: 0.0,
            ma200: 0.0,
            kc_ub32: 0.0,
            kc_ub2: 0.0,
            kc_lb: 0.0,
            kc_sl32: 0.0,
            kc_sl2: 0.0,
            kc_tsl: 0.0,
            vol_ema20: 0.0,
            vol_ema20_2stdev: 0.0,
            diff: 0.0,
            vol_color: String::new(),
            macd: 0.0,
            signal: 0.0,
            histogram: 0.0,
            bull_pivot: false,
            bear_pivot: false,
            bull_div: 0,
            bear_div: 0,
        });
    }
    Ok(data)
}

// Write output CSV
fn write_output(data: &Vec<StockData>, output_path: &str) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(output_path)
        .map_err(|e| e.to_string())?;
    writeln!(
        file,
        "Date,Close,High,Low,Open,Volume,MA10,MA20,MA50,MA100,MA200,KC_UB3.2,KC_UB2,KC_LB,vol_ema20,vol_ema20+2stdev,diff,vol_color,MACD,Signal,Histogram,KC_SL32,KC_SL2,KC_TSL,bull_pivot,bear_pivot,bull_div,bear_div"
    )
    .map_err(|e| e.to_string())?;
    for row in data.iter() {
        writeln!(
            file,
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            row.date,
            row.close,
            row.high,
            row.low,
            row.open,
            row.volume,
            row.ma10,
            row.ma20,
            row.ma50,
            row.ma100,
            row.ma200,
            row.kc_ub32,
            row.kc_ub2,
            row.kc_lb,
            row.vol_ema20,
            row.vol_ema20_2stdev,
            row.diff,
            row.vol_color,
            row.macd,
            row.signal,
            row.histogram,
            row.kc_sl32,
            row.kc_sl2,
            row.kc_tsl,
            row.bull_pivot,
            row.bear_pivot,
            row.bull_div,
            row.bear_div
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

// PyO3 module function
#[pyfunction]
fn run_indicator(input_path: String, output_path: String) -> PyResult<()> {
    let mut data = read_csv(&input_path).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e))?;
    calculate_indicators(&mut data);
    write_output(&data, &output_path).map_err(|e| PyErr::new::<pyo3::exceptions::PyIOError, _>(e))?;
    Ok(())
}
#[pyfunction]
fn darvas_box(high: Vec<f64>, low: Vec<f64>, pivot_len: usize) -> PyResult<Vec<(usize, usize)>> {
    let mut pair: Vec<(usize, usize)> = Vec::new();

    if high.len() != low.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "High and Low lists must have the same length",
        ));
    }

    for idx in 0..high.len() {
        if idx < pivot_len * 2 {
            continue;
        }

        // 1. Check for pivot high (ph)
        let window = &high[idx - pivot_len * 2..=idx]; // Include idx in the slice
        let max_high = window.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if high[idx - pivot_len] == max_high {
            let ph = idx - pivot_len; // Pivot high index
            if !pair.is_empty() && ph <= pair.last().unwrap().1 {
                // Merge with the last box
                pair.last_mut().unwrap().1 = idx;
                continue;
            }
            pair.push((ph, idx));
        }
        // 2. Check for new low if no pivot high
        else if !pair.is_empty() {
            let last_pair = pair.last().unwrap();
            let window_low = &low[last_pair.0..idx + 1];
            let min_low = window_low.iter().copied().fold(f64::INFINITY, f64::min);
            if low[idx] == min_low {
                let l = last_pair.0;
                let window_high = &high[l..idx + 1];
                let window_low = &low[l..idx + 1];
                let max_high = window_high.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let min_low = window_low.iter().copied().fold(f64::INFINITY, f64::min);
                if high[l] == max_high && low[idx] == min_low {
                    pair.last_mut().unwrap().1 = idx; // Update low index
                }
            }
        }
    }

    Ok(pair)
}

// PyO3 module definition
#[pymodule]
fn rust_indicator(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_indicator, _py)?)?;
    m.add_function(wrap_pyfunction!(darvas_box, _py)?)?;
    Ok(())
}