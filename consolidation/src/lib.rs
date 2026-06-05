use pyo3::prelude::*;
use polyfit_rs::polyfit_rs::polyfit;

/// Calculates the Intersection over Union (IoU) for two boxes.
fn calculate_iou(box1: &(i32, i32, f64, f64), box2: &(i32, i32, f64, f64)) -> f64 {
    let x0_1 = box1.0 as f64;
    let x1_1 = box1.1 as f64;
    let high_1 = box1.2;
    let low_1 = box1.3;

    let x0_2 = box2.0 as f64;
    let x1_2 = box2.1 as f64;
    let high_2 = box2.2;
    let low_2 = box2.3;

    let x_left = x0_1.max(x0_2);
    let x_right = x1_1.min(x1_2);
    let x_intersection = (x_right - x_left + 1.0).max(0.0);

    let price_top = high_1.min(high_2);
    let price_bottom = low_1.max(low_2);
    let price_intersection = (price_top - price_bottom).max(0.0);

    let intersection = x_intersection * price_intersection;

    let area_1 = (x1_1 - x0_1 + 1.0) * (high_1 - low_1);
    let area_2 = (x1_2 - x0_2 + 1.0) * (high_2 - low_2);
    let union = area_1 + area_2 - intersection;

    if union > 0.0 { intersection / union } else { 0.0 }
}

fn merge_boxes(box1: &(i32, i32, f64, f64), box2: &(i32, i32, f64, f64)) -> (i32, i32, f64, f64) {
    (
        box1.0.min(box2.0),
        box1.1.max(box2.1),
        box1.2.max(box2.2),
        box1.3.min(box2.3),
    )
}

/// 同步 Python 的 NMS 邏輯
fn nms(mut boxes: Vec<(i32, i32, f64, f64)>, iou_threshold: f64) -> PyResult<Vec<(i32, i32, f64, f64)>> {
    if boxes.is_empty() {
        return Ok(vec![]);
    }

    // 按面積降序排序
    let sort_boxes = |b: &mut Vec<(i32, i32, f64, f64)>| {
        b.sort_by(|a, b| {
            let area_a = ((a.1 - a.0 + 1) as f64) * (a.2 - a.3);
            let area_b = ((b.1 - b.0 + 1) as f64) * (b.2 - b.3);
            area_b.partial_cmp(&area_a).unwrap_or(std::cmp::Ordering::Equal)
        });
    };

    sort_boxes(&mut boxes);
    let mut merged_boxes = vec![];
    let mut iteration = 0;

    while !boxes.is_empty() {
        iteration += 1;
        let mut current_box = boxes.remove(0);
        let mut remaining_boxes = vec![];
        let mut merged = false;

        for box_ in boxes {
            let iou = calculate_iou(&current_box, &box_);
            if iou >= iou_threshold {
                current_box = merge_boxes(&current_box, &box_);
                merged = true;
            } else {
                remaining_boxes.push(box_);
            }
        }

        boxes = remaining_boxes;
        if merged {
            boxes.push(current_box);
            sort_boxes(&mut boxes);
        } else {
            merged_boxes.push(current_box);
        }

        if iteration > 10000 {
            return Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "Infinite loop detected in NMS"
            ));
        }
    }

    merged_boxes.sort_by_key(|b| b.0);
    Ok(merged_boxes)
}

#[pyfunction]
fn run_consolidation(
    opens: Vec<f64>,
    highs: Vec<f64>,
    lows: Vec<f64>,
    closes: Vec<f64>,
    window: i32,
    price_range_threshold: f64,
    slope_threshold: f64,
    iou_threshold: f64,
) -> PyResult<Vec<(i32, i32, f64, f64)>> {
    let n = opens.len();
    if n != highs.len() || highs.len() != lows.len() || lows.len() != closes.len() {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>("Input arrays must have equal length"));
    }
    if n == 0 || window <= 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>("Invalid window or empty input"));
    }

    let w = window as usize;
    let mut true_range = vec![0.0; n];
    let mut atr = vec![0.0; n];

    // 1. 預先計算 True Range (100% 對齊 Python)
    for i in 0..n {
        if i == 0 {
            true_range[i] = highs[i] - lows[i];
        } else {
            let high_low = highs[i] - lows[i];
            let high_close = (highs[i] - closes[i - 1]).abs();
            let low_close = (lows[i] - closes[i - 1]).abs();
            true_range[i] = high_low.max(high_close).max(low_close);
        }
    }

    // 2. 預先計算 14 週期的 ATR (100% 對齊 Python)
    let atr_period = 14;
    for i in 0..n {
        if i < atr_period - 1 {
            let sum_tr: f64 = true_range[0..=i].iter().sum();
            atr[i] = if i + 1 > 0 { sum_tr / (i + 1) as f64 } else { 0.0 };
        } else {
            let sum_tr: f64 = true_range[(i + 1 - atr_period)..=i].iter().sum();
            atr[i] = sum_tr / atr_period as f64;
        }
    }

    let mut range_ok = vec![false; n];
    let mut slope_ok = vec![false; n];
    let mut atr_ok = vec![false; n];
    let x_coeffs: Vec<f64> = (0..w).map(|x| x as f64).collect();

    // 3. 核心視窗計算
    for i in 0..n {
        if i < w {
            continue;
        }

        let l = i - w + 1;
        let r = i + 1; // 模擬 Python 切片 [l:r]

        // 條件 1: 價格範圍
        let window_high = highs[l..r].iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let window_low = lows[l..r].iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let price_range_ratio = (window_high - window_low) / window_high;
        range_ok[i] = price_range_ratio <= price_range_threshold;

        // 條件 2: 斜率
        let ma = closes[l..r].iter().sum::<f64>() / w as f64;
        let y = &closes[l..r];
        if let Ok(coeffs) = polyfit(&x_coeffs, y, 1) {
            // polyfit_rs 返回格式一般為 [intercept, slope]
            let slope = coeffs[1] / ma;
            slope_ok[i] = slope.abs() <= slope_threshold;
        }

        // 條件 3: ATR 縮小
        let historical_atr = atr[l..r].iter().sum::<f64>() / w as f64;
        atr_ok[i] = atr[i] <= historical_atr;
    }

    // 4. Combine conditions & Transform (還原區間)
    let bool_list: Vec<bool> = (0..n).map(|i| range_ok[i] && slope_ok[i] && atr_ok[i]).collect();
    let mut ranges = Vec::new();
    let mut start: Option<usize> = None;

    for i in 0..n {
        if bool_list[i] && start.is_none() {
            start = Some(i);
        } else if !bool_list[i] && start.is_some() {
            let s_idx = start.unwrap();
            let x0 = (s_idx as i32) - (window - 1);
            let x1 = (i - 1) as i32;

            let y_max = highs[s_idx..i].iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            let y_min = lows[s_idx..i].iter().fold(f64::INFINITY, |a, &b| a.min(b));

            ranges.push((x0, x1, y_max, y_min));
            start = None;
        }
    }

    if let Some(s_idx) = start {
        let x0 = (s_idx as i32) - (window - 1);
        let x1 = (n - 1) as i32;
        let y_max = highs[s_idx..n].iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        let y_min = lows[s_idx..n].iter().fold(f64::INFINITY, |a, &b| a.min(b));
        ranges.push((x0, x1, y_max, y_min));
    }

    // 5. NMS 篩選
    let merged_ranges = nms(ranges, iou_threshold)?;
    Ok(merged_ranges)
}

#[pymodule]
fn consolidation(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_consolidation, m)?)?;
    Ok(())
}
