mod common;

use cuda_async::device_operation::DeviceOp;
use cutile::api::{self, DeviceOpReshape};
use cutile::tensor::ToHostVec;
use firepit_kernels::actq::{ActivationQuant, MXFP8_BLOCK, NVFP4_ACTIVATION_BLOCK, fake_quantize};
use std::sync::Arc;

fn e4m3_values() -> Vec<(u8, f32)> {
    (0u8..=0x7e)
        .map(|code| {
            let (exponent, mantissa) = ((code >> 3) as i32, (code & 7) as f32);
            let value = if exponent == 0 {
                mantissa / 8.0 * 2f32.powi(-6)
            } else {
                (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
            };
            (code, value)
        })
        .collect()
}

fn round_e4m3(value: f32) -> f32 {
    let magnitude = value.abs().min(448.0);
    let nearest = e4m3_values()
        .into_iter()
        .min_by(|(a_code, a), (b_code, b)| {
            let (da, db) = ((a - magnitude).abs(), (b - magnitude).abs());
            da.total_cmp(&db).then((a_code & 1).cmp(&(b_code & 1)))
        })
        .unwrap()
        .1;
    nearest.copysign(value)
}

fn round_e2m1(value: f32) -> f32 {
    let bounds = [0.25f32, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
    let values = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let magnitude = value.abs();
    let below = bounds.iter().filter(|&&bound| bound < magnitude).count();
    let tie_up = [bounds[1], bounds[3], bounds[5]].contains(&magnitude) as usize;
    values[below + tie_up].copysign(value)
}

fn mxfp8_reference(row: &[f32]) -> Vec<f32> {
    row.chunks_exact(MXFP8_BLOCK)
        .flat_map(|block| {
            let amax = block.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let floor_power = if amax > 0.0 {
                (amax as f64).log2().floor().exp2()
            } else {
                0.0
            };
            let scale = ((floor_power / 256.0) as f32).max(2f32.powi(-127));
            block.iter().map(move |&x| round_e4m3(x / scale) * scale)
        })
        .collect()
}

fn nvfp4_reference(values: &[f32], k: usize) -> Vec<f32> {
    let amax = values.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let global = if amax == 0.0 {
        1.0
    } else {
        amax / (6.0 * 448.0)
    };
    values
        .chunks_exact(k)
        .flat_map(|row| row.chunks_exact(NVFP4_ACTIVATION_BLOCK))
        .flat_map(|block| {
            let block_amax = block.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let scale = block_amax / (6.0 * global);
            let scale = if scale == 0.0 { 1.0 } else { scale };
            let scale = round_e4m3(scale.clamp(2f32.powi(-9), 448.0));
            block
                .iter()
                .map(move |&x| (round_e2m1(x / (scale * global)) * scale) * global)
        })
        .collect()
}

fn inputs(rows: usize, k: usize) -> Vec<f32> {
    (0..rows * k)
        .map(|i| {
            let row = i / k;
            if row == 1 {
                return 0.0;
            }
            let unit = ((i * 7919 % 104729) as f32 / 104729.0) - 0.5;
            unit * 2f32.powi((i % 23) as i32 - 11) * (1 + row % 5) as f32
        })
        .collect()
}

fn gpu(quant: ActivationQuant, values: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let stream = common::stream();
    let x = api::copy_host_vec_to_device(&Arc::new(values.to_vec()))
        .reshape(&[rows, k])
        .sync_on(&stream)
        .unwrap();
    let view = x.view(&[rows, k]).unwrap();
    fake_quantize(quant, &view, &stream)
        .unwrap()
        .to_host_vec()
        .sync_on(&stream)
        .unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn mxfp8_fake_quant_follows_the_ocp_mx_conversion() {
    let (rows, k) = (6, 2048);
    let values = inputs(rows, k);
    let expected: Vec<f32> = values.chunks_exact(k).flat_map(mxfp8_reference).collect();
    assert_eq!(
        bits(&gpu(ActivationQuant::Mxfp8, &values, rows, k)),
        bits(&expected)
    );
}

#[test]
fn nvfp4_fake_quant_follows_the_modelopt_conversion() {
    let (rows, k) = (6, 512);
    let values = inputs(rows, k);
    let expected = nvfp4_reference(&values, k);
    assert_eq!(
        bits(&gpu(ActivationQuant::Nvfp4, &values, rows, k)),
        bits(&expected)
    );
}

#[test]
fn e2m1_and_e4m3_references_round_ties_to_even() {
    for (value, expected) in [
        (0.25, 0.0),
        (0.75, 1.0),
        (1.25, 1.0),
        (1.75, 2.0),
        (2.5, 2.0),
        (3.5, 4.0),
        (5.0, 4.0),
        (7.0, 6.0),
    ] {
        assert_eq!(round_e2m1(value), expected, "{value}");
        assert_eq!(round_e2m1(-value), -expected, "{value}");
    }
    assert_eq!(round_e4m3(1.0625), 1.0);
    assert_eq!(round_e4m3(1.1875), 1.25);
    assert_eq!(round_e4m3(1000.0), 448.0);
}
