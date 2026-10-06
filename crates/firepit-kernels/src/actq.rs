use cuda_async::device_operation::DeviceOp;
use cutile::api;
use cutile::tensor::{PartitionMut, Tensor, TensorView};
use cutile::tile_kernel::{TileKernel, ToHostVecOp};
use std::sync::Arc;

pub const MXFP8_BLOCK: usize = 32;
pub const NVFP4_ACTIVATION_BLOCK: usize = 16;
const E2M1_MAX: f32 = 6.0;
const E4M3_MAX: f32 = 448.0;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    #[cutile::entry()]
    pub fn mxfp8_fake_quant<const K: i32, const G: i32>(
        out: &mut Tensor<f32, { [1, K] }>,
        input: &Tensor<f32, { [-1, K] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let x: Tile<f32, { [G, 32] }> = input
            .partition(shape![1, K])
            .load([pid.0, 0])
            .reshape(shape![G, 32]);
        let amax: Tile<f32, { [G] }> = reduce_max(absf(x), 1i32);
        let amax: Tile<f32, { [G] }> = amax.reshape(shape![G]);
        let bits: Tile<i32, { [G] }> = bitcast(amax);
        let exponent_mask: Tile<i32, { [G] }> = constant(0x7F80_0000i32, shape![G]);
        let exponent: Tile<i32, { [G] }> = bits & exponent_mask;
        let floor_power: Tile<f32, { [G] }> = bitcast(exponent);
        let element_power: Tile<f32, { [G] }> = constant(256.0f32, shape![G]);
        let smallest_bits: Tile<i32, { [G] }> = constant(0x0040_0000i32, shape![G]);
        let smallest: Tile<f32, { [G] }> = bitcast(smallest_bits);
        let scale = floor_power / element_power;
        let scale = select(lt_tile(scale, smallest), smallest, scale);
        let scale: Tile<f32, { [G, 32] }> = scale.reshape(shape![G, 1]).broadcast(shape![G, 32]);
        let scaled = x / scale;
        let high: Tile<f32, { [G, 32] }> = constant(448.0f32, shape![G, 32]);
        let low: Tile<f32, { [G, 32] }> = constant(-448.0f32, shape![G, 32]);
        let clamped = select(
            lt_tile(high, scaled),
            high,
            select(lt_tile(scaled, low), low, scaled),
        );
        let quantized: Tile<f8e4m3fn, { [G, 32] }> = ftof(clamped, rounding::NearestEven);
        let restored: Tile<f32, { [G, 32] }> = convert_tile(quantized);
        out.store((restored * scale).reshape(shape![1, K]));
    }

    #[cutile::entry()]
    pub fn row_amax<const K: i32>(
        out: &mut Tensor<f32, { [1, 1] }>,
        input: &Tensor<f32, { [-1, K] }>,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let x: Tile<f32, { [1, K] }> = input.partition(shape![1, K]).load([pid.0, 0]);
        let amax: Tile<f32, { [1] }> = reduce_max(absf(x), 1i32);
        out.store(amax.reshape(shape![1, 1]));
    }

    #[cutile::entry()]
    pub fn nvfp4_fake_quant<const K: i32, const G: i32>(
        out: &mut Tensor<f32, { [1, K] }>,
        input: &Tensor<f32, { [-1, K] }>,
        tensor_scale: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let x: Tile<f32, { [G, 16] }> = input
            .partition(shape![1, K])
            .load([pid.0, 0])
            .reshape(shape![G, 16]);
        let amax: Tile<f32, { [G] }> = reduce_max(absf(x), 1i32);
        let amax: Tile<f32, { [G] }> = amax.reshape(shape![G]);
        let global = tensor_scale.broadcast(shape![G]);
        let e2m1_max: Tile<f32, { [G] }> = constant(6.0f32, shape![G]);
        let block = amax / (e2m1_max * global);
        let one: Tile<f32, { [G] }> = constant(1.0f32, shape![G]);
        let nothing: Tile<f32, { [G] }> = constant(0.0f32, shape![G]);
        let block = select(eq_tile(block, nothing), one, block);
        let block_low: Tile<f32, { [G] }> = constant(0.001953125f32, shape![G]);
        let block_high: Tile<f32, { [G] }> = constant(448.0f32, shape![G]);
        let block = select(
            lt_tile(block_high, block),
            block_high,
            select(lt_tile(block, block_low), block_low, block),
        );
        let block: Tile<f8e4m3fn, { [G] }> = ftof(block, rounding::NearestEven);
        let block: Tile<f32, { [G] }> = convert_tile(block);
        let block: Tile<f32, { [G, 16] }> = block.reshape(shape![G, 1]).broadcast(shape![G, 16]);
        let global: Tile<f32, { [G, 16] }> = tensor_scale.broadcast(shape![G, 16]);
        let scaled = x / (block * global);
        let limit: Tile<f32, { [G, 16] }> = constant(6.0f32, shape![G, 16]);
        let magnitude = absf(scaled);
        let magnitude = select(lt_tile(limit, magnitude), limit, magnitude);
        let two: Tile<f32, { [G, 16] }> = constant(2.0f32, shape![G, 16]);
        let four: Tile<f32, { [G, 16] }> = constant(4.0f32, shape![G, 16]);
        let half: Tile<f32, { [G, 16] }> = constant(0.5f32, shape![G, 16]);
        let unit: Tile<f32, { [G, 16] }> = constant(1.0f32, shape![G, 16]);
        let step = select(
            lt_tile(magnitude, two),
            half,
            select(lt_tile(magnitude, four), unit, two),
        );
        let steps = magnitude / step;
        let nearest = floor(steps + half);
        let tie = eq_tile(nearest - steps, half);
        let odd = eq_tile(nearest - floor(nearest * half) * two, unit);
        let nearest = select(tie, select(odd, nearest - unit, nearest), nearest);
        let value = nearest * step;
        let zero: Tile<f32, { [G, 16] }> = constant(0.0f32, shape![G, 16]);
        let value = select(lt_tile(scaled, zero), zero - value, value);
        out.store(((value * block) * global).reshape(shape![1, K]));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationQuant {
    Mxfp8,
    Nvfp4,
}

pub fn fake_quantize(
    quant: ActivationQuant,
    x: &TensorView<'_, f32>,
    stream: &Arc<cuda_core::Stream>,
) -> Result<Tensor<f32>, Box<dyn std::error::Error>> {
    let (rows, k) = (x.shape()[0] as usize, x.shape()[1] as usize);
    let mut out = api::zeros::<f32>(&[rows, k]).sync_on(stream)?;
    match quant {
        ActivationQuant::Mxfp8 => {
            if k % MXFP8_BLOCK != 0 {
                return Err(format!("MXFP8 needs K divisible by {MXFP8_BLOCK}, got {k}").into());
            }
            kernels::mxfp8_fake_quant((&mut out).partition([1, k]), x)
                .generics(vec![k.to_string(), (k / MXFP8_BLOCK).to_string()])
                .sync_on(stream)?;
        }
        ActivationQuant::Nvfp4 => {
            if k % NVFP4_ACTIVATION_BLOCK != 0 {
                return Err(format!(
                    "NVFP4 needs K divisible by {NVFP4_ACTIVATION_BLOCK}, got {k}"
                )
                .into());
            }
            let mut amax = api::zeros::<f32>(&[rows, 1]).sync_on(stream)?;
            kernels::row_amax((&mut amax).partition([1, 1]), x)
                .generics(vec![k.to_string()])
                .sync_on(stream)?;
            let amax = amax
                .dup()
                .to_host_vec()
                .sync_on(stream)?
                .into_iter()
                .fold(0.0f32, f32::max);
            let tensor_scale = if amax == 0.0 {
                1.0
            } else {
                amax / (E2M1_MAX * E4M3_MAX)
            };
            kernels::nvfp4_fake_quant((&mut out).partition([1, k]), x, tensor_scale)
                .generics(vec![
                    k.to_string(),
                    (k / NVFP4_ACTIVATION_BLOCK).to_string(),
                ])
                .sync_on(stream)?;
        }
    }
    Ok(out)
}
