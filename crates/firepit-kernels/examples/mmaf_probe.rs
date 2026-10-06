use cuda_async::device_operation::DeviceOp;
use cuda_core::{Device, Stream, f4e2m1fnx2, f8e4m3fn, f8e8m0fnu};
use cutile::DType;
use cutile::api::{self, DeviceOpReshape};
use cutile::tensor::{IntoPartition, PartitionMut, Tensor};
use cutile::tile_kernel::TileKernel;
use firepit_kernels::actq::{ActivationQuant, fake_quantize};
use firepit_kernels::gemm::{
    DEFAULT_GEMM_TILE, DEFAULT_GROUPED_GEMM_TILE, GemmTile, fp8_gemm_view, nvfp4_grouped_gemm_view,
};
use firepit_kernels::moe::{MoeDims, PrefillPlan};
use firepit_kernels::weights::{HostFp8Matrix, HostNvfp4Matrix, NVFP4_GROUP};
use std::error::Error;
use std::sync::Arc;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

// One prefill GEMM shape, timed with the current kernel and with mmaf_scaled on block-scaled
// inputs, each launch followed by a stream sync; the median of RUNS launches after WARMUP.
const WARMUP: usize = 3;
const RUNS: usize = 11;

#[cutile::module]
mod kernels {
    use cutile::core::*;

    #[cutile::entry()]
    pub fn mxfp8_gemm<const BM: i32, const BN: i32, const BK: i32, const BK_SCALES: i32>(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w: &Tensor<f8e4m3fn, { [-1, -1] }>,
        x_scales: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        w_scales: &Tensor<f8e8m0fnu, { [-1, -1] }>,
        row_scales: &Tensor<f32, { [1, -1] }>,
    ) {
        let pid = get_tile_block_id();
        let part_x = x.partition(shape![BM, BK]);
        let part_w = w.partition(shape![BN, BK]);
        let part_x_scales = x_scales.partition(shape![BM, BK_SCALES]);
        let part_w_scales = w_scales.partition(shape![BN, BK_SCALES]);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for k_tile in 0i32..num_tiles(&part_x, 1) {
            let tile_x = part_x.load([pid.0, k_tile]);
            let tile_w = part_w.load([pid.1, k_tile]).transpose();
            let tile_x_scales = part_x_scales.load([pid.0, k_tile]);
            let tile_w_scales = part_w_scales.load([pid.1, k_tile]).transpose();
            acc = mmaf_scaled(tile_x, tile_w, acc, tile_x_scales, tile_w_scales);
        }
        let row_scale: Tile<f32, { [1, BN] }> =
            row_scales.partition(shape![1, BN]).load([0, pid.1]);
        y.store(acc * row_scale.broadcast(shape![BM, BN]));
    }

    #[cutile::entry()]
    pub fn grouped_nvfp4_mmaf<
        const BM: i32,
        const BN: i32,
        const BK: i32,
        const BK_PACKED: i32,
        const BK_SCALES: i32,
    >(
        y: &mut Tensor<f32, { [BM, BN] }>,
        x: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        w: &Tensor<f4e2m1fnx2, { [-1, -1] }>,
        x_scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        w_scales: &Tensor<f8e4m3fn, { [-1, -1] }>,
        tile_experts: &Tensor<i32, { [-1] }>,
        row_tiles: i32,
        alpha: f32,
    ) {
        let pid: (i32, i32, i32) = get_tile_block_id();
        let expert_tile: Tile<i32, { [1] }> = tile_experts.partition(shape![1]).load([pid.0]);
        let expert: i32 = tile_to_scalar(expert_tile.reshape(shape![]));
        let row_tile = expert * row_tiles + pid.1;
        let part_x = x.partition(shape![BM, BK_PACKED]);
        let part_w = w.partition(shape![BN, BK_PACKED]);
        let part_x_scales = x_scales.partition(shape![BM, BK_SCALES]);
        let part_w_scales = w_scales.partition(shape![BN, BK_SCALES]);
        let mut acc: Tile<f32, { [BM, BN] }> = constant(0.0f32, shape![BM, BN]);
        for k_tile in 0i32..num_tiles(&part_x, 1) {
            let tile_x = part_x.load([pid.0, k_tile]).unpack(shape![BM, BK]);
            let tile_w = part_w
                .load([row_tile, k_tile])
                .unpack(shape![BN, BK])
                .transpose();
            let tile_x_scales = part_x_scales.load([pid.0, k_tile]);
            let tile_w_scales = part_w_scales.load([row_tile, k_tile]).transpose();
            acc = mmaf_scaled(tile_x, tile_w, acc, tile_x_scales, tile_w_scales);
        }
        let alpha: Tile<f32, { [BM, BN] }> = alpha.broadcast(shape![BM, BN]);
        y.store(acc * alpha);
    }
}

struct Lcg(u64);

impl Lcg {
    fn byte(&mut self) -> u8 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 56) as u8
    }

    fn unit(&mut self) -> f32 {
        (self.byte() as f32 - 128.0) / 64.0
    }
}

fn device<T: DType + Send + Sync + 'static>(
    stream: &Arc<Stream>,
    values: Vec<T>,
    shape: &[usize],
) -> Result<Tensor<T>> {
    Ok(api::copy_host_vec_to_device(&Arc::new(values))
        .reshape(shape)
        .sync_on(stream)?)
}

fn time(label: &str, mut launch: impl FnMut() -> Result<()>) -> Result<f64> {
    for _ in 0..WARMUP {
        launch()?;
    }
    let mut samples: Vec<f64> = (0..RUNS)
        .map(|_| {
            let started = Instant::now();
            launch()?;
            Ok(started.elapsed().as_secs_f64() * 1e3)
        })
        .collect::<Result<_>>()?;
    samples.sort_by(f64::total_cmp);
    let median = samples[RUNS / 2];
    println!(
        "TIME {label} median_ms={median:.3} min_ms={:.3} max_ms={:.3}",
        samples[0],
        samples[RUNS - 1]
    );
    Ok(median)
}

fn e4m3_unit_scales(rng: &mut Lcg, len: usize) -> Vec<f8e4m3fn> {
    (0..len).map(|_| f8e4m3fn(0x30 + rng.byte() % 16)).collect()
}

fn dense(stream: &Arc<Stream>, m: usize, n: usize, k: usize, bk: usize) -> Result<()> {
    let mut rng = Lcg(7);
    let tile = GemmTile {
        k: bk,
        ..DEFAULT_GEMM_TILE
    };
    let rows = m.div_ceil(tile.m) * tile.m;
    let bits: Vec<f8e4m3fn> = (0..n * k).map(|_| f8e4m3fn(rng.byte() & 0xbf)).collect();
    let row_scales: Vec<f32> = (0..n).map(|row| 0.25 + (row % 7) as f32 / 16.0).collect();
    let current =
        HostFp8Matrix::with_row_scales(bits.clone(), row_scales.clone(), n, k)?.upload(stream)?;
    let x = device(
        stream,
        (0..rows * k).map(|_| rng.unit()).collect(),
        &[rows, k],
    )?;
    let x_view = x.view(&[rows, k])?;
    let mut y = api::zeros::<f32>(&[rows, n]).sync_on(stream)?;
    println!(
        "SHAPE dense fp8 M={m} rows={rows} N={n} K={k} tile={}x{}x{}",
        tile.m, tile.n, tile.k
    );
    let current_ms = time("current fp8_rows_gemm (f32 x, bf16 hi/lo mma)", || {
        fp8_gemm_view(
            &current,
            0..n,
            &x_view,
            y.slice_mut(&[0..rows, 0..n])?.partition([tile.m, tile.n]),
            tile,
        )
        .submit(&mut firepit_kernels::sink::Eager(stream))?;
        Ok(())
    })?;
    let quant_ms = time(
        "activation quant upper bound (mxfp8 fake-quant, f32 out)",
        || {
            fake_quantize(ActivationQuant::Mxfp8, &x_view, stream)?;
            Ok(())
        },
    )?;
    let x8 = device(
        stream,
        (0..rows * k).map(|_| f8e4m3fn(rng.byte() & 0xbf)).collect(),
        &[rows, k],
    )?;
    let w8 = device(stream, bits, &[n, k])?;
    let scale = |len| vec![f8e8m0fnu(0x7f); len];
    let x_scales = device(stream, scale(rows * k / 32), &[rows, k / 32])?;
    let w_scales = device(stream, scale(n * k / 32), &[n, k / 32])?;
    let row_scales = device(stream, row_scales, &[1, n])?;
    let mmaf_ms = time(
        "mmaf_scaled mxfp8 (e4m3 x and w, e8m0 scales per 32)",
        || {
            kernels::mxfp8_gemm(
                (&mut y).partition([tile.m, tile.n]),
                &x8,
                &w8,
                &x_scales,
                &w_scales,
                &row_scales,
            )
            .generics(vec![
                tile.m.to_string(),
                tile.n.to_string(),
                tile.k.to_string(),
                (tile.k / 32).to_string(),
            ])
            .sync_on(stream)?;
            Ok(())
        },
    )?;
    println!(
        "RESULT dense fp8 current_ms={current_ms:.3} mmaf_ms={mmaf_ms:.3} quant_upper_ms={quant_ms:.3} saving_ms={:.3}",
        current_ms - mmaf_ms - quant_ms
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn grouped(
    stream: &Arc<Stream>,
    tokens: usize,
    experts: usize,
    top_k: usize,
    n: usize,
    k: usize,
    bk: usize,
) -> Result<()> {
    let mut rng = Lcg(11);
    let router = MoeDims::new(k, n, n, experts, top_k)?;
    let dims = router.with_shared_expert();
    let ids: Vec<i32> = (0..tokens)
        .flat_map(|token| {
            let mut picked: Vec<i32> = Vec::with_capacity(top_k + 1);
            let mut candidate = token * 7919;
            while picked.len() < top_k {
                let expert = (candidate % experts) as i32;
                if !picked.contains(&expert) {
                    picked.push(expert);
                }
                candidate += 31;
            }
            picked.push(experts as i32);
            picked
        })
        .collect();
    let weights = vec![1.0f32; ids.len()];
    let tile = GemmTile {
        k: bk,
        ..DEFAULT_GROUPED_GEMM_TILE
    };
    let plan = PrefillPlan::parse(&ids, &weights, &dims, tile.m, stream)?;
    let rows = plan.layout().padded_rows();
    let expert_rows = dims.experts() * n;
    let packed: Vec<f4e2m1fnx2> = (0..expert_rows * k / 2)
        .map(|_| f4e2m1fnx2::from_bits(rng.byte()))
        .collect();
    let scales = e4m3_unit_scales(&mut rng, expert_rows * k / NVFP4_GROUP);
    let current = HostNvfp4Matrix::from_parts(packed.clone(), scales.clone(), 0.5, expert_rows, k)?
        .upload(stream)?;
    let x = device(
        stream,
        (0..rows * k).map(|_| rng.unit()).collect(),
        &[rows, k],
    )?;
    let x_view = x.view(&[rows, k])?;
    let mut y = api::zeros::<f32>(&[rows, n]).sync_on(stream)?;
    println!(
        "SHAPE grouped nvfp4 tokens={tokens} slots={} padded_rows={rows} experts={} N={n} K={k} tile={}x{}x{}",
        dims.top_k(),
        dims.experts(),
        tile.m,
        tile.n,
        tile.k
    );
    let current_ms = time(
        "current grouped_nvfp4_gemm (f32 x, unpack to bf16, hi/lo mma)",
        || {
            nvfp4_grouped_gemm_view(
                &current,
                &x_view,
                y.slice_mut(&[0..rows, 0..n])?.partition([tile.m, tile.n]),
                &plan,
                n,
                tile,
            )
            .submit(&mut firepit_kernels::sink::Eager(stream))?;
            Ok(())
        },
    )?;
    let quant_ms = time(
        "activation quant upper bound (nvfp4 fake-quant, f32 out)",
        || {
            fake_quantize(ActivationQuant::Nvfp4, &x_view, stream)?;
            Ok(())
        },
    )?;
    let x4 = device(
        stream,
        (0..rows * k / 2)
            .map(|_| f4e2m1fnx2::from_bits(rng.byte()))
            .collect(),
        &[rows, k / 2],
    )?;
    let x_scales = device(
        stream,
        e4m3_unit_scales(&mut rng, rows * k / NVFP4_GROUP),
        &[rows, k / NVFP4_GROUP],
    )?;
    let w4 = device(stream, packed, &[expert_rows, k / 2])?;
    let w_scales = device(stream, scales, &[expert_rows, k / NVFP4_GROUP])?;
    let tile_experts = device(
        stream,
        plan.layout().tile_experts().to_vec(),
        &[plan.layout().tile_experts().len()],
    )?;
    let mmaf_ms = time(
        "mmaf_scaled nvfp4 grouped (fp4 x and w, e4m3 scales per 16)",
        || {
            kernels::grouped_nvfp4_mmaf(
                (&mut y).partition([tile.m, tile.n]),
                &x4,
                &w4,
                &x_scales,
                &w_scales,
                &tile_experts,
                (n / tile.n) as i32,
                0.5,
            )
            .generics(vec![
                tile.m.to_string(),
                tile.n.to_string(),
                tile.k.to_string(),
                (tile.k / 2).to_string(),
                (tile.k / NVFP4_GROUP).to_string(),
            ])
            .sync_on(stream)?;
            Ok(())
        },
    )?;
    println!(
        "RESULT grouped nvfp4 current_ms={current_ms:.3} mmaf_ms={mmaf_ms:.3} quant_upper_ms={quant_ms:.3} saving_ms={:.3}",
        current_ms - mmaf_ms - quant_ms
    );
    Ok(())
}

fn main() -> Result<()> {
    if cfg!(debug_assertions) {
        return Err("measurement requires --release".into());
    }
    let usage = "usage: mmaf_probe dense M N K BK | mmaf_probe grouped TOKENS EXPERTS TOP_K N K BK";
    let args: Vec<String> = std::env::args().skip(1).collect();
    let numbers: Vec<usize> = args
        .iter()
        .skip(1)
        .map(|a| a.parse())
        .collect::<std::result::Result<_, _>>()?;
    cutile::jit_cache::enable_default()?;
    let stream: Arc<Stream> = Device::new(0)?.new_stream()?;
    match (args.first().map(String::as_str), numbers.as_slice()) {
        (Some("dense"), &[m, n, k, bk]) => dense(&stream, m, n, k, bk),
        (Some("grouped"), &[tokens, experts, top_k, n, k, bk]) => {
            grouped(&stream, tokens, experts, top_k, n, k, bk)
        }
        _ => Err(usage.into()),
    }
}
