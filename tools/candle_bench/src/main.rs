use anyhow::{bail, Result};
use candle_core::safetensors::load as load_safetensors;
use candle_core::{DType, Device, Module, Tensor, D};
use candle_nn::{ops, Conv2d, Conv2dConfig, Embedding, LayerNorm, Linear};
use std::collections::HashMap;
use std::env;
use std::fs;
use std::time::Instant;

fn read_npy_raw(path: &str) -> Result<(Vec<usize>, String, Vec<u8>)> {
    let bytes = fs::read(path)?;
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("invalid npy header: {path}");
    }
    let major = bytes[6];
    let (hdr_len, data_off) = if major == 1 {
        let header_bytes_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (header_bytes_len, 10 + header_bytes_len)
    } else {
        let header_bytes_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (header_bytes_len, 12 + header_bytes_len)
    };
    let hdr = std::str::from_utf8(&bytes[data_off - hdr_len..data_off])?;
    let descr_pos = hdr.find("'descr'").ok_or_else(|| anyhow::anyhow!("missing descr"))?;
    let after_descr = &hdr[descr_pos + 7..];
    let q1 = after_descr.find('\'').unwrap() + 1;
    let q2 = after_descr[q1..].find('\'').unwrap() + q1;
    let descr = after_descr[q1..q2].to_string();

    let s1 = hdr.find('(').unwrap() + 1;
    let s2 = hdr[s1..].find(')').unwrap() + s1;
    let mut shape = Vec::new();
    for part in hdr[s1..s2].split(',') {
        let trimmed = part.trim();
        if !trimmed.is_empty() {
            shape.push(trimmed.parse::<usize>()?);
        }
    }
    Ok((shape, descr, bytes[data_off..].to_vec()))
}

fn write_npy_f32(path: &str, data: &[f32], shape: &[usize]) -> Result<()> {
    let shape_str = if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        format!(
            "({})",
            shape.iter().map(|dim| dim.to_string()).collect::<Vec<_>>().join(", ")
        )
    };
    let mut hdr = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(' ');
    }
    hdr.push('\n');
    let mut out = Vec::with_capacity(10 + hdr.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    for val in data {
        out.extend_from_slice(&val.to_le_bytes());
    }
    fs::write(path, out)?;
    Ok(())
}

fn load_input_tensor(path: &str, device: &Device, float_dtype: DType) -> Result<Tensor> {
    let (shape, descr, raw) = read_npy_raw(path)?;
    if descr.contains("i8") {
        let mut vals = Vec::with_capacity(raw.len() / 8);
        for chunk in raw.chunks_exact(8) {
            vals.push(i64::from_le_bytes(chunk.try_into()?));
        }
        Ok(Tensor::from_vec(vals, shape, device)?)
    } else {
        let mut vals = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            vals.push(f32::from_le_bytes(chunk.try_into()?));
        }
        Ok(Tensor::from_vec(vals, shape, device)?.to_dtype(float_dtype)?)
    }
}

fn cosine_sim(left: &[f32], right: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut norm_left = 0.0f64;
    let mut norm_right = 0.0f64;
    for (lhs, rhs) in left.iter().zip(right.iter()) {
        let lhs_f64 = *lhs as f64;
        let rhs_f64 = *rhs as f64;
        dot += lhs_f64 * rhs_f64;
        norm_left += lhs_f64 * lhs_f64;
        norm_right += rhs_f64 * rhs_f64;
    }
    dot / (norm_left.sqrt() * norm_right.sqrt()).max(1e-30)
}

fn get_weight(weights: &HashMap<String, Tensor>, key: &str) -> Result<Tensor> {
    weights
        .get(key)
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("missing weight {key}"))
}

fn forward_bge(weights: &HashMap<String, Tensor>, input_ids: &Tensor, device: &Device) -> Result<Tensor> {
    let (_, seq_len) = input_ids.dims2()?;
    let word_embed = Embedding::new(get_weight(weights, "word_embeddings.weight")?, 384);
    let pos_embed = Embedding::new(get_weight(weights, "position_embeddings.weight")?, 384);
    let type_embed = Embedding::new(get_weight(weights, "token_type_embeddings.weight")?, 384);
    let pos_ids = Tensor::arange(0i64, seq_len as i64, device)?.unsqueeze(0)?;
    let type_ids = Tensor::zeros((1, seq_len), DType::I64, device)?;
    let mut hidden = (word_embed.forward(input_ids)? + pos_embed.forward(&pos_ids)?)?;
    hidden = (hidden + type_embed.forward(&type_ids)?)?;
    let embed_norm = LayerNorm::new(
        get_weight(weights, "embed_norm.weight")?,
        get_weight(weights, "embed_norm.bias")?,
        1e-12,
    );
    hidden = embed_norm.forward(&hidden)?;
    let heads = 12usize;
    let head_dim = 32usize;
    let scale = 1.0f64 / (head_dim as f64).sqrt();
    for idx in 0..12 {
        let prefix = format!("layers.{idx}");
        let query_proj = Linear::new(
            get_weight(weights, &format!("{prefix}.attention.query.weight"))?,
            Some(get_weight(weights, &format!("{prefix}.attention.query.bias"))?),
        );
        let key_proj = Linear::new(
            get_weight(weights, &format!("{prefix}.attention.key.weight"))?,
            Some(get_weight(weights, &format!("{prefix}.attention.key.bias"))?),
        );
        let value_proj = Linear::new(
            get_weight(weights, &format!("{prefix}.attention.value.weight"))?,
            Some(get_weight(weights, &format!("{prefix}.attention.value.bias"))?),
        );
        let out_proj = Linear::new(
            get_weight(weights, &format!("{prefix}.attention.dense.weight"))?,
            Some(get_weight(weights, &format!("{prefix}.attention.dense.bias"))?),
        );
        let attn_norm = LayerNorm::new(
            get_weight(weights, &format!("{prefix}.attention.layer_norm.weight"))?,
            get_weight(weights, &format!("{prefix}.attention.layer_norm.bias"))?,
            1e-12,
        );
        let queries = query_proj.forward(&hidden)?.reshape((1, seq_len, heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
        let keys = key_proj.forward(&hidden)?.reshape((1, seq_len, heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
        let values = value_proj.forward(&hidden)?.reshape((1, seq_len, heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
        let scores = (queries.matmul(&keys.transpose(2, 3)?)? * scale)?;
        let probs = ops::softmax(&scores, D::Minus1)?;
        let context = probs.matmul(&values)?.permute((0, 2, 1, 3))?.contiguous()?.reshape((1, seq_len, 384))?;
        let attn_out = attn_norm.forward(&(hidden + out_proj.forward(&context)?)?)?;

        let ffn_in = Linear::new(
            get_weight(weights, &format!("{prefix}.ffn_in.weight"))?,
            Some(get_weight(weights, &format!("{prefix}.ffn_in.bias"))?),
        );
        let ffn_out = Linear::new(
            get_weight(weights, &format!("{prefix}.ffn_out.weight"))?,
            Some(get_weight(weights, &format!("{prefix}.ffn_out.bias"))?),
        );
        let out_norm = LayerNorm::new(
            get_weight(weights, &format!("{prefix}.output_norm.weight"))?,
            get_weight(weights, &format!("{prefix}.output_norm.bias"))?,
            1e-12,
        );
        let ffn_hidden = ffn_out.forward(&ffn_in.forward(&attn_out)?.gelu_erf()?)?;
        hidden = out_norm.forward(&(attn_out + ffn_hidden)?)?;
    }
    let cls_vec = hidden.narrow(1, 0, 1)?.squeeze(1)?;
    let norm = (cls_vec.sqr()?.sum_keepdim(D::Minus1)? + 1e-12)?.sqrt()?;
    Ok(cls_vec.broadcast_div(&norm)?.to_dtype(DType::F32)?)
}

fn eval_bn(input: &Tensor, weights: &HashMap<String, Tensor>, prefix: &str) -> Result<Tensor> {
    let gamma = get_weight(weights, &format!("{prefix}.weight"))?;
    let beta = get_weight(weights, &format!("{prefix}.bias"))?;
    let running_mean = get_weight(weights, &format!("{prefix}.running_mean"))?;
    let running_var = get_weight(weights, &format!("{prefix}.running_var"))?;
    let channels = gamma.dim(0)?;
    let inv_std = (running_var + 1e-5)?.sqrt()?.recip()?;
    let scale = (&gamma * &inv_std)?.reshape((1, channels, 1, 1))?;
    let shift = (&beta - &running_mean * &gamma * &inv_std)?.reshape((1, channels, 1, 1))?;
    Ok(input.broadcast_mul(&scale)?.broadcast_add(&shift)?)
}

fn forward_resnet18(weights: &HashMap<String, Tensor>, input: &Tensor) -> Result<Tensor> {
    let stem_conv = Conv2d::new(
        get_weight(weights, "conv1.weight")?,
        None,
        Conv2dConfig { padding: 3, stride: 2, dilation: 1, groups: 1, cudnn_fwd_algo: None },
    );
    let mut tensor = eval_bn(&stem_conv.forward(input)?, weights, "bn1")?.relu()?;
    tensor = tensor.pad_with_zeros(2, 1, 1)?.pad_with_zeros(3, 1, 1)?.max_pool2d_with_stride(3, 2)?;
    let stages = [
        ("layer1.0", 1usize, false), ("layer1.1", 1, false),
        ("layer2.0", 2, true), ("layer2.1", 1, false),
        ("layer3.0", 2, true), ("layer3.1", 1, false),
        ("layer4.0", 2, true), ("layer4.1", 1, false),
    ];
    for (prefix, stride, downsample) in stages {
        let identity = if downsample {
            let down_conv = Conv2d::new(
                get_weight(weights, &format!("{prefix}.downsample.0.weight"))?,
                None,
                Conv2dConfig { padding: 0, stride, dilation: 1, groups: 1, cudnn_fwd_algo: None },
            );
            eval_bn(&down_conv.forward(&tensor)?, weights, &format!("{prefix}.downsample.1"))?
        } else {
            tensor.clone()
        };
        let conv1 = Conv2d::new(
            get_weight(weights, &format!("{prefix}.conv1.weight"))?,
            None,
            Conv2dConfig { padding: 1, stride, dilation: 1, groups: 1, cudnn_fwd_algo: None },
        );
        let hidden = eval_bn(&conv1.forward(&tensor)?, weights, &format!("{prefix}.bn1"))?.relu()?;
        let conv2 = Conv2d::new(
            get_weight(weights, &format!("{prefix}.conv2.weight"))?,
            None,
            Conv2dConfig { padding: 1, stride: 1, dilation: 1, groups: 1, cudnn_fwd_algo: None },
        );
        let out = eval_bn(&conv2.forward(&hidden)?, weights, &format!("{prefix}.bn2"))?;
        tensor = (out + identity)?.relu()?;
    }
    let gap = tensor.mean_keepdim(3)?.mean_keepdim(2)?.flatten_from(1)?;
    let classifier = Linear::new(get_weight(weights, "fc.weight")?, Some(get_weight(weights, "fc.bias")?));
    Ok(classifier.forward(&gap)?.to_dtype(DType::F32)?)
}

fn eval_rmsnorm(input: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let variance = input.to_dtype(DType::F32)?.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_rms = (variance + eps)?.sqrt()?.recip()?;
    let normed = input.to_dtype(DType::F32)?.broadcast_mul(&inv_rms)?.to_dtype(input.dtype())?;
    Ok(normed.broadcast_mul(weight)?)
}

fn apply_half_rope(tensor: &Tensor, cos: &Tensor, sin: &Tensor, half: usize) -> Result<Tensor> {
    let first = tensor.narrow(D::Minus1, 0, half)?;
    let second = tensor.narrow(D::Minus1, half, half)?;
    let out_first = (first.broadcast_mul(cos)? - second.broadcast_mul(sin)?)?;
    let out_second = (first.broadcast_mul(sin)? + second.broadcast_mul(cos)?)?;
    Ok(Tensor::cat(&[&out_first, &out_second], D::Minus1)?)
}

fn forward_llama(weights: &HashMap<String, Tensor>, input_ids: &Tensor, device: &Device) -> Result<Tensor> {
    let (_, seq_len) = input_ids.dims2()?;
    let tok_emb = Embedding::new(get_weight(weights, "tok_emb.weight")?, 768);
    let mut hidden = tok_emb.forward(input_ids)?;
    let cos = get_weight(weights, "rope_cos")?;
    let sin = get_weight(weights, "rope_sin")?;
    let q_heads = 12usize;
    let kv_heads = 4usize;
    let head_dim = 64usize;
    let half = head_dim / 2;
    let repeat_factor = q_heads / kv_heads;
    let scale = 1.0f64 / (head_dim as f64).sqrt();
    let mut mask_vals = vec![0.0f32; seq_len * seq_len];
    for row in 0..seq_len {
        for col in (row + 1)..seq_len {
            mask_vals[row * seq_len + col] = f32::NEG_INFINITY;
        }
    }
    let causal_mask = Tensor::from_vec(mask_vals, (1, 1, seq_len, seq_len), device)?.to_dtype(hidden.dtype())?;
    for idx in 0..12 {
        let prefix = format!("layers.{idx}");
        let norm1_w = get_weight(weights, &format!("{prefix}.norm1.weight"))?;
        let norm1_out = eval_rmsnorm(&hidden, &norm1_w, 1e-5)?;
        let q_proj = Linear::new(get_weight(weights, &format!("{prefix}.q_proj.weight"))?, None);
        let k_proj = Linear::new(get_weight(weights, &format!("{prefix}.k_proj.weight"))?, None);
        let v_proj = Linear::new(get_weight(weights, &format!("{prefix}.v_proj.weight"))?, None);
        let o_proj = Linear::new(get_weight(weights, &format!("{prefix}.o_proj.weight"))?, None);

        let queries = q_proj.forward(&norm1_out)?.reshape((1, seq_len, q_heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
        let keys = k_proj.forward(&norm1_out)?.reshape((1, seq_len, kv_heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
        let values = v_proj.forward(&norm1_out)?.reshape((1, seq_len, kv_heads, head_dim))?.permute((0, 2, 1, 3))?.contiguous()?;
        let queries = apply_half_rope(&queries, &cos, &sin, half)?;
        let keys = apply_half_rope(&keys, &cos, &sin, half)?;
        let keys_exp = keys
            .unsqueeze(2)?
            .expand((1, kv_heads, repeat_factor, seq_len, head_dim))?
            .reshape((1, q_heads, seq_len, head_dim))?
            .contiguous()?;
        let values_exp = values
            .unsqueeze(2)?
            .expand((1, kv_heads, repeat_factor, seq_len, head_dim))?
            .reshape((1, q_heads, seq_len, head_dim))?
            .contiguous()?;
        let scores = ((queries.matmul(&keys_exp.transpose(2, 3)?)? * scale)?).broadcast_add(&causal_mask)?;
        let probs = ops::softmax(&scores, D::Minus1)?;
        let context = probs.matmul(&values_exp)?.permute((0, 2, 1, 3))?.contiguous()?.reshape((1, seq_len, 768))?;
        hidden = (hidden + o_proj.forward(&context)?)?;

        let norm2_w = get_weight(weights, &format!("{prefix}.norm2.weight"))?;
        let norm2_out = eval_rmsnorm(&hidden, &norm2_w, 1e-5)?;
        let gate_proj = Linear::new(get_weight(weights, &format!("{prefix}.gate_proj.weight"))?, None);
        let up_proj = Linear::new(get_weight(weights, &format!("{prefix}.up_proj.weight"))?, None);
        let down_proj = Linear::new(get_weight(weights, &format!("{prefix}.down_proj.weight"))?, None);
        let swiglu = (gate_proj.forward(&norm2_out)?.silu()? * up_proj.forward(&norm2_out)?)?;
        hidden = (hidden + down_proj.forward(&swiglu)?)?;
    }
    let final_w = get_weight(weights, "norm.weight")?;
    let final_norm = eval_rmsnorm(&hidden, &final_w, 1e-5)?;
    let lm_head = Linear::new(get_weight(weights, "lm_head.weight")?, None);
    Ok(lm_head.forward(&final_norm)?.to_dtype(DType::F32)?)
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|lhs, rhs| lhs.partial_cmp(rhs).unwrap());
    let len = vals.len();
    if len % 2 == 1 { vals[len / 2] } else { 0.5 * (vals[len / 2 - 1] + vals[len / 2]) }
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 7 {
        bail!("usage: candle_bench <model> <weights.safetensors> <input.npy> <ref.npy> <dtype:f32|f16> <device:metal|cpu> [warmup] [iters] [out.npy]");
    }
    let model = &args[1];
    let st_path = &args[2];
    let in_path = &args[3];
    let ref_path = &args[4];
    let dtype_str = &args[5];
    let dev_str = &args[6];
    let warmup: usize = args.get(7).and_then(|arg_text| arg_text.parse().ok()).unwrap_or(10);
    let iters: usize = args.get(8).and_then(|arg_text| arg_text.parse().ok()).unwrap_or(30);
    let out_path = args.get(9);

    let dev = if dev_str == "metal" { Device::new_metal(0)? } else { Device::Cpu };
    let dt = if dtype_str == "f16" { DType::F16 } else { DType::F32 };

    let raw_weights = load_safetensors(st_path, &dev)?;
    let mut weights = HashMap::with_capacity(raw_weights.len());
    for (name, tensor) in raw_weights {
        let converted = if tensor.dtype() == dt { tensor } else { tensor.to_dtype(dt)? };
        weights.insert(name, converted);
    }
    let input_tensor = load_input_tensor(in_path, &dev, dt)?;
    let (_, _, ref_raw) = read_npy_raw(ref_path)?;
    let ref_vals: Vec<f32> = ref_raw.chunks_exact(4).map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap())).collect();

    let run_once = || -> Result<Tensor> {
        match model.as_str() {
            "bge_small_en_v1_5" => forward_bge(&weights, &input_tensor, &dev),
            "llama_85m_prefill" => forward_llama(&weights, &input_tensor, &dev),
            "resnet18_224" => forward_resnet18(&weights, &input_tensor),
            _ => bail!("unsupported model: {model}"),
        }
    };

    for _ in 0..warmup {
        let out = run_once()?;
        let _ = &out;
        dev.synchronize()?;
    }
    let mut times = Vec::with_capacity(iters);
    let mut last_out: Option<Tensor> = None;
    for _ in 0..iters {
        let start = Instant::now();
        let out = run_once()?;
        dev.synchronize()?;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        last_out = Some(out);
    }
    let final_tensor = last_out.unwrap();
    let final_shape = final_tensor.dims().to_vec();
    let final_vec = final_tensor.flatten_all()?.to_vec1::<f32>()?;
    if let Some(save_path) = out_path {
        write_npy_f32(save_path, &final_vec, &final_shape)?;
    }
    let cos = cosine_sim(&final_vec, &ref_vals);
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    let var = times.iter().map(|sample| (sample - mean) * (sample - mean)).sum::<f64>() / (times.len().max(2) - 1) as f64;
    let cv = if mean > 0.0 { var.sqrt() / mean * 100.0 } else { 0.0 };
    let med = median(&mut times);
    let p95_idx = ((0.95 * times.len() as f64).ceil() as usize).saturating_sub(1).min(times.len() - 1);
    println!(
        "{{\"model\":\"{model}\",\"device\":\"{dev_str}\",\"dtype\":\"{dtype_str}\",\"host_med_ms\":{med:.6},\"host_min_ms\":{:.6},\"host_p95_ms\":{:.6},\"host_cv_pct\":{cv:.4},\"cosine_sim\":{cos:.8}}}",
        times[0], times[p95_idx]
    );
    Ok(())
}
