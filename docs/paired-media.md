# Paired image and audio batches

`marrow_data.MediaDataset` keeps one PNG path, one WAV path and one nonnegative class ID per row.
It reads the selected files in order when you call `load_batch`.
Only use manifests from a trusted source. Relative paths resolve from the working directory.

## Load the first shuffled batch

1. Grant `marrow_data` both package capabilities in `package.blood`.

```blood
Dep { name: "marrow_data", caps: [.Fs, .Scheduler] }
```

2. Prepare a UTF-8 CSV with these columns in this order.

```csv
image_path,audio_path,target_id
frames/train01.png,clips/train01.wav,0
frames/train02.png,clips/train02.wav,1
```

3. Pass the manifest bytes to this function inside a context scope.

```blood
fn first_batch(
    mut ctx: marrow_core.Context, manifest: [u8], epoch: u64,
) -> marrow_data.MediaBatch needs { std.sys.Fs } fails { marrow_core.MarrowError } {
    let ds = marrow_data.MediaDataset.from_csv(manifest, true)?
    if ds.len() == 0u64 {
        fail marrow_core.MarrowError.InvalidArchive { detail: "expected one or more media rows" }
    }
    let loader = marrow_data.DataLoader.new(marrow_data.DataLoaderConfig {
        batch_size: 8u64, shuffle: true, seed: 11u64,
        drop_last: false, num_workers: 1u64, prefetch_factor: 1u64,
    }, ds.len())
    let order = loader.plan_epoch(epoch)
    let image = marrow_data.ImageTransform.rgb(224u64, 224u64)
    let audio = marrow_data.AudioTransform { sample_rate: 16000u32, samples: 32000u64 }
    ds.load_batch(mut ctx, order[0u64].view_of(), image, audio, false)?
}
```

The two example rows yield these CPU tensors. Each tensor uses the same shuffled order.

| Field | Type | Shape |
| --- | --- | --- |
| `images` | F32 | `[2, 3, 224, 224]` |
| `waveforms` | F32 | `[2, 1, 32000]` |
| `audio_lengths` | I64 | `[2]` |
| `target_ids` | I64 | `[2]` |

For a full epoch, reuse the dataset and call `load_batch` for each index list from `plan_epoch`.
Each call decodes its rows sequentially. The sampler controls order, batch size and the final partial batch.
End the batch scope after training or inference to reclaim temporary tensors.

## Input formats and limits

- `decode_png` accepts noninterlaced 8-bit grayscale and truecolor PNG files, with optional alpha. It ignores alpha and color profiles.
  It replicates grayscale across RGB and uses nearest-neighbor resizing. Set `mean`, `stddev` and `flip_horizontal` on `ImageTransform` to adjust preprocessing.
  The default output range is `[0, 1]`.
- `decode_wav` reads mono or stereo PCM16 RIFF/WAVE. It averages channels and uses linear interpolation for upsampling or area averaging for downsampling.
  Each clip starts at frame zero. `audio_lengths` counts resampled frames after clipping and before zero padding.
- Each input file can use up to 64 MiB. Each image can contain up to 16,777,216 pixels before or after resizing.
  Each output waveform can contain up to 16,777,216 samples. Sample rates range from 1 to 768,000 Hz.
  Combined image and audio tensors can use up to 512 MiB per batch.
