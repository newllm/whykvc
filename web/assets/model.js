/* Decimal bandwidth and capacity. Internal sizes are bytes, durations seconds. */
(function () {
  const GB = 1e9;
  const runtimeBytes = 1.5 * 2 ** 30;
  const transfer = (bytes, gbps) => gbps > 0 ? bytes / (gbps * GB) : Infinity;
  // Only uncached queries are computed, but each still attends over the full context.
  const prefill = (preset, n, cached = 0) =>
    (n - cached) * (2 * preset.math.active + 4 * preset.layers * preset.q_heads * preset.head_dim * n);

  function estimate(preset, gpu, ctx, batch = 1, bits = 4.85, scale = 1) {
    const m = preset.math;
    const weightsBytes = m.total * bits / 8;
    const activeWeightBytes = m.active * bits / 8;
    const kvBytesPerToken = m.kv_bytes * scale;
    const perReqKvBytes = ctx * kvBytesPerToken;
    const kvBytes = batch * perReqKvBytes;
    const usableBytes = gpu.vram * GB * (gpu.unified ? 0.67 : 1);
    const totalBytes = weightsBytes + kvBytes + runtimeBytes;
    const prefillFlops = prefill(preset, ctx);
    const prefillSec = gpu.bf16 ? prefillFlops / (gpu.bf16 * 1e12) : 0;
    const decodeTok = 1 / transfer(activeWeightBytes + kvBytes, gpu.bandwidth);
    return { weightsBytes, activeWeightBytes, kvBytesPerToken, perReqKvBytes, kvBytes,
      usableBytes, totalBytes, runtimeBytes, prefillFlops, prefillSec, decodeTok };
  }

  window.LK.model = { GB, runtimeBytes, estimate, transfer, prefill };
})();
