// Browser runtime for marrow_nn.export_webgpu. Only load trusted bundles.
export async function createModel(device, manifest, shader, weights) {
  const { version, input, scratch, output, offset, groups: dispatch, weightBytes } = manifest
  const groups = Array.isArray(dispatch) ? Array.from(dispatch) : null
  const limit = Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)
  if (version !== 1 || ![input, scratch, output, offset, weightBytes].every(Number.isSafeInteger) ||
      input < 1 || output < 1 || offset < 0 || input > scratch || offset + output > scratch ||
      scratch * 4 > limit || weightBytes > limit || weightBytes < 4 || weightBytes % 4 ||
      !(weights instanceof ArrayBuffer) || weightBytes !== weights.byteLength ||
      !groups || !groups.every(n => Number.isSafeInteger(n) && n > 0 &&
        n <= device.limits.maxComputeWorkgroupsPerDimension)) {
    throw new RangeError("Invalid WebGPU model dimensions or buffer size")
  }
  const plan = JSON.stringify({ version, scratch, input, output, offset, groups, weightBytes })
  if (typeof shader !== "string" || !shader.trimEnd().endsWith(`\n// marrow-webgpu ${plan}`)) {
    throw new RangeError("WebGPU shader and manifest disagree. Re-export the model files together.")
  }
  const module = device.createShaderModule({ code: shader })
  const compilation = await module.getCompilationInfo()
  const errors = compilation.messages.filter(item => item.type === "error")
  if (errors.length) throw new Error(errors.map(item => item.message).join("\n"))
  const layout = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
    { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }
  ] })
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] })
  const pipelines = await Promise.all(groups.map((_, i) => device.createComputePipelineAsync({
    layout: pipelineLayout,
    compute: { module, entryPoint: `node${i + 1}` }
  })))
  const buffers = []
  let closed = false
  let busy = false
  function allocate(size, usage) {
    const buffer = device.createBuffer({ size, usage })
    buffers.push(buffer)
    return buffer
  }
  function close() {
    if (busy) throw new Error("Wait for prediction before closing")
    for (const buffer of buffers) buffer.destroy()
    closed = true
  }
  try {
    const arena = allocate(scratch * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC)
    const params = allocate(weightBytes, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST)
    const result = allocate(output * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST)
    device.queue.writeBuffer(params, 0, weights)
    const bindGroup = device.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: arena } },
      { binding: 1, resource: { buffer: params } }
    ] })
    async function predict(values) {
      if (closed || busy) throw new Error(closed ? "Model closed" : "Prediction in progress")
      if (!(values instanceof Float32Array) || values.length !== input) throw new RangeError("Bad input size")
      busy = true
      try {
        device.queue.writeBuffer(arena, 0, values)
        const encoder = device.createCommandEncoder()
        const pass = encoder.beginComputePass()
        pass.setBindGroup(0, bindGroup)
        for (const [index, pipeline] of pipelines.entries()) {
          pass.setPipeline(pipeline)
          pass.dispatchWorkgroups(groups[index])
        }
        pass.end()
        encoder.copyBufferToBuffer(arena, offset * 4, result, 0, output * 4)
        device.queue.submit([encoder.finish()])
        await result.mapAsync(GPUMapMode.READ)
        return new Float32Array(result.getMappedRange().slice(0))
      } finally {
        if (result.mapState === "mapped") result.unmap()
        busy = false
      }
    }
    return { predict, close }
  } catch (error) {
    close()
    throw error
  }
}

export async function loadModel(device, base) {
  const root = new URL(base, globalThis.location.href)
  const files = await Promise.all(["model.json", "model.wgsl", "weights.bin"].map(async name => {
    const response = await fetch(new URL(name, root))
    if (!response.ok) throw new Error(`Failed to fetch ${name} (${response.status})`)
    return response
  }))
  return createModel(device, await files[0].json(), await files[1].text(), await files[2].arrayBuffer())
}
