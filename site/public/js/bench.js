// Optional WebGPU micro-benchmark: a 1024x1024 float matrix multiply repeated for about three
// seconds. Downloads nothing; the result stays in the page. It gives a rough class of the graphics
// chip, not the speed of any model.
//
// Each workgroup of 16x16 threads computes a 64x64 block, 4x4 outputs per thread, from tiles held in
// workgroup memory. A plain one-output-per-thread shader mostly measures memory traffic: on an
// RTX 3090 it read about 1,600 GFLOPS against about 4,000 for this one (both checked for a correct
// result).

const N = 1024;
const SHADER = `
@group(0) @binding(0) var<storage, read> a : array<f32>;
@group(0) @binding(1) var<storage, read> b : array<f32>;
@group(0) @binding(2) var<storage, read_write> c : array<f32>;
var<workgroup> As : array<array<f32, 16>, 64>;
var<workgroup> Bs : array<array<f32, 64>, 16>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg : vec3<u32>, @builtin(local_invocation_id) lid : vec3<u32>) {
  let n = ${N}u;
  let row0 = wg.y * 64u + lid.y * 4u;
  let col0 = wg.x * 64u + lid.x * 4u;
  let tid = lid.y * 16u + lid.x;
  var acc : array<array<f32, 4>, 4>;
  for (var t = 0u; t < n / 16u; t = t + 1u) {
    for (var i = 0u; i < 4u; i = i + 1u) {
      let idx = tid + i * 256u;
      let r = idx / 16u;
      let k = idx % 16u;
      As[r][k] = a[(wg.y * 64u + r) * n + t * 16u + k];
      let kr = idx / 64u;
      let cc = idx % 64u;
      Bs[kr][cc] = b[(t * 16u + kr) * n + wg.x * 64u + cc];
    }
    workgroupBarrier();
    for (var k = 0u; k < 16u; k = k + 1u) {
      var bv : array<f32, 4>;
      for (var j = 0u; j < 4u; j = j + 1u) { bv[j] = Bs[k][lid.x * 4u + j]; }
      for (var i = 0u; i < 4u; i = i + 1u) {
        let av = As[lid.y * 4u + i][k];
        for (var j = 0u; j < 4u; j = j + 1u) { acc[i][j] = acc[i][j] + av * bv[j]; }
      }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i = i + 1u) {
    for (var j = 0u; j < 4u; j = j + 1u) { c[(row0 + i) * n + col0 + j] = acc[i][j]; }
  }
}`;

// Class edges. Measured anchor: RTX 3090 (35.6 TFLOPS rated) reads about 4,000 here, roughly 11% of
// its rating. The other edges scale that ratio by rated FP32 throughput and are estimates until more
// machines are measured: 2,500 is about a 22 TFLOPS card (RTX 3080, 4070 Ti and up), 700 about
// 6 TFLOPS (RTX 3060, 4060, larger Apple chips), 150 about 1.4 TFLOPS (recent integrated graphics).
export function classify(gflops) {
  if (gflops >= 2500) return "high-end graphics card";
  if (gflops >= 700) return "mid-range graphics card or a fast Apple chip";
  if (gflops >= 150) return "entry graphics or integrated GPU";
  return "low-power graphics";
}

export async function runBench(seconds = 3) {
  if (!navigator.gpu) throw new Error("this browser has no WebGPU");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no graphics adapter available");
  const device = await adapter.requestDevice();
  const size = N * N * 4;
  const data = new Float32Array(N * N).map(() => Math.random());
  const mk = (usage) => device.createBuffer({ size, usage });
  const a = mk(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const b = mk(GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  const c = mk(GPUBufferUsage.STORAGE);
  device.queue.writeBuffer(a, 0, data);
  device.queue.writeBuffer(b, 0, data);
  const pipeline = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: SHADER }), entryPoint: "main" } });
  const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [0, 1, 2].map((i) => ({ binding: i, resource: { buffer: [a, b, c][i] } })) });
  const pass = (count) => {
    const enc = device.createCommandEncoder();
    const p = enc.beginComputePass();
    p.setPipeline(pipeline);
    p.setBindGroup(0, bind);
    for (let i = 0; i < count; i += 1) p.dispatchWorkgroups(N / 64, N / 64);
    p.end();
    device.queue.submit([enc.finish()]);
    return device.queue.onSubmittedWorkDone();
  };
  await pass(2); // warm-up, discarded
  let runs = 0;
  const t0 = performance.now();
  while (performance.now() - t0 < seconds * 1000) {
    await pass(8);
    runs += 8;
  }
  const secs = (performance.now() - t0) / 1000;
  device.destroy();
  const gflops = Math.round((2 * N ** 3 * runs) / secs / 1e9);
  return { gflops, className: classify(gflops), seconds: Math.round(secs * 10) / 10 };
}
