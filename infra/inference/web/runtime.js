// Shared by classic workers; the host owns asset locations and model selection.
globalThis.webInference = {
  async load(ort, runtimeURL, manifestURL) {
    const response = await fetch(manifestURL);
    if (!response.ok) throw new Error(`could not load model manifest: HTTP ${response.status}`);
    const { encoding, onnx, external } = await response.json();
    const graph = new URL(onnx, manifestURL);
    const externalData = external.map(path => ({ path, data: new URL(path, graph).href }));
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    ort.env.wasm.wasmPaths = runtimeURL;
    const session = await ort.InferenceSession.create(graph.href, { executionProviders: ['wasm'], externalData });
    return { encoding, session };
  },

  predictor(ort, session) {
    return async (tokens, count, width, actions) => {
      const result = await session.run({ tokens: new ort.Tensor('float32', tokens, [1, count, width]) });
      const value = result.value.data[0];
      const logits = result.logits.data.subarray(count - actions, count);
      if (result.logits.data.length !== count || logits.length !== actions ||
          !Number.isFinite(value) || !logits.every(Number.isFinite)) {
        throw new Error('invalid network prediction');
      }
      const output = new Float32Array(actions + 1);
      output[0] = value;
      output.set(logits, 1);
      return output;
    };
  },
};
