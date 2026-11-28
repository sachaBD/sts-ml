// Host this alongside gumbel.js and gumbel.wasm, with the shared runtime at the supplied URL.
let module, session, ortURL, queue = Promise.resolve();

async function run({ op, runtime, model, command }) {
  if (op === 'load') {
    const url = new URL(runtime, self.location.href).href;
    if (!ortURL) {
      importScripts(url, new URL('ort.wasm.min.js', url).href, './gumbel.js');
      ortURL = url;
    } else if (url !== ortURL) {
      throw new Error('create a new worker to change inference runtime');
    }
    module ??= await createGumbel();
    const manifestURL = new URL(model, self.location.href);
    const { encoding, session: next } = await webInference.load(ort, new URL('.', url).href, manifestURL);
    try {
      await call({ op: 'init', encoding });
    } catch (error) {
      await next.release();
      throw error;
    }
    module.predictTokens = webInference.predictor(ort, next);
    const previous = session;
    session = next;
    if (previous) await previous.release();
    return { ok: true };
  }
  if (op !== 'inspect' || !session || !command || command.op === 'init') throw new Error('invalid inspection request');
  return call(command);
}

async function call(command) {
  const result = JSON.parse(await module.ccall('session_json', 'string', ['string'],
    [JSON.stringify(command)], { async: true }));
  if (result.error) throw new Error(result.error);
  return result;
}

// Never re-enter C++ while Asyncify is suspended.
onmessage = ({ data: { id, ...message } }) => {
  queue = queue.then(async () => {
    try { postMessage({ id, result: await run(message) }); }
    catch (error) { postMessage({ id, error: error.message || String(error) }); }
  });
};
