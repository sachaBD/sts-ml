// Runs the turn_tree WASM module and the combat network off the page's thread.
// {id, op: 'load', model} loads a model's web-model.json and starts a fresh tree for its encoding;
// {id, op: 'call', command} sends one turn_tree_json command. Replies carry the same id and a result or an error.
let module, session, queue = Promise.resolve();
importScripts('./runtime/runtime.js', './runtime/ort.wasm.min.js', './turn_tree.js');

async function call(command) {
  const result = JSON.parse(await module.ccall('turn_tree_json', 'string', ['string'], [JSON.stringify(command)],
                                               { async: true }));
  if (result.error) throw new Error(result.error);
  return result;
}

async function run({ op, model, command }) {
  module ??= await createTurnTree();
  if (op === 'load') {
    const { encoding, session: next } = await webInference.load(ort, new URL('./runtime/', self.location.href).href,
                                                                new URL(model, self.location.href));
    module.predictTokens = webInference.predictor(ort, next);
    await session?.release();
    session = next;
    return call({ op: 'init', encoding });
  }
  if (op !== 'call' || !session) throw new Error('load a model first');
  return call(command);
}

// Never re-enter C++ while Asyncify is suspended.
onmessage = ({ data: { id, ...message } }) => {
  queue = queue.then(async () => {
    try { postMessage({ id, result: await run(message) }); }
    catch (error) { postMessage({ id, error: error.message || String(error) }); }
  });
};
