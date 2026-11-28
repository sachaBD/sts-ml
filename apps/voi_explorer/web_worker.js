let queue = Promise.resolve();
let engine, python, model, root;

async function bridge(raw) {
  const result = await engine.ccall('voi_json', 'string', ['string'], [raw], { async: true });
  const { error } = JSON.parse(result);
  if (error) throw new Error(error);
  return result;
}

async function boot() {
  importScripts('./runtime/runtime.js', './runtime/ort.wasm.min.js', './voi.js', './pyodide/pyodide.js');
  engine = await createVoi();
  const runtime = await loadPyodide({ indexURL: new URL('./pyodide/', self.location.href).href });
  await runtime.loadPackage('numpy');
  const response = await fetch('./search.zip');
  if (!response.ok) throw new Error(`could not load search code: HTTP ${response.status}`);
  runtime.unpackArchive(await response.arrayBuffer(), 'zip');
  runtime.globals.set('bridge', bridge);
  runtime.runPython('import json\nfrom apps.voi_explorer.web_search import deck_start, search');
  python = runtime;
}

async function run(message) {
  if (!python) await boot();
  python.globals.set('request_json', JSON.stringify(message));
  if (message.op === 'open') {
    root = null;
    if (model?.url !== message.model) {
      const url = new URL(message.model, self.location.href);
      const next = await webInference.load(ort, new URL('./runtime/', self.location.href).href, url);
      engine.predictTokens = webInference.predictor(ort, next.session);
      const previous = model;
      model = { ...next, url: message.model };
      if (previous) await previous.session.release();
    }
    const start_json = python.runPython(`
request = json.loads(request_json)
deck_start(request['start_json'], request['deck'], request['card_count'])`);
    root = JSON.parse(await bridge(JSON.stringify({ start_json, encoding: model.encoding })));
    if ('win' in root) throw new Error('Fight ended before its first decision');
  } else if (message.op === 'rerun' && root && !('win' in root)) {
    root = JSON.parse(await bridge(JSON.stringify({ root: true })));
  } else if (!['action', 'turn'].includes(message.op) || !root || 'win' in root) {
    throw new Error('No decision to play');
  }
  python.globals.set('root_json', JSON.stringify(root));
  const result = await python.runPythonAsync(`
request = json.loads(request_json)
root, reply = await search(bridge, json.loads(root_json), request['settings'],
                           'rerun' if request['op'] == 'open' else request['op'])
json.dumps([root, reply], allow_nan=False)`);
  let reply;
  [root, reply] = JSON.parse(result);
  return reply;
}

onmessage = ({ data: { id, ...message } }) => {
  queue = queue.then(async () => {
    try { postMessage({ id, result: await run(message) }); }
    catch (error) { postMessage({ id, error: error.message || String(error) }); }
  });
};
