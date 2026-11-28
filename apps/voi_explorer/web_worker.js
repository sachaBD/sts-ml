let queue = Promise.resolve();
let engine, python, model, root, imported = false;

async function bridge(raw) {
  const result = await engine.ccall('voi_json', 'string', ['string'], [raw], { async: true });
  const { error } = JSON.parse(result);
  if (error) throw new Error(error);
  return result;
}

async function loadSearch() {
  const [runtime, response] = await Promise.all([
    loadPyodide({ indexURL: new URL('./pyodide/', self.location.href).href }), fetch('./search.zip'),
  ]);
  await runtime.loadPackage('numpy');
  if (!response.ok) throw new Error(`could not load search code: HTTP ${response.status}`);
  runtime.unpackArchive(await response.arrayBuffer(), 'zip');
  runtime.globals.set('bridge', bridge);
  runtime.runPython('import json\nfrom apps.voi_explorer.web_search import deck_start, search');
  python = runtime;
}

async function loadModel(url) {
  if (model?.url === url) return;
  const next = await webInference.load(ort, new URL('./runtime/', self.location.href).href,
    new URL(url, self.location.href));
  const previous = model;
  model = { ...next, url };
  if (previous) await previous.session.release();
}

async function prepare(url) {
  if (!imported) {
    importScripts('./runtime/runtime.js', './runtime/ort.wasm.min.js', './voi.js', './pyodide/pyodide.js');
    imported = true;
  }
  const results = await Promise.allSettled([
    engine ?? createVoi().then(module => { engine = module; }),
    python ?? loadSearch(),
    loadModel(url),
  ]);
  for (const result of results) if (result.status === 'rejected') throw result.reason;
}

async function run(message) {
  if (message.op === 'preload') {
    await prepare(message.model);
    return { ok: true };
  }
  if (message.op === 'open') {
    root = null;
    await prepare(message.model);
    engine.predictTokens = webInference.predictor(ort, model.session);
    python.globals.set('request_json', JSON.stringify(message));
    const start_json = python.runPython(`
request = json.loads(request_json)
deck_start(request['start_json'], request['deck'], request['card_count'])`);
    root = JSON.parse(await bridge(JSON.stringify({ start_json, encoding: model.encoding })));
    if ('win' in root) throw new Error('Fight ended before its first decision');
  } else if (['inspect', 'rerun'].includes(message.op) && root && !('win' in root)) {
    root = JSON.parse(await bridge(JSON.stringify({ root: true })));
  } else if (!['action', 'turn'].includes(message.op) || !root || 'win' in root) {
    throw new Error('No decision to play');
  }
  python.globals.set('request_json', JSON.stringify(message));
  python.globals.set('root_json', JSON.stringify(root));
  python.globals.set('checkpoint', new URL(model.url, self.location.href).href);
  const result = await python.runPythonAsync(`
request = json.loads(request_json)
root, reply = await search(bridge, json.loads(root_json), request['settings'],
                           'rerun' if request['op'] == 'open' else request['op'], checkpoint,
                           request.get('detail', 'summary') if request['op'] == 'inspect' else 'full')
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
