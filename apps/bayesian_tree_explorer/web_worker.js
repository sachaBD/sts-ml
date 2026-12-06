let queue = Promise.resolve();
let runtimePromise = null;

async function loadRuntime() {
  const [configResponse, archiveResponse] = await Promise.all([
    fetch('./config.json'),
    fetch('./python.zip'),
  ]);
  if (!configResponse.ok) throw new Error(`could not load browser config: HTTP ${configResponse.status}`);
  if (!archiveResponse.ok) throw new Error(`could not load python bundle: HTTP ${archiveResponse.status}`);
  const config = await configResponse.json();
  const pyodideBase = new URL(config.pyodide, self.location.href).href;
  if (typeof loadPyodide === 'undefined') {
    importScripts(new URL('pyodide.js', pyodideBase).href);
  }
  const pyodide = await loadPyodide({indexURL: pyodideBase});
  await pyodide.loadPackage('numpy');
  pyodide.unpackArchive(await archiveResponse.arrayBuffer(), 'zip');
  pyodide.runPython('import json\nfrom apps.bayesian_tree_explorer.infer import handle_request');
  return pyodide;
}

function runtime() {
  if (!runtimePromise) {
    runtimePromise = loadRuntime().catch(error => {
      runtimePromise = null;
      throw error;
    });
  }
  return runtimePromise;
}

async function run(request) {
  const pyodide = await runtime();
  if (request.settings.solver === 'gaussian') await pyodide.loadPackage('scipy');
  pyodide.globals.set('request_json', JSON.stringify(request));
  return JSON.parse(pyodide.runPython('json.dumps(handle_request(json.loads(request_json)))'));
}

// Warm Pyodide and NumPy while the user edits the initial tree.
runtime().catch(() => {});

onmessage = ({data: {id, request}}) => {
  queue = queue.then(async () => {
    try { postMessage({id, result: await run(request)}); }
    catch (error) { postMessage({id, error: error.message || String(error)}); }
  });
};
