const browserInfer = (() => {
  const base = new URL('.', document.currentScript.src);
  const workerUrl = new URL('web_worker.js', base);
  const timeoutMs = 30_000;
  let worker = null, nextId = 0;
  const pending = new Map();

  function stop(current, error) {
    if (worker !== current) return;
    worker = null;
    current.terminate();
    for (const {timer, reject} of pending.values()) {
      clearTimeout(timer);
      reject(error);
    }
    pending.clear();
  }

  function start() {
    const current = new Worker(workerUrl);
    current.onmessage = ({data}) => {
      const entry = pending.get(data.id);
      if (!entry) return;
      if (data.error) { stop(current, new Error(data.error)); return; }
      pending.delete(data.id);
      clearTimeout(entry.timer);
      entry.resolve(data.result);
    };
    current.onerror = event => stop(current, new Error(event.message || 'Inference worker failed.'));
    current.onmessageerror = () => stop(current, new Error('Could not read the inference result.'));
    return current;
  }

  return request => new Promise((resolve, reject) => {
    const current = worker ??= start();
    const id = ++nextId;
    const timer = setTimeout(() => stop(current, new Error('Inference did not respond after 30 seconds.')), timeoutMs);
    pending.set(id, {timer, resolve, reject});
    try { current.postMessage({id, request}); }
    catch (error) { stop(current, error); }
  });
})();
