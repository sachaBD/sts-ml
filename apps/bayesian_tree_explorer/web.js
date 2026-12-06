const browserInfer = (() => {
  const base = new URL('.', document.currentScript.src);
  const worker = new Worker(new URL('web_worker.js', base));
  let id = 0;
  const pending = new Map();
  worker.onmessage = ({data}) => {
    const entry = pending.get(data.id);
    if (!entry) return;
    pending.delete(data.id);
    if (data.error) entry.reject(new Error(data.error));
    else entry.resolve(data.result);
  };
  worker.onerror = event => {
    for (const {reject} of pending.values()) reject(new Error(event.message || 'Worker failed'));
    pending.clear();
  };
  return request => new Promise((resolve, reject) => {
    pending.set(++id, {resolve, reject});
    worker.postMessage({id, request});
  });
})();
