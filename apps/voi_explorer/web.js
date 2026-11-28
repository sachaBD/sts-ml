const browserVOI = (() => {
  const base = new URL('.', document.currentScript.src);
  const worker = new Worker(new URL('web_worker.js', base));
  let id = 0;
  const pending = new Map();
  worker.onmessage = ({ data }) => {
    const { resolve, reject } = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) reject(new Error(data.error));
    else resolve(data.result);
  };
  worker.onerror = event => {
    for (const { reject } of pending.values()) reject(new Error(event.message || 'Worker failed'));
    pending.clear();
  };
  return {
    async catalog() {
      const response = await fetch(new URL('site.json', base));
      if (!response.ok) throw new Error(`could not load fight presets: HTTP ${response.status}`);
      return response.json();
    },
    run(message) {
      return new Promise((resolve, reject) => {
        pending.set(++id, { resolve, reject });
        worker.postMessage({ id, ...message });
      });
    },
  };
})();
