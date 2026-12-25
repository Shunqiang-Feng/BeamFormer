// Runs the model off the main thread. Messages: {turn} stops the load before it, {turn, url} loads a
// model, {turn, id, rss} runs it. Every answer carries the turn it belongs to.
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/";
importScripts(ORT + "ort.wasm.min.js");
ort.env.wasm.wasmPaths = ORT;
ort.env.wasm.numThreads = 1;
let session = null, loaded = 0, stop = new AbortController();

// Models stay in the browser's cache, so choosing one again or coming back later downloads nothing.
// Without a cache (private window, no space left) the page still works.
const store = () => caches.open("beamformer-models").catch(() => null);

async function download(url, turn, signal) {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = +response.headers.get("Content-Length"), reader = response.body.getReader(), parts = [];
  for (let got = 0; ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    postMessage({ turn, progress: (got += value.length), total });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

async function load({ turn, url }, signal) {
  const old = session;
  session = null;
  await old?.release();
  const cache = self.caches ? await store() : null, hit = await cache?.match(url);
  const model = hit ? new Uint8Array(await hit.arrayBuffer()) : await download(url, turn, signal);
  signal.throwIfAborted();
  session = await ort.InferenceSession.create(model);
  loaded = turn;
  postMessage({ turn, ready: true });
  if (cache && !hit) {
    // Files of an earlier upload have another address and are not needed any more.
    const folder = url.slice(0, url.lastIndexOf("/") + 1);
    try {
      for (const key of await cache.keys()) if (!key.url.startsWith(folder)) await cache.delete(key);
      await cache.put(url, new Response(model));
    } catch {}
  }
}

let queue = Promise.resolve();
onmessage = ({ data }) => {
  if (!data.rss) { stop.abort(); stop = new AbortController(); }
  const { signal } = stop;
  queue = queue.then(async () => {
    try {
      if (data.url) { if (!signal.aborted) await load(data, signal); }
      else if (data.rss && session && loaded === data.turn) {
        const { spectrum } = await session.run({ rss: new ort.Tensor("float32", data.rss, [1, data.rss.length]) });
        postMessage({ turn: data.turn, id: data.id, spectrum: spectrum.data });
      }
    } catch (error) {
      if (!signal.aborted) postMessage({ turn: data.turn, error: String(error) });
    }
  });
};
