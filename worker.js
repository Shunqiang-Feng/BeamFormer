// Runs the model off the main thread. Messages: {load: name, url} or {id, rss}.
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/";
importScripts(ORT + "ort.wasm.min.js");
ort.env.wasm.wasmPaths = ORT;
ort.env.wasm.numThreads = 1;
let session = null;

async function download(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = +response.headers.get("Content-Length"), reader = response.body.getReader(), parts = [];
  for (let got = 0; ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    postMessage({ progress: (got += value.length), total });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

let queue = Promise.resolve();
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      if (data.load) {
        session = null;
        const next = await ort.InferenceSession.create(await download(data.url));
        session = next;
        postMessage({ ready: data.load });
      } else if (session) {
        const { spectrum } = await session.run({ rss: new ort.Tensor("float32", data.rss, [1, data.rss.length]) });
        postMessage({ id: data.id, spectrum: spectrum.data });
      }
    } catch (error) {
      postMessage({ error: String(error) });
    }
  });
};
