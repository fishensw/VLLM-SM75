import http from 'node:http';

// These loopback RPCs carry one complete scenario. Its explicit deadline
// can exceed the five-minute headers timeout of Node's built-in fetch.
export async function fetchVerifier(input, init) {
  const request = new Request(input, init);
  const address = new URL(request.url);
  if (address.hostname !== '127.0.0.1' || address.protocol !== 'http:') {
    throw new Error('Expected a local verifier');
  }
  const body = request.body ? Buffer.from(await request.arrayBuffer()) : null;
  const signal = AbortSignal.any([request.signal, AbortSignal.timeout(31 * 60 * 1000)]);
  return new Promise((resolve, reject) => {
    const rpc = http.request(address, {
      method: request.method, headers: Object.fromEntries(request.headers), signal,
    }, async res => {
      try {
        const chunks = [];
        let size = 0;
        for await (const chunk of res) {
          size += chunk.length;
          if (size > 16 * 1024 * 1024) throw new Error('Verifier reply too large');
          chunks.push(chunk);
        }
        const data = chunks.length ? Buffer.concat(chunks, size) : null;
        resolve(new Response(data, {status: res.statusCode, headers: res.headers}));
      } catch (err) { reject(err); }
    });
    rpc.on('error', reject);
    rpc.end(body);
  });
}

