// Speech to text for Hindi, on this device.
// Model: TinyASR (Apache-2.0). It copes with music and English words better than the older model in stt/indic. The model is downloaded once (32 MB) and kept in the browser.
const BASE = new URL('./', import.meta.url).href;
// exact version of the file, and its sha256
const URL_ = 'https://huggingface.co/TelegramMessenger/TinyASR/resolve/688bb321efd4609a4ff1378647faba0a6ce4e48e/models/hi-mr-ur.tzf.gz';
const SHA = 'e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed', SIZE = 31845582, CACHE = 'mes-speech-tiny-v1';

const hex = b => [...new Uint8Array(b)].map(x => x.toString(16).padStart(2, '0')).join('');
async function kept(){ const r = await (await caches.open(CACHE)).match(URL_), b = r && new Uint8Array(await r.arrayBuffer()); return b?.length === SIZE ? b : null; }
async function keep(all){
  try { navigator.storage?.persist?.(); await (await caches.open(CACHE)).put(URL_, new Response(all));
    // the older Hindi model (138 MB) is not used any more, the other languages keep theirs
    const c = await caches.open('mes-speech-v2'); for(const k of await c.keys()) if(k.url.includes('indicconformer-hi-onnx')) await c.delete(k); }
  catch(e){ console.warn('The speech model could not be kept for next time', e); } }
async function download(){
  const bad = () => new Error('the speech model download was not right, try again');
  const r = await fetch(URL_); if(!r.ok) throw new Error('the speech model could not be downloaded (' + r.status + ')');
  const all = new Uint8Array(SIZE), rd = r.body.getReader(); let n = 0, shown = 0;
  for(;;){ const {done, value} = await rd.read(); if(done) break; if(n + value.length > SIZE) throw bad(); all.set(value, n); n += value.length;
    if(n - shown > 1e6){ shown = n; self.postMessage({progress: {status: 'progress', file: 'model.onnx', progress: n / SIZE * 100}}); } }
  if(n !== SIZE || hex(await crypto.subtle.digest('SHA-256', all)) !== SHA) throw bad();
  await keep(all); return all; }
const unzip = async b => new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
const own = async name => { const r = await fetch(BASE + name); if(!r.ok) throw new Error('a part of the speech engine is missing (' + name + ')'); return new Uint8Array(await r.arrayBuffer()); };

// ---- the engine is a WebAssembly file with a C interface: sound and text go in and out through its memory ----
let x = null, model = 0, lid = 0, err = 0, vad = null, ready = null;
const mem = () => new Uint8Array(x.memory.buffer);
const put = b => { const p = x.tinyasr_alloc(b.length); if(!p) throw new Error('not enough memory for the speech model'); mem().set(b, p); return p; };
const text = s => new TextEncoder().encode(s + '\0');
const str = p => { const m = mem(); let q = p; while(m[q]) q++; return new TextDecoder().decode(m.slice(p, q)); };
function using(list, fn){ const ps = []; try { for(const b of list) ps.push(put(b)); return fn(...ps); } finally { ps.forEach((p, i) => x.tinyasr_dealloc(p, list[i].length)); } }
function load(){
  return ready ??= (async () => {
    const zip = await kept().catch(() => null) || await download();
    // the faster build where the browser can run it
    let code = await own('tinyasr-relaxed.wasm'); if(!WebAssembly.validate(code)) code = await own('tinyasr.wasm');
    x = (await WebAssembly.instantiate(code, {env: {now: () => performance.now() / 1000}})).instance.exports;
    vad = await own('silero_vad.onnx'); const asr = await unzip(zip); err = x.tinyasr_alloc(512);
    model = using([asr, vad], (a, v) => x.tinyasr_load(a, asr.length, v, vad.length, err, 512));
    if(!model) throw new Error('the speech model did not start: ' + str(err)); })(); }

// how likely the people speak Hindi and not English, 0 to 1. undefined: no speech heard
async function hindi(pcm){
  if(!lid){ const b = await own('tinylid.bin'); lid = using([b], p => x.tinylid_load(p, b.length)); if(!lid) throw new Error('the language finder did not start'); using([vad], v => x.tinylid_set_vad(lid, v, vad.length)); }
  return using([pcm, text('hi,en'), new Uint8Array(36)], (a, c, o) => { if(x.tinylid_detect(lid, a, pcm.length / 4, c, o, 32, o + 32) !== 1) return undefined;
    const p = new DataView(x.memory.buffer).getFloat32(o + 32, true); return str(o) === 'hi' ? p : 1 - p; }); }

function hear(pcm){
  const words = [];
  // hi-Deva: English words are written in Hindi letters too
  using([pcm, text('hi-Deva')], (a, l) => { const f = x.tinyasr_file_new(model, l, 0, err, 512); if(!f) throw new Error(str(err));
    try { let r; const take = () => { while((r = x.tinyasr_file_next(f))) for(const w of JSON.parse(str(r))){ const t = w.text.trim(); if(!t) continue; if(w.join && words.length){ const p = words[words.length - 1]; p.text += t; p.end = w.end; } else words.push({text: t, start: w.start, end: w.end}); } };
      x.tinyasr_file_push(f, a, pcm.length / 4); take(); x.tinyasr_file_finish(f); take(); }
    finally { x.tinyasr_file_free(f); } });
  // short lines of up to 5 words, a new one after every pause or sentence: the captions stay in time with the voice
  const chunks = []; let c = null;
  for(const w of words){ if(!c || c.n >= 5 || w.start - c.timestamp[1] > .6 || /[।?!]$/.test(c.text)){ c = {n: 0, text: '', timestamp: [w.start, w.end]}; chunks.push(c); } c.text += (c.text ? ' ' : '') + w.text; c.timestamp[1] = w.end; c.n++; }
  // the model ends words a little early: hold each line a bit longer, but not into the next one
  chunks.forEach((c, i) => { c.timestamp[1] = Math.max(c.timestamp[1], Math.min(c.timestamp[1] + .25, chunks[i + 1]?.timestamp[0] ?? Infinity)); });
  return {text: words.map(w => w.text).join(' '), chunks: chunks.map(({text, timestamp}) => ({text, timestamp}))}; }

self.onmessage = async e => { const {id, audio, opts} = e.data;
  try { await load(); if(!audio){ self.postMessage({id, ready: true}); return; }
    const pcm = new Uint8Array(audio.buffer, audio.byteOffset, audio.byteLength), out = hear(pcm);
    if(opts.sure) out.sure = await hindi(pcm);
    self.postMessage({id, out}); }
  catch(err){ ready = null; model = lid = 0; self.postMessage({id, error: String(err && err.message || err)}); } };
