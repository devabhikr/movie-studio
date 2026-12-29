// Speech to text for Indian languages, on this device.
// Models: AI4Bharat IndicConformer large, CTC part (MIT), one per language, int8 ONNX files made by OpenVoiceOS. The model of the chosen language is downloaded once (138 MB) and kept in the browser.
import * as ort from './ort.js';
const BASE = new URL('./', import.meta.url).href;
// language: [short name, exact version of the files, sha256 of the model]
const LANG = {
  hindi: ['hi', '8960b8611af5b8c375d442d52907360176410c8b', 'c2044177b6d44494fe40be755466845a4c7bd1b5a5d1f6a15b33b2b4ba6011cd'],
  bengali: ['bn', '46053d8f1c1b1ed12eb1b34f3f7ccf8512fb08b1', '800f1dd216bc85ebd0ab9b18f35e83d34665b61f24db382683a68616922bf753'],
  marathi: ['mr', 'b738dbf822f12c57ae8d9ea46c9fa9a52f977060', 'df2d4fb0af1a2b395e6f21f6536c5dfd6510e7db9b567b634f0bc0b412d34c93'],
  gujarati: ['gu', '2042e7df6f2cbcffc4c1046b2122da77ad5d8ceb', 'a8e5612fac4960c333ea34b8826a34c94999d5b7655666399505da129e29eec7'],
  punjabi: ['pa', 'a02bd2a0b75d41bd26c9f1e6d7e520a8f83f468d', 'fc4b5b704338d3d83c9d67d7c44824e7d5c05d8e71c36a85de2dcc27a262a89c'],
  tamil: ['ta', '10e43940d12106763c3aebe1922b70d37fc0c6fd', 'b96af48383b0bd4b31014cddf3810e253c89865776264562a88926bfec339b48'],
  telugu: ['te', 'd952dec2a1d256a1569cdfc9a9615cba05a1a2e3', 'd615acecbfcffca3fa04ed8bc62284ba30cf48f90f537d4d0040b1b0e75f0b1c'],
  kannada: ['kn', '55b6f618ade2fc7cf8127f1c6778ea069961fb8c', '40f8b318a22bb2f1ba943bb7d897369776707b98b746821e914420aa82619813'],
  malayalam: ['ml', 'e3c79c0a33835432119fd27bf7d53a40138a6401', 'e1d1bfd48ecc92d3731b40f14e4ed68741b7365d42835ae0fab87ea2fdb9a415'],
  odia: ['or', 'd22557deb8610706dcd841b10ff5edeab9ec4b64', '175d16b83013d0426883beeb5783808f9b08fa3117827606cac417ec14c0223f'],
  nepali: ['ne', '5b29dcf7cf27dfc6dbd2e5d2f72583cb9001ddb6', 'd0ebb2298f49af137296169a9b2e7511e0aae62a780649a941ec7e10d2071513'],
  urdu: ['ur', 'c93610bb4c08642b1e48b6f17b2141d5446898fc', 'e4e3ac4b30544c1f2b3531c791d4986341df61f40ea25d93050f135e02f6faac'],
};
const SIZE = 137677313, RATE = 16000, CACHE = 'mes-speech-v2', BLANK = 256;
const urlOf = lang => `https://huggingface.co/OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-${LANG[lang][0]}-onnx/resolve/${LANG[lang][1]}/model.int8.onnx`;
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = {mjs: BASE + 'ort-wasm-simd-threaded.js', wasm: BASE + 'ort-wasm-simd-threaded.wasm'};
caches.delete('mes-speech-v1').catch(() => {});       // the older, bigger model

const hex = b => [...new Uint8Array(b)].map(x => x.toString(16).padStart(2, '0')).join('');
// kept in the browser in pieces, because one big entry can be refused
const PIECE = 32 * 1048576, count = Math.ceil(SIZE / PIECE);
async function kept(url){
  const c = await caches.open(CACHE).catch(() => null); if(!c || !await c.match(url + '?ok')) return null;
  const all = new Uint8Array(SIZE);
  for(let i = 0; i < count; i++){ const b = new Uint8Array(await (await c.match(url + '?piece=' + i))?.arrayBuffer() ?? 0); if(b.length !== Math.min(PIECE, SIZE - i * PIECE)) return null; all.set(b, i * PIECE); }
  return all; }
async function keep(url, all){
  try { navigator.storage?.persist?.(); const c = await caches.open(CACHE); for(let i = 0; i < count; i++) await c.put(url + '?piece=' + i, new Response(all.slice(i * PIECE, (i + 1) * PIECE))); await c.put(url + '?ok', new Response('1')); }
  catch(e){ console.warn('The speech model could not be kept for next time', e); } }
async function model(lang){
  const url = urlOf(lang), old = await kept(url).catch(() => null); if(old) return old;
  const bad = () => new Error('the speech model download was not right, try again');
  const r = await fetch(url); if(!r.ok) throw new Error('the speech model could not be downloaded (' + r.status + ')');
  const all = new Uint8Array(SIZE), rd = r.body.getReader(); let n = 0, shown = 0;
  for(;;){ const {done, value} = await rd.read(); if(done) break; if(n + value.length > SIZE) throw bad(); all.set(value, n); n += value.length;
    if(n - shown > 2e6){ shown = n; self.postMessage({progress: {status: 'progress', file: 'model.onnx', progress: n / SIZE * 100}}); } }
  if(n !== SIZE || hex(await crypto.subtle.digest('SHA-256', all)) !== LANG[lang][2]) throw bad();
  await keep(url, all); return all; }

let ready = null, now = '', letters = null;
async function load(lang){
  if(ready && now === lang) return ready;
  const old = ready; ready = null; if(old) await old.then(s => s.release()).catch(() => {});
  now = lang; ready = (async () => { letters ??= await (await fetch(BASE + 'letters.json')).json(); return ort.InferenceSession.create(await model(lang), {executionProviders: ['wasm']}); })();
  return ready; }

// ---- what the model hears: 80 mel bands, 100 times a second, made like NVIDIA NeMo makes them ----
const N = 512, HOP = 160, MEL = 80, BINS = N / 2 + 1;
const win = Float64Array.from({length: N}, (_, i) => i < 56 || i >= 456 ? 0 : .5 - .5 * Math.cos(2 * Math.PI * (i - 56) / 399));
const bands = (() => { const toMel = h => h >= 1000 ? 15 + Math.log(h / 1000) * 27 / Math.log(6.4) : h * 3 / 200, toHz = m => m >= 15 ? 1000 * Math.exp((m - 15) * Math.log(6.4) / 27) : m * 200 / 3;
  const p = Array.from({length: MEL + 2}, (_, i) => toHz(toMel(8000) * i / (MEL + 1)));
  return Array.from({length: MEL}, (_, m) => { const w = [], [a, b, c] = p.slice(m, m + 3); let from = -1;
    for(let k = 0; k < BINS; k++){ const f = k * RATE / N, v = Math.min((f - a) / (b - a), (c - f) / (c - b)); if(v > 0){ if(from < 0) from = k; w.push(v * 2 / (c - a)); } else if(from >= 0) break; }
    return {from: Math.max(0, from), w}; }); })();
const cosT = Float64Array.from({length: N / 2}, (_, i) => Math.cos(2 * Math.PI * i / N)), sinT = Float64Array.from({length: N / 2}, (_, i) => -Math.sin(2 * Math.PI * i / N));
const flip = Uint16Array.from({length: N}, (_, i) => { let r = 0; for(let b = 0; b < 9; b++) r |= (i >> b & 1) << (8 - b); return r; });
function fft(re, im){
  for(let len = 2; len <= N; len *= 2){ const half = len / 2, step = N / len;
    for(let i = 0; i < N; i += len) for(let j = 0; j < half; j++){ const c = cosT[j * step], s = sinT[j * step], a = i + j, b = a + half, x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } } }
function mels(x){
  const T = Math.floor(x.length / HOP), out = new Float32Array(MEL * T), re = new Float64Array(N), im = new Float64Array(N), pw = new Float64Array(BINS), at = i => i < 0 || i >= x.length ? 0 : i ? x[i] - .97 * x[i - 1] : x[0];
  for(let t = 0; t < T; t++){ im.fill(0); for(let i = 0; i < N; i++) re[flip[i]] = win[i] && win[i] * at(t * HOP - N / 2 + i); fft(re, im);
    for(let k = 0; k < BINS; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
    for(let m = 0; m < MEL; m++){ const {from, w} = bands[m]; let q = 0; for(let k = 0; k < w.length; k++) q += w[k] * pw[from + k]; out[m * T + t] = Math.log(q + 2 ** -24); } }
  for(let m = 0; m < MEL; m++){ const r = out.subarray(m * T, (m + 1) * T); let a = 0, q = 0; for(const v of r) a += v; a /= T; for(const v of r) q += (v - a) ** 2; q = Math.sqrt(q / Math.max(1, T - 1)) + 1e-5; for(let t = 0; t < T; t++) r[t] = (r[t] - a) / q; }
  return {data: out, T}; }

// cut long sound at its quietest points, 9 to 16 s apart
const FRAME = 320;
function pieces(x){
  const n = Math.floor(x.length / FRAME), e = new Float32Array(n); for(let i = 0; i < n; i++){ let q = 0; for(let k = i * FRAME; k < (i + 1) * FRAME; k++) q += x[k] * x[k]; e[i] = Math.sqrt(q / FRAME); }
  const out = []; let a = 0;
  while(a < n){ let b = n; if(n - a > 800){ let best = Infinity; for(let i = a + 450; i < Math.min(n - 25, a + 800); i++){ let q = 0; for(let k = i - 5; k <= i + 5; k++) q += e[k]; if(q < best){ best = q; b = i; } } }
    let top = 0; for(let i = a; i < b; i++) top = Math.max(top, e[i]); if(top > .004 && b - a > 15) out.push([a * FRAME, b * FRAME]); a = b; }
  return out; }

// a vowel sign needs a letter before it: without one the screen shows a dotted circle
const tidy = w => w.replace(/^\p{M}+/u, '').replace(/[\u094D\u09CD\u0A4D\u0ACD\u0B4D\u0BCD\u0C4D\u0CCD\u0D4D]+(?=\p{M})/gu, '').normalize('NFC');
async function hear(x, lang){
  const s = await load(lang), names = letters[lang], words = []; let sum = 0, cnt = 0;
  for(const [a, b] of pieces(x)){
    const {data, T} = mels(x.subarray(a, b)), {logprobs} = await s.run({audio_signal: new ort.Tensor('float32', data, [1, MEL, T]), length: new ort.Tensor('int64', BigInt64Array.of(BigInt(T)), [1])});
    const [, F, V] = logprobs.dims, L = logprobs.data, sec = .04; let prev = BLANK, w = null;
    const end = () => { if(w){ w.w = tidy(w.w); if(/\p{L}/u.test(w.w)) words.push(w); } w = null; };
    for(let f = 0; f < F; f++){ let c = 0; for(let k = 1; k < V; k++) if(L[f * V + k] > L[f * V + c]) c = k;
      if(c === BLANK || !c){ prev = c; continue; }
      const p = Math.exp(L[f * V + c]), t = a / RATE + f * sec; sum += p; cnt++; if(c === prev){ if(w){ w.e = t + sec; w.p += p; w.n++; } continue; } prev = c;
      let l = names[c]; if(l[0] === '▁'){ end(); l = l.slice(1); } w ??= {w: '', s: t, e: t, p: 0, n: 0}; w.p += p; w.n++; w.w += l; w.e = t + sec; }
    end(); logprobs.dispose?.(); }
  // short lines of up to 5 words, a new one after every pause: the captions stay in time with the voice
  const chunks = []; let c = null;
  for(const v of words){ if(!c || c.n >= 5 || v.s - c.timestamp[1] > .6){ c = {n: 0, p: 0, text: '', timestamp: [v.s, v.e]}; chunks.push(c); } c.text += (c.text ? ' ' : '') + v.w; c.timestamp[1] = v.e + .1; c.n++; c.p += v.p / v.n; }
  // lines the model only guessed at (music, noise) are left out
  // sure: how certain the model is, 0 to 1. Clear speech in this language gives .9, music or another language much less
  return {sure: cnt ? sum / cnt : 0, text: chunks.filter(c => c.p / c.n > .45).map(c => c.text).join(' '), chunks: chunks.filter(c => c.p / c.n > .45).map(({text, timestamp}) => ({text, timestamp}))}; }

self.onmessage = async e => { const {id, audio, opts} = e.data;
  try { if(!audio){ await load(opts.language); self.postMessage({id, ready: true}); return; } self.postMessage({id, out: await hear(audio, opts.language)}); }
  catch(err){ ready = null; self.postMessage({id, error: String(err && err.message || err)}); } };
