// Speech to text for Indian languages, on this device.
// Model: Meta Omnilingual ASR 300M CTC, int8 (Apache-2.0), exported by sherpa-onnx. It is downloaded once (365 MB) and kept in the browser.
// The model knows 1600 languages and may write Hindi words in a sister script (Gujarati, Bengali…). The Indian scripts have the same layout in Unicode,
// so every letter is moved to the script of the chosen language and the chances of the same letter are added up.
import * as ort from './ort.js';
const BASE = new URL('./', import.meta.url).href;
const MODEL = {url: 'https://huggingface.co/csukuangfj/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12/resolve/main/model.int8.onnx',
  size: 365352120, sha256: 'e7c4e54ee4c4c47829cc6667d5d00ed8ea7bef1dcfeef0fce766f77752a2726c'};
const BLOCK = {hindi: 0x900, marathi: 0x900, nepali: 0x900, bhojpuri: 0x900, bengali: 0x980, punjabi: 0xA00, gujarati: 0xA80, odia: 0xB00, tamil: 0xB80, telugu: 0xC00, kannada: 0xC80, malayalam: 0xD00};
const RATE = 16000, FRAME = 320, CACHE = 'mes-speech-v1';
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = {mjs: BASE + 'ort-wasm-simd-threaded.js', wasm: BASE + 'ort-wasm-simd-threaded.wasm'};

const hex = b => [...new Uint8Array(b)].map(x => x.toString(16).padStart(2, '0')).join('');
// kept in the browser in pieces, because one 365 MB entry can be refused
const PIECE = 32 * 1048576, key = i => MODEL.url + '?piece=' + i, count = Math.ceil(MODEL.size / PIECE);
async function kept(){
  const c = await caches.open(CACHE).catch(() => null); if(!c || !await c.match(MODEL.url + '?ok')) return null;
  const all = new Uint8Array(MODEL.size);
  for(let i = 0; i < count; i++){ const b = new Uint8Array(await (await c.match(key(i)))?.arrayBuffer() ?? 0); if(b.length !== Math.min(PIECE, MODEL.size - i * PIECE)) return null; all.set(b, i * PIECE); }
  return all; }
async function keep(all){
  try { navigator.storage?.persist?.(); const c = await caches.open(CACHE); for(let i = 0; i < count; i++) await c.put(key(i), new Response(all.slice(i * PIECE, (i + 1) * PIECE))); await c.put(MODEL.url + '?ok', new Response('1')); }
  catch(e){ console.warn('The speech model could not be kept for next time', e); caches.delete(CACHE).catch(() => {}); } }
async function model(){
  const old = await kept().catch(() => null); if(old) return old;
  const r = await fetch(MODEL.url); if(!r.ok) throw new Error('the Hindi speech model could not be downloaded (' + r.status + ')');
  const all = new Uint8Array(MODEL.size), rd = r.body.getReader(); let n = 0, shown = 0;
  for(;;){ const {done, value} = await rd.read(); if(done) break; if(n + value.length > MODEL.size) throw new Error('the Hindi speech model download was not right, try again'); all.set(value, n); n += value.length;
    if(n - shown > 3e6){ shown = n; self.postMessage({progress: {status: 'progress', file: 'model.onnx', progress: n / MODEL.size * 100}}); } }
  if(n !== MODEL.size || hex(await crypto.subtle.digest('SHA-256', all)) !== MODEL.sha256) throw new Error('the Hindi speech model download was not right, try again');
  await keep(all); return all; }

let ready = null, tokens = null;
const load = () => ready ??= (async () => {
  tokens = []; for(const l of (await (await fetch(BASE + 'tokens.txt')).text()).split('\n')){ const i = l.lastIndexOf(' '); if(i >= 0) tokens[+l.slice(i + 1)] = l.slice(0, i) || ' '; }
  return ort.InferenceSession.create(await model(), {executionProviders: ['wasm']}); })();

// for one language: which letter each model token stands for (-1 = not used)
const tables = {};
function table(lang){
  if(tables[lang]) return tables[lang];
  const b0 = BLOCK[lang], names = [' '], idx = new Map([[' ', 0]]), of = new Int16Array(tokens.length).fill(-1);
  const inBlock = c => c >= b0 && c < b0 + 0x80, own = new Set(tokens.slice(4).filter(t => t && [...t].every(ch => inBlock(ch.codePointAt(0)))));
  tokens.forEach((t, i) => { if(i < 4) return; if(t === ' '){ of[i] = 0; return; }
    const f = [...t].map(ch => { const c = ch.codePointAt(0); return c >= 0x900 && c < 0xD80 && c !== 0x964 && c !== 0x965 ? String.fromCodePoint(b0 + (c - 0x900) % 0x80) : ch; }).join('');
    if(!own.has(f)) return; if(!idx.has(f)){ idx.set(f, names.length); names.push(f); } of[i] = idx.get(f); });
  return tables[lang] = {names, of}; }

// cut long sound at its quietest points, 5 to 9 s apart: long pieces confuse the model
function pieces(x){
  const n = Math.floor(x.length / FRAME), e = new Float32Array(n); for(let i = 0; i < n; i++){ let q = 0; for(let k = i * FRAME; k < (i + 1) * FRAME; k++) q += x[k] * x[k]; e[i] = Math.sqrt(q / FRAME); }
  const out = []; let a = 0;
  while(a < n){ let b = n; if(n - a > 450){ let best = Infinity; for(let i = a + 250; i < Math.min(n - 25, a + 450); i++){ let q = 0; for(let k = i - 5; k <= i + 5; k++) q += e[k]; if(q < best){ best = q; b = i; } } }
    let top = 0; for(let i = a; i < b; i++) top = Math.max(top, e[i]); if(top > .004 && b - a > 15) out.push([a * FRAME, b * FRAME]); a = b; }
  return out; }

// bring quiet and loud voices to the same level, second by second
function level(y){
  const n = y.length, h = 8000, sum = new Float64Array(n + 1), p = new Float32Array(n); let top = 0; for(let i = 0; i < n; i++) sum[i + 1] = sum[i] + y[i] * y[i];
  for(let i = 0; i < n; i++){ p[i] = Math.sqrt((sum[Math.min(n, i + h)] - sum[Math.max(0, i - h)]) / (2 * h)); if(p[i] > top) top = p[i]; }
  for(let i = 0; i < n; i++) y[i] /= Math.max(p[i], .25 * top + 1e-6); }

// a vowel sign needs a letter before it: without one the screen shows a dotted circle
const tidy = w => w.replace(/^\p{M}+/u, '').replace(/[\u094D\u09CD\u0A4D\u0ACD\u0B4D\u0BCD\u0C4D\u0CCD\u0D4D]+(?=\p{M})/gu, '').replace(/([\u093E-\u094C])[\u093E-\u094C]+/g, '$1').normalize('NFC');

async function hear(x, lang){
  const s = await load(), {names, of} = table(lang), words = []; let latin = 0, indic = 0;     // which letters the model itself would write: English speech comes out in Latin ones
  for(const [a, b] of pieces(x)){
    const y = x.slice(a, b); level(y); let m = 0, q = 0; for(const v of y) m += v; m /= y.length; for(const v of y) q += (v - m) ** 2; q = Math.sqrt(q / y.length) + 1e-5; for(let i = 0; i < y.length; i++) y[i] = (y[i] - m) / q;
    const {logits} = await s.run({x: new ort.Tensor('float32', y, [1, y.length])}), [, T, V] = logits.dims, L = logits.data, P = new Float32Array(names.length), sec = (b - a) / RATE / T;
    let prev = -1, w = null; const end = () => { if(w){ w.w = tidy(w.w); if(/\p{L}/u.test(w.w)) words.push(w); } w = null; };
    for(let f = 0; f < T; f++){ const o = f * V; let mx = -Infinity, top = 0; for(let k = 0; k < V; k++) if(L[o + k] > mx){ mx = L[o + k]; top = k; }
      let sum = 0, blank = 0; P.fill(0); for(let k = 0; k < V; k++){ const d = L[o + k] - mx; if(d < -14) continue; const p = Math.exp(d); sum += p; if(k < 4) blank += p; else if(of[k] >= 0) P[of[k]] += p; }
      if(blank / sum > .6){ prev = -1; continue; }
      if(/\p{Script=Latin}/u.test(tokens[top])) latin++; else if(of[top] > 0) indic++;
      let c = 0; for(let k = 1; k < P.length; k++) if(P[k] > P[c]) c = k; if(P[c] < sum * 1e-4) continue;     // sounds like no letter of this language
      const t = a / RATE + f * sec; if(c === prev){ if(w) w.e = t + sec; continue; } prev = c;
      if(names[c] === ' '){ end(); continue; } w ??= {w: '', s: t, e: t}; w.w += names[c]; w.e = t + sec; }
    end(); logits.dispose?.(); }
  // short lines of up to 5 words, a new one after every pause: the captions stay in time with the voice
  const chunks = []; let c = null;
  for(const v of words){ if(!c || c.n >= 5 || v.s - c.timestamp[1] > .6){ c = {n: 0, text: '', timestamp: [v.s, v.e]}; chunks.push(c); } c.text += (c.text ? ' ' : '') + v.w; c.timestamp[1] = v.e + .1; c.n++; }
  return {latin: latin / Math.max(1, latin + indic), text: words.map(v => v.w).join(' '), chunks: chunks.map(({text, timestamp}) => ({text, timestamp}))}; }

self.onmessage = async e => { const {id, audio, opts} = e.data;
  try { if(!audio){ await load(); self.postMessage({id, ready: true}); return; } self.postMessage({id, out: await hear(audio, opts.language)}); }
  catch(err){ ready = null; self.postMessage({id, error: String(err && err.message || err)}); } };
