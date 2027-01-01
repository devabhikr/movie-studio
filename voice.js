// src/services/story/pcVoice.ts
var PC_VOICE_URL = "http://127.0.0.1:7861";
var NOT_RUNNING = 'The PC voice is not running. Double-click "Start ProDraw Voice" on your Desktop, wait until it says ready, then try again.';
async function pcSpeak(text, lang, ref, expressive = 0.5, url = PC_VOICE_URL) {
  let res;
  try {
    res = await fetch(`${url}/speak`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ text, lang, ref, expressive }) });
  } catch {
    throw new Error(NOT_RUNNING);
  }
  if (!res.ok) {
    let msg = `error ${res.status}`;
    try {
      msg = (await res.json()).error ?? msg;
    } catch {
    }
    throw new Error(`The PC voice could not make this line: ${msg}`);
  }
  return res.blob();
}

// src/services/story/supertonic.ts
var SUPERTONIC_HOST = "https://huggingface.co/supertone-oss-archive/supertonic-3/resolve/aafc6e32416a594460b32413efc49d7fe4ce6d46/";
var SUPERTONIC_FILES = ["onnx/duration_predictor.onnx", "onnx/text_encoder.onnx", "onnx/vector_estimator.onnx", "onnx/vocoder.onnx"];
var SUPERTONIC_CONFIG = ["onnx/tts.json", "onnx/unicode_indexer.json"];
var STEPS = 10;
var SPEED = 0.95;
var TAGS = { laugh: "<laugh>", laughs: "<laugh>", laughing: "<laugh>", giggles: "<laugh>", chuckles: "<laugh>", breath: "<breath>", breathes: "<breath>", inhales: "<breath>", sigh: "<sigh>", sighs: "<sigh>" };
function supertonicText(text) {
  return text.replace(/[[(<]\s*([a-z ]+?)\s*[\])>]/gi, (_m, w) => {
    const t = TAGS[w.toLowerCase().replace(/\s+/g, "")];
    return t ? ` ${t} ` : " ";
  }).replace(/\s+/g, " ").trim();
}
function dropTags(text) {
  return text.replace(/\[[^\]]*\]|<[a-z ]+>/gi, " ").replace(/\s+([,.!?।])/g, "$1").replace(/\s+/g, " ").trim();
}
function prepText(text, lang) {
  let t = text.normalize("NFKD");
  t = t.replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, "");
  const swap = { "\u2013": "-", "\u2011": "-", "\u2014": "-", _: " ", "\u201C": '"', "\u201D": '"', "\u2018": "'", "\u2019": "'", "\xB4": "'", "`": "'", "[": " ", "]": " ", "|": " ", "/": " ", "#": " ", "\u2192": " ", "\u2190": " " };
  for (const [a, b] of Object.entries(swap)) t = t.split(a).join(b);
  t = t.replace(/[♥☆♡©\\]/g, "").replace(/@/g, " at ");
  t = t.replace(/ ([,.!?;:'])/g, "$1").replace(/\s+/g, " ").trim();
  if (!/[.!?;:,'"')\]}…>。؟」』]$/.test(t)) t += ".";
  return `<${lang}>${t}</${lang}>`;
}
async function loadSupertonic(ort, getBytes2, onProgress) {
  const json = async (p) => JSON.parse(new TextDecoder().decode(await getBytes2(SUPERTONIC_HOST + p)));
  const [cfg, indexer] = await Promise.all(SUPERTONIC_CONFIG.map(json));
  const sessions = [];
  let base = 0;
  for (const f of SUPERTONIC_FILES) {
    let last = 0;
    const bytes = await getBytes2(SUPERTONIC_HOST + f, (l) => {
      last = l;
      onProgress?.(base + l, 0);
    });
    base += last;
    sessions.push(await ort.InferenceSession.create(new Uint8Array(bytes)));
  }
  const [dp, enc, est, voc] = sessions;
  return { dp, enc, est, voc, cfg, indexer };
}
async function loadSupertonicStyle(ort, getBytes2, name) {
  const s = JSON.parse(new TextDecoder().decode(await getBytes2(`${SUPERTONIC_HOST}voice_styles/${name}.json`)));
  const t = (x) => new ort.Tensor("float32", Float32Array.from(x.data.flat(Infinity)), x.dims);
  return { ttl: t(s.style_ttl), dp: t(s.style_dp) };
}
var randn = () => Math.sqrt(-2 * Math.log(Math.max(1e-4, Math.random()))) * Math.cos(2 * Math.PI * Math.random());
async function supertonicSay(ort, m, style, text, lang) {
  const rate = m.cfg.ae.sample_rate;
  const s = prepText(text, lang);
  const ids = [];
  for (const ch of s) {
    const cp = ch.codePointAt(0);
    ids.push(BigInt(cp < m.indexer.length ? m.indexer[cp] : -1));
  }
  const n = ids.length;
  const textIds = new ort.Tensor("int64", BigInt64Array.from(ids), [1, n]);
  const textMask = new ort.Tensor("float32", new Float32Array(n).fill(1), [1, 1, n]);
  const dur = (await m.dp.run({ text_ids: textIds, style_dp: style.dp, text_mask: textMask })).duration.data[0] / SPEED;
  const textEmb = (await m.enc.run({ text_ids: textIds, style_ttl: style.ttl, text_mask: textMask })).text_emb;
  const chunk = m.cfg.ae.base_chunk_size * m.cfg.ttl.chunk_compress_factor;
  const dim = m.cfg.ttl.latent_dim * m.cfg.ttl.chunk_compress_factor;
  const len = Math.max(1, Math.ceil(Math.floor(dur * rate) / chunk));
  let xt = new Float32Array(dim * len);
  for (let i = 0; i < xt.length; i++) xt[i] = randn();
  const latentMask = new ort.Tensor("float32", new Float32Array(len).fill(1), [1, 1, len]);
  const total = new ort.Tensor("float32", Float32Array.from([STEPS]), [1]);
  for (let step = 0; step < STEPS; step++) {
    const out = await m.est.run({
      noisy_latent: new ort.Tensor("float32", xt, [1, dim, len]),
      text_emb: textEmb,
      style_ttl: style.ttl,
      latent_mask: latentMask,
      text_mask: textMask,
      current_step: new ort.Tensor("float32", Float32Array.from([step]), [1]),
      total_step: total
    });
    xt = Float32Array.from(out.denoised_latent.data);
  }
  const wav = (await m.voc.run({ latent: new ort.Tensor("float32", xt, [1, dim, len]) })).wav_tts.data;
  return { pcm: Float32Array.from(wav.subarray(0, Math.min(wav.length, Math.floor(dur * rate)))), rate };
}

// src/services/story/piper.ts
var ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
var PHONEMIZE = "https://cdn.jsdelivr.net/npm/@diffusionstudio/piper-wasm@1.0.0/build/";
var VOICE_HOST = "https://huggingface.co/rhasspy/piper-voices/resolve/main/";
var KOKORO_HOST = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/";
var KOKORO_MODEL = KOKORO_HOST + "onnx/model_fp16.onnx";
var CACHE = "prodraw-voices-v1";
var v = (id, name, mb = 63) => {
  const [loc, who, q] = id.split("-");
  const lang = loc.slice(0, 2);
  return { id, lang, name: `${name} \xB7 small, older`, engine: "piper", path: `${lang}/${loc}/${who}/${q}/${id}.onnx`, mb };
};
var k = (who, name) => {
  const lang = who[0] === "h" ? "hi" : "en";
  return { id: `kokoro-${who}`, lang, name, engine: "kokoro", path: `${KOKORO_HOST}voices/${who}.bin`, accent: lang === "hi" ? "hi" : who[0] === "b" ? "en-gb" : "en-us", mb: 160 };
};
var st = (lang, who, extra = "") => ({
  id: `st-${lang}-${who}`,
  lang,
  name: `New ${who[0] === "F" ? "woman" : "man"} ${who[1]}${extra} \xB7 can laugh/sigh`,
  engine: "supertonic",
  path: who,
  mb: 390
});
var stAll = (lang) => ["F1", "F2", "F3", "F4", "F5", "M1", "M2", "M3", "M4", "M5"].map((w) => st(lang, w));
var pc = (lang) => ({ id: `pc-${lang}`, lang, name: "PC voice (Chatterbox) \xB7 most human, can copy your voice", engine: "pc", path: "", mb: 0 });
var VOICES = [
  k("af_heart", "Heart (woman, US) \xB7 most natural"),
  pc("en"),
  ...stAll("en"),
  k("af_bella", "Bella (woman, US) \xB7 lively"),
  k("bf_emma", "Emma (woman, UK)"),
  k("am_michael", "Michael (man, US)"),
  k("am_puck", "Puck (man, US) \xB7 playful"),
  v("en_US-amy-medium", "Amy (woman, US)"),
  v("en_US-lessac-medium", "Lessac (woman, US)"),
  v("en_US-ryan-medium", "Ryan (man, US)"),
  v("en_GB-alba-medium", "Alba (woman, UK)"),
  k("hf_alpha", "Alpha (woman) \xB7 natural"),
  pc("hi"),
  ...stAll("hi"),
  k("hf_beta", "Beta (woman) \xB7 natural"),
  k("hm_omega", "Omega (man) \xB7 natural"),
  v("hi_IN-priyamvada-medium", "Priyamvada (woman)"),
  v("hi_IN-pratham-medium", "Pratham (man)"),
  v("hi_IN-rohan-medium", "Rohan (man)"),
  // Supertonic 3 reads 31 languages with the same download, so these cost nothing extra once one "New" voice is on the device
  ...["es", "pt", "fr", "ar", "id", "ko", "ja"].flatMap(stAll)
];
var voiceInfo = (id) => VOICES.find((x) => x.id === id);
async function openCache() {
  try {
    return typeof caches === "undefined" ? null : await caches.open(CACHE);
  } catch {
    return null;
  }
}
async function getBytes(url, onProgress) {
  const cache = await openCache();
  const hit = await cache?.match(url);
  if (hit) return hit.arrayBuffer();
  let res;
  try {
    res = await fetch(url);
  } catch {
    throw new Error("Could not download the voice. Connect to the internet once to get it; after that it works offline.");
  }
  if (!res.ok) throw new Error(`Could not download the voice (error ${res.status}).`);
  const total = Number(res.headers.get("content-length")) || 0;
  let bytes;
  if (res.body && onProgress) {
    const reader = res.body.getReader();
    const parts = [];
    let loaded = 0;
    for (; ; ) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      loaded += value.length;
      onProgress(loaded, total);
    }
    const all = new Uint8Array(loaded);
    let at = 0;
    for (const p of parts) {
      all.set(p, at);
      at += p.length;
    }
    bytes = all.buffer;
  } else bytes = await res.arrayBuffer();
  try {
    await cache?.put(url, new Response(bytes.slice(0), { headers: { "content-type": res.headers.get("content-type") ?? "application/octet-stream" } }));
  } catch {
  }
  return bytes;
}
var blobUrl = async (url, type, onProgress) => URL.createObjectURL(new Blob([await getBytes(url, onProgress)], { type }));
async function voiceDownloaded(id) {
  const info = voiceInfo(id);
  const cache = await openCache();
  if (info?.engine === "pc") return true;
  if (!info || !cache) return false;
  const urls = info.engine === "kokoro" ? [KOKORO_MODEL, info.path, PHONEMIZE + "piper_phonemize.data"] : info.engine === "supertonic" ? [...SUPERTONIC_FILES, ...SUPERTONIC_CONFIG, `voice_styles/${info.path}.json`].map((f) => SUPERTONIC_HOST + f) : [VOICE_HOST + info.path, VOICE_HOST + info.path + ".json", PHONEMIZE + "piper_phonemize.data"];
  urls.push(ORT + "ort-wasm-simd-threaded.wasm");
  for (const u of urls) if (!await cache.match(u)) return false;
  return true;
}
var runtime = null;
function loadRuntime(onProgress) {
  runtime ?? (runtime = (async () => {
    const ort = await import(
      /* @vite-ignore */
      await blobUrl(ORT + "ort.wasm.min.mjs", "text/javascript")
    );
    ort.env.wasm.numThreads = 1;
    // run the voice engine in a background worker, so making voices does not freeze the page
    // ("This page isn't responding"). The worker takes over the input data it is given,
    // so each run gets its own copy (some inputs, like the voice style, are used again).
    ort.env.wasm.proxy = true;
    const run0 = ort.InferenceSession.prototype.run;
    ort.InferenceSession.prototype.run = function(feeds, ...rest) {
      const copy = {};
      for (const k in feeds) {
        const t = feeds[k];
        copy[k] = new ort.Tensor(t.type, t.data.slice(), t.dims);
      }
      return run0.call(this, copy, ...rest);
    };
    ort.env.wasm.wasmPaths = {
      mjs: await blobUrl(ORT + "ort-wasm-simd-threaded.mjs", "text/javascript"),
      wasm: await blobUrl(ORT + "ort-wasm-simd-threaded.wasm", "application/wasm", onProgress)
    };
    const js = new TextDecoder().decode(await getBytes(PHONEMIZE + "piper_phonemize.js"));
    const mod = await import(
      /* @vite-ignore */
      URL.createObjectURL(new Blob([js + "\nexport default createPiperPhonemize;"], { type: "text/javascript" }))
    );
    return {
      ort,
      createPhonemize: mod.default,
      wasm: await blobUrl(PHONEMIZE + "piper_phonemize.wasm", "application/wasm"),
      // the 18 MB word list is read once and handed to every phonemizer copy (no new download per copy)
      data: await getBytes(PHONEMIZE + "piper_phonemize.data", onProgress)
    };
  })());
  runtime.catch(() => runtime = null);
  return runtime;
}
var voices = /* @__PURE__ */ new Map();
var kokoroSession = null;
var supertonicModel = null;
function loadVoice(rt, id, onProgress) {
  let p = voices.get(id);
  if (!p) {
    const info = voiceInfo(id);
    if (!info) return Promise.reject(new Error(`Unknown voice "${id}".`));
    p = (async () => {
      if (info.engine === "supertonic") {
        supertonicModel ?? (supertonicModel = loadSupertonic(rt.ort, getBytes, onProgress));
        supertonicModel.catch(() => supertonicModel = null);
        const model2 = await supertonicModel;
        const style = await loadSupertonicStyle(rt.ort, getBytes, info.path);
        return { session: null, st: { model: model2, style }, config: { audio: { sample_rate: model2.cfg.ae.sample_rate }, espeak: { voice: info.lang }, inference: { noise_scale: 0, length_scale: 1, noise_w: 0 } } };
      }
      if (info.engine === "kokoro") {
        const style = new Float32Array(await getBytes(info.path));
        kokoroSession ?? (kokoroSession = getBytes(KOKORO_MODEL, onProgress).then((m) => rt.ort.InferenceSession.create(new Uint8Array(m))));
        kokoroSession.catch(() => kokoroSession = null);
        const session2 = await kokoroSession;
        return { session: session2, style, config: { audio: { sample_rate: 24e3 }, espeak: { voice: info.accent }, inference: { noise_scale: 0, length_scale: 1, noise_w: 0 } } };
      }
      const config = JSON.parse(new TextDecoder().decode(await getBytes(VOICE_HOST + info.path + ".json")));
      const model = await getBytes(VOICE_HOST + info.path, onProgress);
      const session = await rt.ort.InferenceSession.create(new Uint8Array(model));
      return { session, config };
    })();
    p.catch(() => voices.delete(id));
    voices.set(id, p);
  }
  return p;
}
// One phonemizer is kept and reused. Making a new one for every sentence (as before) loaded the
// 18 MB word list into fresh memory each time, so long scripts made the whole page slow.
// A copy leaks a little memory on each use, so it is swapped for a fresh one after a while.
var phonemizer = null;
async function newPhonemizer(rt) {
  const box = { uses: 0, chars: 0, onLine: null };
  box.mod = await rt.createPhonemize({
    print: (data) => box.onLine?.(data),
    printErr: (m) => box.onErr?.(new Error(m)),
    getPreloadedPackage: () => rt.data,
    locateFile: (u) => u.endsWith(".wasm") ? rt.wasm : u
  });
  return box;
}
async function phonemize(rt, lang, text) {
  for (let attempt = 0; ; attempt++) {
    if (!phonemizer || phonemizer.uses >= 25 || phonemizer.chars >= 6e3) phonemizer = newPhonemizer(rt);
    const p = phonemizer;
    let box;
    try {
      box = await p;
      box.uses++;
      box.chars += text.length;
      return await new Promise((resolve, reject) => {
        box.onLine = (data) => {
          try {
            resolve(JSON.parse(data));
          } catch (e) {
            reject(e);
          }
        };
        box.onErr = reject;
        box.mod.callMain(["-l", lang, "--input", JSON.stringify([{ text }]), "--espeak_data", "/espeak-ng-data"]);
      });
    } catch (e) {
      if (phonemizer === p) phonemizer = null;
      if (attempt) throw e;
    } finally {
      if (box) box.onLine = box.onErr = null;
    }
  }
}
function wavBlob(pcm, sampleRate) {
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const dv = new DataView(buf);
  const str = (o, s) => [...s].forEach((c, i) => dv.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF");
  dv.setUint32(4, 36 + pcm.length * 2, true);
  str(8, "WAVE");
  str(12, "fmt ");
  dv.setUint32(16, 16, true);
  dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true);
  dv.setUint32(24, sampleRate, true);
  dv.setUint32(28, sampleRate * 2, true);
  dv.setUint16(32, 2, true);
  dv.setUint16(34, 16, true);
  str(36, "data");
  dv.setUint32(40, pcm.length * 2, true);
  for (let i = 0; i < pcm.length; i++) dv.setInt16(44 + i * 2, Math.max(-1, Math.min(1, pcm[i])) * 32767, true);
  return new Blob([buf], { type: "audio/wav" });
}
async function prepareVoice(id, onProgress) {
  const info = voiceInfo(id);
  const size = (info?.mb ?? 60) * 1048576 + 25 * 1048576;
  let base = 0;
  let last = 0;
  const step = (loaded) => {
    last = loaded;
    onProgress?.(Math.min(size, base + loaded), size);
  };
  const rt = await loadRuntime(step);
  base += last;
  last = 0;
  await loadVoice(rt, id, step);
  onProgress?.(size, size);
}
var KOKORO_VOCAB = Object.fromEntries(
  [...";:,.!?"].map((c, i) => [c, i + 1]).concat([
    ["\u2014", 9],
    ["\u2026", 10],
    ['"', 11],
    ["(", 12],
    [")", 13],
    ["\u201C", 14],
    ["\u201D", 15],
    [" ", 16],
    ["\u0303", 17],
    ["\u02A3", 18],
    ["\u02A5", 19],
    ["\u02A6", 20],
    ["\u02A8", 21],
    ["\u1D5D", 22],
    ["\uAB67", 23],
    ["A", 24],
    ["I", 25],
    ["O", 31],
    ["Q", 33],
    ["S", 35],
    ["T", 36],
    ["W", 39],
    ["Y", 41],
    ["\u1D4A", 42],
    ...[..."abcdefghijklmnopqrstuvwxyz"].map((c, i) => [c, 43 + i]).filter(([c]) => c !== "g"),
    ["\u0251", 69],
    ["\u0250", 70],
    ["\u0252", 71],
    ["\xE6", 72],
    ["\u03B2", 75],
    ["\u0254", 76],
    ["\u0255", 77],
    ["\xE7", 78],
    ["\u0256", 80],
    ["\xF0", 81],
    ["\u02A4", 82],
    ["\u0259", 83],
    ["\u025A", 85],
    ["\u025B", 86],
    ["\u025C", 87],
    ["\u025F", 90],
    ["\u0261", 92],
    ["\u0265", 99],
    ["\u0268", 101],
    ["\u026A", 102],
    ["\u029D", 103],
    ["\u026F", 110],
    ["\u0270", 111],
    ["\u014B", 112],
    ["\u0273", 113],
    ["\u0272", 114],
    ["\u0274", 115],
    ["\xF8", 116],
    ["\u0278", 118],
    ["\u03B8", 119],
    ["\u0153", 120],
    ["\u0279", 123],
    ["\u027E", 125],
    ["\u027B", 126],
    ["\u0281", 128],
    ["\u027D", 129],
    ["\u0282", 130],
    ["\u0283", 131],
    ["\u0288", 132],
    ["\u02A7", 133],
    ["\u028A", 135],
    ["\u028B", 136],
    ["\u028C", 138],
    ["\u0263", 139],
    ["\u0264", 140],
    ["\u03C7", 142],
    ["\u028E", 143],
    ["\u0292", 147],
    ["\u0294", 148],
    ["\u02C8", 156],
    ["\u02CC", 157],
    ["\u02D0", 158],
    ["\u02B0", 162],
    ["\u02B2", 164],
    ["\u2193", 169],
    ["\u2192", 171],
    ["\u2197", 172],
    ["\u2198", 173],
    ["\u1D7B", 177]
  ])
);
function kokoroTokens(phonemes) {
  const out = [];
  for (const c of phonemes) {
    const id = KOKORO_VOCAB[c];
    if (id !== void 0) out.push(id);
  }
  return out.slice(0, 510);
}
var KID_SPEED = 0.9;
var SENTENCE_GAP = 0.35;
var DOTS_GAP = 0.6;
function sentences(text) {
  const out = [];
  // also split on Japanese / Chinese 。！？ and the Arabic ؟, so those scripts are not read as one long line
  const parts = text.replace(/\s+/g, " ").trim().match(/[^.!?।…。！？؟]+(?:\.{2,}|…|[.!?।。！？؟]+)?["'”’)」』]*|[.!?।…。！？؟]+/g) ?? [];
  for (const p of parts) {
    const t = p.trim();
    if (!/[\p{L}\p{N}]/u.test(t)) {
      if (out.length && /\.{2,}|…/.test(t)) out[out.length - 1].gap = DOTS_GAP;
      continue;
    }
    out.push({ text: t.replace(/।/g, "."), gap: /(\.{2,}|…)["'”’)]*$/.test(t) ? DOTS_GAP : SENTENCE_GAP });
  }
  return out;
}
function trimQuiet(pcm, rate) {
  let peak = 0;
  for (const x of pcm) peak = Math.max(peak, Math.abs(x));
  if (!peak) return pcm.subarray(0, 0);
  const lim = peak * 0.02;
  let a = 0;
  let b = pcm.length - 1;
  while (a < b && Math.abs(pcm[a]) < lim) a++;
  while (b > a && Math.abs(pcm[b]) < lim) b--;
  const keep = Math.round(rate * 0.04);
  return pcm.subarray(Math.max(0, a - keep), Math.min(pcm.length, b + 1 + keep));
}
function joinSentences(parts, rate) {
  const lead = Math.round(rate * 0.05);
  const tail = Math.round(rate * 0.12);
  const fade = Math.round(rate * 0.01);
  let n = lead + tail;
  parts.forEach((p, i) => n += p.pcm.length + (i < parts.length - 1 ? Math.round(rate * p.gap) : 0));
  const out = new Float32Array(n);
  let at = lead;
  parts.forEach((p, i) => {
    const len = p.pcm.length;
    for (let j = 0; j < len; j++) out[at + j] = p.pcm[j] * Math.min(1, j / fade, (len - 1 - j) / fade);
    at += len + (i < parts.length - 1 ? Math.round(rate * p.gap) : 0);
  });
  return out;
}
async function sayOne(rt, voice, info, text) {
  const { session, config } = voice;
  if (voice.st) {
    const { pcm, rate } = await supertonicSay(rt.ort, voice.st.model, voice.st.style, text, info.lang);
    return trimQuiet(pcm, rate);
  }
  const ort = rt.ort;
  const big = (a) => BigInt64Array.from(a.map((n) => BigInt(n)));
  const ph = await phonemize(rt, config.espeak.voice, text);
  const feeds = {};
  let styleRow = 0;
  if (info.engine === "kokoro") {
    const tokens = kokoroTokens(ph.phonemes.join(""));
    if (!tokens.length) return new Float32Array(0);
    const row = styleRow = Math.min(tokens.length, 510) - 1;
    const ids = [0, ...tokens, 0];
    feeds[session.inputNames.includes("tokens") ? "tokens" : "input_ids"] = new ort.Tensor("int64", big(ids), [1, ids.length]);
    feeds.style = new ort.Tensor("float32", voice.style.slice(row * 256, row * 256 + 256), [1, 256]);
    feeds.speed = new ort.Tensor("float32", Float32Array.from([KID_SPEED]), [1]);
  } else {
    const ids = ph.phoneme_ids;
    feeds.input = new ort.Tensor("int64", big(ids), [1, ids.length]);
    feeds.input_lengths = new ort.Tensor("int64", big([ids.length]));
    feeds.scales = new ort.Tensor("float32", Float32Array.from([config.inference.noise_scale, config.inference.length_scale / KID_SPEED, config.inference.noise_w]));
    if ((config.num_speakers ?? 1) > 1) feeds.sid = new ort.Tensor("int64", big([0]));
  }
  let pcm = Float32Array.from((await session.run(feeds))[session.outputNames[0]].data);
  // the small (fp16) Kokoro model overflows on a few short lines, such as "शुभ रात्रि", and gives only NaN, which was heard as silence.
  // The style made for a line one or a few sounds longer is almost the same and works.
  for (const step of [1, 3, 8]) {
    if (info.engine !== "kokoro" || !pcm.some(Number.isNaN)) break;
    const row = Math.min(styleRow + step, 509);
    const style = new ort.Tensor("float32", voice.style.slice(row * 256, row * 256 + 256), [1, 256]);
    pcm = Float32Array.from((await session.run({ ...feeds, style }))[session.outputNames[0]].data);
  }
  return trimQuiet(pcm, config.audio.sample_rate);
}
async function speak(id, text, onProgress, pcOpts, onSay) {
  const pcInfo = voiceInfo(id);
  if (pcInfo?.engine === "pc") {
    onSay?.(0, 1);
    const blob = await pcSpeak(text, pcInfo.lang, pcOpts?.ref, pcOpts?.expressive);
    onSay?.(1, 1);
    return blob;
  }
  await prepareVoice(id, onProgress);
  const rt = await loadRuntime();
  const voice = await loadVoice(rt, id);
  const info = voiceInfo(id);
  const rate = voice.config.audio.sample_rate;
  const parts = [];
  const said = info.engine === "supertonic" ? supertonicText(text) : dropTags(text);
  const list = sentences(said);
  onSay?.(0, list.length);
  for (let i = 0; i < list.length; i++) {
    const s = list[i];
    const pcm = await sayOne(rt, voice, info, s.text);
    if (pcm.length) parts.push({ pcm, gap: s.gap });
    onSay?.(i + 1, list.length);
    await new Promise((r) => setTimeout(r));
  }
  return wavBlob(joinSentences(parts, rate), rate);
}
export {
  VOICES,
  prepareVoice,
  speak,
  voiceDownloaded
};
