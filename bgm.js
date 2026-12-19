// Background music made inside the browser. Every note is played by the app itself,
// so the music is 100% free to use on YouTube: no licence, no credit, no Content ID claims.
// renderMood(id) returns a WAV blob that loops without a gap.

export const MOODS = {
  suspense:  {name: 'Suspense (dark, ticking)',     bpm: 76,  bars: 16},
  emotional: {name: 'Emotional (soft piano)',       bpm: 72,  bars: 16},
  action:    {name: 'Action (fast, driving)',       bpm: 124, bars: 16},
  mystery:   {name: 'Mystery (calm, bells)',        bpm: 66,  bars: 16},
  epic:      {name: 'Epic (big drums, strings)',    bpm: 90,  bars: 16},
  horror:    {name: 'Horror (low drone, creepy)',   bpm: 60,  bars: 12},
};

const SR = 44100;
const hz = m => 440 * 2 ** ((m - 69) / 12);       // MIDI note to frequency

// chords as MIDI notes (root position), 4 chords repeated over the loop
const PROG = {
  suspense:  [[45, 48, 52], [41, 45, 48], [43, 46, 50], [44, 47, 52]],   // Am F Gm E(b6)
  emotional: [[45, 48, 52], [41, 45, 48], [48, 52, 55], [43, 47, 50]],   // Am F C G
  action:    [[40, 43, 47], [36, 40, 43], [38, 42, 45], [35, 39, 42]],   // Em C D B
  mystery:   [[50, 53, 57], [46, 50, 53], [48, 52, 55], [45, 49, 52]],   // Dm Bb C A
  epic:      [[38, 41, 45], [34, 38, 41], [36, 40, 43], [33, 37, 40]],   // Dm Bb C A
  horror:    [[36, 39, 42], [37, 40, 43], [36, 39, 42], [35, 38, 41]],   // dim clusters
};

function rng(seed){ return () => (seed = (seed * 16807) % 2147483647) / 2147483647; }

function impulse(ctx, secs, decay){
  const len = Math.floor(SR * secs), b = ctx.createBuffer(2, len, SR), r = rng(7);
  for(let c = 0; c < 2; c++){ const d = b.getChannelData(c); for(let i = 0; i < len; i++) d[i] = (r() * 2 - 1) * (1 - i / len) ** decay; }
  return b; }

function noiseBuf(ctx){ const b = ctx.createBuffer(1, SR, SR), d = b.getChannelData(0), r = rng(3); for(let i = 0; i < SR; i++) d[i] = r() * 2 - 1; return b; }

export async function renderMood(id){
  const M = MOODS[id] || MOODS.suspense, prog = PROG[id] || PROG.suspense;
  const beat = 60 / M.bpm, bar = beat * 4, loop = bar * M.bars, tail = 4;
  const ctx = new OfflineAudioContext(2, Math.ceil((loop + tail) * SR), SR);
  const master = ctx.createGain(); master.gain.value = .5;
  const comp = ctx.createDynamicsCompressor(); comp.threshold.value = -14; comp.ratio.value = 4;
  master.connect(comp).connect(ctx.destination);
  const verb = ctx.createConvolver(); verb.buffer = impulse(ctx, 3.2, 2.5);
  const wet = ctx.createGain(); wet.gain.value = id === 'action' ? .18 : .38; verb.connect(wet).connect(master);
  const dry = ctx.createGain(); dry.connect(master); dry.connect(verb);
  const noise = noiseBuf(ctx), r = rng(id.length * 101 + 5);

  // one note: osc type, frequency, start, length, volume, attack, release, filter cutoff, pan
  const note = (type, f, t, len, vol, att = .01, rel = .2, cut = 8000, pan = 0, detune = 0) => {
    const o = ctx.createOscillator(); o.type = type; o.frequency.value = f; o.detune.value = detune;
    const g = ctx.createGain(), lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = cut;
    const p = ctx.createStereoPanner(); p.pan.value = pan;
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + att);
    g.gain.setValueAtTime(vol, Math.max(t + att, t + len - rel)); g.gain.linearRampToValueAtTime(0, t + len);
    o.connect(lp).connect(g).connect(p).connect(dry); o.start(t); o.stop(t + len + .05); };
  const pluck = (type, f, t, vol, decay, cut = 6000, pan = 0) => {
    const o = ctx.createOscillator(); o.type = type; o.frequency.value = f;
    const g = ctx.createGain(), lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = cut;
    const p = ctx.createStereoPanner(); p.pan.value = pan;
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(vol, t + .005); g.gain.exponentialRampToValueAtTime(.0001, t + decay);
    o.connect(lp).connect(g).connect(p).connect(dry); o.start(t); o.stop(t + decay + .05); };
  const pad = (chord, t, len, vol, cut, type = 'sawtooth') => chord.forEach((m, k) => {
    for(const d of [-9, 9]) note(type, hz(m + 12), t, len + .3, vol, len * .3, len * .35, cut, (k - 1) * .5 + d / 30, d); });
  const kick = (t, vol = .9) => { const o = ctx.createOscillator(), g = ctx.createGain();
    o.frequency.setValueAtTime(140, t); o.frequency.exponentialRampToValueAtTime(42, t + .25);
    g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(.001, t + .45); o.connect(g).connect(master); o.start(t); o.stop(t + .5); };
  const hit = (t, vol, len, freq, type = 'highpass') => { const s = ctx.createBufferSource(); s.buffer = noise;
    const f = ctx.createBiquadFilter(); f.type = type; f.frequency.value = freq; const g = ctx.createGain();
    g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(.001, t + len); s.connect(f).connect(g).connect(dry); s.start(t, r() * .5); s.stop(t + len + .05); };
  const tom = (t, vol) => { const o = ctx.createOscillator(), g = ctx.createGain();
    o.frequency.setValueAtTime(110, t); o.frequency.exponentialRampToValueAtTime(55, t + .6);
    g.gain.setValueAtTime(vol, t); g.gain.exponentialRampToValueAtTime(.001, t + .9); o.connect(g).connect(dry); o.start(t); o.stop(t + 1); hit(t, vol * .4, .3, 400, 'lowpass'); };

  for(let b = 0; b < M.bars; b++){
    const t = b * bar, ch = prog[b % 4], root = ch[0], late = b >= M.bars / 2;
    if(id === 'suspense'){
      pad(ch, t, bar, .022, 900);
      note('sine', hz(root - 12), t, bar, .22, .4, .5, 300);
      for(let k = 0; k < 8; k++) hit(t + k * beat / 2, k % 2 ? .05 : .09, .05, 7000);           // clock tick
      if(b % 2 === 0){ kick(t, .55); kick(t + beat * .4, .4); }                                  // heartbeat
      if(late) for(let k = 0; k < 4; k++) pluck('triangle', hz(ch[k % 3] + 24), t + k * beat + beat / 2, .05, .6, 3000, k % 2 ? .4 : -.4);
    } else if(id === 'emotional'){
      pad(ch, t, bar, .012, 1400, 'triangle');
      note('sine', hz(root - 12), t, bar, .16, .05, .6, 500);
      const arp = [0, 1, 2, 1, 0, 2, 1, 2];
      arp.forEach((k, j) => pluck('triangle', hz(ch[k] + 12 + (j > 3 && k === 0 ? 12 : 0)), t + j * beat / 2, .16, 1.6, 2600, (k - 1) * .3));
      if(late) pluck('sine', hz(ch[2] + 24), t, .1, 2.5, 4000);
    } else if(id === 'action'){
      pad(ch, t, bar, .012, 1800);
      for(let k = 0; k < 8; k++){ pluck('sawtooth', hz(root - 12), t + k * beat / 2, .16, .18, 900);       // driving bass
        pluck('sawtooth', hz(ch[k % 3] + 12), t + k * beat / 2, .05, .14, 2400, k % 2 ? .35 : -.35); }
      for(let k = 0; k < 4; k++){ kick(t + k * beat, .8); if(k % 2) hit(t + k * beat, .35, .2, 1500, 'bandpass'); }
      for(let k = 0; k < 8; k++) hit(t + k * beat / 2 + beat / 4, .07, .04, 8000);
      if(late) pluck('square', hz(ch[2] + 24), t + beat * 3.5, .05, .4, 3000);
    } else if(id === 'mystery'){
      pad(ch, t, bar, .016, 700, 'triangle');
      note('sine', hz(root - 12), t, bar, .14, .8, .8, 300);
      const n = 3 + Math.floor(r() * 3);
      for(let k = 0; k < n; k++){ const m = ch[Math.floor(r() * 3)] + 24 + (r() < .3 ? 12 : 0);
        pluck('sine', hz(m), t + Math.floor(r() * 8) * beat / 2, .11, 2.2, 6000, r() * 1.2 - .6); }
    } else if(id === 'epic'){
      pad(ch, t, bar, .02, 2200);
      note('sawtooth', hz(root - 12), t, bar, .07, .1, .4, 600);
      for(let k = 0; k < 8; k++) pluck('sawtooth', hz(ch[(k + b) % 3] + 12), t + k * beat / 2, .05, .2, 2000, k % 2 ? .3 : -.3);
      tom(t, .7); tom(t + beat * 1.5, .5); tom(t + beat * 2, .7); if(late){ tom(t + beat * 3, .5); tom(t + beat * 3.5, .6); }
      if(b % 4 === 0) hit(t, .25, 1.8, 3000);                                                     // cymbal swell
    } else {                                                                                       // horror
      note('sawtooth', hz(root - 24), t, bar, .08, 1, 1, 220, 0, -6); note('sawtooth', hz(root - 24), t, bar, .08, 1, 1, 220, 0, 7);
      note('sine', hz(ch[1] + 12), t, bar, .04, bar * .45, bar * .45, 2000, .5, (b % 2 ? 1 : -1) * 30);
      if(b % 2 === 1) pluck('triangle', hz(ch[2] + 36), t + beat * 2.5, .05, 3, 5000, -.6);
      if(b % 4 === 3) hit(t + beat * 3, .12, 1.5, 300, 'lowpass');
    }
  }
  const buf = await ctx.startRendering();
  // wrap the reverb tail to the start so the loop has no gap
  const n = Math.floor(loop * SR), out = [];
  for(let c = 0; c < 2; c++){ const d = buf.getChannelData(c), o = d.slice(0, n);
    for(let i = n; i < d.length; i++) o[i - n] += d[i]; out.push(o); }
  return wav(out); }

function wav(chs){
  const n = chs[0].length, b = new ArrayBuffer(44 + n * 4), v = new DataView(b);
  const s = (o, t) => [...t].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  s(0, 'RIFF'); v.setUint32(4, 36 + n * 4, true); s(8, 'WAVE'); s(12, 'fmt '); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 2, true); v.setUint32(24, SR, true); v.setUint32(28, SR * 4, true);
  v.setUint16(32, 4, true); v.setUint16(34, 16, true); s(36, 'data'); v.setUint32(40, n * 4, true);
  // same loudness for every mood (RMS about 0.08), never clipping
  let peak = 0, sq = 0; for(const d of chs) for(let i = 0; i < n; i++){ peak = Math.max(peak, Math.abs(d[i])); sq += d[i] * d[i]; }
  const rms = Math.sqrt(sq / (n * chs.length)) || 1, k = Math.min(.08 / rms, .95 / (peak || 1));
  for(let i = 0, o = 44; i < n; i++) for(const d of chs){ v.setInt16(o, Math.max(-1, Math.min(1, d[i] * k)) * 32767, true); o += 2; }
  return new Blob([b], {type: 'audio/wav'}); }
