# Movie Explain Studio

A one-page app for making movie explanation videos. It runs in the phone or computer browser, free, and nothing is uploaded.

The interface is in Hindi. The first screen asks what to make (explain video, Shorts or both) and the length. After that there is one screen per job: scenes, story, voice and look, video, Shorts. A strip at the bottom shows every scene with three marks: scene picked, story written, voice made. Work is saved in the browser; only the movie file has to be opened again. In `index.html` the `<select>`s hold every choice, and the buttons (`data-chips`) only show and change them.

1. Open a movie and its subtitles (.srt / .vtt), or let the app read the subtitles built into the movie file (MKV, WebM, MP4, MOV and others). This starts by itself when the video opens and takes the Hindi track first. Or read subtitles printed on the picture (Tesseract, Hindi and English), or make subtitles from the sound (small Whisper model). All of it runs on the device.
2. Pick scenes: auto from the subtitles, with any AI (copy prompt, paste answer), or tap "+ यहाँ सीन जोड़ो" while watching. Pick a video length (5, 10, 15 or 20 min), and optionally only a part of the movie, like 30:00-40:00.
3. Make a screenshot, GIF or short clip for each scene, or download all as a zip. Tick "clips as long as the voice" to make each clip last as long as its scene's narration, so the clips fill the whole video.
4. Copy the explain prompt, paste the AI's answer back ("Scene 1: ..."). The prompt asks for one connected story: a hook, cause and effect between scenes, a setup, rising trouble and climax placed by scene number, one name per person, and no invented events. It also sends a little of the dialogue skipped between scenes. Choose who tells the story (a narrator from outside, the hero, the heroine or the movie itself), the movie type and whether to tell the ending. Optional: "make the story better" copies a second prompt that has the AI check and rewrite its own story.
5. While each scene is narrated, the video plays the movie itself and cuts between several shots from that scene (every 3–8 s, or your own "+ अभी वाला शॉट" picks), so it is never empty even when the GIFs or clips are short. When a scene is shorter than its narration, the moments just before and after it are used too.
6. Pick a voice and tap Test voice to hear the first lines in a few seconds, then Make voices. Voices: Kokoro (English, Hindi), Supertonic 3 "New" voices (Hindi, English, Spanish, Portuguese, French, Arabic, Indonesian, Korean, Japanese), and the PC voice (Chatterbox, needs ProDraw Voice running on the computer).
7. Pick background music: six free moods made by the app itself (Suspense, Emotional, Action, Mystery, Epic, Horror), safe for YouTube with no credit and no claims, or tap "मेरा संगीत" to use your own song or music file (links to the YouTube Audio Library, Pixabay Music, Kevin MacLeod and Free Music Archive are in the app). Set the volume; the music gets softer while the voice talks and fades out at the end.
8. Pick a frame style (Cinema, Split card, Comic, Breaking news) and a scene change (fade, dip to black, slide, zoom, red wipe, flash or a mix). Preview with play/pause, a seek bar, ±5 s, scene skip and 0.5× to 2× speed, then export the video (the scene changes are in the export too).
9. Make shorts from the full movie, the exported video or any other video. **Shorts बनाओ** finds important scenes (loud and tense moments, big lines, picked scenes; or paste an AI's choice), writes captions from the subtitles or the sound (English subtitles on a Hindi film are skipped and the Hindi is written from the sound), and makes 9:16 videos of 15 s to 3 min. Templates: whole picture, bigger, fill, 2 screens, 3 screens, face in a circle. Caption styles: classic yellow, word highlight, one big word, black box, red news bar, neon.

Speech model: Xenova/whisper-tiny (Apache-2.0), run with @xenova/transformers 2.17.2 (Apache-2.0), files in `stt/`.

Speech model for Hindi: TinyASR (Apache-2.0, https://github.com/dkaraush/tinyasr), Hindi, Marathi and Urdu pack, with its language finder and the Silero voice finder (MIT), files in `stt/tiny/`. The WebAssembly files are the ones from TinyASR commit 82df8aa. The model (32 MB) comes from Hugging Face the first time and stays in the browser.

Speech models for the other Indian languages: AI4Bharat IndicConformer large, CTC part (MIT), one per language, int8 ONNX files by OpenVoiceOS, run with ONNX Runtime Web (MIT), files in `stt/indic/`. The model of the chosen language (138 MB) comes from Hugging Face the first time and stays in the browser.

Sound reader: ffmpeg.wasm (@ffmpeg/ffmpeg 0.12.15, MIT; @ffmpeg/core 0.12.10, GPL-2.0-or-later), files in `ff/`.

Picture text reader: tesseract.js 7.0.0 with tesseract.js-core 7.0.0 and the Hindi and English `4.0.0_best_int` language files (Apache-2.0; the language packages are MIT), files in `ocr/`.

Face finder: MediaPipe Tasks Vision 1.5.0 with the BlazeFace short-range model (Apache-2.0), files in `face/`.

Video packing: mp4-muxer 5.2.2 (MIT), files in `mux/`.

Ideas for the shorts maker came from reading open source clip makers: ClipsKitty (sound signals, whole sentences), AI-Youtube-Shorts-Generator (what makes a moment strong, scores, no overlaps, long videos in parts) and OpenClipper (split screens, steady framing). No code was copied.
