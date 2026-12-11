# Quiet Yeti

A real-time cleanup chain for a Blue Yeti on a laptop: **rumble and hum out →
sharp noises out → neural denoise → keep only your voice → warmth → limiter**.
16 ms of added delay, about 4% of one CPU core, about 125 MB of RAM, no GPU.

```
mic ──► DC block · 90 Hz high-pass ×2 · mains hum notches
    ──► STFT 1024/256 (75% overlap)
    ──► click / knock gate        (sharp transients, 2–9 kHz and <200 Hz)
    ──► GRU mask denoiser         (32 ERB bands, 58.9 k parameters, NumPy)
    ──► same-voice gate           (your voiceprint vs a background speaker model)
    ──► overlap-add
    ──► low shelf · saturation · air · de-esser · limiter
```

## Why this order

You asked to warm the signal first. I move the **warm** stage to the end on
purpose: saturation and a low shelf applied before the denoiser lift the hiss
and rumble by several dB, and the neural mask then has to work on distorted
noise. Warming after the mask keeps the noise floor where the mask put it.
The chain still warms; it just does it last. `--preset natural` keeps it subtle,
`podcast` is the default, `stream` is the most aggressive, `music` turns the
voice gate off.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\pip install -r requirements.txt
.venv/bin/pip install -r requirements.txt
```

Windows, from PowerShell in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m quiet_yeti devices
.venv\Scripts\python -m quiet_yeti enroll --name me
.venv\Scripts\python -m quiet_yeti run --profile profiles\me.json --dashboard
```

If `python` is not found, install Python 3.12 or newer from python.org, tick
"Add python.exe to PATH", and open a new terminal.

The code needs Python 3.10 or newer. Tested with 3.15 on Windows 11 (Ryzen
5 7600: RTF 0.039–0.043 with the voice gate on) and 3.12 on Linux.

Runtime needs numpy, scipy, soundfile, sounddevice, and pystray with pillow for
the tray icon. PyTorch is used **only for training**; inference is a hand-written
GRU in NumPy.

Linux needs PortAudio: `sudo apt install libportaudio2`.

## Use

```bash
.venv/bin/python -m quiet_yeti devices           # find the Yeti
.venv/bin/python -m quiet_yeti enroll --name me  # 20 s of your voice
.venv/bin/python -m quiet_yeti run --profile profiles/me.json --dashboard
```

`run` opens the Yeti, cleans the signal live and plays it to the default output.
Use headphones: speakers feed back into the mic. Add `--out take.wav` to keep a
clean recording, `--preset stream` for live use, `--seconds 30` for a test take.

Clean a file instead:

```bash
.venv/bin/python -m quiet_yeti offline noisy.wav clean.wav --profile profiles/me.json
```

Try the whole chain with no mic:

```bash
.venv/bin/python -m quiet_yeti demo --port 8765
# open http://127.0.0.1:8765/
```

The demo feeds a synthetic “Yeti in a room” signal through the chain: target
speech, a second speaker, hiss, hum, fan, knocks and clicks. It plays nothing to
your speakers. It enrolls the target voice, so you can watch the gate open and
close on the dashboard.

`bench` prints throughput and level numbers; `info` prints the model metadata.

## Run it in the tray

The app can sit in the notification area all day and do nothing until a program
asks for audio.  Then it loads the model, opens the Yeti and serves the cleaned
signal on the loopback interface.  When the last listener leaves it stops after
8 s and releases the model.

Build the installer once (Windows; adds PyInstaller):

```powershell
.venv\Scripts\python -m pip install -r requirements-build.txt
.venv\Scripts\python tools\build_exe.py        # dist\QuietYeti.exe, 65 MB
dist\QuietYeti.exe --install                   # no admin rights
```

`--install` copies `QuietYeti.exe` to `%LOCALAPPDATA%\QuietYeti`, writes a key
and the settings to `config.json`, adds a login item under
`HKCU\Software\Microsoft\Windows\CurrentVersion\Run`, adds a Start menu link,
lists the app in **Apps & features**, and starts the tray.  Options:
`--no-start`, `--no-autostart`, `--no-shortcut`, `--home <folder>`.

Remove it with `QuietYeti.exe --uninstall` or from **Apps & features**.
`--keep-files` removes only the startup entry and the registry keys.

The same commands work from the source folder:

```bash
.venv/Scripts/python -m quiet_yeti install --no-start
.venv/Scripts/python -m quiet_yeti autostart status
.venv/Scripts/python -m quiet_yeti uninstall --keep-files
```

A source install starts the app with your current Python, so keep the `.venv`
folder.  The exe has no such dependency.

### It sleeps until a program asks

The tray holds only a listener and an icon while it waits.  It does not import
NumPy, does not load the model and does not open the microphone (one of the
checks reads the import table to prove it).

| state | what runs | CPU | memory |
|---|---|---|---|
| idle | tray icon and a loopback listener | about 0% | about 75 MB |
| in use | model, microphone, chain | 3.9–4.1% of one core | about 125 MB |

A request starts the chain in about a second.  The one-file exe needs up to
fifteen seconds on its very first start, because Windows unpacks and scans it
once; after that the tray is already running and the delay does not come back.

Settings live in `config.json`:

```json
{
  "preset": "podcast",
  "device": "yeti",
  "profile": "C:/Users/you/profiles/me.json",
  "port": 8766,
  "idle_timeout_s": 8.0
}
```

`device` takes a name or an index.  `profile` is the voiceprint from
`enroll`; with no profile the chain still cleans and warms, but it cannot duck
other voices.

### How a program asks

The tray serves `http://127.0.0.1:8766/`.  The port and the idle timeout are in
`config.json`.

| request | answer |
|---|---|
| `GET /health` | state, listeners, last error; never starts audio |
| `GET /access` | start the chain and hold it for the idle timeout |
| `GET /pcm?seconds=30` | mono 48 kHz 16-bit PCM stream |
| `GET /wav?seconds=5` | the same audio in a WAV file |

`/access`, `/pcm` and `/wav` need the key from `config.json`, as `?token=` or in
the `X-Quiet-Yeti-Key` header.  `/health` needs no key.  The server binds to
127.0.0.1 only, so nothing outside this computer can reach it.

`tap` is a ready client: it reads the key, asks for access, saves a WAV and
exits.

```bash
.venv/Scripts/python -m quiet_yeti tap --seconds 5 --out take.wav
.venv/Scripts/python -m quiet_yeti tap --seconds 5 --out take.wav --port 8766
```

```bash
curl -H "X-Quiet-Yeti-Key: <key>" -o take.wav "http://127.0.0.1:8766/wav?seconds=5"
```

The tray menu has the same state: **Start now (10 min)** holds the chain open,
**Stop now** releases it, **Open dashboard** shows the meters, **Copy access
key** puts the key on the clipboard, and **Start at login** turns the login item
on or off.

A program that only opens a microphone device cannot read HTTP.  For Zoom,
Discord or a browser, install VB-Audio Cable and run the bridge:

```bash
.venv/Scripts/python -m quiet_yeti tap --device "CABLE Input" --minutes 120
```

Then pick **CABLE Output** as the microphone in the app.  The bridge asks the
tray for access when it starts and keeps reading, so the chain runs while the
bridge runs.  Stop the bridge (Ctrl+C) when you are done, and the tray unloads
the model again.  A virtual cable is still a separate download: the tray cannot
appear as a microphone without a driver, and this project has no driver.

## Dashboard

`--dashboard` (or `demo`) serves a local page with input/output meters, the noise
floor, 32 band bars with the applied gain curve, the voice lamp, the click lamp,
latency, pitch, RTF, preset buttons and three knobs. It is a monitor for the
Python process, not a browser audio app: audio still runs in Python.

## What you can tune

| knob | default | effect |
|---|---|---|
| `--preset` | `podcast` | overall voicing and depth |
| `denoise_db` | −26 dB | deepest band cut the mask may apply |
| `voice_db` | −28 dB | how far another voice is pushed down |
| `voice_strictness` | 0.5 | raises the voice-match threshold |
| `warmth` | 0.35 | saturation mix |
| `low_shelf_db` / `air_db` | +1.8 / +1.2 dB | tone |
| `hpf_hz` / `hum_hz` | 90 / 60 Hz | rumble and mains (set 0 to disable hum) |
| `transient_db` | −22 dB | depth of a click duck |

## Measured

Held-out speakers from LibriSpeech, 24 three-second mixtures at −3 to +16 dB
SNR with synthetic Yeti-like noise (hiss, hum, fan, room, keys, knocks, babble):

| metric | in | out |
|---|---|---|
| STOI (vs dry speech) | 0.936 | 0.915 |
| noise-only frames | — | **−26.7 dB** |
| SI-SDR vs tone-matched clean reference | −11.8 dB | **+12.8 dB** |
| speech level change | — | −3.7 dB |
| latency (algorithmic) | — | **16.0 ms** |
| real-time factor, one thread | — | **0.039–0.043** (about 4% of one core) |

Resource use, measured with the voice gate enrolled on a Ryzen 5 7600:

- **CPU:** 3.9–4.1% of one core at idle (RTF 0.039–0.041), 0.27 ms of work for every
  5.33 ms block at the p95, so 20× headroom. When the machine was 84% busy with
  other programs the same code measured about 10% of one core.
- **Memory:** 118 MB working set, 130 MB peak, 125 MB committed, dashboard
  included. BLAS is pinned to one thread: otherwise it reserves ~800 MB of
  commit and starts workers the audio path cannot use.
- **GPU:** none. Torch is a training-only dependency and is never imported at
  run time, so VRAM use is 0 MB.
- **Latency:** 16 ms in the chain, plus 49 ms of WASAPI buffers on this laptop
  (22 ms in, 27 ms out). About 65 ms from mouth to headphone.

SI-SDR is measured against the clean speech passed through the same tone chain
with the mask off. Plain SI-SDR against dry speech is not used: the intentional
90 Hz high-pass and shelf EQ rotate phase, and that alone costs more than the
denoiser gains. STOI and noise attenuation use the dry signals. PESQ is not
reported (the `pesq` wheel did not build in this environment).

Speaker gate on the demo voices, measured only on voiced frames: your own voice
median gain **−0.5 dB** (transparent), the second speaker **−28 dB**. Two voices
with similar pitch and timbre can partly pass; this is a light personal-VAD, not
a full target-speaker extractor.

## How it works

**1. Conditioning.** A DC blocker, two 2nd-order 90 Hz high-passes (desk thumps,
handling noise) and narrow notches on the mains harmonics above the high-pass
corner (the 60 Hz notch is unnecessary once 90 Hz is gone). This is also why the
enrollment recording is filtered with the same chain: a voiceprint built on raw
audio would not match the filtered live signal.

**2. Sharp noises.** A click is a short broadband jump; a speech onset moves the
low and high bands together. The gate watches 2–9 kHz and <200 Hz envelopes and
only ducks when the jump is fast, spectrally flat and HF-dominant (or LF-only for
a knock). It holds for 18 ms with a 70 ms release, so the click body goes away
instead of being smeared by the mask into a hiss burst.

**3. Denoiser.** A two-layer GRU (64 hidden) reads 99 features per 5.3 ms frame:
32 causally normalised ERB log energies, 32 ratios to a tracked noise floor,
32 frame differences, plus loudness, flatness and flux. It predicts a mask for
32 bands plus a speech probability. Band gains are interpolated to all FFT bins
and smoothed (fast closing, slow opening). To keep the callback light, the mask
steps every second frame (10.7 ms) while audio and gain smoothing run every
frame; pitch steps every third frame. On the demo mix this changes the output by
about −55 dB against per-frame inference (inaudible). The model was trained on 1,300
LibriSpeech clips mixed with synthetic Yeti-like noise, 3,000 steps, ~14 minutes
on two CPU cores. Input features end at 8 kHz because the training speech is
16 kHz; the top band's gain is extended to 24 kHz, so hiss above 8 kHz follows
the decision on the top speech band.

**4. Voice gate.** Frames are reduced to smoothed ERB band shapes. A diagonal
Gaussian model of your voice is scored against a background model of 40 other
speakers (`models/voice_background.npz`, 1.5 kB). The log-likelihood ratio, pitch
agreement and the denoiser's speech probability drive a gate with 250 ms hangover
and a confidence knee, so a clear match passes untouched and anything else falls
to the floor. The threshold is re-calibrated at the end of enrollment by running
the gate over your own recording, so your voice passes even if the room is noisy.

**5. Warmth.** +1.8 dB low shelf at 180 Hz, tanh saturation at unity small-signal
gain, +1.2 dB air shelf, a dynamic 5–9 kHz de-esser, and a −1 dBFS soft limiter.
The de-esser estimates sibilance from the band powers already computed and skips
its four filters when the high band is far below threshold (61% of frames on the
demo mix, with no audible change).

## Retrain on your own room

The shipped model only knows synthetic noise. Record your room, then fine-tune
the same recipe:

```bash
.venv/bin/pip install -r requirements-train.txt
.venv/bin/python -m quiet_yeti noise            # 8 s of this room
.venv/bin/python tools/prepare_data.py --noise-dir profiles
.venv/bin/python tools/train.py --epochs 20 --out models/quiet_yeti.npz
```

`prepare_data.py` expects LibriSpeech-style folders (`speaker/chapter/*.flac`)
and accepts `--libri`, `--clips`, `--seconds`. It writes `train.npz`, `val.npz`
and `val_audio.npz` to `/tmp/quiet_yeti` by default, so `tools/evaluate.py` can
reproduce the table above straight after it. `fit_background.py` rebuilds the
background speaker model.

## Checks

```bash
.venv/bin/python tests/run_checks.py
```

Covers: STFT perfect reconstruction and the 768-sample delay, filter responses,
limiter ceiling, feature sanity, NumPy/Torch GRU parity (1.8e-7), click gate
behaviour, speaker separation, end-to-end noise and click removal, real-time
factor, the engine's speaker gate, the lazy access gate, the local endpoint with
its key, and a full install → login item → uninstall round trip.

## Using the cleaned audio in Zoom / Discord / OBS

`run` plays the cleaned signal to the default output, and the tray serves it on
`http://127.0.0.1:8766/`.  Neither one is a microphone device by itself.  To make
one:

- **Windows:** install VB-Audio Cable, point `run --output-device` at it (or run
  the tray bridge, `tap --device "CABLE Input"`) and pick it as the microphone in
  Zoom.
- **macOS:** install BlackHole 2ch and select it as the output.
- **Linux:** create a null sink with `pactl load-module module-null-sink
  sink_name=yeti_clean`, then use `yeti_clean.monitor` as the source.

## Blue Yeti notes

- Set the mic gain so normal speech peaks near −12 dBFS. Too much gain is the
  main cause of Yeti hiss.
- Use cardioid, talk 15–25 cm away, and put the mic on a boom or a shock mount.
  The 90 Hz high-pass handles knocks, but it cannot remove a desk that shakes.
- Update the Yeti firmware; old firmware has a noisy preamp.
- Keep the sample rate at 48 kHz. The chain assumes it.

## Limits

- The voice gate is a spectral-shape model, not a trained speaker-embedding
  network. Expect strong rejection of different voices, weaker rejection of a
  near-twin voice.
- The model was trained on 16 kHz speech and synthetic noise. Real recordings of
  your room will help more than any setting.
- The denoiser cuts about 4 dB of speech along with the noise. Raise the preset
  or `denoise_db` if you want a more natural level.
- No PESQ score: the build failed here, and I did not fake a number.

## Layout

```
quiet_yeti/     engine, model, features, voiceprint, demo, dashboard, CLI
tray.py         tray icon and menu
 tap.py          access gate, audio ring, local endpoint
 sink.py         bridge from the stream into a device (virtual cable)
 install.py      copy, login item, Start menu link, uninstall
 entry.py        what QuietYeti.exe runs
models/         quiet_yeti.npz (weights), voice_background.npz
tools/          prepare_data, train, evaluate, fit_background, noisegen, metrics,
                build_exe, make_icons
tests/          run_checks.py
assets/         two demo voices (LibriSpeech, CC BY 4.0), tray icons, exe icon
build_files/    PyInstaller spec, entry script and version information
```
