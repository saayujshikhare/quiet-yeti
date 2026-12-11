"""Play the tray's cleaned stream into an output device.

This is the bridge for programs that can only read a microphone device: point it
at a virtual cable's input, and pick the cable's output as the mic in Zoom,
Discord or OBS.  The tray starts the chain while the bridge reads; closing the
bridge lets the chain stop again.
"""

import time

from .config import SAMPLE_RATE

BLOCK = 960          # 20 ms, the same size the tray writes


def pcm_request(base: str, token: str, seconds: float):
    """A GET request that streams raw 16-bit PCM from the tray."""
    import urllib.request

    request = urllib.request.Request(f"{base}/pcm?seconds={max(1.0, seconds):.0f}")
    if token:
        request.add_header("X-Quiet-Yeti-Key", token)
    return urllib.request.urlopen(request, timeout=15)


def iter_blocks(base: str, token: str, seconds: float = 3600.0):
    """Yield float32 blocks of cleaned audio, in real time."""
    import numpy as np

    answer = pcm_request(base, token, seconds)
    need = BLOCK * 2
    buf = b""
    sent = 0
    limit = int(seconds * SAMPLE_RATE) + BLOCK
    try:
        while sent < limit:
            while len(buf) < need:
                piece = answer.read(need - len(buf))
                if not piece:
                    break
                buf += piece
            if len(buf) < need:
                break
            block = np.frombuffer(buf[:need], dtype="<i2").astype(np.float32) / 32768.0
            buf = buf[need:]
            sent += BLOCK
            yield block
    finally:
        answer.close()


def play(base: str, token: str, device: str | int, minutes: float = 0.0) -> dict:
    """Stream the tray into a device until Ctrl+C or the time runs out."""
    import numpy as np
    import sounddevice as sd

    from .audio_io import find_output

    index = device
    if isinstance(device, str):
        index = find_output(device)
        if index is None:
            raise RuntimeError(
                f"no output device matched {device!r}. Run 'devices' and check "
                "the name; VB-Cable shows up as 'CABLE Input'.")
    try:
        name = str(sd.query_devices(index)["name"])
    except Exception:
        name = str(index)
    stream = sd.OutputStream(device=index, samplerate=SAMPLE_RATE, channels=1,
                             dtype="float32", blocksize=BLOCK)
    limit = float(minutes) * 60.0 if minutes else 0.0
    started = time.time()
    blocks = 0
    try:
        with stream:
            for block in iter_blocks(base, token, seconds=limit or 3600.0):
                stream.write(np.ascontiguousarray(block, dtype=np.float32))
                blocks += 1
                if limit and time.time() - started >= limit:
                    break
    finally:
        try:
            stream.close()
        except Exception:
            pass
    return {"device": name, "blocks": blocks,
            "seconds": round(time.time() - started, 1),
            "frames": blocks * BLOCK}
