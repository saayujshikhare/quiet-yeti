"""Draw the tray icons and the exe icon.  Run: python tools/make_icons.py"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

BG = (12, 19, 24, 255)
EDGE = (46, 66, 78, 255)
DIM = (74, 138, 118, 255)
LIVE = (89, 211, 164, 255)


def draw(size: int = 1024, live: bool = False) -> Image.Image:
    """Five waveform bars in a rounded square; readable down to 16 px."""
    scale = size / 64.0
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    radius = int(14 * scale)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=BG,
                        outline=LIVE if live else EDGE,
                        width=max(1, int((2.4 if live else 1.6) * scale)))

    heights = [20, 32, 44, 32, 20] if live else [16, 25, 34, 25, 16]
    width = 5.5 * scale
    gap = 3.4 * scale
    total = len(heights) * width + (len(heights) - 1) * gap
    x = (size - total) / 2.0
    cy = size * 0.5
    color = LIVE if live else DIM

    if live:
        glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        for h in heights:
            gd.rounded_rectangle([x, cy - h * scale / 2, x + width, cy + h * scale / 2],
                                 radius=width / 2, fill=LIVE)
            x += width + gap
        glow = glow.filter(ImageFilter.GaussianBlur(6 * scale))
        img.alpha_composite(glow)
        x = (size - total) / 2.0

    for h in heights:
        top = cy - h * scale / 2
        bottom = cy + h * scale / 2
        d.rounded_rectangle([x, top, x + width, bottom], radius=width / 2, fill=color)
        x += width + gap

    return img


def main():
    ASSETS.mkdir(exist_ok=True)
    idle = draw(1024, live=False).resize((256, 256), Image.LANCZOS)
    live = draw(1024, live=True).resize((256, 256), Image.LANCZOS)
    idle.resize((64, 64), Image.LANCZOS).save(ASSETS / "tray_idle.png")
    live.resize((64, 64), Image.LANCZOS).save(ASSETS / "tray_active.png")
    idle.save(ASSETS / "quiet_yeti.ico",
              sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                     (128, 128), (256, 256)])
    for name in ("tray_idle.png", "tray_active.png", "quiet_yeti.ico"):
        print(f"wrote assets/{name}  {(ASSETS / name).stat().st_size} bytes")


if __name__ == "__main__":
    main()
