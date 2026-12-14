"""Local files shared by sensor scans and calibration reports."""
import json
from PIL import Image, ImageDraw, ImageFont


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def report_font(size):
    try:
        return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size,index=2)
    except OSError:
        return ImageFont.load_default()


def sheet(rows, path, width):
    height = width*3//4
    image = Image.new('RGB', (len(rows[0])*width, len(rows)*(height+44)), '#20292d')
    draw = ImageDraw.Draw(image)
    font = report_font(22)
    for j, row in enumerate(rows):
        for i, (label, file) in enumerate(row):
            x, y = i*width, j*(height+44)
            draw.text((x+12, y+5), label, font=font, fill='white')
            with Image.open(file) as frame:
                image.paste(frame.convert('RGB').resize((width,height), Image.Resampling.LANCZOS), (x,y+44))
    image.save(path)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
