#!/usr/bin/env python3
"""
cover_generator.py
Typography-aware Novel Cover, Series Poster, and Chapter Thumbnail Generator.
Prioritizes each novel's custom .otf/.ttf font from GDrive Metadata/ or ./fonts/,
maintains exact NovelsStream dimensions:
- Chapter / Release Thumbnails: 1280x720 (16:9)
- Series Portrait Covers:       800x1200 (2:3)
- Series Hero Posters:          1920x1080 (16:9)
Supports WebP (alpha-ready, high compression), JPEG, and PNG outputs.
"""

import os
import re
from pathlib import Path

from novel_info_manager import ensure_novel_assets, ensure_novel_font, get_novel_info, normalize_novel_name


def extract_episode_subtitle(chapter_title: str) -> str:
    """Extracts the descriptive subtitle from a chapter heading (e.g. 'Chapter 1: Foo' -> 'Foo')."""
    if not chapter_title:
        return ""
    stripped = re.sub(
        r"^(?:Vol(?:ume)?s?\.?\s*\d+\s*[-_:|–—]*\s*)?(?:Chapters?|Ch\.?|Episodes?|Ep\.?|Parts?|Pt\.?)\s*(?:[-–—:]\s*)?\d+(?:\s*[-–]\s*\d+)?(?:\.\d+)?(?:\s*[-_:|–—]+\s*)?",
        "",
        str(chapter_title).strip(),
        flags=re.IGNORECASE,
    ).strip()
    if not stripped or stripped.lower() in {"audiobook", "unknown title"}:
        return ""
    return stripped


def wrap_text_lines(text: str, measure_width_fn, max_width: int, max_lines: int = 3) -> tuple:
    """
    Word-wraps text to fit within `max_width` pixels using `measure_width_fn(line) -> float`.
    Returns `(lines, fits_all)` where `fits_all` is True iff all words fit within `max_lines`.
    """
    words = str(text or "").split()
    if not words:
        return ([""], True)

    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if measure_width_fn(candidate) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    fits_all = len(lines) <= max_lines and all(measure_width_fn(ln) <= max_width for ln in lines)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and measure_width_fn(f"{last}...") > max_width:
            if " " in last:
                last = last.rsplit(" ", 1)[0]
            else:
                last = last[:-1]
        lines[-1] = f"{last}..." if last else "..."
    return (lines, fits_all)


def get_series_palette(series_title: str) -> dict:
    norm = normalize_novel_name(series_title or "")
    if "mysteries" in norm or "lotm" in norm:
        return {
            "accent": (218, 178, 96),
            "accent_dim": (162, 124, 64),
            "highlight": (214, 78, 86),
            "title_fill": (246, 241, 232),
            "sub_fill": (196, 198, 212),
            "bg_dark": (10, 11, 20),
        }
    if "shadowslave" in norm:
        return {
            "accent": (222, 186, 88),
            "accent_dim": (176, 144, 66),
            "highlight": (126, 200, 255),
            "title_fill": (244, 246, 252),
            "sub_fill": (182, 194, 214),
            "bg_dark": (7, 9, 15),
        }
    if "reverend" in norm:
        return {
            "accent": (228, 190, 86),
            "accent_dim": (174, 140, 62),
            "highlight": (108, 214, 182),
            "title_fill": (248, 244, 236),
            "sub_fill": (188, 194, 204),
            "bg_dark": (11, 10, 16),
        }
    return {
        "accent": (222, 186, 88),
        "accent_dim": (176, 144, 66),
        "highlight": (110, 180, 255),
        "title_fill": (245, 247, 252),
        "sub_fill": (182, 192, 208),
        "bg_dark": (10, 12, 22),
    }


def resolve_novel_font_path(series_title: str = None, fonts_dir: str = "./fonts", novel_dir: str = "./novel") -> str | None:
    """
    Resolves the authentic series-specific .otf/.ttf font if present locally or on GDrive Metadata/.
    Falls back cleanly to project Cinzel / Marcellus fonts only when no series font exists.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if series_title:
        norm = normalize_novel_name(series_title)
        search_dirs = [
            os.path.abspath(fonts_dir),
            os.path.abspath(novel_dir),
            os.path.join(script_dir, "fonts"),
            os.path.join(script_dir, "novel"),
            os.getcwd(),
        ]
        seen = set()
        for d in search_dirs:
            if d in seen or not os.path.isdir(d):
                continue
            seen.add(d)
            for fname in sorted(os.listdir(d)):
                if not fname.lower().endswith((".otf", ".ttf")):
                    continue
                stem_norm = normalize_novel_name(os.path.splitext(fname)[0])
                if stem_norm and (stem_norm == norm or norm in stem_norm or stem_norm in norm):
                    full = os.path.join(d, fname)
                    if os.path.getsize(full) > 1024:
                        return full
        try:
            fetched = ensure_novel_font(series_title, target_dir=os.path.join(script_dir, "fonts"))
            if fetched and os.path.exists(fetched):
                return fetched
        except Exception:
            pass

        # Fallback: check NovelsStream public accessible custom fonts registry (everyone scope only)
        try:
            import urllib.request
            import json as _json
            api_base = os.getenv("NOVELS_STREAM_URL", "https://novelstream.site").rstrip("/")
            req = urllib.request.Request(f"{api_base}/api/public/fonts", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                fonts_list = _json.loads(r.read().decode("utf-8")).get("fonts", [])
            for f_obj in fonts_list:
                if not f_obj.get("accessible") or not f_obj.get("fileUrl"):
                    continue
                fname_norm = normalize_novel_name(f_obj.get("name", ""))
                if fname_norm and (fname_norm == norm or norm in fname_norm or fname_norm in norm):
                    ext = "." + str(f_obj.get("format") or "ttf").lstrip(".")
                    cache_dir_f = os.path.join(script_dir, "fonts")
                    os.makedirs(cache_dir_f, exist_ok=True)
                    dest_f = os.path.join(cache_dir_f, f"{f_obj.get('name', series_title)}{ext}")
                    dl_url = f_obj["fileUrl"] if f_obj["fileUrl"].startswith("http") else f"{api_base}{f_obj['fileUrl']}"
                    req2 = urllib.request.Request(dl_url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req2, timeout=12) as r2:
                        f_data = r2.read()
                    if len(f_data) > 1024:
                        with open(dest_f, "wb") as out_f:
                            out_f.write(f_data)
                        return dest_f
        except Exception:
            pass
    return None


def _pick_font_path(candidates: list[str]) -> str | None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for path_or_name in candidates:
        if not path_or_name:
            continue
        if os.path.isabs(path_or_name) and os.path.exists(path_or_name):
            return path_or_name
        for p in [
            os.path.join(script_dir, "fonts", path_or_name),
            os.path.join(".", "fonts", path_or_name),
            os.path.join(script_dir, path_or_name),
            os.path.join(".", path_or_name),
            f"/usr/share/fonts/truetype/dejavu/{path_or_name}",
        ]:
            if os.path.exists(p):
                return p
    return None


def _save_pil_image(img, out_path: str, quality: int = 88) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    ext = Path(out_path).suffix.lower()
    if ext == ".webp":
        img.save(out_path, "WEBP", quality=quality, method=6)
    elif ext == ".png":
        img.save(out_path, "PNG", optimize=True)
    else:
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGB")
        img.save(out_path, "JPEG", quality=max(quality, 92), optimize=True)
    return out_path


def _load_ttf(ImageFont, path: str | None, size: int):
    if path and os.path.exists(path):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    fb = _pick_font_path(["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"])
    if fb:
        try:
            return ImageFont.truetype(fb, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _font_has_glyph(font, ch: str) -> bool:
    if not ch or ch.isspace():
        return True
    try:
        mask = font.getmask(ch)
        if not (mask is not None and mask.size[0] > 0 and mask.size[1] > 0):
            return False
        if ch != "\uffff":
            try:
                nd = font.getmask("\uffff")
                if nd is not None and mask.size == nd.size and bytes(mask) == bytes(nd):
                    return False
            except Exception:
                pass
        return True
    except Exception:
        return False


def _split_font_runs(txt: str, primary_fnt, fallback_fnt) -> list[tuple[str, object]]:
    """
    Splits `txt` into contiguous font runs so FreeType/Libraqm OpenType kerning
    and sidebearings stay intact across words instead of drawing per-character.
    """
    s = str(txt or "")
    if not s:
        return []
    runs = []
    cur_text = []
    cur_font = None
    for ch in s:
        chosen = primary_fnt
        if not ch.isspace() and fallback_fnt and not _font_has_glyph(primary_fnt, ch):
            if _font_has_glyph(fallback_fnt, ch):
                chosen = fallback_fnt
        # Keep whitespace on current run to preserve natural word kerning
        if ch.isspace() and cur_font is not None:
            chosen = cur_font
        if cur_font is None or chosen is cur_font:
            cur_font = chosen
            cur_text.append(ch)
        else:
            runs.append(("".join(cur_text), cur_font))
            cur_font = chosen
            cur_text = [ch]
    if cur_text and cur_font is not None:
        runs.append(("".join(cur_text), cur_font))
    return runs


def _text_advance_width(draw, txt: str, fnt, fallback_fnt=None) -> float:
    """Measures true horizontal advance width (preserving kerning) across font runs."""
    if not txt:
        return 0.0
    total = 0.0
    for run_str, used in _split_font_runs(txt, fnt, fallback_fnt):
        try:
            total += float(used.getlength(run_str))
        except Exception:
            bb = draw.textbbox((0, 0), run_str, font=used)
            total += float(max(0, bb[2] - bb[0]))
    return total


def _draw_centered_glyphs(draw, center_x: int, cy: int, txt: str, fnt, fallback_fnt, fill, shadow_offset: int = 2, shadow_fill=(0, 0, 0)):
    runs = _split_font_runs(txt, fnt, fallback_fnt)
    if not runs:
        return
    widths = []
    for run_str, used in runs:
        try:
            w = float(used.getlength(run_str))
        except Exception:
            bb = draw.textbbox((0, 0), run_str, font=used)
            w = float(max(0, bb[2] - bb[0]))
        widths.append(w)

    start_x = center_x - (sum(widths) / 2.0)
    if shadow_offset:
        sx = start_x + shadow_offset
        for (run_str, used), rw in zip(runs, widths):
            draw.text((int(round(sx)), cy + shadow_offset), run_str, font=used, fill=shadow_fill)
            sx += rw
    cx = start_x
    for (run_str, used), rw in zip(runs, widths):
        draw.text((int(round(cx)), cy), run_str, font=used, fill=fill)
        cx += rw


def _resolve_base_artwork(series_title: str, input_dir: str | None = None, cache_dir: str | None = None):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    novel_dir = os.path.join(script_dir, "novel")
    assets_covers_dir = os.path.join(script_dir, "assets", "covers")

    # Local/GDrive-cached candidates (novel_dir first; assets/covers only if GDrive/novel has none)
    cover_cands = []
    bg_cands = []
    if series_title:
        clean_title = re.sub(r"[^\w\s-]", "", series_title).strip()
        for prefix in dict.fromkeys([series_title, clean_title]):
            if not prefix:
                continue
            for ext in ("png", "webp", "jpg", "jpeg"):
                if input_dir:
                    cover_cands.append(os.path.join(input_dir, f"{prefix}_cover.{ext}"))
                    bg_cands.append(os.path.join(input_dir, f"{prefix}_thumb_bg.{ext}"))
                if cache_dir:
                    bg_cands.append(os.path.join(cache_dir, f"{prefix}_thumb_bg.{ext}"))
                for base_dir in (novel_dir, os.path.join(".", "novel")):
                    cover_cands.extend([
                        os.path.join(base_dir, f"{prefix}_cover.{ext}"),
                        os.path.join(base_dir, f"{prefix}_cover_base.{ext}"),
                    ])
                    bg_cands.append(os.path.join(base_dir, f"{prefix}_thumb_bg.{ext}"))

    if input_dir and os.path.isdir(input_dir):
        for n in ("cover.png", "cover.webp", "cover.jpg", "poster.webp", "poster.jpg", "poster.png"):
            cover_cands.append(os.path.join(input_dir, n))
        for n in ("thumb_bg.png", "thumb_bg.webp", "thumb_bg.jpg"):
            bg_cands.append(os.path.join(input_dir, n))

    if series_title and "reverend" in series_title.lower():
        for ext in ("png", "jpg", "webp"):
            bg_cands.append(os.path.join(novel_dir, f"thumb_bg.{ext}"))

    cover_path = next((p for p in cover_cands if p and os.path.exists(p) and os.path.getsize(p) > 500), None)
    thumb_bg_path = next((p for p in bg_cands if p and os.path.exists(p) and os.path.getsize(p) > 500), None)

    if (not cover_path or not thumb_bg_path) and series_title:
        try:
            assets = ensure_novel_assets(series_title, target_dir=novel_dir)
            if not cover_path and assets.get("cover"):
                cover_path = assets["cover"]
            if not thumb_bg_path and assets.get("thumb_bg"):
                thumb_bg_path = assets["thumb_bg"]
        except Exception:
            pass

    if (not cover_path or not thumb_bg_path) and series_title:
        clean_title = re.sub(r"[^\w\s-]", "", series_title).strip()
        for prefix in dict.fromkeys([series_title, clean_title]):
            for ext in ("webp", "jpg", "jpeg", "png"):
                for base_dir in (assets_covers_dir, os.path.join(".", "assets", "covers")):
                    if not cover_path:
                        for c_p in (os.path.join(base_dir, f"{prefix}_cover.{ext}"), os.path.join(base_dir, f"{prefix}_cover_base.{ext}")):
                            if os.path.exists(c_p) and os.path.getsize(c_p) > 500:
                                cover_path = c_p
                                break
                    if not thumb_bg_path:
                        b_p = os.path.join(base_dir, f"{prefix}_thumb_bg.{ext}")
                        if os.path.exists(b_p) and os.path.getsize(b_p) > 500:
                            thumb_bg_path = b_p

    return cover_path, thumb_bg_path


def _resolve_typography_paths(series_title: str) -> tuple[str | None, str | None, str | None, str | None]:
    novel_font = resolve_novel_font_path(series_title)
    display = novel_font or _pick_font_path(["Cinzel.ttf", "Marcellus-Regular.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSans-Bold.ttf"])
    # Use the novel's exclusive font across headers, series titles, and subtitles too,
    # falling back per-glyph to DejaVu only for unsupported symbols (e.g. bullets).
    serif = novel_font or _pick_font_path(["Cinzel.ttf", "Marcellus-Regular.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSans-Bold.ttf"])
    sub = novel_font or _pick_font_path(["Marcellus-Regular.ttf", "Cinzel.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"]) or serif
    fallback = _pick_font_path(["DejaVuSans-Bold.ttf", "DejaVuSans.ttf"])
    return display, serif, sub, fallback


def generate_chapter_thumbnail(
    series_title: str,
    chapter_title: str,
    chapter_number,
    author: str,
    output_path: str,
    cache_dir: str = None,
    input_dir: str = None,
    part_num: int = None,
    total_parts: int = None,
    width: int = 1280,
    height: int = 720,
) -> bool:
    """
    Generates a 1280x720 (16:9) release thumbnail rendered with the novel's reference
    .otf/.ttf font over its widescreen thumb_bg or cover artwork.
    """
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont

        palette = get_series_palette(series_title)
        cover_path, thumb_bg_path = _resolve_base_artwork(series_title, input_dir=input_dir, cache_dir=cache_dir)
        font_display_path, font_serif_path, font_sub_path, font_fallback_path = _resolve_typography_paths(series_title)

        is_tensura = bool(series_title and ("tensura" in series_title.lower() or "slime" in series_title.lower()))
        vol_num = None
        if is_tensura:
            m_v = re.search(r"Vol(?:ume)?\.?\s*(\d+)", f"{chapter_title} {chapter_number} {input_dir or ''}", re.I)
            if m_v:
                vol_num = m_v.group(1)

        if thumb_bg_path and os.path.exists(thumb_bg_path):
            custom_bg = Image.open(thumb_bg_path).convert("RGB")
            img_base = custom_bg.resize((width, height), Image.Resampling.LANCZOS)
            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            o_draw = ImageDraw.Draw(overlay)
            # Frosted right-panel gradient leaving left hero artwork intact
            grad_start = int(width * 0.46)
            grad_span = max(1, int(width * 0.145))
            bg_rgb = palette["bg_dark"]
            for x in range(grad_start, width):
                factor = min(1.0, (x - grad_start) / float(grad_span))
                alpha = int(218 * (factor ** 1.35))
                o_draw.line([(x, 0), (x, height)], fill=(bg_rgb[0], bg_rgb[1], bg_rgb[2], alpha))
            badge_mask = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            bm_draw = ImageDraw.Draw(badge_mask)
            bm_draw.ellipse(
                [(int(width * 0.56), int(height * 0.08)), (int(width * 0.98), int(height * 0.92))],
                fill=(bg_rgb[0], bg_rgb[1], bg_rgb[2], 145),
            )
            badge_mask = badge_mask.filter(ImageFilter.GaussianBlur(45))
            overlay = Image.alpha_composite(overlay, badge_mask)
            img = Image.alpha_composite(img_base.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(img)
            badge_start_x = int(width * 0.578)
            badge_end_x = width - 45
            badge_center_x = (badge_start_x + badge_end_x) // 2
        elif cover_path and os.path.exists(cover_path):
            poster = Image.open(cover_path).convert("RGB")
            pw, ph = poster.size
            bg = poster.resize((width, height), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=25))
            dark_overlay = Image.new("RGBA", (width, height), (12, 13, 19, 198))
            bg.paste(dark_overlay, (0, 0), dark_overlay)
            img = bg
            draw = ImageDraw.Draw(img)

            new_h = height - 64
            new_w = int(pw * (new_h / max(1, ph)))
            fg_poster = poster.resize((new_w, new_h), Image.Resampling.LANCZOS)
            fg_x, fg_y = 42, 32
            shadow = Image.new("RGBA", (new_w + 28, new_h + 28), (0, 0, 0, 190)).filter(ImageFilter.GaussianBlur(12))
            img.paste(shadow, (fg_x - 10, fg_y - 4), shadow)
            img.paste(fg_poster, (fg_x, fg_y))
            draw.rectangle([(fg_x, fg_y), (fg_x + new_w, fg_y + new_h)], outline=palette["accent"], width=3)
            badge_start_x = fg_x + new_w + 48
            badge_end_x = width - 45
            badge_center_x = (badge_start_x + badge_end_x) // 2
        else:
            img = Image.new("RGB", (width, height), palette["bg_dark"])
            draw = ImageDraw.Draw(img)
            for y in range(height):
                r = int(28 - (22 * y / height))
                g = int(20 - (14 * y / height))
                b = int(46 - (30 * y / height))
                draw.line([(0, y), (width, y)], fill=(r, g, b))
            draw.rectangle([(24, 24), (width - 24, height - 24)], outline=palette["accent"], width=3)
            draw.rectangle([(34, 34), (width - 34, height - 34)], outline=palette["accent_dim"], width=1)
            badge_start_x = 90
            badge_end_x = width - 90
            badge_center_x = width // 2

        panel_w = badge_end_x - badge_start_x
        gold_main = palette["accent"]
        gold_dim = palette["accent_dim"]

        if is_tensura and vol_num:
            badge_header = "VOLUME"
            badge_main_number = str(vol_num)
            title_block_text = "THAT TIME I GOT REINCARNATED AS A SLIME"
        else:
            ch_str = str(chapter_number)
            badge_header = "CHAPTERS" if "-" in ch_str else "CHAPTER"
            badge_main_number = ch_str
            title_block_text = (series_title or "Audiobook").strip().upper()

        ep_sub = extract_episode_subtitle(chapter_title)
        if part_num and total_parts:
            badge_tag = f"PART {part_num} OF {total_parts}  •  AUDIOBOOK"
        elif part_num:
            badge_tag = f"PART {part_num}  •  AUDIOBOOK"
        elif ep_sub:
            badge_tag = ep_sub.upper()
        else:
            badge_tag = "UNABRIDGED AUDIOBOOK"

        def _measure_w(txt, fnt):
            return _text_advance_width(draw, txt, fnt)

        # 1. Eyebrow Header with flanking rules
        font_header = _load_ttf(ImageFont, font_serif_path, 34)
        fb_header = _load_ttf(ImageFont, font_fallback_path, 34)
        hdr_w = int(round(_measure_w(badge_header, font_header)))
        hdr_h = draw.textbbox((0, 0), badge_header, font=font_header)[3]
        hdr_y = 90
        hdr_mid_y = hdr_y + (hdr_h // 2) + 4
        wing = min(56, max(18, (panel_w - hdr_w - 36) // 2))
        if wing >= 16:
            hx1 = badge_center_x - (hdr_w // 2) - 16
            hx2 = badge_center_x + (hdr_w // 2) + 16
            draw.line([(hx1 - wing, hdr_mid_y), (hx1, hdr_mid_y)], fill=gold_dim, width=2)
            draw.line([(hx2, hdr_mid_y), (hx2 + wing, hdr_mid_y)], fill=gold_dim, width=2)
        _draw_centered_glyphs(draw, badge_center_x, hdr_y, badge_header, font_header, fb_header, gold_main, shadow_offset=2)

        # 2. Hero Chapter / Range Number in novel's custom display font
        num_str = re.sub(r"\s*-\s*", " - ", str(badge_main_number)) if ("reverend" in (series_title or "").lower() and "-" in str(badge_main_number)) else str(badge_main_number)
        max_num_w = panel_w - 28
        num_font_size = 166 if len(num_str) <= 3 else (136 if len(num_str) <= 6 else 104)
        font_num = _load_ttf(ImageFont, font_display_path, num_font_size)
        while _measure_w(num_str, font_num) > max_num_w and num_font_size > 44:
            num_font_size -= 4
            font_num = _load_ttf(ImageFont, font_display_path, num_font_size)
        num_bb = draw.textbbox((0, 0), num_str, font=font_num)
        num_w = int(round(_measure_w(num_str, font_num)))
        num_h = num_bb[3] - num_bb[1]
        num_y = max(142, 240 - (num_h // 2))
        _draw_centered_glyphs(
            draw,
            badge_center_x,
            num_y,
            num_str,
            font_num,
            _load_ttf(ImageFont, font_fallback_path, num_font_size),
            palette["title_fill"],
            shadow_offset=4,
        )

        # 3. Ornamental Rule + Diamond
        rule_y = max(382, num_y + num_h + 44)
        rule_half = max(110, min(max(num_w // 2 + 48, 160), (panel_w // 2) - 24))
        draw.line([(badge_center_x - rule_half, rule_y), (badge_center_x - 10, rule_y)], fill=gold_main, width=2)
        draw.line([(badge_center_x + 10, rule_y), (badge_center_x + rule_half, rule_y)], fill=gold_main, width=2)
        draw.polygon([
            (badge_center_x, rule_y - 5),
            (badge_center_x + 5, rule_y),
            (badge_center_x, rule_y + 5),
            (badge_center_x - 5, rule_y),
        ], fill=gold_main)

        # 4. Series Title in novel's custom font
        title_lines = [title_block_text]
        chosen_title_size = 38
        title_font = _load_ttf(ImageFont, font_serif_path, chosen_title_size)
        max_title_w = panel_w - 16
        for sz in [40, 36, 32, 29, 26, 23, 20]:
            candidate_font = _load_ttf(ImageFont, font_serif_path, sz)
            wrapped, fits = wrap_text_lines(
                title_block_text,
                lambda t, f=candidate_font: _measure_w(t, f),
                max_title_w,
                max_lines=3,
            )
            title_lines = wrapped
            chosen_title_size = sz
            title_font = candidate_font
            if fits:
                break

        title_fallback = _load_ttf(ImageFont, font_fallback_path, chosen_title_size)
        line_h = int(chosen_title_size * 1.32)
        cur_y = rule_y + 28
        for line in title_lines:
            _draw_centered_glyphs(draw, badge_center_x, cur_y, line, title_font, title_fallback, palette["title_fill"], shadow_offset=2)
            cur_y += line_h

        # 5. Clean Bottom Kicker
        if badge_tag:
            chosen_tag_size = 21
            tag_lines = [badge_tag]
            tag_font = _load_ttf(ImageFont, font_sub_path, chosen_tag_size)
            for sz in [21, 19, 17, 15]:
                tf = _load_ttf(ImageFont, font_sub_path, sz)
                wrapped_t, fits_t = wrap_text_lines(
                    badge_tag,
                    lambda t, f=tf: _measure_w(t, f),
                    max_title_w,
                    max_lines=2,
                )
                tag_lines = wrapped_t
                chosen_tag_size = sz
                tag_font = tf
                if fits_t:
                    break
            tag_fallback = _load_ttf(ImageFont, font_fallback_path, chosen_tag_size)
            tag_y = min(height - 54 - (len(tag_lines) - 1) * int(chosen_tag_size * 1.28), cur_y + 16)
            for tline in tag_lines:
                _draw_centered_glyphs(draw, badge_center_x, tag_y, tline, tag_font, tag_fallback, palette["sub_fill"], shadow_offset=1)
                tag_y += int(chosen_tag_size * 1.28)

        _save_pil_image(img, output_path, quality=88)
        return True
    except Exception as e:
        print(f"[!] Failed to generate chapter thumbnail: {e}")
        return False


def generate_series_cover(
    series_title: str,
    output_path: str,
    author: str = None,
    width: int = 800,
    height: int = 1200,
) -> bool:
    """
    Generates a crisp 2:3 portrait Novel Series Cover (`cover.webp`) matching NovelsStream
    card and detail proportions, using the novel's custom .otf/.ttf typography when rendering
    on clean/unbranded base artwork (e.g. Lord of the Mysteries) or adapting existing official covers cleanly.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps

        info = get_novel_info(series_title)
        resolved_author = author or info.get("author") or ""
        palette = get_series_palette(series_title)
        cover_path, _ = _resolve_base_artwork(series_title)
        font_display_path, _, font_sub_path, font_fallback_path = _resolve_typography_paths(series_title)

        has_clean_base_only = bool(
            (cover_path and "_cover_base." in os.path.basename(cover_path).lower())
            or normalize_novel_name(series_title or "") in {"lordofthemysteries", "awimpsstrategyguidetoconquerthetower"}
        )
        if cover_path and os.path.exists(cover_path):
            raw_src = Image.open(cover_path)
            if raw_src.mode in ("RGBA", "LA") or (raw_src.mode == "P" and "transparency" in raw_src.info):
                rgba = raw_src.convert("RGBA")
                backing = Image.new("RGB", rgba.size, palette["bg_dark"])
                backing.paste(rgba, mask=rgba.split()[3])
                raw_img = backing
            else:
                raw_img = raw_src.convert("RGB")
            img = ImageOps.fit(raw_img, (width, height), method=Image.Resampling.LANCZOS, centering=(0.5, 0.35 if has_clean_base_only else 0.45))
        else:
            img = Image.new("RGB", (width, height), palette["bg_dark"])
            has_clean_base_only = True

        if has_clean_base_only or not cover_path:
            # Render bespoke editorial series cover typography using authentic novel font
            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            o_draw = ImageDraw.Draw(overlay)
            bg_rgb = palette["bg_dark"]
            # Soft bottom gradient for clean typography contrast (leaving portrait focus intact)
            grad_top = int(height * 0.62)
            for y in range(grad_top, height):
                t = (y - grad_top) / float(max(1, height - grad_top))
                a = int(235 * (t ** 1.15))
                o_draw.line([(0, y), (width, y)], fill=(bg_rgb[0], bg_rgb[1], bg_rgb[2], a))
            # Subtle top vignette
            for y in range(0, int(height * 0.12)):
                t = 1.0 - (y / float(max(1, int(height * 0.12))))
                o_draw.line([(0, y), (width, y)], fill=(bg_rgb[0], bg_rgb[1], bg_rgb[2], int(105 * t)))

            img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(img)

            def _measure_w(txt, fnt):
                return _text_advance_width(draw, txt, fnt)

            title_text = (series_title or "Audiobook").strip().upper()
            max_w = width - 96
            chosen_sz = 64
            title_lines = [title_text]
            for sz in [68, 62, 56, 50, 44]:
                cand = _load_ttf(ImageFont, font_display_path, sz)
                wrapped, fits = wrap_text_lines(title_text, lambda t, f=cand: _measure_w(t, f), max_w, max_lines=3)
                title_lines = wrapped
                chosen_sz = sz
                if fits:
                    break
            title_font = _load_ttf(ImageFont, font_display_path, chosen_sz)
            title_fb = _load_ttf(ImageFont, font_fallback_path, chosen_sz)
            line_h = int(chosen_sz * 1.18)
            block_h = len(title_lines) * line_h
            cur_y = height - 86 - block_h

            # Kicker above title
            kicker_font = _load_ttf(ImageFont, _resolve_typography_paths(series_title)[1], 21)
            _draw_centered_glyphs(draw, width // 2, cur_y - 38, "UNABRIDGED AUDIOBOOK", kicker_font, _load_ttf(ImageFont, font_fallback_path, 21), palette["accent"], shadow_offset=2)

            for ln in title_lines:
                _draw_centered_glyphs(draw, width // 2, cur_y, ln, title_font, title_fb, palette["title_fill"], shadow_offset=4)
                cur_y += line_h

            rule_y = cur_y + 12
            draw.line([(width // 2 - 140, rule_y), (width // 2 + 140, rule_y)], fill=palette["accent"], width=2)
            if resolved_author and resolved_author.lower() != "unknown author":
                auth_font = _load_ttf(ImageFont, font_sub_path, 24)
                _draw_centered_glyphs(draw, width // 2, rule_y + 16, f"BY {resolved_author.upper()}", auth_font, _load_ttf(ImageFont, font_fallback_path, 24), palette["sub_fill"], shadow_offset=2)

        _save_pil_image(img, output_path, quality=88)
        return True
    except Exception as e:
        print(f"[!] Failed to generate series cover for {series_title}: {e}")
        return False


def generate_series_poster(
    series_title: str,
    output_path: str,
    author: str = None,
    genre: str = None,
    status: str = None,
    width: int = 1920,
    height: int = 1080,
) -> bool:
    """
    Generates a 1920x1080 (16:9) Series Hero Poster rendered with the novel's custom .otf/.ttf
    typography, suitable for NovelsStream poster backdrop & rich display cards.
    """
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont

        info = get_novel_info(series_title)
        resolved_author = author or info.get("author") or ""
        resolved_genre = genre or info.get("genre") or ""
        resolved_status = status or info.get("status") or ""
        palette = get_series_palette(series_title)
        cover_path, thumb_bg_path = _resolve_base_artwork(series_title)
        font_display_path, font_serif_path, font_sub_path, font_fallback_path = _resolve_typography_paths(series_title)

        if thumb_bg_path and os.path.exists(thumb_bg_path):
            bg_raw = Image.open(thumb_bg_path).convert("RGB")
            img_base = bg_raw.resize((width, height), Image.Resampling.LANCZOS)
            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            o_draw = ImageDraw.Draw(overlay)
            bg_rgb = palette["bg_dark"]
            g_start = int(width * 0.44)
            g_span = max(1, int(width * 0.16))
            for x in range(g_start, width):
                factor = min(1.0, (x - g_start) / float(g_span))
                o_draw.line([(x, 0), (x, height)], fill=(bg_rgb[0], bg_rgb[1], bg_rgb[2], int(222 * (factor ** 1.3))))
            img = Image.alpha_composite(img_base.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(img)
            panel_left = int(width * 0.56)
            panel_right = width - 84
        else:
            img = Image.new("RGB", (width, height), palette["bg_dark"])
            draw = ImageDraw.Draw(img)
            if cover_path and os.path.exists(cover_path):
                poster = Image.open(cover_path).convert("RGB")
                bg = poster.resize((width, height), Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(radius=30))
                dark_ov = Image.new("RGBA", (width, height), (10, 12, 20, 200))
                bg.paste(dark_ov, (0, 0), dark_ov)
                img = bg
                draw = ImageDraw.Draw(img)
                ch = height - 110
                cw = int(poster.size[0] * (ch / max(1, poster.size[1])))
                fg = poster.resize((cw, ch), Image.Resampling.LANCZOS)
                img.paste(fg, (72, 55))
                draw.rectangle([(72, 55), (72 + cw, 55 + ch)], outline=palette["accent"], width=4)
                panel_left = 72 + cw + 72
            else:
                panel_left = 120
            panel_right = width - 84

        panel_center_x = (panel_left + panel_right) // 2
        panel_w = max(320, panel_right - panel_left)

        def _measure_w(txt, fnt):
            return _text_advance_width(draw, txt, fnt)

        kicker_font = _load_ttf(ImageFont, font_serif_path, 38)
        _draw_centered_glyphs(
            draw,
            panel_center_x,
            int(height * 0.22),
            "AUDIOBOOK SERIES",
            kicker_font,
            _load_ttf(ImageFont, font_fallback_path, 38),
            palette["accent"],
            shadow_offset=2,
        )

        title_text = (series_title or "Audiobook").strip().upper()
        chosen_sz = 96
        title_lines = [title_text]
        for sz in [108, 96, 84, 72, 62]:
            cand = _load_ttf(ImageFont, font_display_path, sz)
            wrapped, fits = wrap_text_lines(title_text, lambda t, f=cand: _measure_w(t, f), panel_w - 24, max_lines=3)
            title_lines = wrapped
            chosen_sz = sz
            if fits:
                break
        title_font = _load_ttf(ImageFont, font_display_path, chosen_sz)
        title_fb = _load_ttf(ImageFont, font_fallback_path, chosen_sz)
        line_h = int(chosen_sz * 1.24)
        cur_y = int(height * 0.34)
        for ln in title_lines:
            _draw_centered_glyphs(draw, panel_center_x, cur_y, ln, title_font, title_fb, palette["title_fill"], shadow_offset=5)
            cur_y += line_h

        rule_y = cur_y + 28
        half_r = min(280, (panel_w // 2) - 40)
        draw.line([(panel_center_x - half_r, rule_y), (panel_center_x - 14, rule_y)], fill=palette["accent"], width=3)
        draw.line([(panel_center_x + 14, rule_y), (panel_center_x + half_r, rule_y)], fill=palette["accent"], width=3)
        draw.polygon([
            (panel_center_x, rule_y - 7),
            (panel_center_x + 7, rule_y),
            (panel_center_x, rule_y + 7),
            (panel_center_x - 7, rule_y),
        ], fill=palette["accent"])

        cur_y = rule_y + 42
        if resolved_author and resolved_author.lower() != "unknown author":
            auth_f = _load_ttf(ImageFont, font_serif_path, 40)
            _draw_centered_glyphs(
                draw,
                panel_center_x,
                cur_y,
                f"Written by {resolved_author}",
                auth_f,
                _load_ttf(ImageFont, font_fallback_path, 40),
                palette["title_fill"],
                shadow_offset=2,
            )
            cur_y += 66

        meta_line = "  •  ".join([x for x in (resolved_genre, resolved_status) if x])
        if meta_line:
            sub_f = _load_ttf(ImageFont, font_sub_path, 30)
            m_lines, _ = wrap_text_lines(meta_line, lambda t, f=sub_f: _measure_w(t, f), panel_w - 40, max_lines=2)
            for ml in m_lines:
                _draw_centered_glyphs(draw, panel_center_x, cur_y, ml, sub_f, _load_ttf(ImageFont, font_fallback_path, 30), palette["sub_fill"], shadow_offset=1)
                cur_y += 42

        _save_pil_image(img, output_path, quality=88)
        return True
    except Exception as e:
        print(f"[!] Failed to generate series poster for {series_title}: {e}")
        return False


def generate_series_assets_bundle(
    series_title: str,
    out_dir: str = "./output_covers",
    upload_to_hf_repo: str = None,
    hf_token: str = None,
) -> dict:
    """
    Generates both the 2:3 portrait series cover (`cover.webp`) and 16:9 widescreen hero
    poster (`poster.webp`) using the novel's custom font, optionally uploading to Hugging Face.
    """
    os.makedirs(out_dir, exist_ok=True)
    safe = re.sub(r'[\/\\:\*\?"<>\|]', "_", series_title).strip()
    novel_out = os.path.join(out_dir, safe)
    os.makedirs(novel_out, exist_ok=True)

    cover_path = os.path.join(novel_out, "cover.webp")
    poster_path = os.path.join(novel_out, "poster.webp")

    ok_cov = generate_series_cover(series_title, cover_path)
    ok_pos = generate_series_poster(series_title, poster_path)
    res = {
        "series": series_title,
        "cover_path": cover_path if ok_cov else None,
        "poster_path": poster_path if ok_pos else None,
        "font_path": resolve_novel_font_path(series_title),
    }

    if upload_to_hf_repo and (ok_cov or ok_pos):
        from hf_uploader import upload_series_covers_to_hf
        res["hf"] = upload_series_covers_to_hf(
            series_title=series_title,
            cover_path=cover_path if ok_cov else None,
            poster_path=poster_path if ok_pos else None,
            repo_id=upload_to_hf_repo,
            token=hf_token,
            path_in_repo=series_title,
        )
    return res


def _parse_chapter_thumb_metadata(series_title: str, original_name: str, db_records: list) -> dict:
    """Extracts chapter number/range, subtitle, and part index from an existing cover filename & db records."""
    stem = os.path.splitext(original_name or "")[0]
    stem = re.sub(r"_(?:cover|thumb)$", "", stem, flags=re.I)

    part_num = None
    total_parts = None
    m_part = re.search(r"[_\s-]+Part\s*(\d+)(?:\s*of\s*(\d+))?", stem, flags=re.I)
    if m_part:
        part_num = int(m_part.group(1))
        if m_part.group(2):
            total_parts = int(m_part.group(2))
        elif part_num >= 2:
            total_parts = part_num
        stem_no_part = stem[:m_part.start()].strip()
    else:
        stem_no_part = stem

    ch_num = "1"
    ch_title = stem_no_part
    m_range = re.search(r"\bChapters?\s*0*(\d+(?:\s*-\s*\d+)?)(?:\s*[_:\-–—]+\s*(.*))?$", stem_no_part, flags=re.I)
    if m_range:
        ch_num = re.sub(r"\s*-\s*", "-", m_range.group(1).strip())
        sub = (m_range.group(2) or "").strip()
        # Avoid redundant nested "Chapter N" duplicate inside title
        sub = re.sub(r"^Chapter\s*[:_\- ]*\d+\s*[-_ :]*", "", sub, flags=re.I).strip()
        if sub and "-" not in ch_num:
            ch_title = f"Chapter {ch_num}: {sub}"
        elif "-" in ch_num:
            ch_title = f"Chapters {ch_num}"
        else:
            ch_title = f"Chapter {ch_num}"

    # Fallback: check matching timeline/audio entry if title still missing
    if "-" in ch_num and part_num and not total_parts:
        sibs = [
            r for r in db_records
            if r.get("role") in ("cover", "chapter_audio") and f"Chapters {ch_num}" in str(r.get("original_name", ""))
        ]
        if len(sibs) >= 2:
            total_parts = max(part_num, 2)

    out_webp_name = re.sub(r"\.(?:jpg|jpeg|png|webp)$", ".webp", original_name, flags=re.I)
    if not out_webp_name.lower().endswith(".webp"):
        out_webp_name = f"{stem}_cover.webp"

    return {
        "chapter_number": ch_num,
        "chapter_title": ch_title,
        "part_num": part_num,
        "total_parts": total_parts,
        "target_name": out_webp_name,
    }


def _parse_chapter_filter(chapters_spec: str | None) -> set[str] | None:
    """Parses a chapter filter like '3263' or '3260-3263,3265' into normalized chapter strings."""
    if not chapters_spec:
        return None
    raw = str(chapters_spec).strip()
    if not raw:
        return None
    allowed: set[str] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        m_rng = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", tok)
        if m_rng:
            a, b = int(m_rng.group(1)), int(m_rng.group(2))
            if a <= b and (b - a) <= 5000:
                for n in range(a, b + 1):
                    allowed.add(str(n))
            allowed.add(f"{a}-{b}")
            continue
        allowed.add(tok.lstrip("0") or "0" if tok.isdigit() else tok)
    return allowed or None


def refresh_hf_series_assets_and_thumbnails(
    series_title: str,
    repo_id: str = None,
    token: str = None,
    out_dir: str = "./output_covers",
    refresh_chapter_thumbs: bool = True,
    delete_superseded: bool = False,
    chapter_filter: str = None,
    rotate_ids: bool = False,
) -> dict:
    """
    Regenerates series cover.webp, poster.webp, and all existing chapter thumbnails
    in `<series_title>/db.json`, uploading & updating indexes in ONE atomic HF commit.
    Reuses existing `<id>.dat` paths in-place so live NovelsStream `/m/...` links
    remain valid across updates.
    """
    import json
    import urllib.parse
    from PIL import Image
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
    from hf_uploader import (
        HTML_FRONTEND_TEMPLATE,
        _hf_call_with_backoff,
        _hf_commit_operations,
        _utc_iso,
        generate_disguised_name,
    )

    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    if not token:
        raise ValueError("HF_TOKEN is required to refresh HF covers/thumbnails.")
    worker_url = os.getenv("WORKER_URL", "https://dl.e-ux.workers.dev").rstrip("/")
    folder = series_title.strip("/")
    api = HfApi(token=token)
    info = get_novel_info(series_title)
    author = info.get("author") or "Author"

    safe = re.sub(r'[\/\\:\*\?"<>\|]', "_", series_title).strip()
    work_dir = os.path.join(out_dir, safe, "refreshed")
    os.makedirs(work_dir, exist_ok=True)

    # 1. Fetch existing db.json
    db_filename = f"{folder}/db.json"
    try:
        db_local = _hf_call_with_backoff(hf_hub_download, repo_id=repo_id, filename=db_filename, repo_type="dataset", token=token, label="HF dl db.json")
        with open(db_local, "r", encoding="utf-8") as f:
            db_records = json.load(f)
        if not isinstance(db_records, list):
            db_records = []
    except Exception:
        db_records = []

    ops = []
    temp_files = []
    old_paths_candidate_delete = set()

    def _queue_image(
        local_path: str,
        role: str,
        target_name: str,
        existing_id: str = None,
        extra: dict = None,
    ) -> dict:
        with Image.open(local_path) as im:
            im.verify()
        if existing_id:
            fid = str(existing_id).strip()
            disg_name = f"{fid}.dat"
        else:
            fid, disg_name = generate_disguised_name(local_path)
        remote_path = f"{folder}/{disg_name}"
        file_mb = round(os.path.getsize(local_path) / (1024 * 1024), 3)
        ops.append(CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=local_path))
        rec = {
            "id": fid,
            "role": role,
            "original_name": target_name,
            "disguised_name": disg_name,
            "path": remote_path,
            "size_mb": file_mb,
            "series": series_title,
            "image_format": "webp",
            "direct_url": f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_path}",
            "download_url": f"{worker_url}/?repo={repo_id}&file={remote_path}&name={urllib.parse.quote(target_name)}",
            "uploaded_at": _utc_iso(),
        }
        if extra:
            rec.update(extra)
        return rec

    existing_role_ids = {}
    for old in db_records:
        if isinstance(old, dict) and old.get("role") in ("series_cover", "series_poster") and old.get("id"):
            existing_role_ids.setdefault(old["role"], old["id"])

    # 2. Series cover.webp & poster.webp
    cov_p = os.path.join(work_dir, "cover.webp")
    pos_p = os.path.join(work_dir, "poster.webp")
    series_meta = {
        k: info[k]
        for k in ("author", "genre", "status", "description")
        if isinstance(info, dict) and info.get(k)
    } or None
    series_recs = []
    if generate_series_cover(series_title, cov_p):
        series_recs.append(_queue_image(cov_p, "series_cover", "cover.webp", existing_id=(None if rotate_ids else existing_role_ids.get("series_cover")), extra=series_meta))
    if generate_series_poster(series_title, pos_p):
        series_recs.append(_queue_image(pos_p, "series_poster", "poster.webp", existing_id=(None if rotate_ids else existing_role_ids.get("series_poster")), extra=series_meta))

    for sr in series_recs:
        for old in list(db_records):
            if old.get("role") == sr["role"]:
                if old.get("path") and old["path"] != sr["path"]:
                    old_paths_candidate_delete.add(old["path"])
        db_records = [r for r in db_records if r.get("role") != sr["role"]]
        db_records.insert(0, sr)

    # 3. Regenerate existing chapter thumbnails
    refreshed_thumbs = 0
    allowed_chapters = _parse_chapter_filter(chapter_filter)
    if refresh_chapter_thumbs:
        for idx, rec in enumerate(list(db_records)):
            if rec.get("role") != "cover":
                continue
            orig_name = rec.get("original_name") or ""
            meta = _parse_chapter_thumb_metadata(series_title, orig_name, db_records)
            if allowed_chapters is not None and str(meta.get("chapter_number") or "").strip() not in allowed_chapters:
                continue
            out_thumb = os.path.join(work_dir, meta["target_name"])
            ok = generate_chapter_thumbnail(
                series_title=series_title,
                chapter_title=meta["chapter_title"],
                chapter_number=meta["chapter_number"],
                author=author,
                output_path=out_thumb,
                part_num=meta["part_num"],
                total_parts=meta["total_parts"],
            )
            if ok and os.path.exists(out_thumb):
                new_rec = _queue_image(
                    out_thumb,
                    "cover",
                    meta["target_name"],
                    existing_id=(None if rotate_ids else rec.get("id")),
                )
                if rec.get("path") and rec["path"] != new_rec["path"]:
                    old_paths_candidate_delete.add(rec["path"])
                db_records[idx] = new_rec
                refreshed_thumbs += 1

    # 4. Write updated db.json + index.html + manifest.json and commit atomically
    db_tmp = os.path.join(work_dir, "db.json")
    html_tmp = os.path.join(work_dir, "index.html")
    m_tmp = os.path.join(work_dir, "manifest.json")
    temp_files.extend([db_tmp, html_tmp, m_tmp])
    with open(db_tmp, "w", encoding="utf-8") as f:
        json.dump(db_records, f, indent=2, ensure_ascii=False)
    with open(html_tmp, "w", encoding="utf-8") as f:
        f.write(HTML_FRONTEND_TEMPLATE)
    ops.append(CommitOperationAdd(path_in_repo=db_filename, path_or_fileobj=db_tmp))
    ops.append(CommitOperationAdd(path_in_repo=f"{folder}/index.html", path_or_fileobj=html_tmp))

    try:
        m_local = _hf_call_with_backoff(hf_hub_download, repo_id=repo_id, filename="manifest.json", repo_type="dataset", token=token, label="HF dl manifest")
        with open(m_local, "r", encoding="utf-8") as mf:
            novels_list = json.load(mf).get("novels", [])
    except Exception:
        novels_list = []
    if folder not in novels_list:
        novels_list.append(folder)
    with open(m_tmp, "w", encoding="utf-8") as mf:
        json.dump({"novels": novels_list, "updated_at": _utc_iso()}, mf, indent=2)
    ops.append(CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=m_tmp))

    still_referenced = {r.get("path") for r in db_records if r.get("path")}
    deleted_count = 0
    if delete_superseded:
        for old_p in sorted(old_paths_candidate_delete):
            if old_p not in still_referenced:
                ops.append(CommitOperationDelete(path_in_repo=old_p))
                deleted_count += 1

    # Deduplicate ops by path_in_repo keeping latest Add
    dedup = {}
    for op in ops:
        dedup[op.path_in_repo] = op
    final_ops = list(dedup.values())

    _hf_commit_operations(
        api,
        repo_id,
        "dataset",
        final_ops,
        f"Refresh cover/poster + {refreshed_thumbs} WebP thumbnails for {series_title}",
    )
    print(f"[✓] [HF] '{series_title}': refreshed {len(series_recs)} series art + {refreshed_thumbs} thumbnails, deleted {deleted_count} superseded blobs in 1 atomic commit!", flush=True)
    return {
        "series": series_title,
        "series_assets": len(series_recs),
        "refreshed_thumbnails": refreshed_thumbs,
        "deleted_superseded": deleted_count,
    }


def _discover_cli_novels(repo_id: str, token: str | None) -> list[str]:
    """Discovers novel titles dynamically from state.json, HF manifest.json, and defaults."""
    seen = set()
    ordered = []
    def _add(name: str):
        clean = str(name or "").strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            ordered.append(clean)

    if os.path.exists("state.json"):
        try:
            with open("state.json", "r", encoding="utf-8") as sf:
                st = json.load(sf)
            for k in (st.get("novels") or {}).keys():
                _add(k)
        except Exception:
            pass

    if token:
        try:
            from huggingface_hub import hf_hub_download
            m_path = hf_hub_download(repo_id=repo_id, filename="manifest.json", repo_type="dataset", token=token)
            with open(m_path, "r", encoding="utf-8") as mf:
                manifest = json.load(mf)
            for k in (manifest.get("novels") or []):
                _add(k)
        except Exception:
            pass

    for fallback in ("Shadow Slave", "Lord of the Mysteries", "Reverend Insanity", "The Author's POV", "The Nameless Extra I Proofread This World"):
        _add(fallback)
    return ordered


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Generate novel covers, posters, and thumbnails with custom fonts.")
    parser.add_argument("--novels", nargs="*", default=None)
    parser.add_argument("--out-dir", default="./output_covers")
    parser.add_argument("--upload-hf", action="store_true", help="Upload generated series cover.webp & poster.webp to HF.")
    parser.add_argument("--refresh-thumbnails", action="store_true", help="Also regenerate and replace all existing chapter thumbnails on HF in 1 atomic commit per novel.")
    parser.add_argument("--chapters", default="", help="Optional comma/range chapter filter (e.g. '3263' or '3260-3263') when refreshing thumbnails.")
    parser.add_argument("--rotate-ids", action="store_true", help="Assign fresh .dat filenames instead of overwriting old cover IDs in place.")
    parser.add_argument("--delete-superseded", action="store_true", help="Explicitly delete old replaced blobs during refresh (off by default).")
    parser.add_argument("--repo", default=os.getenv("HF_REPO", "ausable14/DB"))
    args = parser.parse_args()

    tok = os.getenv("HF_TOKEN") if (args.upload_hf or args.refresh_thumbnails) else None
    novels_list = [n for n in (args.novels or []) if str(n).strip()] or _discover_cli_novels(args.repo, os.getenv("HF_TOKEN"))
    results = []
    for n in novels_list:
        if args.refresh_thumbnails:
            r = refresh_hf_series_assets_and_thumbnails(
                n,
                repo_id=args.repo,
                token=tok,
                out_dir=args.out_dir,
                refresh_chapter_thumbs=True,
                delete_superseded=args.delete_superseded,
                chapter_filter=args.chapters or None,
                rotate_ids=args.rotate_ids,
            )
        else:
            r = generate_series_assets_bundle(n, out_dir=args.out_dir, upload_to_hf_repo=(args.repo if args.upload_hf else None), hf_token=tok)
        results.append(r)
    print(json.dumps(results, indent=2, default=str))
