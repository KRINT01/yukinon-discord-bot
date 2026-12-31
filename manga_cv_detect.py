import io
import os
import re
import base64

from PIL import Image, ImageOps

from config import OPENCV_THREADS, api_log

try:
    import numpy as np
    import cv2

    try:
        # Default 1 thread on Render 0.1 vCPU / 512MB RAM; scales via OPENCV_THREADS on multi-core VPS hosts
        cv2.setNumThreads(OPENCV_THREADS)
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    HAS_CV2 = True
except ImportError:
    np = None
    cv2 = None
    HAS_CV2 = False

MANGA_CV_RENDER_VERSION = "v50"
# Largest page decoded at full size; keeps one render within a 512MB host.
# Larger JPEGs are decoded at 1/2, 1/4 or 1/8 scale, other formats are skipped.
MAX_DECODE_PIXELS = 32_000_000
SOM_CV_MAX_DIM = 360  # Fast 360px grid derived from single 1024px resize (~1-2.5s for 10 pages with OpenCV+NumPy!)
# Bundle 2 RAM & Discord upload optimization: quality=90 with standard 4:2:0 subsampling (~50% smaller than 94/4:4:4)
MANGA_RENDER_JPEG_QUALITY = 90

# Pre-allocated reusable OpenCV morphological kernels
_CV2_K3 = np.ones((3, 3), np.uint8) if HAS_CV2 else None
_CV2_K5 = np.ones((5, 5), np.uint8) if HAS_CV2 else None
_CV2_K7 = np.ones((7, 7), np.uint8) if HAS_CV2 else None
_CV2_K9 = np.ones((9, 9), np.uint8) if HAS_CV2 else None
_CV2_K15 = np.ones((15, 15), np.uint8) if HAS_CV2 else None
_CV2_ELLIPSE_7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)) if HAS_CV2 else None
_CV2_ELLIPSE_11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)) if HAS_CV2 else None
_CV2_ELLIPSE_13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)) if HAS_CV2 else None
_CV2_ELLIPSE_17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)) if HAS_CV2 else None


def _coerce_image_bytes_sync(raw_bytes_or_path: bytes | str | os.PathLike) -> bytes:
    """Loads raw image bytes from a `/tmp` disk path or returns `bytes` directly (streaming-safe)."""
    if isinstance(raw_bytes_or_path, (bytes, bytearray, memoryview)):
        return bytes(raw_bytes_or_path)
    if isinstance(raw_bytes_or_path, (str, os.PathLike)):
        path_str = os.fspath(raw_bytes_or_path)
        if not path_str or not os.path.exists(path_str):
            return b""
        with open(path_str, "rb") as f:
            return f.read()
    return b""


def _probe_image_header(raw_bytes: bytes) -> tuple[int, str, bool]:
    """Returns `(pixel_count, format, has_alpha)` from the header without decoding the pixels."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            has_alpha = "A" in probe.getbands() or "transparency" in probe.info
            return probe.width * probe.height, probe.format or "", has_alpha
    except Image.DecompressionBombError:
        return MAX_DECODE_PIXELS * 1000, "", False
    except Exception:
        return 0, "", False


def _page_too_large(pixels: int, fmt: str, can_reduce: bool = True) -> bool:
    """True when a page is skipped: over the limit and not a JPEG that fits at 1/8 scale or larger."""
    if pixels <= MAX_DECODE_PIXELS:
        return False
    return not (can_reduce and fmt == "JPEG" and pixels <= MAX_DECODE_PIXELS * 64)


def _open_upright(raw_bytes: bytes) -> Image.Image:
    """Opens and decodes a page with its EXIF rotation applied, holding one full copy afterwards."""
    src = Image.open(io.BytesIO(raw_bytes))
    # exif_transpose copies even when there is nothing to rotate
    if src.getexif().get(0x0112, 1) == 1:
        src.load()
        return src
    with src:
        return ImageOps.exif_transpose(src)


def _iter_white_backed_strips(img: Image.Image, rows: int = 256):
    """Yields `(top, rgb_strip)` over a transparent page, so no second full-size RGBA copy is made."""
    for top in range(0, img.height, rows):
        tile = img.crop((0, top, img.width, min(img.height, top + rows))).convert("RGBA")
        strip = Image.new("RGB", tile.size, (255, 255, 255))
        strip.paste(tile, mask=tile.getchannel("A"))
        yield top, strip


def _has_alpha(img: Image.Image) -> bool:
    return "A" in img.getbands() or "transparency" in img.info


def _open_page_rgb_pil(raw_bytes: bytes) -> Image.Image:
    """Opens a page as upright RGB, with transparent areas composited onto white."""
    with _open_upright(raw_bytes) as img:
        if not _has_alpha(img):
            return img.convert("RGB")
        page = Image.new("RGB", img.size)
        for top, strip in _iter_white_backed_strips(img):
            page.paste(strip, (0, top))
        return page


def _open_alpha_page_bgr(raw_bytes: bytes) -> "np.ndarray":
    """Same pixels as `_open_page_rgb_pil`, written straight into the BGR array to save two page copies."""
    with _open_upright(raw_bytes) as img:
        page = np.empty((img.height, img.width, 3), dtype=np.uint8)
        for top, strip in _iter_white_backed_strips(img):
            page[top:top + strip.height] = np.asarray(strip)[:, :, ::-1]
        return page


def _decode_page_bgr(raw_bytes: bytes) -> tuple["np.ndarray | None", bool]:
    """
    Decodes one page for both detection and rendering, so they always share a geometry.
    Returns `(img_bgr, too_large)`; `(None, False)` means OpenCV cannot decode the bytes.
    """
    pixels, fmt, has_alpha = _probe_image_header(raw_bytes)
    flag = cv2.IMREAD_COLOR
    if pixels > MAX_DECODE_PIXELS:
        reduced = (
            (2, cv2.IMREAD_REDUCED_COLOR_2),
            (4, cv2.IMREAD_REDUCED_COLOR_4),
            (8, cv2.IMREAD_REDUCED_COLOR_8),
        )
        if _page_too_large(pixels, fmt):
            return None, True
        flag = next(f for n, f in reduced if pixels <= MAX_DECODE_PIXELS * n * n)
    elif has_alpha:
        try:
            return _open_alpha_page_bgr(raw_bytes), False
        except Exception as e:
            api_log(f"MangaCV: alpha composite failed, decoding without it: {e}")
    return cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), flag), False


def _oversize_page_result() -> tuple[str, list[dict]]:
    """A blank page with no badges, so an oversized page yields no dialogue instead of failing the job."""
    api_log(f"MangaCV: page over {MAX_DECODE_PIXELS} pixels skipped (not decoded)")
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "white").save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8"), []


def _prune_nested_child_bubbles(detected: list[dict], close_pil: bool = False) -> list[dict]:
    """
    `close_pil` is unused; it stays because existing tests pass it.

    Drops tiny inner white text-glow halos (from Pass A1/A2) that sit >=70% inside a larger
    enclosing colored pastel speech bubble (`is_pastel=True`).
    Safety guard: NEVER lets a non-pastel B&W panel background prune white bubbles inside it,
    and if a pastel candidate somehow wraps >=2 independent large white speech bubbles,
    drops the enclosing panel instead of the real bubbles!
    """
    if len(detected) <= 1:
        return detected

    def _contained_ratio(child_box, parent_box) -> float:
        ay1, ax1, ay2, ax2 = child_box
        by1, bx1, by2, bx2 = parent_box
        a_area = max(1, (ay2 - ay1) * (ax2 - ax1))
        b_area = max(1, (by2 - by1) * (bx2 - bx1))
        if b_area <= a_area * 1.15:
            return 0.0
        ov_y = max(0, min(ay2, by2) - max(ay1, by1))
        ov_x = max(0, min(ax2, bx2) - max(ax1, bx1))
        return (ov_x * ov_y) / float(a_area)

    drop_indices: set[int] = set()

    # Check if any large enclosing region wraps >=2 distinct full-sized bubbles (panel leak guard!)
    for j, b in enumerate(detected):
        if not b.get("is_pastel"):
            continue
        contained_real = []
        for i, a in enumerate(detected):
            if i == j or a.get("is_pastel"):
                continue
            if _contained_ratio(a["bbox_norm"], b["bbox_norm"]) >= 0.70:
                ay1, ax1, ay2, ax2 = a["bbox_norm"]
                # Count substantial speech bubbles (not tiny narrow kanji-column halos)
                if (ax2 - ax1) >= 75 and (ay2 - ay1) >= 75 and float(a.get("rect_fill") or 0.0) >= 0.72:
                    contained_real.append(i)
        if len(contained_real) >= 2:
            drop_indices.add(j)

    # v32: Drop any giant white/light panel (>= 8% of page) that encloses >= 1 real inner speech bubble
    for j, b in enumerate(detected):
        if j in drop_indices or b.get("is_pastel") or b.get("is_dark") or b.get("is_outlined_text"):
            continue
        by1, bx1, by2, bx2 = b["bbox_norm"]
        if ((by2 - by1) * (bx2 - bx1)) < 80000:
            continue
        for i, a in enumerate(detected):
            if i == j or i in drop_indices:
                continue
            ay1, ax1, ay2, ax2 = a["bbox_norm"]
            if (
                _contained_ratio(a["bbox_norm"], b["bbox_norm"]) >= 0.70
                and (ax2 - ax1) >= 55
                and (ay2 - ay1) >= 55
                and int(a.get("glyph_count") or 0) >= 3
            ):
                drop_indices.add(j)
                break

    # Drop tiny white text-glow halos inside surviving pastel bubbles OR dark-aura halo clouds
    for i, a in enumerate(detected):
        if i in drop_indices or a.get("is_pastel") or a.get("is_halo_whisper"):
            continue
        ay1, ax1, ay2, ax2 = a["bbox_norm"]
        a_tiny_speck = (((ay2 - ay1) * (ax2 - ax1)) < 4500)
        for j, b in enumerate(detected):
            if i == j or j in drop_indices:
                continue
            if b.get("is_pastel") and _contained_ratio(a["bbox_norm"], b["bbox_norm"]) >= 0.70:
                drop_indices.add(i)
                break
            if a_tiny_speck and b.get("is_halo_whisper") and _contained_ratio(a["bbox_norm"], b["bbox_norm"]) >= 0.65:
                drop_indices.add(i)
                break

    # v45: Prune narrow margin-edge slivers (`width < 68‰`, touching left/right border) sitting vertically
    # alongside a much wider Pass A5 starburst (`>= 1.8x` wider, `height >= 140‰`) so they never steal badge #1!
    for i, a in enumerate(detected):
        if i in drop_indices or a.get("is_flash_or_open_text") or a.get("is_dark"):
            continue
        ay1, ax1, ay2, ax2 = a["bbox_norm"]
        aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
        if aw >= 68 or (ax1 > 20 and ax2 < 980):
            continue
        for j, b in enumerate(detected):
            if i == j or j in drop_indices or not b.get("is_flash_or_open_text"):
                continue
            by1, bx1, by2, bx2 = b["bbox_norm"]
            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            if bw < aw * 1.8 or bh < 140:
                continue
            v_ov = max(0, min(ay2, by2) - max(ay1, by1)) / float(ah)
            h_gap = max(0, max(ax1, bx1) - min(ax2, bx2))
            if v_ov >= 0.55 and h_gap <= 45:
                drop_indices.add(i)
                break

    # v46: Prune Pass A5 open-text false positives overlapping a larger `is_dark` speech bubble by >= 20%
    # (prevents white clothing/wings/highlights on the rim of a black bubble from stealing its badge!)
    for i, a in enumerate(detected):
        if i in drop_indices or not a.get("is_flash_or_open_text"):
            continue
        ay1, ax1, ay2, ax2 = a["bbox_norm"]
        a_area = max(1, (ay2 - ay1) * (ax2 - ax1))
        for j, b in enumerate(detected):
            if i == j or j in drop_indices or not (b.get("is_dark") or b.get("is_halo_whisper")):
                continue
            by1, bx1, by2, bx2 = b["bbox_norm"]
            b_area = max(1, (by2 - by1) * (bx2 - bx1))
            if b_area <= a_area:
                continue
            ov_y = max(0, min(ay2, by2) - max(ay1, by1))
            ov_x = max(0, min(ax2, bx2) - max(ax1, bx1))
            if ((ov_x * ov_y) / float(a_area)) >= 0.20:
                drop_indices.add(i)
                break

    # v48: Prune tiny classic white specks (`area < 0.15%, gly <= 3`) sitting directly under/beside
    # a much larger `is_halo_whisper` dark cloud (e.g. Page 39 `!!!` white-halo speck below `一時撤退よっ!!!`).
    for i, a in enumerate(detected):
        if i in drop_indices or a.get("is_dark") or a.get("is_pastel") or a.get("is_halo_whisper") or a.get("is_flash_or_open_text"):
            continue
        ay1, ax1, ay2, ax2 = a["bbox_norm"]
        a_area = max(1, (ay2 - ay1) * (ax2 - ax1))
        if a_area >= 1500 or int(a.get("glyph_count") or 0) > 3:
            continue
        aw = max(1, ax2 - ax1)
        for j, b in enumerate(detected):
            if i == j or j in drop_indices or not b.get("is_halo_whisper"):
                continue
            by1, bx1, by2, bx2 = b["bbox_norm"]
            b_area = max(1, (by2 - by1) * (bx2 - bx1))
            if b_area < a_area * 5 or int(b.get("glyph_count") or 0) < 10:
                continue
            ov_x = max(0, min(ax2, bx2) - max(ax1, bx1))
            v_gap = max(0, max(ay1, by1) - min(ay2, by2))
            if (ov_x / float(aw)) >= 0.50 and v_gap <= 15:
                drop_indices.add(i)
                break

    return [item for idx, item in enumerate(detected) if idx not in drop_indices]


def _sort_bubbles_manga_reading_order(bubbles: list[dict]) -> list[dict]:
    """
    Sorts detected CV bubbles in natural Japanese Manga reading order:
    Top-to-Bottom panel rows, and Right-to-Left within each row.
    """
    if len(bubbles) <= 1:
        return bubbles

    ordered = sorted(bubbles, key=lambda d: (d["bbox_norm"][0], -d["bbox_norm"][3]))
    bands: list[list[dict]] = []
    for item in ordered:
        y1, _, y2, _ = item["bbox_norm"]
        placed = False
        for band in bands:
            # Compare with the band's first item only, so one tall bubble cannot chain rows together
            b_y1, _, b_y2, _ = band[0]["bbox_norm"]
            ov = min(y2, b_y2) - max(y1, b_y1)
            min_h = max(1.0, min(y2 - y1, b_y2 - b_y1))
            if ov >= min_h * 0.42:
                band.append(item)
                placed = True
                break
        if not placed:
            bands.append([item])

    bands.sort(key=lambda b: min(x["bbox_norm"][0] for x in b))
    result: list[dict] = []
    for band in bands:
        band.sort(key=lambda x: (-((x["bbox_norm"][1] + x["bbox_norm"][3]) / 2.0), x["bbox_norm"][0]))
        result.extend(band)
    return result


def _release_cv_page_masks(page_cv: list[dict]) -> None:
    for c_obj in page_cv:
        c_obj["mask_np"] = None
    page_cv.clear()


# ==============================================================================
# STAGE 1A: VECTORIZED OPENCV + NUMPY CV BUBBLE & UI-LABEL DETECTOR
# ==============================================================================
def _fill_mask_holes_cv2(comp_crop: "np.ndarray") -> "np.ndarray":
    """Fills all enclosed interior holes (kanji strokes) inside a uint8 binary mask in C."""
    ch, cw = comp_crop.shape
    padded = np.zeros((ch + 2, cw + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = comp_crop
    ff_mask = np.zeros((ch + 4, cw + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 128)
    return np.where(padded[1:-1, 1:-1] == 128, np.uint8(0), np.uint8(255))


def _close_rim_bays_cv2(
    filled_crop: "np.ndarray",
    gentle: bool = False,
    kernel_size: int | None = None,
) -> "np.ndarray":
    """
    Seals concave kanji/furigana-to-border bays on validated bubbles (e.g. `技 わざ` touching
    the diagonal right rim of a white bubble, or kanji touching gloom shading lines) using
    elliptical closing strictly inside the bubble's bounding box without bridging figure-8 waists.
    """
    ch, cw = filled_crop.shape
    if kernel_size is not None and kernel_size >= 3:
        ksz = int(kernel_size) | 1
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        pad = (ksz // 2) + 1
    else:
        kern = _CV2_ELLIPSE_11 if gentle else _CV2_ELLIPSE_13
        pad = 6 if gentle else 7
    buf = np.zeros((ch + pad * 2, cw + pad * 2), dtype=np.uint8)
    buf[pad:-pad, pad:-pad] = filled_crop
    closed = cv2.morphologyEx(buf, cv2.MORPH_CLOSE, kern)
    closed = _fill_mask_holes_cv2(closed)
    return closed[pad:-pad, pad:-pad]


def _collect_margin_labels_cv2(
    labels: "np.ndarray",
    stats: "np.ndarray",
    sw: int,
    sh: int,
    max_area_px: int,
    edge_pad: int = 1,
) -> set[int]:
    """
    Identifies ONLY true outer page-margin / gutter components (preserving corner speech
    bubbles touching 2 adjacent edges!): a border-probed label is margin only if its area
    exceeds `max_area_px`, it touches >= 3 edges, spans opposite edges, or spans >75% width/height.
    """
    margin_lbls: set[int] = {0}
    probes = []
    for bx in (edge_pad, sw // 2, sw - 1 - edge_pad):
        for by in (edge_pad, sh - 1 - edge_pad):
            probes.append((bx, by))
    for by in (sh // 3, (2 * sh) // 3):
        for bx in (edge_pad, sw - 1 - edge_pad):
            probes.append((bx, by))

    for bx, by in probes:
        lbl = int(labels[by, bx])
        if lbl <= 0 or lbl in margin_lbls:
            continue
        cx1 = int(stats[lbl, cv2.CC_STAT_LEFT])
        cy1 = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        cx2, cy2 = cx1 + cw, cy1 + ch
        t_l = cx1 <= edge_pad
        t_t = cy1 <= edge_pad
        t_r = cx2 >= sw - edge_pad
        t_b = cy2 >= sh - edge_pad
        et = int(t_l) + int(t_t) + int(t_r) + int(t_b)
        spans_opposite = (t_l and t_r) or (t_t and t_b)
        if area > max_area_px or et >= 3 or spans_opposite or cw > int(sw * 0.75) or ch > int(sh * 0.75):
            margin_lbls.add(lbl)
    return margin_lbls


def _compute_vis_boundary_enclosure_cv2(
    filled_crop: "np.ndarray",
    cx1: int,
    cy1: int,
    cx2: int,
    cy2: int,
    sw: int,
    sh: int,
    vis_gray: "np.ndarray",
    vis_chroma: "np.ndarray",
) -> float:
    """
    Measures the fraction of full-res (`vis_gray`) perimeter pixels of `filled_crop`
    that lie within 7px of a true dark achromatic bubble outline (`gray < 155 & chroma < 45`).
    Used by v33 to verify compact 1-2 char exclamation ovals & scalloped thought clouds
    without admitting unbordered character faces or background gaps.
    """
    vh_v, vw_v = vis_gray.shape[:2]
    vy1 = max(0, int(round((cy1 / float(sh)) * vh_v)))
    vx1 = max(0, int(round((cx1 / float(sw)) * vw_v)))
    vy2 = min(vh_v, int(round((cy2 / float(sh)) * vh_v)))
    vx2 = min(vw_v, int(round((cx2 / float(sw)) * vw_v)))
    if (vx2 - vx1) < 8 or (vy2 - vy1) < 8:
        return 0.0
    vm = cv2.resize(filled_crop, (vx2 - vx1, vy2 - vy1), interpolation=cv2.INTER_NEAREST)
    py1, px1 = max(0, vy1 - 10), max(0, vx1 - 10)
    py2, px2 = min(vh_v, vy2 + 10), min(vw_v, vx2 + 10)
    vfm = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
    vfm[vy1 - py1 : vy2 - py1, vx1 - px1 : vx2 - px1] = vm
    bdr = cv2.subtract(vfm, cv2.erode(vfm, _CV2_K3, borderType=cv2.BORDER_CONSTANT, borderValue=0))
    bdr_cnt = int(np.count_nonzero(bdr))
    if bdr_cnt <= 0:
        return 0.0
    dark_rim = np.where(
        (vis_gray[py1:py2, px1:px2] < 155) & (vis_chroma[py1:py2, px1:px2] < 45),
        np.uint8(255),
        np.uint8(0),
    )
    dark_near = cv2.dilate(dark_rim, _CV2_K15, iterations=1)
    return float(np.count_nonzero((bdr > 0) & (dark_near > 0))) / float(bdr_cnt)


def _extract_and_filter_white_components_cv2(
    bin_mask: "np.ndarray",
    small_bgr: "np.ndarray",
    small_gray: "np.ndarray",
    small_chroma: "np.ndarray",
    small_sat: "np.ndarray",
    sw: int,
    sh: int,
    already_covered: "np.ndarray",
    min_w: int,
    min_h: int,
    max_w: int,
    max_h: int,
    max_area_px: int,
    is_secondary_pass: bool = False,
    is_pastel_pass: bool = False,
    vis_gray: "np.ndarray | None" = None,
    vis_chroma: "np.ndarray | None" = None,
) -> list[dict]:
    """
    Vectorized `cv2.connectedComponentsWithStats` + NumPy bubble validator supporting BOTH
    classic white bubbles (Pass A1/A2) and colored/pastel light speech bubbles (Pass A3):
    - Allows corner speech bubbles (touching 2 adjacent edges); rejects >=3 edges or opposite spans.
    - Allows Pass A3 pastel bubbles to supersede tiny Pass A1 white text-glow halos inside them
      (`ov_px > filled_area * 0.65`), followed by `_prune_nested_child_bubbles()`.
    """
    found: list[dict] = []
    min_area_px = max(220, int(sw * sh * 0.0022))
    edge_pad = 2 if is_pastel_pass else 1

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=4)
    if num_labels <= 1:
        return found

    margin_lbls = _collect_margin_labels_cv2(labels, stats, sw, sh, max_area_px, edge_pad=edge_pad)

    for lbl in range(1, num_labels):
        if lbl in margin_lbls:
            continue
        cx1 = int(stats[lbl, cv2.CC_STAT_LEFT])
        cy1 = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp_area = int(stats[lbl, cv2.CC_STAT_AREA])
        cx2 = cx1 + cw
        cy2 = cy1 + ch

        if comp_area > max_area_px or cw < min_w or ch < min_h or cw > max_w or ch > max_h:
            continue

        t_l = cx1 <= edge_pad
        t_t = cy1 <= edge_pad
        t_r = cx2 >= sw - edge_pad
        t_b = cy2 >= sh - edge_pad
        edge_touches = int(t_l) + int(t_t) + int(t_r) + int(t_b)
        if edge_touches >= 3 or (t_l and t_r) or (t_t and t_b):
            continue

        comp_crop = np.where(labels[cy1:cy2, cx1:cx2] == lbl, np.uint8(255), np.uint8(0))

        if is_secondary_pass and not is_pastel_pass:
            ov_px = int(np.count_nonzero(comp_crop & already_covered[cy1:cy2, cx1:cx2]))
            if ov_px > comp_area * 0.25:
                continue

        filled_crop = _fill_mask_holes_cv2(comp_crop)
        filled_area = max(1, int(np.count_nonzero(filled_crop)))
        holes_area = int(np.count_nonzero((filled_crop > 0) & (comp_crop == 0)))

        rect_fill = filled_area / float(max(1, cw * ch))
        aspect = max(cw, ch) / float(max(1, min(cw, ch)))

        # v47: Compact scalloped bubble-dot cloud rescue (e.g. Page 26 `強い…`) — when thin kanji strokes
        # notch the scalloped rim of a small enclosed cloud, gently close rim bays before rf/sol checks.
        is_scalloped_dot_cloud = False
        if (
            (not is_pastel_pass)
            and (not is_secondary_pass)
            and (vis_gray is not None and vis_chroma is not None)
            and 130 <= filled_area <= 500
            and holes_area >= 12
            and 0.36 <= rect_fill < 0.58
            and aspect <= 2.4
        ):
            _closed_try = _close_rim_bays_cv2(filled_crop, gentle=True)
            _closed_fa = max(1, int(np.count_nonzero(_closed_try)))
            _closed_rf = _closed_fa / float(max(1, cw * ch))
            if _closed_fa >= 165 and _closed_rf >= 0.45:
                filled_crop = _closed_try
                filled_area = _closed_fa
                holes_area = int(np.count_nonzero((filled_crop > 0) & (comp_crop == 0)))
                rect_fill = _closed_rf
                is_scalloped_dot_cloud = True

        if (filled_area < (165 if is_scalloped_dot_cloud else min_area_px)) or filled_area > max_area_px:
            continue
        min_rf = 0.56 if is_pastel_pass else (0.45 if is_scalloped_dot_cloud else 0.50)
        if rect_fill < min_rf or (cw > sw * 0.42 and rect_fill < 0.62):
            continue
        if (aspect > 4.2 and rect_fill < 0.65) or (min(cw, ch) < 14 and rect_fill < 0.62):
            continue
        min_holes = 6 if is_pastel_pass else 3
        if (
            holes_area < min_holes
            or (comp_area / float(filled_area)) < 0.18
            or (holes_area / float(filled_area)) > 0.78
        ):
            continue

        # Anti-False-Positive Guard 1: Convex Hull Solidity >= 0.79
        # Rejects irregular shirt sleeves, SFX outlines, and panel corners while keeping spiky shout bubbles!
        solidity = 1.0
        cnts, _ = cv2.findContours(filled_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            main_cnt = max(cnts, key=cv2.contourArea)
            hull_area = cv2.contourArea(cv2.convexHull(main_cnt))
            solidity = cv2.contourArea(main_cnt) / max(1.0, hull_area)
        # v33/v47: Permit scalloped thought clouds (`0.70 <= sol < 0.79`) and compact scalloped bubble-dot clouds
        # into strict full-res rim enclosure + compact glyph density verification.
        is_thought_cloud_cand = (
            (not is_pastel_pass)
            and (vis_gray is not None and vis_chroma is not None)
            and (0.70 <= solidity < 0.79)
            and (rect_fill >= 0.58 or (is_scalloped_dot_cloud and rect_fill >= 0.45))
            and filled_area <= int(sw * sh * 0.04)
        )
        if solidity < 0.79 and not is_thought_cloud_cand:
            continue

        if is_pastel_pass:
            ov_px = int(np.count_nonzero(filled_crop & already_covered[cy1:cy2, cx1:cx2]))
            if ov_px > filled_area * 0.65:
                continue
        elif is_secondary_pass:
            ov_fpx = int(np.count_nonzero(filled_crop & already_covered[cy1:cy2, cx1:cx2]))
            if ov_fpx > filled_area * 0.25:
                continue

        c_sub = small_chroma[cy1:cy2, cx1:cx2]
        g_sub = small_gray[cy1:cy2, cx1:cx2]
        mask_bool = filled_crop > 0

        if not is_pastel_pass:
            c_vals = c_sub[mask_bool]
            chroma_ratio = float(np.count_nonzero(c_vals >= 28)) / float(max(1, c_vals.size))
            mean_chroma = float(c_vals.mean()) if c_vals.size else 255.0
            if chroma_ratio >= 0.20 or mean_chroma >= 18.0:
                continue
        else:
            s_sub = small_sat[cy1:cy2, cx1:cx2]
            s_vals = s_sub[mask_bool]
            mean_s = float(s_vals.mean()) if s_vals.size else 255.0
            mean_c_p = float(c_sub[mask_bool].mean()) if mask_bool.any() else 0.0
            high_sat_ratio = float(np.count_nonzero(s_vals >= 95)) / float(max(1, s_vals.size))
            # Pass A3 is strictly for colored/pastel bubbles (reject achromatic B&W gray panels/screentones!)
            if (mean_s < 10.0 and mean_c_p < 8.0) or mean_s >= 75.0 or high_sat_ratio >= 0.30:
                continue

            bgr_sub = small_bgr[cy1:cy2, cx1:cx2]
            bg_mask = mask_bool & (g_sub >= 170)
            if int(np.count_nonzero(bg_mask)) < int(filled_area * 0.45):
                continue
            bg_std = float(np.std(bgr_sub[bg_mask], axis=0).mean())
            if bg_std > 32.0:
                continue

        # Anti-False-Positive Guard 2: True dark achromatic ink count, density bounds, and glyph count
        # Kills blank white sleeves/skin (dens < 0.012), single-stroke SFX/folds (ccs < 3), and solid SFX blobs (dens > 0.45)
        inner_core = cv2.erode(filled_crop, _CV2_K5, iterations=1)
        if not np.any(inner_core):
            inner_core = cv2.erode(filled_crop, _CV2_K3, iterations=1)
        inner_area = max(1, int(np.count_nonzero(inner_core)))
        ink_chroma_max = 42 if is_pastel_pass else 32
        black_ink_px = int(
            np.count_nonzero(
                (inner_core > 0)
                & (g_sub < 145 if is_pastel_pass else g_sub < 135)
                & (c_sub < ink_chroma_max)
            )
        )
        ink_density = black_ink_px / float(inner_area)
        # v23: solidity >= 0.85 preserves small speech ovals with pointing tails (e.g. sol=0.88, rf=0.74)
        is_small_clean_oval = (filled_area < 550 and solidity >= 0.85 and rect_fill >= 0.72)
        is_thin_small_oval = (
            (not is_pastel_pass)
            and (not is_secondary_pass)
            and (vis_gray is not None and vis_chroma is not None)
            and is_small_clean_oval
            and (black_ink_px < 6 or ink_density < 0.025)
            and black_ink_px >= 2
            and ink_density >= 0.012
        )
        min_blk_px = 2 if is_thin_small_oval else (6 if (is_small_clean_oval or is_scalloped_dot_cloud) else 12)
        min_ink_dens = 0.012 if is_thin_small_oval else (0.025 if is_small_clean_oval else 0.012)
        if black_ink_px < min_blk_px or ink_density < min_ink_dens or ink_density > 0.45:
            continue
        # Anti-Anime-Face Guard: irregular low-rect_fill/low-solidity white character faces have
        # sparser ink than real speech bubbles (e.g. P2/5 & P4/5 faces: rf=0.60-0.62, sol=0.81-0.82, dens<=0.035)
        if (not is_pastel_pass) and (not is_thought_cloud_cand) and rect_fill < 0.65 and solidity < 0.86 and ink_density < 0.038:
            continue
        if (not is_pastel_pass) and filled_area > int(sw * sh * 0.035) and (rect_fill < 0.70 or solidity < 0.88) and ink_density < 0.045:
            continue

        ink_bin = np.where((inner_core > 0) & (g_sub < 145) & (c_sub < (45 if is_pastel_pass else 35)), np.uint8(255), np.uint8(0))
        num_ink_cc, _ = cv2.connectedComponents(ink_bin, connectivity=8)
        min_ink_cc = (1 if (is_thin_small_oval or ((not is_pastel_pass) and (vis_gray is not None) and filled_area < 750 and rect_fill >= 0.68 and solidity >= 0.88 and ink_density >= 0.065)) else (2 if ((not is_pastel_pass) and rect_fill >= 0.68 and solidity >= 0.82 and ink_density >= 0.045) else 3))
        if (num_ink_cc - 1) < min_ink_cc:
            continue

        # Anti-False-Positive Guard 3: Full-res (~1024px) compact text-glyph count!
        # Eliminates B&W & color anime faces/bodies (which have only 1-3 eye/mouth/crease marks inside the core)
        # while keeping 100% of real speech bubbles (including 2-char bubbles like `は？`, `…っ!!` and spiky shout bubbles!)
        glyph_count = int(num_ink_cc - 1)
        if vis_gray is not None and vis_chroma is not None:
            vh_v, vw_v = vis_gray.shape[:2]
            vy1_v = max(0, int(round((cy1 / float(sh)) * vh_v)))
            vx1_v = max(0, int(round((cx1 / float(sw)) * vw_v)))
            vy2_v = min(vh_v, int(round((cy2 / float(sh)) * vh_v)))
            vx2_v = min(vw_v, int(round((cx2 / float(sw)) * vw_v)))
            if (vx2_v - vx1_v) >= 12 and (vy2_v - vy1_v) >= 12:
                vm_full = cv2.resize(filled_crop, (vx2_v - vx1_v, vy2_v - vy1_v), interpolation=cv2.INTER_NEAREST)
                v_in = cv2.erode(vm_full, _CV2_K7, iterations=1)
                if not np.any(v_in):
                    v_in = cv2.erode(vm_full, _CV2_K5, iterations=1)
                vg_sub = vis_gray[vy1_v:vy2_v, vx1_v:vx2_v]
                vc_sub = vis_chroma[vy1_v:vy2_v, vx1_v:vx2_v]
                v_ink = np.where((v_in > 0) & (vg_sub < 145) & (vc_sub < (46 if is_pastel_pass else 38)), np.uint8(255), np.uint8(0))
                vn_cc, _, vcc_st, _ = cv2.connectedComponentsWithStats(v_ink, connectivity=8)
                reg_glyphs = 0
                dot_glyphs = 0
                bold_glyphs = 0
                max_ink_span_v = 0
                large_art_px = 0
                solid_blob_px = 0
                total_ink_v = 0
                max_bold_dim_v = max(68, int(max(vw_v, vh_v) * 0.075))
                max_art_span_v = max(85, int(max(vw_v, vh_v) * 0.095))
                for k_cc in range(1, vn_cc):
                    gw_v = int(vcc_st[k_cc, cv2.CC_STAT_WIDTH])
                    gh_v = int(vcc_st[k_cc, cv2.CC_STAT_HEIGHT])
                    ga_v = int(vcc_st[k_cc, cv2.CC_STAT_AREA])
                    if ga_v >= 8:
                        max_ink_span_v = max(max_ink_span_v, gw_v, gh_v)
                        total_ink_v += ga_v
                        if gw_v > max_art_span_v or gh_v > max_art_span_v:
                            large_art_px += ga_v
                        if gw_v >= 28 and gh_v >= 28 and ga_v >= 900 and (ga_v / float(max(1, gw_v * gh_v))) >= 0.60:
                            solid_blob_px += ga_v
                    if 3 <= gw_v <= 40 and 3 <= gh_v <= 42 and ga_v >= 8:
                        reg_glyphs += 1
                    elif 2 <= gw_v <= 5 and 2 <= gh_v <= 5 and 4 <= ga_v <= 16:
                        dot_glyphs += 1
                    elif (
                        (not is_pastel_pass)
                        and 16 <= gw_v <= max_bold_dim_v
                        and 16 <= gh_v <= max_bold_dim_v
                        and 220 <= ga_v <= int(max_bold_dim_v * max_bold_dim_v * 0.72)
                        and (max(gw_v, gh_v) / float(max(1, min(gw_v, gh_v)))) <= 2.2
                        and 0.22 <= (ga_v / float(max(1, gw_v * gh_v))) <= 0.62
                    ):
                        bold_glyphs += 1
                glyph_count = reg_glyphs + dot_glyphs + bold_glyphs
                is_bold_display_oval = (
                    (not is_pastel_pass)
                    and bold_glyphs >= 2
                    and rect_fill >= 0.68
                    and solidity >= 0.82
                    and ink_density >= 0.045
                    and max_ink_span_v <= max_bold_dim_v
                )
                is_dense_bold_bubble = (
                    (not is_pastel_pass)
                    and ink_density >= 0.085
                    and glyph_count >= 6
                    and solidity >= 0.86
                    and max_ink_span_v <= 75
                )
                # v33: Compact enclosed 1-2 char exclamation oval (`あ`, `みっ`, `えっ`, `は？`) verified by >=90% dark rim
                is_compact_excl_oval = False
                if (
                    (not is_pastel_pass)
                    and filled_area < 750
                    and rect_fill >= 0.68
                    and solidity >= 0.88
                    and ink_density >= 0.075
                    and 1 <= glyph_count <= 2
                    and 8 <= max_ink_span_v <= 36
                ):
                    if _compute_vis_boundary_enclosure_cv2(filled_crop, cx1, cy1, cx2, cy2, sw, sh, vis_gray, vis_chroma) >= 0.90:
                        is_compact_excl_oval = True
                gly_per_k = glyph_count / float(max(1, filled_area)) * 1000.0
                # v33: Scalloped thought-cloud verification (`(すいちゃん…)`) — requires >=88% dark outline + crisp compact glyphs
                if is_scalloped_dot_cloud:
                    enc_ratio = _compute_vis_boundary_enclosure_cv2(filled_crop, cx1, cy1, cx2, cy2, sw, sh, vis_gray, vis_chroma)
                    if not (enc_ratio >= 0.94 and glyph_count >= 6 and max_ink_span_v <= 28 and gly_per_k >= 22.0 and ink_density >= 0.08):
                        continue
                elif is_thought_cloud_cand:
                    enc_ratio = _compute_vis_boundary_enclosure_cv2(filled_crop, cx1, cy1, cx2, cy2, sw, sh, vis_gray, vis_chroma)
                    if not (enc_ratio >= 0.88 and glyph_count >= 4 and max_ink_span_v <= 32 and gly_per_k >= 5.5):
                        continue
                elif is_thin_small_oval:
                    enc_ratio = _compute_vis_boundary_enclosure_cv2(filled_crop, cx1, cy1, cx2, cy2, sw, sh, vis_gray, vis_chroma)
                    if not (enc_ratio >= 0.92 and glyph_count >= 2 and max_ink_span_v <= 36):
                        continue
                if is_secondary_pass and not is_pastel_pass:
                    if rect_fill < 0.70 or glyph_count < 8 or max_ink_span_v > 40:
                        continue
                min_glyphs = 1 if is_compact_excl_oval else (2 if (is_bold_display_oval or is_thin_small_oval) else (6 if (rect_fill < 0.62 or solidity < 0.86) else 3))
                if glyph_count < min_glyphs:
                    continue
                # Anti-Face / Anti-Hair-Gap Guard for irregular low-rect_fill (< 0.65) white shapes:
                if (not is_pastel_pass) and (not is_dense_bold_bubble) and (not is_thought_cloud_cand) and rect_fill < 0.65 and (gly_per_k < 8.5 or max_ink_span_v > 75):
                    continue
                if (
                    (not is_pastel_pass)
                    and (not is_dense_bold_bubble)
                    and (not is_bold_display_oval)
                    and (not is_compact_excl_oval)
                    and filled_area > int(sw * sh * 0.035)
                    and (rect_fill < 0.70 or solidity < 0.88)
                    and gly_per_k < 8.0
                ):
                    continue
                # v32 Anti-White-Panel Guard: rejects rectangular manga panels (high rect_fill/solidity)
                # containing large connected artwork (> max_art_span_v) and sparse text glyphs
                if not is_pastel_pass:
                    large_art_ratio = large_art_px / float(max(1, total_ink_v))
                    if (
                        filled_area > int(sw * sh * 0.08)
                        and max_ink_span_v > max_art_span_v
                        and (gly_per_k < 5.5 or large_art_ratio >= 0.30)
                    ):
                        continue
                    if (
                        filled_area > int(sw * sh * 0.04)
                        and max_ink_span_v > max(120, int(max(vw_v, vh_v) * 0.14))
                        and large_art_ratio >= 0.45
                    ):
                        continue
                    # v43 Anti-Skull / Solid-Art-Blob Guard & Low-Solidity Collar Guard:
                    if (not is_bold_display_oval) and (solid_blob_px / float(max(1, total_ink_v))) >= 0.65 and reg_glyphs < 8:
                        continue
                    if (not is_thought_cloud_cand) and rect_fill < 0.60 and solidity < 0.74:
                        continue

        # Seal concave rim-kanji bays ONLY AFTER passing all validation guards (keeps Page 3 調子乗/思 inside mask!)
        final_mask = _close_rim_bays_cv2(filled_crop, gentle=(not is_pastel_pass))
        # v48: When a compact scalloped bubble-dot cloud was split by thin kanji strokes (e.g. Page 26 `強い…`),
        # union any immediately adjacent companion white lobe inside the same cloud so the top kanji erases cleanly!
        if is_scalloped_dot_cloud:
            pad_y = max(12, int(round(ch * 0.65)))
            sy1, sy2 = max(0, cy1 - pad_y), min(sh, cy2 + pad_y)
            sx1, sx2 = max(0, cx1 - 3), min(sw, cx2 + 3)
            sib_lbls = np.unique(labels[sy1:sy2, sx1:sx2])
            sib_boxes = [(cx1, cy1, cx2, cy2, final_mask)]
            for sl in sib_lbls:
                sl_i = int(sl)
                if sl_i <= 0 or sl_i == lbl or sl_i in margin_lbls:
                    continue
                scx1 = int(stats[sl_i, cv2.CC_STAT_LEFT])
                scy1 = int(stats[sl_i, cv2.CC_STAT_TOP])
                scw = int(stats[sl_i, cv2.CC_STAT_WIDTH])
                sch = int(stats[sl_i, cv2.CC_STAT_HEIGHT])
                sca = int(stats[sl_i, cv2.CC_STAT_AREA])
                scx2, scy2 = scx1 + scw, scy1 + sch
                if sca < 25 or sca > filled_area or scw > cw + 6 or sch > ch:
                    continue
                ov_sx = max(0, min(cx2, scx2) - max(cx1, scx1))
                gap_sy = max(0, max(cy1, scy1) - min(cy2, scy2))
                if (ov_sx / float(max(1, min(cw, scw)))) < 0.60 or gap_sy > 4:
                    continue
                sm_crop = np.where(labels[scy1:scy2, scx1:scx2] == sl_i, np.uint8(255), np.uint8(0))
                if int(np.count_nonzero(sm_crop & already_covered[scy1:scy2, scx1:scx2])) > sca * 0.25:
                    continue
                sm_filled = _close_rim_bays_cv2(_fill_mask_holes_cv2(sm_crop), gentle=True)
                sib_boxes.append((scx1, scy1, scx2, scy2, sm_filled))
            if len(sib_boxes) > 1:
                nx1 = min(b[0] for b in sib_boxes)
                ny1 = min(b[1] for b in sib_boxes)
                nx2 = max(b[2] for b in sib_boxes)
                ny2 = max(b[3] for b in sib_boxes)
                merged_m = np.zeros((ny2 - ny1, nx2 - nx1), dtype=np.uint8)
                for bx1, by1, bx2, by2, bm in sib_boxes:
                    merged_m[by1 - ny1 : by2 - ny1, bx1 - nx1 : bx2 - nx1] |= bm
                final_mask = _close_rim_bays_cv2(_fill_mask_holes_cv2(merged_m), gentle=True)
                cx1, cy1, cx2, cy2 = nx1, ny1, nx2, ny2
        already_covered[cy1:cy2, cx1:cx2] |= final_mask
        bbox_norm = [
            int(round((cy1 / float(sh)) * 1000.0)),
            int(round((cx1 / float(sw)) * 1000.0)),
            int(round((cy2 / float(sh)) * 1000.0)),
            int(round((cx2 / float(sw)) * 1000.0)),
        ]
        found.append({
            "bbox_norm": bbox_norm,
            "mask_np": final_mask,
            "rect_fill": rect_fill,
            "solidity": solidity,
            "glyph_count": glyph_count,
            "is_dark": False,
            "is_pastel": bool(is_pastel_pass),
        })

    return found


def _recover_tiny_exclamation_ovals_cv2(
    white_bin_base: "np.ndarray",
    small_chroma: "np.ndarray",
    vis_gray: "np.ndarray",
    vis_chroma: "np.ndarray",
    sw: int,
    sh: int,
    already_covered: "np.ndarray",
) -> list[dict]:
    """
    Pass A1b (v26 — Full-Vis-Res Tiny Enclosed Exclamation Oval Recovery):
    Runs directly on `vis_gray` (~1120px) so tiny 1-3 character speech ovals (`ん？`, `くっ`,
    `ありゃ`, `あっ`, `はっ`) are never split in half by bold interior kanji on the 360px grid,
    locking them to pixel-exact SoM CV badges.
    Strictly guarded by size (`20..76 x 22..84`, `fa 500..3000`), convexity (`sol >= 0.90`,
    `rf >= 0.72`), pure white interior (`in_w >= 0.62`), dark/gray outer rim (`r9<135 >= 0.36`,
    `r9<175 >= 0.60`), and `>= 2` crisp compact black glyphs with zero large art blobs.
    """
    found: list[dict] = []
    vh, vw = vis_gray.shape[:2]
    cov_vis = (
        cv2.resize(already_covered, (vw, vh), interpolation=cv2.INTER_NEAREST)
        if np.any(already_covered)
        else np.zeros((vh, vw), dtype=np.uint8)
    )

    w_bin = np.where((vis_gray >= 225) & (vis_chroma <= 18), np.uint8(255), np.uint8(0))
    nl, lbls, st, _ = cv2.connectedComponentsWithStats(w_bin, connectivity=4)
    if nl <= 1:
        return found

    for lbl in range(1, nl):
        bx = int(st[lbl, cv2.CC_STAT_LEFT])
        by = int(st[lbl, cv2.CC_STAT_TOP])
        bw = int(st[lbl, cv2.CC_STAT_WIDTH])
        bh = int(st[lbl, cv2.CC_STAT_HEIGHT])
        ba = int(st[lbl, cv2.CC_STAT_AREA])
        if not (20 <= bw <= 76 and 22 <= bh <= 84 and 300 <= ba <= 2600):
            continue
        if bx <= 4 or by <= 4 or (bx + bw) >= vw - 4 or (by + bh) >= vh - 4:
            continue
        if (max(bw, bh) / float(max(1, min(bw, bh)))) > 2.2:
            continue

        cc = np.where(lbls[by : by + bh, bx : bx + bw] == lbl, np.uint8(255), np.uint8(0))
        if int(np.count_nonzero(cc & cov_vis[by : by + bh, bx : bx + bw])) > ba * 0.20:
            continue

        fc = _fill_mask_holes_cv2(cc)
        fa = int(np.count_nonzero(fc))
        ha = int(np.count_nonzero((fc > 0) & (cc == 0)))
        if not (500 <= fa <= 3000) or ha < 30:
            continue

        rf = fa / float(max(1, bw * bh))
        if rf < 0.72:
            continue

        cnts, _ = cv2.findContours(fc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        mc = max(cnts, key=cv2.contourArea)
        sol = cv2.contourArea(mc) / max(1.0, cv2.contourArea(cv2.convexHull(mc)))
        if sol < 0.90:
            continue

        # Surrounding rim: accept EITHER 9x9 gray/dark panel surround OR tight 5x5 dark oval outline
        # on a white panel (catches thin-bordered tiny ovals like Page 6 `は、はい。` with sol>=0.95)!
        py1, px1 = max(0, by - 7), max(0, bx - 7)
        py2, px2 = min(vh, by + bh + 7), min(vw, bx + bw + 7)
        vfm = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        vfm[by - py1 : by + bh - py1, bx - px1 : bx + bw - px1] = fc
        vring5 = cv2.dilate(vfm, _CV2_K5, iterations=1) - vfm
        vring9 = cv2.dilate(vfm, _CV2_K9, iterations=1) - vfm
        r5_cnt = float(max(1, int(np.count_nonzero(vring5))))
        r9_cnt = float(max(1, int(np.count_nonzero(vring9))))
        r5_165 = float(
            np.count_nonzero((vring5 > 0) & (vis_gray[py1:py2, px1:px2] < 165) & (vis_chroma[py1:py2, px1:px2] < 40))
        ) / r5_cnt
        r9_135 = float(np.count_nonzero((vring9 > 0) & (vis_gray[py1:py2, px1:px2] < 135))) / r9_cnt
        r9_175 = float(np.count_nonzero((vring9 > 0) & (vis_gray[py1:py2, px1:px2] < 175))) / r9_cnt
        if not ((r9_135 >= 0.36 and r9_175 >= 0.60) or (r5_165 >= 0.58 and sol >= 0.95 and rf >= 0.76)):
            continue

        vin = cv2.erode(fc, _CV2_K5, iterations=1)
        if not np.any(vin):
            continue
        vg_s = vis_gray[by : by + bh, bx : bx + bw]
        vc_s = vis_chroma[by : by + bh, bx : bx + bw]
        in_w = float(np.count_nonzero((vin > 0) & (vg_s >= 225) & (vc_s <= 18))) / float(max(1, int(np.count_nonzero(vin))))
        if in_w < 0.62:
            continue

        v_ink = np.where((vin > 0) & (vg_s < 135) & (vc_s < 28), np.uint8(255), np.uint8(0))
        vn, _, vst, _ = cv2.connectedComponentsWithStats(v_ink, connectivity=8)
        gly = sum(
            1
            for k in range(1, vn)
            if (3 <= int(vst[k, cv2.CC_STAT_WIDTH]) <= 28 and 3 <= int(vst[k, cv2.CC_STAT_HEIGHT]) <= 30 and int(vst[k, cv2.CC_STAT_AREA]) >= 8)
            or (1 <= int(vst[k, cv2.CC_STAT_WIDTH]) <= 6 and 2 <= int(vst[k, cv2.CC_STAT_HEIGHT]) <= 6 and 4 <= int(vst[k, cv2.CC_STAT_AREA]) <= 18)
        )
        big_art = sum(
            1
            for k in range(1, vn)
            if int(vst[k, cv2.CC_STAT_WIDTH]) > int(bw * 0.78)
            or int(vst[k, cv2.CC_STAT_HEIGHT]) > int(bh * 0.65)
        )
        if gly < 2 or big_art > 0:
            continue

        # Mark covered on the 360px grid so later passes don't duplicate it
        sx1 = max(0, int(round((bx / float(vw)) * sw)))
        sy1 = max(0, int(round((by / float(vh)) * sh)))
        sx2 = min(sw, max(sx1 + 1, int(round(((bx + bw) / float(vw)) * sw))))
        sy2 = min(sh, max(sy1 + 1, int(round(((by + bh) / float(vh)) * sh))))
        fc_small = np.where(
            cv2.resize(fc, (sx2 - sx1, sy2 - sy1), interpolation=cv2.INTER_NEAREST) >= 128,
            np.uint8(255),
            np.uint8(0),
        )
        already_covered[sy1:sy2, sx1:sx2] |= fc_small

        bbox_norm = [
            int(round((by / float(vh)) * 1000.0)),
            int(round((bx / float(vw)) * 1000.0)),
            int(round(((by + bh) / float(vh)) * 1000.0)),
            int(round(((bx + bw) / float(vw)) * 1000.0)),
        ]
        found.append({
            "bbox_norm": bbox_norm,
            "mask_np": fc,
            "rect_fill": rf,
            "solidity": sol,
            "glyph_count": int(gly),
            "is_dark": False,
            "is_pastel": False,
        })

    return found


def _recover_gutter_merged_white_bubbles_cv2(
    white_bin_base: "np.ndarray",
    small_gray: "np.ndarray",
    small_chroma: "np.ndarray",
    vis_gray: "np.ndarray",
    vis_chroma: "np.ndarray",
    sw: int,
    sh: int,
    already_covered: "np.ndarray",
    max_area_px: int,
) -> list[dict]:
    """
    Pass A4 (Gutter-Detached White Margin Recovery):
    When a borderless white speech oval inside a dark panel touches a thin white panel gutter
    (<=14px wide), Pass A1 merges it into the giant white page-margin component (`margin_lbls`).
    Opening ONLY the margin component with a 17x17 ellipse (after closing 7x7 kanji holes and
    trimming the 4px page edge) cleanly severs thin panel gutters and recovers the enclosed white
    oval — verified strictly by high solidity (>=0.88), dark surrounding panel (>=55%), and
    full-res 1024px black-ink glyph count (>=5).
    """
    found: list[dict] = []
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(white_bin_base, connectivity=4)
    if num_l <= 1:
        return found

    margin_lbls = _collect_margin_labels_cv2(labels, stats, sw, sh, max_area_px, edge_pad=1)
    margin_ids = [m for m in margin_lbls if m > 0]
    if not margin_ids:
        return found

    margin_mask = np.isin(labels, margin_ids).astype(np.uint8) * 255
    m_filled = cv2.morphologyEx(margin_mask, cv2.MORPH_CLOSE, _CV2_K7)
    m_filled[:4, :] = 0
    m_filled[-4:, :] = 0
    m_filled[:, :4] = 0
    m_filled[:, -4:] = 0
    m_open = cv2.morphologyEx(m_filled, cv2.MORPH_OPEN, _CV2_ELLIPSE_17)

    onl, olbls, ost, _ = cv2.connectedComponentsWithStats(m_open, connectivity=4)
    if onl <= 1:
        return found

    vh_v, vw_v = vis_gray.shape[:2]
    max_w = int(sw * 0.55)
    max_h = int(sh * 0.55)

    for ol in range(1, onl):
        ox1 = int(ost[ol, cv2.CC_STAT_LEFT])
        oy1 = int(ost[ol, cv2.CC_STAT_TOP])
        ow_ = int(ost[ol, cv2.CC_STAT_WIDTH])
        oh_ = int(ost[ol, cv2.CC_STAT_HEIGHT])
        oa = int(ost[ol, cv2.CC_STAT_AREA])
        ox2, oy2 = ox1 + ow_, oy1 + oh_

        if oa < 400 or oa > max_area_px or ow_ > max_w or oh_ > max_h:
            continue

        sub_m = np.where(olbls[oy1:oy2, ox1:ox2] == ol, np.uint8(255), np.uint8(0))
        if int(np.count_nonzero(sub_m & already_covered[oy1:oy2, ox1:ox2])) > oa * 0.20:
            continue

        rf = oa / float(max(1, ow_ * oh_))
        if rf < 0.68:
            continue
        cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        mc = max(cnts, key=cv2.contourArea)
        sol = cv2.contourArea(mc) / max(1.0, cv2.contourArea(cv2.convexHull(mc)))
        if sol < 0.88:
            continue

        # Must be white achromatic interior
        c_sub = small_chroma[oy1:oy2, ox1:ox2]
        c_vals = c_sub[sub_m > 0]
        if c_vals.size == 0 or float(c_vals.mean()) >= 16.0:
            continue

        # Must sit predominantly inside a darker panel (not a blank white margin/corner!)
        px1, py1 = max(0, ox1 - 4), max(0, oy1 - 4)
        px2, py2 = min(sw, ox2 + 4), min(sh, oy2 + 4)
        fm = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        fm[oy1 - py1 : oy2 - py1, ox1 - px1 : ox2 - px1] = sub_m
        oring = cv2.dilate(fm, _CV2_K7, iterations=1) - fm
        dark_border_ratio = float(
            np.count_nonzero((oring > 0) & (small_gray[py1:py2, px1:px2] < 140))
        ) / float(max(1, int(np.count_nonzero(oring))))
        if dark_border_ratio < 0.55:
            continue

        # Must contain real dark achromatic text ink inside eroded interior
        inn = cv2.erode(sub_m, _CV2_K5, iterations=1)
        if not np.any(inn):
            continue
        g_sub = small_gray[oy1:oy2, ox1:ox2]
        blk = int(np.count_nonzero((inn > 0) & (g_sub < 135) & (c_sub < 32)))
        dens = blk / float(max(1, int(np.count_nonzero(inn))))
        if blk < 14 or not (0.015 <= dens <= 0.42):
            continue

        # Full-res (~1024px) compact-glyph count verification
        vy1_v = max(0, int(round((oy1 / float(sh)) * vh_v)))
        vx1_v = max(0, int(round((ox1 / float(sw)) * vw_v)))
        vy2_v = min(vh_v, int(round((oy2 / float(sh)) * vh_v)))
        vx2_v = min(vw_v, int(round((ox2 / float(sw)) * vw_v)))
        if (vx2_v - vx1_v) < 16 or (vy2_v - vy1_v) < 16:
            continue
        vm_full = cv2.resize(sub_m, (vx2_v - vx1_v, vy2_v - vy1_v), interpolation=cv2.INTER_NEAREST)
        v_in = cv2.erode(vm_full, _CV2_K7, iterations=1)
        vg_sub = vis_gray[vy1_v:vy2_v, vx1_v:vx2_v]
        vc_sub = vis_chroma[vy1_v:vy2_v, vx1_v:vx2_v]
        v_ink = np.where((v_in > 0) & (vg_sub < 145) & (vc_sub < 38), np.uint8(255), np.uint8(0))
        vn_cc, _, vcc_st, _ = cv2.connectedComponentsWithStats(v_ink, connectivity=8)
        gly = sum(
            1
            for k_cc in range(1, vn_cc)
            if (3 <= int(vcc_st[k_cc, cv2.CC_STAT_WIDTH]) <= 40 and 3 <= int(vcc_st[k_cc, cv2.CC_STAT_HEIGHT]) <= 42 and int(vcc_st[k_cc, cv2.CC_STAT_AREA]) >= 8)
            or (2 <= int(vcc_st[k_cc, cv2.CC_STAT_WIDTH]) <= 5 and 2 <= int(vcc_st[k_cc, cv2.CC_STAT_HEIGHT]) <= 5 and 4 <= int(vcc_st[k_cc, cv2.CC_STAT_AREA]) <= 16)
        )
        if gly < 5:
            continue

        already_covered[oy1:oy2, ox1:ox2] |= sub_m
        bbox_norm = [
            int(round((oy1 / float(sh)) * 1000.0)),
            int(round((ox1 / float(sw)) * 1000.0)),
            int(round((oy2 / float(sh)) * 1000.0)),
            int(round((ox2 / float(sw)) * 1000.0)),
        ]
        found.append({
            "bbox_norm": bbox_norm,
            "mask_np": sub_m,
            "rect_fill": rf,
            "solidity": sol,
            "glyph_count": gly,
            "is_dark": False,
            "is_pastel": False,
        })

    return found


def _recover_border_gapped_narration_boxes_cv2(
    small_gray: "np.ndarray",
    small_chroma: "np.ndarray",
    vis_gray: "np.ndarray",
    vis_chroma: "np.ndarray",
    sw: int,
    sh: int,
    already_covered: "np.ndarray",
    min_w: int,
    min_h: int,
    max_area_px: int,
) -> list[dict]:
    """
    Pass A4b (v23 — Border-Gapped Rectangular Narration Box Recovery):
    Recovers rectangular narration/caption boxes (e.g. `太った。` overhanging a panel border)
    whose black outline has small 2-8px artistic breaks where panel frames or hair cross it,
    causing Pass A1/A2 to leak into the outer page margin.
    - Extracts strictly straight H/V dark lines (>=16px at ~1024px vis res), downscales to
      the 360px grid, and closes small 5-7px border gaps via `MORPH_CLOSE(_CV2_K7)`.
    - Strictly validated by high rectangularity (`rect_fill >= 0.84`), convexity (`solidity >= 0.86`),
      clean white interior (`mean_chroma < 16.0`), straight dark border enclosure (`>= 65%`),
      and full-res dark text ink (`>= 2` distinct CCs including large display kanji).
    """
    found: list[dict] = []
    vh_v, vw_v = vis_gray.shape[:2]

    vh_dark = np.where((vis_gray < 145) & (vis_chroma < 35), np.uint8(255), np.uint8(0))
    hv_h = cv2.morphologyEx(vh_dark, cv2.MORPH_OPEN, np.ones((1, max(16, int(vw_v * 0.022))), np.uint8))
    hv_v = cv2.morphologyEx(vh_dark, cv2.MORPH_OPEN, np.ones((max(16, int(vh_v * 0.020)), 1), np.uint8))
    hv_lines_vis = cv2.dilate(hv_h | hv_v, _CV2_K3, iterations=1)
    del vh_dark, hv_h, hv_v

    hv_small = cv2.resize(hv_lines_vis, (sw, sh), interpolation=cv2.INTER_AREA)
    del hv_lines_vis
    hv_bin = np.where(hv_small >= 28, np.uint8(255), np.uint8(0))
    hv_sealed = cv2.morphologyEx(hv_bin, cv2.MORPH_CLOSE, _CV2_K7)
    white_a4b = np.where((small_gray >= 232) & (hv_sealed == 0), np.uint8(255), np.uint8(0))

    nl4, lbls4, st4, _ = cv2.connectedComponentsWithStats(white_a4b, connectivity=4)
    if nl4 <= 1:
        return found

    max_w = int(sw * 0.45)
    max_h = int(sh * 0.45)

    for lbl in range(1, nl4):
        cx1 = int(st4[lbl, cv2.CC_STAT_LEFT])
        cy1 = int(st4[lbl, cv2.CC_STAT_TOP])
        cw = int(st4[lbl, cv2.CC_STAT_WIDTH])
        ch = int(st4[lbl, cv2.CC_STAT_HEIGHT])
        ca = int(st4[lbl, cv2.CC_STAT_AREA])
        cx2, cy2 = cx1 + cw, cy1 + ch

        if ca < 240 or ca > max_area_px or cw < min_w or ch < min_h or cw > max_w or ch > max_h:
            continue
        if cx1 <= 1 or cy1 <= 1 or cx2 >= sw - 1 or cy2 >= sh - 1:
            continue

        ccrop = np.where(lbls4[cy1:cy2, cx1:cx2] == lbl, np.uint8(255), np.uint8(0))
        if int(np.count_nonzero(ccrop & already_covered[cy1:cy2, cx1:cx2])) > ca * 0.20:
            continue

        fc = _fill_mask_holes_cv2(ccrop)
        fa = max(1, int(np.count_nonzero(fc)))
        rf = fa / float(max(1, cw * ch))
        if rf < 0.84:
            continue

        cnts, _ = cv2.findContours(fc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        mc = max(cnts, key=cv2.contourArea)
        sol = cv2.contourArea(mc) / max(1.0, cv2.contourArea(cv2.convexHull(mc)))
        if sol < 0.86:
            continue

        c_sub = small_chroma[cy1:cy2, cx1:cx2]
        c_vals = c_sub[fc > 0]
        if c_vals.size == 0 or float(c_vals.mean()) >= 16.0:
            continue

        # Must be surrounded on >= 65% of its perimeter by actual straight dark H/V borders
        px1, py1 = max(0, cx1 - 4), max(0, cy1 - 4)
        px2, py2 = min(sw, cx2 + 4), min(sh, cy2 + 4)
        fm = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        fm[cy1 - py1 : cy2 - py1, cx1 - px1 : cx2 - px1] = fc
        oring = cv2.dilate(fm, _CV2_K7, iterations=1) - fm
        b_rat = float(
            np.count_nonzero((oring > 0) & (hv_bin[py1:py2, px1:px2] > 0))
        ) / float(max(1, int(np.count_nonzero(oring))))
        if b_rat < 0.65:
            continue

        inn = cv2.erode(fc, _CV2_K5, iterations=1)
        if not np.any(inn):
            continue
        g_sub = small_gray[cy1:cy2, cx1:cx2]
        blk = int(np.count_nonzero((inn > 0) & (g_sub < 135) & (c_sub < 32)))
        dens = blk / float(max(1, int(np.count_nonzero(inn))))
        if blk < 12 or not (0.025 <= dens <= 0.42):
            continue

        # Full-res (~1024px) dark-ink check (supports bold display kanji like 太った。 while rejecting art blobs)
        vy1_v = max(0, int(round((cy1 / float(sh)) * vh_v)))
        vx1_v = max(0, int(round((cx1 / float(sw)) * vw_v)))
        vy2_v = min(vh_v, int(round((cy2 / float(sh)) * vh_v)))
        vx2_v = min(vw_v, int(round((cx2 / float(sw)) * vw_v)))
        if (vx2_v - vx1_v) < 16 or (vy2_v - vy1_v) < 16:
            continue
        vm_full = cv2.resize(fc, (vx2_v - vx1_v, vy2_v - vy1_v), interpolation=cv2.INTER_NEAREST)
        v_in = cv2.erode(vm_full, _CV2_K7, iterations=1)
        if not np.any(v_in):
            continue
        vg_sub = vis_gray[vy1_v:vy2_v, vx1_v:vx2_v]
        vc_sub = vis_chroma[vy1_v:vy2_v, vx1_v:vx2_v]
        v_ink = np.where((v_in > 0) & (vg_sub < 140) & (vc_sub < 35), np.uint8(255), np.uint8(0))
        vn_cc, _, vst, _ = cv2.connectedComponentsWithStats(v_ink, connectivity=8)
        bw_v, bh_v = vx2_v - vx1_v, vy2_v - vy1_v
        valid_ccs = sum(
            1
            for k_cc in range(1, vn_cc)
            if int(vst[k_cc, cv2.CC_STAT_AREA]) >= 12
            and int(vst[k_cc, cv2.CC_STAT_WIDTH]) <= int(bw_v * 0.85)
            and int(vst[k_cc, cv2.CC_STAT_HEIGHT]) <= int(bh_v * 0.55)
        )
        if valid_ccs < 2:
            continue

        already_covered[cy1:cy2, cx1:cx2] |= fc
        bbox_norm = [
            int(round((cy1 / float(sh)) * 1000.0)),
            int(round((cx1 / float(sw)) * 1000.0)),
            int(round((cy2 / float(sh)) * 1000.0)),
            int(round((cx2 / float(sw)) * 1000.0)),
        ]
        found.append({
            "bbox_norm": bbox_norm,
            "mask_np": fc,
            "rect_fill": rf,
            "solidity": sol,
            "glyph_count": int(valid_ccs),
            "is_dark": False,
            "is_pastel": False,
            "is_border_gapped": True,
        })

    return found


def _detect_uncovered_flash_and_open_text_cv2(
    vis_gray: "np.ndarray",
    vis_chroma: "np.ndarray",
    already_covered: "np.ndarray",
) -> list[dict]:
    """
    Pass A5 (v23 — Uncovered Radial-Line Flash Bubbles & Borderless White-Center Dialogue):
    Runs strictly on UNCOVERED areas of pages that already have classic enclosed bubbles,
    catching open radial-line flash bubbles (`フラッシュ吹き出し`) whose radiating lines prevent
    Pass A1/A2 from closing a convex contour.
    - Extracts crisp dark achromatic glyphs (`vis_gray <= 115`, `vis_chroma <= 26`) sitting on
      clean pure-white backgrounds (`white_ring >= 0.56`, `color_ring <= 0.12`), rejecting thin
      radial spokes (`aspect > 4.0 & min_dim <= 3`) and large SFX brushstrokes.
    - Groups glyphs with a single tight ellipse kernel (never crossing solid black panel frames)
      and requires `>= 6` glyphs, `w_box >= 0.55`, `w_bg >= 0.80`, `color_box <= 0.08`, and `gly_fill >= 0.050`.
    - Marks detections `is_outlined_text=True, is_flash_or_open_text=True` so Stage 3 erases
      ONLY the interior text glyphs while keeping surrounding radiating flash lines 100% intact!
    """
    vh, vw = vis_gray.shape[:2]
    cov_vis = (
        cv2.dilate(
            cv2.resize(already_covered, (vw, vh), interpolation=cv2.INTER_NEAREST),
            _CV2_K7,
            iterations=1,
        )
        if np.any(already_covered)
        else np.zeros((vh, vw), dtype=np.uint8)
    )

    white_px = (vis_gray >= 230) & (vis_chroma <= 22)
    col_art_px = (vis_chroma >= 28)
    dark_ink = (vis_gray <= 135) & (vis_chroma <= 26)
    white_near = cv2.dilate(white_px.astype(np.uint8), _CV2_K5, iterations=1) > 0
    # v42 Hybrid Pass A5: run normal glyphs on `dark_ink & white_near` (blocks anime eyes/faces/legs!),
    # and run solid `dark_ink` ONLY for giant bold shout kanji (>=28px, area>=420, wr>=0.64, asp<=2.4)!
    cand_norm = np.where(dark_ink & white_near & (cov_vis == 0), np.uint8(255), np.uint8(0))
    if not np.any(cand_norm):
        return []

    g_scale = max(vw, vh) / 1024.0
    max_gw = int(round(34 * g_scale))
    max_gh = int(round(38 * g_scale))
    max_ga = int(round(520 * g_scale * g_scale))
    max_bgw = int(round(88 * g_scale))
    max_bgh = int(round(92 * g_scale))
    max_bga = int(round(3600 * g_scale * g_scale))
    min_giant_dim = int(round(22 * g_scale))
    min_giant_area = int(round(180 * g_scale * g_scale))
    hi_giant_area = int(round(420 * g_scale * g_scale))

    glyph_mask = np.zeros((vh, vw), dtype=np.uint8)
    n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(cand_norm, connectivity=8)
    for k in range(1, n_cc):
        x1 = int(st[k, cv2.CC_STAT_LEFT])
        y1 = int(st[k, cv2.CC_STAT_TOP])
        gw = int(st[k, cv2.CC_STAT_WIDTH])
        gh = int(st[k, cv2.CC_STAT_HEIGHT])
        ga = int(st[k, cv2.CC_STAT_AREA])
        is_char = (3 <= gw <= max_gw and 3 <= gh <= max_gh and 8 <= ga <= max_ga)
        is_bold_char = (
            14 <= gw <= max_bgw
            and 14 <= gh <= max_bgh
            and 150 <= ga <= max_bga
            and (max(gw, gh) / float(max(1, min(gw, gh)))) <= 2.4
            and (ga / float(max(1, gw * gh))) >= 0.22
        )
        is_punct = (2 <= gw <= 8 and 2 <= gh <= 8 and 4 <= ga <= 36)
        if not (is_char or is_bold_char or is_punct):
            continue
        if (max(gw, gh) / float(max(1, min(gw, gh)))) > 4.0 and min(gw, gh) <= 3:
            continue
        px1, py1 = max(0, x1 - 4), max(0, y1 - 4)
        px2, py2 = min(vw, x1 + gw + 4), min(vh, y1 + gh + 4)
        sc = (lbls[py1:py2, px1:px2] == k).astype(np.uint8)
        ring = cv2.dilate(sc, _CV2_K7, iterations=1) - sc
        rcnt = float(max(1, int(np.count_nonzero(ring))))
        wr = int(np.count_nonzero((ring > 0) & white_px[py1:py2, px1:px2])) / rcnt
        cr = int(np.count_nonzero((ring > 0) & col_art_px[py1:py2, px1:px2])) / rcnt
        if wr >= 0.56 and cr <= 0.12:
            glyph_mask[py1:py2, px1:px2][sc > 0] = 255

    cand_solid = np.where(dark_ink & (cov_vis == 0), np.uint8(255), np.uint8(0))
    n_sc, slbls, sst, _ = cv2.connectedComponentsWithStats(cand_solid, connectivity=8)
    for k in range(1, n_sc):
        x1 = int(sst[k, cv2.CC_STAT_LEFT])
        y1 = int(sst[k, cv2.CC_STAT_TOP])
        gw = int(sst[k, cv2.CC_STAT_WIDTH])
        gh = int(sst[k, cv2.CC_STAT_HEIGHT])
        ga = int(sst[k, cv2.CC_STAT_AREA])
        if not (
            (gw >= min_giant_dim or gh >= min_giant_dim)
            and 16 <= gw <= max_bgw
            and 16 <= gh <= max_bgh
            and min_giant_area <= ga <= max_bga
            and (max(gw, gh) / float(max(1, min(gw, gh)))) <= 2.4
            and (ga / float(max(1, gw * gh))) >= 0.22
        ):
            continue
        px1, py1 = max(0, x1 - 4), max(0, y1 - 4)
        px2, py2 = min(vw, x1 + gw + 4), min(vh, y1 + gh + 4)
        sc = (slbls[py1:py2, px1:px2] == k).astype(np.uint8)
        ring = cv2.dilate(sc, _CV2_K7, iterations=1) - sc
        rcnt = float(max(1, int(np.count_nonzero(ring))))
        wr = int(np.count_nonzero((ring > 0) & white_px[py1:py2, px1:px2])) / rcnt
        cr = int(np.count_nonzero((ring > 0) & col_art_px[py1:py2, px1:px2])) / rcnt
        req_wr_s = 0.64 if ga >= hi_giant_area else 0.72
        if wr >= req_wr_s and cr <= 0.10:
            glyph_mask[py1:py2, px1:px2][sc > 0] = 255

    if not np.any(glyph_mask):
        return []

    # Barrier mask of solid black panel borders so clusters never bridge across neighboring panels
    panel_dark = np.where((vis_gray <= 85) & (vis_chroma <= 25), np.uint8(255), np.uint8(0))
    solid_dark = cv2.dilate(cv2.morphologyEx(panel_dark, cv2.MORPH_OPEN, np.ones((12, 12), np.uint8)), _CV2_K3, iterations=1)
    p_h = cv2.morphologyEx(panel_dark, cv2.MORPH_OPEN, np.ones((1, max(45, int(vw * 0.08))), np.uint8))
    p_v = cv2.morphologyEx(panel_dark, cv2.MORPH_OPEN, np.ones((max(45, int(vh * 0.06)), 1), np.uint8))
    w_gut_a5 = np.where((vis_gray >= 230) & (vis_chroma <= 22), np.uint8(255), np.uint8(0))
    gw_h_a5 = cv2.dilate(cv2.morphologyEx(w_gut_a5, cv2.MORPH_OPEN, np.ones((1, max(45, int(vw * 0.08))), np.uint8)), np.ones((9, 1), np.uint8), iterations=1)
    gw_v_a5 = cv2.dilate(cv2.morphologyEx(w_gut_a5, cv2.MORPH_OPEN, np.ones((max(45, int(vh * 0.06)), 1), np.uint8)), np.ones((1, 9), np.uint8), iterations=1)
    p_borders = cv2.dilate(((p_h | p_v) & cv2.bitwise_not(solid_dark)) | (p_h & gw_h_a5) | (p_v & gw_v_a5), _CV2_K3, iterations=1)
    del panel_dark, solid_dark, p_h, p_v, w_gut_a5, gw_h_a5, gw_v_a5

    k_grp = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (max(19, int(vw * 0.028)) | 1, max(25, int(vh * 0.036)) | 1),
    )
    grp = cv2.dilate(glyph_mask, k_grp, iterations=1)
    grp[p_borders > 0] = 0
    grp[cov_vis > 0] = 0

    gn, glbls, gst, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    found: list[dict] = []
    for k in range(1, gn):
        gx1 = int(gst[k, cv2.CC_STAT_LEFT])
        gy1 = int(gst[k, cv2.CC_STAT_TOP])
        gw = int(gst[k, cv2.CC_STAT_WIDTH])
        gh = int(gst[k, cv2.CC_STAT_HEIGHT])
        gx2, gy2 = gx1 + gw, gy1 + gh

        sub_g = glyph_mask[gy1:gy2, gx1:gx2] & ((glbls[gy1:gy2, gx1:gx2] == k).astype(np.uint8) * 255)
        n_gly, _ = cv2.connectedComponents(sub_g, connectivity=8)
        n_gly -= 1
        if n_gly < 6:
            continue

        ys, xs = np.nonzero(sub_g)
        if ys.size == 0:
            continue
        tx1 = max(0, gx1 + int(xs.min()) - 8)
        ty1 = max(0, gy1 + int(ys.min()) - 8)
        tx2 = min(vw, gx1 + int(xs.max()) + 9)
        ty2 = min(vh, gy1 + int(ys.max()) + 9)
        tw, th = tx2 - tx1, ty2 - ty1
        if tw < 20 or th < 26 or (tw * th) > int(vw * vh * 0.22):
            continue
        if float(np.count_nonzero(cov_vis[ty1:ty2, tx1:tx2])) / float(max(1, tw * th)) >= 0.20:
            continue

        sg = vis_gray[ty1:ty2, tx1:tx2]
        sc_ = vis_chroma[ty1:ty2, tx1:tx2]
        w_cnt = int(np.count_nonzero((sg >= 225) & (sc_ <= 24)))
        non_ink_cnt = max(1, int(np.count_nonzero(sg >= 150)))
        w_box = float(w_cnt) / float(max(1, sg.size))
        w_bg = float(w_cnt) / float(non_ink_cnt)
        c_box = float(np.count_nonzero(sc_ >= 28)) / float(max(1, sc_.size))
        gly_fill = float(np.count_nonzero(sub_g)) / float(max(1, tw * th))
        mid_art = float(np.count_nonzero((sg >= 120) & (sg <= 215))) / float(max(1, sg.size))
        # v30/v35/v46/v47: Solid black printed-ink purity & screentone-art guard (rejects light-gray hollow SFX
        # and shaded anime/manga skin/wing artwork [mid_art > 0.20, dk_pur < 0.55] while preserving crisp jet-black
        # sparkle/speedline dialogue columns [dk_pur >= 0.60] on Pages 6, 8, 22, and 31!)
        dk135_cnt = int(np.count_nonzero((sg <= 135) & (sc_ <= 26)))
        dk65_cnt = int(np.count_nonzero((sg <= 65) & (sc_ <= 26)))
        dk_pur = dk65_cnt / float(max(1, dk135_cnt))
        if dk_pur < 0.45 or (mid_art > 0.20 and dk_pur < 0.55):
            continue
        is_tall_clean_col = (mid_art <= 0.28 and dk_pur >= 0.62 and n_gly >= 9 and w_box >= 0.53 and w_bg >= 0.65 and gly_fill >= 0.055 and th >= int(tw * 2.00))
        is_dense_sparkle = ((mid_art <= 0.25 and dk_pur >= 0.68 and n_gly >= 14 and w_box >= 0.50 and gly_fill >= 0.058 and th >= int(tw * 1.65)) or is_tall_clean_col)
        is_sparkle_col = (n_gly >= 8 and th >= int(tw * 1.15) and w_box >= 0.42 and w_bg >= 0.58 and (mid_art <= 0.18 or is_dense_sparkle))
        if c_box > 0.08 or gly_fill < 0.038 or not ((w_box >= 0.55 and w_bg >= 0.78) or is_sparkle_col):
            continue

        ms_w = max(8, min(96, tw // 2))
        ms_h = max(8, min(96, th // 2))
        mask_np = np.full((ms_h, ms_w), 255, dtype=np.uint8)
        bbox_norm = [
            int(round((ty1 / float(vh)) * 1000.0)),
            int(round((tx1 / float(vw)) * 1000.0)),
            int(round((ty2 / float(vh)) * 1000.0)),
            int(round((tx2 / float(vw)) * 1000.0)),
        ]
        found.append({
            "bbox_norm": bbox_norm,
            "mask_np": mask_np,
            "rect_fill": 0.92,
            "solidity": 0.96,
            "glyph_count": int(n_gly),
            "is_dark": False,
            "is_pastel": False,
            "is_outlined_text": True,
            "is_flash_or_open_text": True,
        })

    # v44: Merge horizontally adjacent Pass A5 starburst columns sharing pure-white interior
    # (no black panel border between them; prevents split columns like Page 22 leaving half un-erased!)
    if len(found) >= 2:
        max_hgap = max(28, int(round(vw * 0.045)))
        changed = True
        while changed and len(found) >= 2:
            changed = False
            found.sort(key=lambda d: (d["bbox_norm"][1], d["bbox_norm"][0]))
            for i_f in range(len(found)):
                for j_f in range(i_f + 1, len(found)):
                    b1, b2 = found[i_f]["bbox_norm"], found[j_f]["bbox_norm"]
                    ay1, ax1, ay2, ax2 = int(b1[0] * vh / 1000), int(b1[1] * vw / 1000), int(b1[2] * vh / 1000), int(b1[3] * vw / 1000)
                    by1, bx1, by2, bx2 = int(b2[0] * vh / 1000), int(b2[1] * vw / 1000), int(b2[2] * vh / 1000), int(b2[3] * vw / 1000)
                    ov_y = min(ay2, by2) - max(ay1, by1)
                    min_h_pair = max(1, min(ay2 - ay1, by2 - by1))
                    if ov_y < int(min_h_pair * 0.45):
                        continue
                    h_gap = bx1 - ax2 if bx1 >= ax2 else (ax1 - bx2 if ax1 >= bx2 else 0)
                    if h_gap > max_hgap:
                        continue
                    nx1, ny1, nx2, ny2 = min(ax1, bx1), min(ay1, by1), max(ax2, bx2), max(ay2, by2)
                    if ((nx2 - nx1) * (ny2 - ny1)) > int(vw * vh * 0.22):
                        continue
                    gy_lo, gy_hi = max(ay1, by1), min(ay2, by2)
                    gx_lo, gx_hi = min(ax2, bx2), max(ax1, bx1)
                    if gx_hi > gx_lo and gy_hi > gy_lo:
                        if np.any(p_borders[gy_lo:gy_hi, gx_lo:gx_hi] > 0) or np.any(cov_vis[gy_lo:gy_hi, gx_lo:gx_hi] > 0):
                            continue
                        gap_g = vis_gray[gy_lo:gy_hi, gx_lo:gx_hi]
                        gap_c = vis_chroma[gy_lo:gy_hi, gx_lo:gx_hi]
                        if (float(np.count_nonzero((gap_g >= 220) & (gap_c <= 26))) / float(max(1, gap_g.size))) < 0.75:
                            continue
                    mw_m = max(8, min(96, (nx2 - nx1) // 2))
                    mh_m = max(8, min(96, (ny2 - ny1) // 2))
                    found[i_f]["bbox_norm"] = [
                        int(round((ny1 / float(vh)) * 1000.0)),
                        int(round((nx1 / float(vw)) * 1000.0)),
                        int(round((ny2 / float(vh)) * 1000.0)),
                        int(round((nx2 / float(vw)) * 1000.0)),
                    ]
                    found[i_f]["mask_np"] = np.full((mh_m, mw_m), 255, dtype=np.uint8)
                    found[i_f]["glyph_count"] = int(found[i_f]["glyph_count"]) + int(found[j_f]["glyph_count"])
                    found.pop(j_f)
                    changed = True
                    break
                if changed:
                    break

    return found


def _detect_uncovered_white_halo_whispers_cv2(
    vis_gray: "np.ndarray",
    vis_chroma: "np.ndarray",
    already_covered: "np.ndarray",
    existing_detected: list[dict],
    is_color: bool = True,
) -> list[dict]:
    """
    Pass A5b (v28 — Uncovered White-Halo Outlined Whisper & Caption Recovery):
    Runs strictly on UNCOVERED non-white panel regions of manga pages that already have classic
    enclosed bubbles, locking borderless white-outlined side-whispers and narrations
    (e.g. `まずっ`, `ゲヘナの…？`, `ハァ…`, `あとで先生に報告だ。`, `セリカちゃんの言った通りになったなぁ。`)
    directly to pixel-exact SoM CV badges so vision models never drift `box_2d` onto nearby
    shoulders/hair or drop narrow single-column whispers.
    Uses local-contrast `medianBlur(21)` white-halo detection (`vg >= 182 & vc <= 32 & vg >= loc_bg + 22`)
    paired with crisp dark achromatic text cores (`vg <= 125 & vc <= 34 & vg <= loc_bg - 6`,
    `w_in >= 0.37`, `g_min <= 75`), panel-border barriers, and `>= 3` glyphs (`>= 2` substantial CCs).
    """
    vh, vw = vis_gray.shape[:2]
    cov_vis = (
        cv2.dilate(
            cv2.resize(already_covered, (vw, vh), interpolation=cv2.INTER_NEAREST),
            _CV2_K7,
            iterations=1,
        )
        if np.any(already_covered)
        else np.zeros((vh, vw), dtype=np.uint8)
    )
    # Unmask ONLY pitch-black-surrounded tiny white specks (<0.45% page, <=3 glyphs) so a tiny
    # white kana cutout inside a dark cloud never blocks Pass A5b on the full dark cloud!
    for d in existing_detected:
        y1n, x1n, y2n, x2n = d["bbox_norm"]
        dy1 = max(0, int(y1n * vh / 1000.0) - 4)
        dy2 = min(vh, int(y2n * vh / 1000.0) + 4)
        dx1 = max(0, int(x1n * vw / 1000.0) - 4)
        dx2 = min(vw, int(x2n * vw / 1000.0) + 4)
        if (
            (not d.get("is_dark"))
            and (not d.get("is_halo_whisper"))
            and ((y2n - y1n) * (x2n - x1n)) < 4500
        ):
            sy1_p, sy2_p = max(0, dy1 - 14), min(vh, dy2 + 14)
            sx1_p, sx2_p = max(0, dx1 - 14), min(vw, dx2 + 14)
            _sur = vis_gray[sy1_p:sy2_p, sx1_p:sx2_p]
            if _sur.size >= 64 and float(np.percentile(_sur, 25)) <= 40.0 and float(np.median(_sur)) <= 90.0:
                cov_vis[dy1:dy2, dx1:dx2] = 0
                continue
        cov_vis[dy1:dy2, dx1:dx2] = 255

    # Panel border barrier so whisper clusters never cross black panel frames
    p_dk = np.where((vis_gray <= 85) & (vis_chroma <= 25), np.uint8(255), np.uint8(0))
    solid_dark_b = cv2.dilate(cv2.morphologyEx(p_dk, cv2.MORPH_OPEN, np.ones((12, 12), np.uint8)), _CV2_K3, iterations=1)
    p_h = cv2.morphologyEx(p_dk, cv2.MORPH_OPEN, np.ones((1, max(45, int(vw * 0.08))), np.uint8))
    p_v = cv2.morphologyEx(p_dk, cv2.MORPH_OPEN, np.ones((max(45, int(vh * 0.06)), 1), np.uint8))
    w_gut_b = np.where((vis_gray >= 230) & (vis_chroma <= 22), np.uint8(255), np.uint8(0))
    gw_h_b = cv2.dilate(cv2.morphologyEx(w_gut_b, cv2.MORPH_OPEN, np.ones((1, max(45, int(vw * 0.08))), np.uint8)), np.ones((9, 1), np.uint8), iterations=1)
    gw_v_b = cv2.dilate(cv2.morphologyEx(w_gut_b, cv2.MORPH_OPEN, np.ones((max(45, int(vh * 0.06)), 1), np.uint8)), np.ones((1, 9), np.uint8), iterations=1)
    p_bar = cv2.dilate(((p_h | p_v) & cv2.bitwise_not(solid_dark_b)) | (p_h & gw_h_b) | (p_v & gw_v_b), _CV2_K3, iterations=1)
    del p_dk, solid_dark_b, p_h, p_v, w_gut_b, gw_h_b, gw_v_b

    g_scale_b = max(1.0, vh / 1024.0)
    med_k_b = int(round(21 * g_scale_b)) | 1
    loc_bg = cv2.medianBlur(vis_gray, med_k_b)
    halo_px = (
        (vis_gray >= 182)
        & (vis_chroma <= 32)
        & (vis_gray.astype(np.int16) >= loc_bg.astype(np.int16) + 22)
    )
    dk_px = (
        (vis_gray <= 125)
        & (vis_chroma <= 34)
        & (
            (vis_gray.astype(np.int16) <= loc_bg.astype(np.int16) - 6)
            | ((loc_bg <= 40) & (vis_gray <= 65))
        )
    )
    if not np.any(halo_px) or not np.any(dk_px):
        return []

    cand = np.where(
        dk_px & (cv2.dilate(halo_px.astype(np.uint8), _CV2_K5, iterations=1) > 0) & (cov_vis == 0) & (p_bar == 0),
        np.uint8(255),
        np.uint8(0),
    )
    if not np.any(cand):
        return []

    n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    if n_cc <= 1:
        return []

    max_gw_b = int(round((28 if is_color else 44) * g_scale_b))
    max_ga_b = int(round((260 if is_color else 780) * g_scale_b * g_scale_b))
    gly_m = np.zeros((vh, vw), dtype=np.uint8)
    gly_stats: list[tuple[int, int, float, float]] = []
    for k in range(1, n_cc):
        x1 = int(st[k, cv2.CC_STAT_LEFT])
        y1 = int(st[k, cv2.CC_STAT_TOP])
        gw = int(st[k, cv2.CC_STAT_WIDTH])
        gh = int(st[k, cv2.CC_STAT_HEIGHT])
        ga = int(st[k, cv2.CC_STAT_AREA])
        if not (2 <= gw <= max_gw_b and 2 <= gh <= max_gw_b and 3 <= ga <= max_ga_b):
            continue
        if (max(gw, gh) / float(max(1, min(gw, gh)))) > 4.2 and min(gw, gh) <= 2:
            continue
        px1, py1 = max(0, x1 - 4), max(0, y1 - 4)
        px2, py2 = min(vw, x1 + gw + 4), min(vh, y1 + gh + 4)
        sc = (lbls[py1:py2, px1:px2] == k).astype(np.uint8)
        r_in = cv2.dilate(sc, _CV2_K5, iterations=1) - sc
        rc = float(max(1, int(np.count_nonzero(r_in))))
        w_in = int(np.count_nonzero((r_in > 0) & halo_px[py1:py2, px1:px2])) / rc
        c_in = int(np.count_nonzero((r_in > 0) & (vis_chroma[py1:py2, px1:px2] >= 30))) / rc
        g_min = int(vis_gray[py1:py2, px1:px2][sc > 0].min())
        if (w_in >= 0.37 and g_min <= 75) or (w_in >= 0.46 and ga <= 8 and g_min <= 105):
            gly_m[py1:py2, px1:px2][sc > 0] = 255
            gly_stats.append((x1 + gw // 2, y1 + gh // 2, w_in, c_in))

    if not np.any(gly_m):
        return []

    kw_b = int(round((17 if is_color else 25) * g_scale_b)) | 1
    kh_b = int(round(25 * g_scale_b)) | 1
    k_grp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw_b, kh_b))
    grp = cv2.dilate(gly_m, k_grp, iterations=1)
    grp[p_bar > 0] = 0
    grp[cov_vis > 0] = 0

    gn, gl, gst, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
    raw_clusters: list[dict] = []
    for k in range(1, gn):
        gx1 = int(gst[k, cv2.CC_STAT_LEFT])
        gy1 = int(gst[k, cv2.CC_STAT_TOP])
        gw = int(gst[k, cv2.CC_STAT_WIDTH])
        gh = int(gst[k, cv2.CC_STAT_HEIGHT])
        sub_g = gly_m[gy1 : gy1 + gh, gx1 : gx1 + gw] & ((gl[gy1 : gy1 + gh, gx1 : gx1 + gw] == k).astype(np.uint8) * 255)
        n_sg, _, st_sg, _ = cv2.connectedComponentsWithStats(sub_g, connectivity=8)
        ng = n_sg - 1
        is_vert_col = (gh >= int(gw * 1.8) and gw <= int(vw * 0.08))
        is_tall_vert_col = (gh >= int(gw * 2.1) and gw <= int(vw * 0.075))
        min_ng_req = 3 if (is_color or is_tall_vert_col) else (4 if is_vert_col else 8)
        if ng < min_ng_req:
            continue
        big_g = sum(1 for j in range(1, n_sg) if int(st_sg[j, cv2.CC_STAT_AREA]) >= 10)
        if big_g < 2:
            continue

        ys, xs = np.nonzero(sub_g)
        if ys.size == 0:
            continue
        tx1 = max(0, gx1 + int(xs.min()) - 7)
        ty1 = max(0, gy1 + int(ys.min()) - 7)
        tx2 = min(vw, gx1 + int(xs.max()) + 8)
        ty2 = min(vh, gy1 + int(ys.max()) + 8)
        tw, th = tx2 - tx1, ty2 - ty1
        if tw < 14 or th < 14 or (tw * th) > int(vw * vh * 0.08):
            continue
        if float(np.count_nonzero(cov_vis[ty1:ty2, tx1:tx2])) / float(max(1, tw * th)) >= 0.20:
            continue
        gfill = float(np.count_nonzero(sub_g)) / float(max(1, tw * th))
        if gfill < 0.035:
            continue

        # v29: Cluster-level white-halo purity & ring-chroma guards!
        # Eliminates anime hair/collar/desk/tie false positives (avg_w <= 0.47) and colored SFX (`バタ`, c_ring=0.43)
        # while keeping 100% of real white-outlined whispers (avg_w = 0.51..0.64, c_ring <= 0.20)!
        avg_w = 0.0
        cl_pts = [g for g in gly_stats if tx1 <= g[0] <= tx2 and ty1 <= g[1] <= ty2]
        if cl_pts:
            avg_w = sum(g[2] for g in cl_pts) / float(len(cl_pts))
            avg_c = sum(g[3] for g in cl_pts) / float(len(cl_pts))
            if avg_w < (0.50 if is_color else 0.52) or avg_c > 0.28:
                continue
        if not is_color:
            # v49: Reject flat top-edge black-corner decorative art/highlights (e.g. Page 35 top-left wavy corner)
            if ty1 <= int(vh * 0.015) and th < int(tw * 1.15) and ng < 12:
                continue
            p25_g = float(np.percentile(vis_gray[ty1:ty2, tx1:tx2], 25))
            mean_loc_bg = float(np.mean(loc_bg[ty1:ty2, tx1:tx2]))
            is_solid_cloud = avg_w >= 0.56 and ((p25_g <= 35.0 and mean_loc_bg <= 112.0) or (p25_g <= 25.0 and mean_loc_bg <= 132.0 and avg_w >= 0.62))
            is_half_cloud_caption = (avg_w >= 0.62 and ng >= 16 and p25_g <= 65.0 and mean_loc_bg <= 125.0)
            is_midgray_halo_col = (
                th >= int(tw * 1.90)
                and tw <= int(vw * 0.075)
                and (ng >= 4 or (ng >= 3 and th >= int(tw * 2.10) and avg_w >= 0.56 and gfill >= 0.055))
                and big_g >= 2
                and avg_w >= 0.52
                and gfill >= 0.052
                and p25_g <= 150.0
                and mean_loc_bg <= 195.0
            )
            if ng < 8 and not (is_solid_cloud and avg_w >= 0.60) and not is_midgray_halo_col:
                continue
            if not (is_solid_cloud or is_half_cloud_caption or is_midgray_halo_col):
                continue

        raw_clusters.append({"x1": tx1, "y1": ty1, "x2": tx2, "y2": ty2, "ng": int(ng)})

    # v29: Merge vertically aligned split whisper columns in the same panel (e.g. Page 2 `パトロ` + `ール中`)
    # strictly checking that NO black panel border sits between them!
    raw_clusters.sort(key=lambda c: (c["y1"], c["x1"]))
    merged: list[dict] = []
    max_vgap_px = max(24, int(round(vh * 0.032)))
    for cl in raw_clusters:
        did_merge = False
        for prev in merged:
            ov_x = min(prev["x2"], cl["x2"]) - max(prev["x1"], cl["x1"])
            min_w_pair = max(1, min(prev["x2"] - prev["x1"], cl["x2"] - cl["x1"]))
            v_gap = cl["y1"] - prev["y2"]
            if ov_x >= int(min_w_pair * 0.40) and -10 <= v_gap <= max_vgap_px:
                nx1 = min(prev["x1"], cl["x1"])
                ny1 = min(prev["y1"], cl["y1"])
                nx2 = max(prev["x2"], cl["x2"])
                ny2 = max(prev["y2"], cl["y2"])
                if (nx2 - nx1) * (ny2 - ny1) <= int(vw * vh * 0.08):
                    # Verify no solid black panel border runs horizontally between prev and cl
                    gy_a, gy_b = max(0, prev["y2"] - 2), min(vh, cl["y1"] + 2)
                    if gy_b <= gy_a or not np.any(p_bar[gy_a:gy_b, nx1:nx2]):
                        prev["x1"], prev["y1"], prev["x2"], prev["y2"] = nx1, ny1, nx2, ny2
                        prev["ng"] += cl["ng"]
                        did_merge = True
                        break
        if not did_merge:
            merged.append(cl)

    found: list[dict] = []
    for cl in merged:
        tx1, ty1, tx2, ty2 = cl["x1"], cl["y1"], cl["x2"], cl["y2"]
        tw, th = tx2 - tx1, ty2 - ty1
        ms_w = max(8, min(96, tw // 2))
        ms_h = max(8, min(96, th // 2))
        mask_np = np.full((ms_h, ms_w), 255, dtype=np.uint8)
        bbox_norm = [
            int(round((ty1 / float(vh)) * 1000.0)),
            int(round((tx1 / float(vw)) * 1000.0)),
            int(round((ty2 / float(vh)) * 1000.0)),
            int(round((tx2 / float(vw)) * 1000.0)),
        ]
        found.append({
            "bbox_norm": bbox_norm,
            "mask_np": mask_np,
            "rect_fill": 0.92,
            "solidity": 0.96,
            "glyph_count": int(cl["ng"]),
            "is_dark": False,
            "is_pastel": False,
            "is_outlined_text": True,
            "is_halo_whisper": True,
        })

    return found


def _extract_bw_soft_shaded_bubbles_cv2(
    small_gray: "np.ndarray",
    vis_gray: "np.ndarray",
    sw: int,
    sh: int,
    already_covered: "np.ndarray",
    min_w: int,
    min_h: int,
    max_area_px: int,
) -> list[dict]:
    """
    Pass A3-BW (runs ONLY on pure B&W manga pages):
    Detects soft-shaded / airbrush / gradient-rim vertical flashback & monologue ovals
    (`190 <= median_bg <= 244`, surrounded by a darker forest/screentone background with
    `in_lum - out_lum >= 35` and crisp vertical kanji glyphs) that fall below Pass A1's
    `gray >= 232` threshold. Marked `is_pastel=True` so Stage 3 erases ink cleanly via
    TELEA inpainting without losing the soft-gray oval gradient!
    """
    found: list[dict] = []
    vh_v, vw_v = vis_gray.shape[:2]
    # Hard-ink border mask (<140) preserves panel frames while keeping soft gray bubble interiors intact
    vis_hard_dark = np.where(vis_gray < 140, np.uint8(255), np.uint8(0))
    sdark_hard = cv2.resize(vis_hard_dark, (sw, sh), interpolation=cv2.INTER_AREA)
    del vis_hard_dark

    soft_bin = np.where((small_gray >= 195) & (sdark_hard < 28), np.uint8(255), np.uint8(0))
    soft_bin[:2, :] = 0
    soft_bin[-2:, :] = 0
    soft_bin[:, :2] = 0
    soft_bin[:, -2:] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(soft_bin, connectivity=4)
    if num_labels <= 1:
        return found

    margin_lbls = _collect_margin_labels_cv2(labels, stats, sw, sh, max_area_px, edge_pad=2)
    max_soft_w = int(sw * 0.40)
    max_soft_h = int(sh * 0.45)
    max_soft_area = int(sw * sh * 0.12)

    for lbl in range(1, num_labels):
        if lbl in margin_lbls:
            continue
        cx1 = int(stats[lbl, cv2.CC_STAT_LEFT])
        cy1 = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        comp_area = int(stats[lbl, cv2.CC_STAT_AREA])
        cx2, cy2 = cx1 + cw, cy1 + ch

        if (
            comp_area > max_soft_area
            or cw < min_w
            or ch < min_h
            or cw > max_soft_w
            or ch > max_soft_h
            or ch < int(cw * 1.15)
        ):
            continue

        comp_crop = np.where(labels[cy1:cy2, cx1:cx2] == lbl, np.uint8(255), np.uint8(0))
        if int(np.count_nonzero(comp_crop & already_covered[cy1:cy2, cx1:cx2])) > comp_area * 0.20:
            continue

        filled_crop = _close_rim_bays_cv2(_fill_mask_holes_cv2(comp_crop))
        fa = max(1, int(np.count_nonzero(filled_crop)))
        if fa < 220 or fa > max_soft_area:
            continue

        rect_fill = fa / float(max(1, cw * ch))
        if rect_fill < 0.66:
            continue

        cnts, _ = cv2.findContours(filled_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        main_cnt = max(cnts, key=cv2.contourArea)
        solidity = cv2.contourArea(main_cnt) / max(1.0, cv2.contourArea(cv2.convexHull(main_cnt)))
        if solidity < 0.80:
            continue

        g_sub = small_gray[cy1:cy2, cx1:cx2]
        bg_mask = (filled_crop > 0) & (g_sub >= 165)
        if int(np.count_nonzero(bg_mask)) < int(fa * 0.45):
            continue
        in_bg_lum = float(np.median(g_sub[bg_mask]))
        in_bg_p95 = float(np.percentile(g_sub[bg_mask], 95))
        # Soft-shaded flashback oval (median 190..244 WITH bright white inner core p95 >= 246);
        # rejects BOTH pure-white 255 faces/panels AND flat gray cobblestone/screentone tiles (p95 <= 242)!
        if not (190.0 <= in_bg_lum <= 244.0) or in_bg_p95 < 246.0 or float(np.std(g_sub[bg_mask])) > 26.0:
            continue

        # Surrounding ring must be significantly darker than the soft-shaded oval
        px1, py1 = max(0, cx1 - 5), max(0, cy1 - 5)
        px2, py2 = min(sw, cx2 + 5), min(sh, cy2 + 5)
        full_m = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        full_m[cy1 - py1 : cy2 - py1, cx1 - px1 : cx2 - px1] = filled_crop
        outer_ring = cv2.dilate(full_m, _CV2_K9, iterations=1) - full_m
        out_lum = float(np.median(small_gray[py1:py2, px1:px2][outer_ring > 0])) if np.any(outer_ring) else 255.0
        if out_lum > 195.0 or (in_bg_lum - out_lum) < 35.0:
            continue

        inner_core = cv2.erode(filled_crop, _CV2_K5, iterations=1)
        if not np.any(inner_core):
            inner_core = cv2.erode(filled_crop, _CV2_K3, iterations=1)
        blk = int(np.count_nonzero((inner_core > 0) & (g_sub < 135)))
        dens = blk / float(max(1, int(np.count_nonzero(inner_core))))
        if blk < 6 or dens < 0.045 or dens > 0.35:
            continue

        # Full-res (~1024px) compact-glyph verification & long line-art stroke rejection
        vy1_v = max(0, int(round((cy1 / float(sh)) * vh_v)))
        vx1_v = max(0, int(round((cx1 / float(sw)) * vw_v)))
        vy2_v = min(vh_v, int(round((cy2 / float(sh)) * vh_v)))
        vx2_v = min(vw_v, int(round((cx2 / float(sw)) * vw_v)))
        if (vx2_v - vx1_v) < 12 or (vy2_v - vy1_v) < 12:
            continue
        vm_full = cv2.resize(filled_crop, (vx2_v - vx1_v, vy2_v - vy1_v), interpolation=cv2.INTER_NEAREST)
        v_in = cv2.erode(vm_full, _CV2_K7, iterations=1)
        if not np.any(v_in):
            v_in = cv2.erode(vm_full, _CV2_K5, iterations=1)
        vg_sub = vis_gray[vy1_v:vy2_v, vx1_v:vx2_v]
        v_ink = np.where((v_in > 0) & (vg_sub < 145), np.uint8(255), np.uint8(0))
        vn_cc, _, vcc_st, _ = cv2.connectedComponentsWithStats(v_ink, connectivity=8)
        g_s3 = max(1.0, vh_v / 1024.0)
        max_g3 = int(round(58 * g_s3))
        max_ga3 = int(round(1350 * g_s3 * g_s3))
        max_art3 = int(round(64 * g_s3))
        max_art_a3 = int(round(1500 * g_s3 * g_s3))
        glyph_count = 0
        long_art = 0
        for k_cc in range(1, vn_cc):
            gw_v = int(vcc_st[k_cc, cv2.CC_STAT_WIDTH])
            gh_v = int(vcc_st[k_cc, cv2.CC_STAT_HEIGHT])
            ga_v = int(vcc_st[k_cc, cv2.CC_STAT_AREA])
            if (3 <= gw_v <= max_g3 and 3 <= gh_v <= max_g3 and 8 <= ga_v <= max_ga3) or (2 <= gw_v <= 5 and 2 <= gh_v <= 5 and 4 <= ga_v <= 16):
                glyph_count += 1
            elif max(gw_v, gh_v) > max_art3 or ga_v > max_art_a3:
                long_art += 1
        if glyph_count < 3 or long_art >= 1:
            continue

        already_covered[cy1:cy2, cx1:cx2] |= filled_crop
        bbox_norm = [
            int(round((cy1 / float(sh)) * 1000.0)),
            int(round((cx1 / float(sw)) * 1000.0)),
            int(round((cy2 / float(sh)) * 1000.0)),
            int(round((cx2 / float(sw)) * 1000.0)),
        ]
        found.append({
            "bbox_norm": bbox_norm,
            "mask_np": filled_crop,
            "rect_fill": rect_fill,
            "solidity": solidity,
            "glyph_count": glyph_count,
            "is_dark": False,
            "is_pastel": True,
        })

    return found


def _detect_colored_ui_banners_cv2(
    vis_bgr: "np.ndarray",
    vis_gray: "np.ndarray",
    vis_chroma: "np.ndarray",
    vis_sat: "np.ndarray",
    covered_vis_mask: "np.ndarray",
) -> list[dict]:
    """
    Pass C-Banner (runs ONLY on color pages with 0 classic white/dark bubbles — e.g. character
    profile / infographic sheets, NEVER on standard B&W/color manga pages):
    Detects uniform medium/dark colored horizontal section banners & expression caption bars
    containing bright white text (e.g. `◆ 基本情報`, `◆ プロフィール`, `◆ 能力`, `通常`/`嬉`/`怒`/`哀`/`楽`/`照`),
    including detaching thin vertical artwork (neckties/ribbons) touching a horizontal caption bar.
    """
    vh, vw = vis_gray.shape[:2]
    col_bg_raw = (
        (vis_gray >= 40)
        & (vis_gray <= 185)
        & (vis_sat >= 45)
        & (vis_chroma >= 35)
    ).astype(np.uint8) * 255
    if not np.any(col_bg_raw):
        return []

    found: list[dict] = []

    def _validate_banner(comp: "np.ndarray", x1: int, y1: int, bw: int, bh: int) -> dict | None:
        if bw < 32 or bh < 14 or bh > int(vh * 0.065) or bw > int(vw * 0.55) or bw < int(bh * 1.4):
            return None
        filled = _fill_mask_holes_cv2(comp)
        fa = int(np.count_nonzero(filled))
        rf = fa / float(max(1, bw * bh))
        if rf < 0.72:
            return None
        if int(np.count_nonzero(filled & covered_vis_mask[y1 : y1 + bh, x1 : x1 + bw])) > fa * 0.25:
            return None
        cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        mc = max(cnts, key=cv2.contourArea)
        sol = cv2.contourArea(mc) / max(1.0, cv2.contourArea(cv2.convexHull(mc)))
        if sol < 0.86:
            return None

        sub_bgr = vis_bgr[y1 : y1 + bh, x1 : x1 + bw]
        sub_g = vis_gray[y1 : y1 + bh, x1 : x1 + bw]
        sub_c = vis_chroma[y1 : y1 + bh, x1 : x1 + bw]
        inner = cv2.erode(filled, _CV2_K3, iterations=1)
        if not np.any(inner):
            return None

        # Measure background color uniformity strictly inside eroded core (excludes JPEG edge halos & white text AA)
        bg_core = cv2.erode(filled, _CV2_K5, iterations=1)
        if not np.any(bg_core):
            bg_core = inner
        w_raw = np.where((bg_core > 0) & (sub_g >= 185) & (sub_c <= 55), np.uint8(255), np.uint8(0))
        w_fringe = cv2.dilate(w_raw, _CV2_K3, iterations=1) > 0
        pure_bg = (bg_core > 0) & (~w_fringe) & (comp > 0)
        if int(np.count_nonzero(pure_bg)) < max(16, int(fa * 0.20)):
            return None
        bg_std = float(np.std(sub_bgr[pure_bg], axis=0).mean())
        if bg_std > 22.0:
            return None

        # Verify crisp white achromatic text inside the banner
        w_text = np.where((inner > 0) & (sub_g >= 205) & (sub_c <= 42), np.uint8(255), np.uint8(0))
        w_cnt = int(np.count_nonzero(w_text))
        w_ratio = w_cnt / float(max(1, int(np.count_nonzero(inner))))
        if w_cnt < 20 or not (0.012 <= w_ratio <= 0.45):
            return None

        wn, _, wst, _ = cv2.connectedComponentsWithStats(w_text, connectivity=8)
        w_gly = sum(
            1
            for j in range(1, wn)
            if 2 <= int(wst[j, cv2.CC_STAT_WIDTH]) <= 32
            and 3 <= int(wst[j, cv2.CC_STAT_HEIGHT]) <= 36
            and int(wst[j, cv2.CC_STAT_AREA]) >= 6
        )
        if w_gly < 1:
            return None

        covered_vis_mask[y1 : y1 + bh, x1 : x1 + bw] |= filled
        ms_w = max(8, min(96, bw // 2))
        ms_h = max(8, min(96, bh // 2))
        mask_compact = np.where(
            cv2.resize(filled, (ms_w, ms_h), interpolation=cv2.INTER_NEAREST) >= 128,
            np.uint8(255),
            np.uint8(0),
        )
        bbox_norm = [
            int(round((y1 / float(vh)) * 1000.0)),
            int(round((x1 / float(vw)) * 1000.0)),
            int(round(((y1 + bh) / float(vh)) * 1000.0)),
            int(round(((x1 + bw) / float(vw)) * 1000.0)),
        ]
        return {
            "bbox_norm": bbox_norm,
            "mask_np": mask_compact,
            "rect_fill": rf,
            "solidity": sol,
            "glyph_count": int(w_gly),
            "is_dark": False,
            "is_pastel": False,
            "is_ui_banner": True,
        }

    n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(col_bg_raw, connectivity=4)
    for k in range(1, n_cc):
        x1 = int(st[k, cv2.CC_STAT_LEFT])
        y1 = int(st[k, cv2.CC_STAT_TOP])
        bw = int(st[k, cv2.CC_STAT_WIDTH])
        bh = int(st[k, cv2.CC_STAT_HEIGHT])
        if bw < 32 or bh < 14 or bw > int(vw * 0.55) or bh > int(vh * 0.22):
            continue
        comp = np.where(lbls[y1 : y1 + bh, x1 : x1 + bw] == k, np.uint8(255), np.uint8(0))
        res = _validate_banner(comp, x1, y1, bw, bh)
        if res is not None:
            found.append(res)
            continue

        # Fallback: detach thin vertical art (e.g. blue tie/ribbon) touching a horizontal caption bar
        if bh > int(vh * 0.025):
            bar_filled = _fill_mask_holes_cv2(cv2.morphologyEx(comp, cv2.MORPH_CLOSE, _CV2_K5))
            kh_open = np.ones((5, max(17, min(41, bw // 2))), np.uint8)
            opened = cv2.morphologyEx(bar_filled, cv2.MORPH_OPEN, kh_open)
            on, ol, ost, _ = cv2.connectedComponentsWithStats(opened, connectivity=4)
            for j in range(1, on):
                ox = int(ost[j, cv2.CC_STAT_LEFT])
                oy = int(ost[j, cv2.CC_STAT_TOP])
                ow = int(ost[j, cv2.CC_STAT_WIDTH])
                oh = int(ost[j, cv2.CC_STAT_HEIGHT])
                sub_m = (
                    np.where(ol[oy : oy + oh, ox : ox + ow] == j, np.uint8(255), np.uint8(0))
                    & comp[oy : oy + oh, ox : ox + ow]
                )
                sub_res = _validate_banner(sub_m, x1 + ox, y1 + oy, ow, oh)
                if sub_res is not None:
                    found.append(sub_res)

    return found


def _detect_pastel_table_labels_cv2(
    vis_bgr: "np.ndarray",
    vis_gray: "np.ndarray",
    vis_chroma: "np.ndarray",
    vis_sat: "np.ndarray",
    covered_vis_mask: "np.ndarray",
) -> list[dict]:
    """
    Pass C-PastelLabel (runs ONLY on color pages with 0 classic white/dark bubbles):
    Detects small uniform light-pastel table row header cells (e.g. `年齢`, `身長`, `誕生日`, `所属`)
    with dark text that are too narrow/short (~20px tall at 1024px) for the 360px Pass A3 grid.
    """
    vh, vw = vis_gray.shape[:2]
    pastel_bg = (
        (vis_gray >= 185)
        & (vis_gray <= 242)
        & (vis_sat >= 18)
        & (vis_sat <= 85)
        & (vis_chroma >= 16)
    ).astype(np.uint8) * 255
    if not np.any(pastel_bg):
        return []

    found: list[dict] = []
    pn_cc, plbls, pst, _ = cv2.connectedComponentsWithStats(pastel_bg, connectivity=4)
    for k in range(1, pn_cc):
        x1 = int(pst[k, cv2.CC_STAT_LEFT])
        y1 = int(pst[k, cv2.CC_STAT_TOP])
        bw = int(pst[k, cv2.CC_STAT_WIDTH])
        bh = int(pst[k, cv2.CC_STAT_HEIGHT])
        if bw < 32 or bh < 14 or bh > int(vh * 0.06) or bw > int(vw * 0.35) or bw < int(bh * 1.4):
            continue

        comp = np.where(plbls[y1 : y1 + bh, x1 : x1 + bw] == k, np.uint8(255), np.uint8(0))
        filled = _fill_mask_holes_cv2(comp)
        fa = int(np.count_nonzero(filled))
        rf = fa / float(max(1, bw * bh))
        if rf < 0.82:
            continue
        if int(np.count_nonzero(filled & covered_vis_mask[y1 : y1 + bh, x1 : x1 + bw])) > fa * 0.25:
            continue

        sub_bgr = vis_bgr[y1 : y1 + bh, x1 : x1 + bw]
        sub_g = vis_gray[y1 : y1 + bh, x1 : x1 + bw]
        sub_c = vis_chroma[y1 : y1 + bh, x1 : x1 + bw]
        if float(np.std(sub_bgr[comp > 0], axis=0).mean()) > 16.0:
            continue

        inner = cv2.erode(filled, _CV2_K3, iterations=1)
        if not np.any(inner):
            continue
        d_text = np.where((inner > 0) & (sub_g <= 145) & (sub_c <= 45), np.uint8(255), np.uint8(0))
        d_cnt = int(np.count_nonzero(d_text))
        d_ratio = d_cnt / float(max(1, int(np.count_nonzero(inner))))
        if d_cnt < 20 or not (0.02 <= d_ratio <= 0.45):
            continue
        dn, _, dst, _ = cv2.connectedComponentsWithStats(d_text, connectivity=8)
        d_gly = sum(
            1
            for j in range(1, dn)
            if 2 <= int(dst[j, cv2.CC_STAT_WIDTH]) <= 28
            and 3 <= int(dst[j, cv2.CC_STAT_HEIGHT]) <= 32
            and int(dst[j, cv2.CC_STAT_AREA]) >= 6
        )
        if d_gly < 2:
            continue

        covered_vis_mask[y1 : y1 + bh, x1 : x1 + bw] |= filled
        ms_w = max(8, min(96, bw // 2))
        ms_h = max(8, min(96, bh // 2))
        mask_compact = np.where(
            cv2.resize(filled, (ms_w, ms_h), interpolation=cv2.INTER_NEAREST) >= 128,
            np.uint8(255),
            np.uint8(0),
        )
        bbox_norm = [
            int(round((y1 / float(vh)) * 1000.0)),
            int(round((x1 / float(vw)) * 1000.0)),
            int(round(((y1 + bh) / float(vh)) * 1000.0)),
            int(round(((x1 + bw) / float(vw)) * 1000.0)),
        ]
        found.append({
            "bbox_norm": bbox_norm,
            "mask_np": mask_compact,
            "rect_fill": rf,
            "solidity": 0.96,
            "glyph_count": int(d_gly),
            "is_dark": False,
            "is_pastel": False,
            "is_pastel_label": True,
        })

    return found


def _detect_white_outlined_text_clusters_cv2(
    vis_gray: "np.ndarray",
    vis_chroma: "np.ndarray",
    is_color: bool = True,
    covered_vis_mask: "np.ndarray | None" = None,
    has_sheet_ui: bool = False,
) -> list[dict]:
    """
    Pass C fallback (runs when Passes A1/A2/A4/B find 0 classic white/dark enclosed bubbles,
    including character-sheet / CG pages where Pass A3 / C-Banner found only pills/banners):
    - Detects dark-on-white or white-halo-outlined Japanese text clusters while skipping any
      pixels already covered by Pass A3 / C-Banner / C-PastelLabel (`covered_vis_mask`).
    - When `has_sheet_ui=True` (character profile sheet with >=3 UI banners/labels), uses a
      tighter vertical kernel (`kh=max(7, int(vh*0.008))|1`) so table rows (`16歳`, `170cm`,
      `9月19日`, `私立岩戸高等学校`) and bilingual name lines (`浬 結衣` vs `Kairi Yui`) stay
      cleanly separated, and allows 3-character detail captions like `デカい`.
    - Anti-artwork glyph density guard (`gly_fill >= 0.040`) eliminates sparse wrist-cuff/skin/hair
      line-art clusters (`gly_fill ~ 0.015`) while preserving all real text blocks (`0.08-0.25`)!
    """
    vh, vw = vis_gray.shape[:2]
    white_px = (vis_gray >= (225 if is_color else 218)) & (vis_chroma <= 30)
    dark_any = (vis_gray <= 145)
    if not np.any(white_px) or not np.any(dark_any):
        return []

    ring_k = _CV2_K7 if is_color else _CV2_K5
    w_thresh = 0.42 if is_color else 0.46
    white_near = cv2.dilate(white_px.astype(np.uint8), ring_k, iterations=1) > 0
    dark_core_cand = np.where(dark_any & white_near, np.uint8(255), np.uint8(0))
    if covered_vis_mask is not None:
        dark_core_cand[covered_vis_mask > 0] = 0

    n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(dark_core_cand, connectivity=8)
    if n_cc <= 1:
        return []

    glyph_mask = np.zeros((vh, vw), dtype=np.uint8)
    for k in range(1, n_cc):
        gw = int(st[k, cv2.CC_STAT_WIDTH])
        gh = int(st[k, cv2.CC_STAT_HEIGHT])
        ga = int(st[k, cv2.CC_STAT_AREA])
        if 2 <= gw <= 46 and 2 <= gh <= 48 and ga >= 6:
            x1 = int(st[k, cv2.CC_STAT_LEFT])
            y1 = int(st[k, cv2.CC_STAT_TOP])
            px1, py1 = max(0, x1 - 4), max(0, y1 - 4)
            px2, py2 = min(vw, x1 + gw + 4), min(vh, y1 + gh + 4)
            sub_c = (lbls[py1:py2, px1:px2] == k).astype(np.uint8)
            ring = cv2.dilate(sub_c, ring_k, iterations=1) - sub_c
            ring_cnt = max(1, int(np.count_nonzero(ring)))
            w_ratio = int(np.count_nonzero((ring > 0) & white_px[py1:py2, px1:px2])) / float(ring_cnt)
            if w_ratio >= w_thresh:
                glyph_mask[py1:py2, px1:px2][sub_c > 0] = 255

    if not np.any(glyph_mask):
        return []

    outlined_glyphs = cv2.dilate(glyph_mask, _CV2_K3, iterations=1)
    kw = max(15, int(vw * 0.030)) | 1
    kh = (max(7, int(vh * 0.008)) | 1) if has_sheet_ui else (max(11, int(vh * 0.015)) | 1)
    kern_grp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, kh))
    grouped = cv2.dilate(outlined_glyphs, kern_grp, iterations=1)

    gn, glbls, gst, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    found: list[dict] = []
    min_gly_req = (3 if has_sheet_ui else 4) if is_color else 8
    min_th_req = 18 if has_sheet_ui else 24
    pad = 6 if has_sheet_ui else 10
    min_gly_fill = 0.045 if has_sheet_ui else 0.040

    for k in range(1, gn):
        gx1 = int(gst[k, cv2.CC_STAT_LEFT])
        gy1 = int(gst[k, cv2.CC_STAT_TOP])
        gw = int(gst[k, cv2.CC_STAT_WIDTH])
        gh = int(gst[k, cv2.CC_STAT_HEIGHT])
        gx2, gy2 = gx1 + gw, gy1 + gh
        sub_g = glyph_mask[gy1:gy2, gx1:gx2] & ((glbls[gy1:gy2, gx1:gx2] == k).astype(np.uint8) * 255)
        n_gly, _ = cv2.connectedComponents(sub_g, connectivity=8)
        n_gly -= 1
        if n_gly < min_gly_req:
            continue
        ys, xs = np.nonzero(sub_g)
        if ys.size == 0:
            continue
        tx1 = max(0, gx1 + int(xs.min()) - pad)
        ty1 = max(0, gy1 + int(ys.min()) - pad)
        tx2 = min(vw, gx1 + int(xs.max()) + pad + 1)
        ty2 = min(vh, gy1 + int(ys.max()) + pad + 1)
        tw, th = tx2 - tx1, ty2 - ty1
        if tw < 24 or th < min_th_req or (tw * th) > int(vw * vh * 0.35):
            continue
        # Anti-Artwork Density Guard: kills sparse cuff/hair/eye line-art clusters (`gly_fill ~ 0.015`)
        # while keeping real printed/outlined text blocks (`gly_fill ~ 0.08-0.25`)!
        gly_fill = float(np.count_nonzero(sub_g)) / float(max(1, tw * th))
        if gly_fill < min_gly_fill:
            continue
        # Character-sheet artwork guard: printed sheet text sits on clean white paper (`col_rat <= 0.22`);
        # rejects portrait-border hair/blouse/gap clusters (e.g. `col_rat=0.24..0.57`, `w_rat=0.25..0.50`, `n_gly <= 6`)!
        if has_sheet_ui:
            sub_g_box = vis_gray[ty1:ty2, tx1:tx2]
            sub_c_box = vis_chroma[ty1:ty2, tx1:tx2]
            col_rat = float(np.count_nonzero(sub_c_box >= 28)) / float(max(1, sub_c_box.size))
            white_rat = float(np.count_nonzero((sub_g_box >= 235) & (sub_c_box <= 18))) / float(max(1, sub_g_box.size))
            if col_rat > 0.22 or (n_gly <= 6 and white_rat < 0.55):
                continue
        if covered_vis_mask is not None:
            cov_ov = float(np.count_nonzero(covered_vis_mask[ty1:ty2, tx1:tx2])) / float(max(1, tw * th))
            if cov_ov >= 0.25:
                continue
        # On pure B&W pages, reject compact square artwork/hair/face clusters; keep real vertical text columns
        if (not is_color) and (th / float(max(1, tw))) < 1.90:
            continue

        # Store compact 64px-max solid mask for crisp SoM red outline drawing
        ms_w = max(8, min(96, tw // 2))
        ms_h = max(8, min(96, th // 2))
        mask_np = np.full((ms_h, ms_w), 255, dtype=np.uint8)
        bbox_norm = [
            int(round((ty1 / float(vh)) * 1000.0)),
            int(round((tx1 / float(vw)) * 1000.0)),
            int(round((ty2 / float(vh)) * 1000.0)),
            int(round((tx2 / float(vw)) * 1000.0)),
        ]
        found.append({
            "bbox_norm": bbox_norm,
            "mask_np": mask_np,
            "rect_fill": 0.92,
            "solidity": 0.96,
            "glyph_count": int(n_gly),
            "is_dark": False,
            "is_pastel": False,
            "is_outlined_text": True,
        })

    return found


def _detect_page_bubbles_and_build_som_b64_cv2_sync(
    raw_bytes: bytes,
    vision_max_dim: int = 1024,
    vision_quality: int = 84,
) -> tuple[str, list[dict]]:
    """
    Fully vectorized OpenCV + NumPy Stage 1 detector & Set-of-Mark JPEG builder:
    - Pass A1 (`gray >= 232`): clean base white bubble pass (corner-bubble & small tailed-oval safe!).
    - Pass A2 (`INTER_AREA` dark-outline preservation): thin-bordered ovals on white panels.
    - Pass A3 (`gray >= 175 & (sat >= 16 | chroma >= 14) & sat < 95 & dark_box < 24`): enclosed
      OR borderless pastel/colored light speech bubbles & character-sheet pills.
    - Pass A4: Gutter-detached white ovals inside dark panels.
    - Pass A4b (v23): Border-gapped rectangular narration boxes (e.g. `太った。` with 2-8px border breaks).
    - Pass B (`gray <= 95`): enclosed dark speech bubbles with strict anti-dark-panel guards.
    - Pass A5 (v23): Uncovered radial-line flash bubbles & borderless white-center dialogue on manga pages.
    - Pass C-Banner, Pass C-PastelLabel & Pass C (strictly on pages with 0 classic white/dark bubbles):
      colored section banners (`◆ 基本情報`, `◆ 能力`, `通常`/`嬉`/...) and pastel table row labels (`年齢`, `身長`).
    """
    img_bgr, too_large = _decode_page_bgr(raw_bytes)
    if too_large:
        return _oversize_page_result()
    if img_bgr is None:
        from manga_pil_fallback import _detect_page_bubbles_and_build_som_b64_pil_sync
        return _detect_page_bubbles_and_build_som_b64_pil_sync(raw_bytes, vision_max_dim, vision_quality)

    orig_h, orig_w = img_bgr.shape[:2]
    vis_scale = min(1.0, vision_max_dim / float(max(orig_w, orig_h)))
    vw = max(32, int(round(orig_w * vis_scale)))
    vh = max(32, int(round(orig_h * vis_scale)))
    # INTER_AREA gives anti-aliased LANCZOS-grade kanji sharpness for OCR at C speed
    vis_bgr = (
        cv2.resize(img_bgr, (vw, vh), interpolation=cv2.INTER_AREA)
        if vis_scale < 1.0
        else img_bgr.copy()
    )
    del img_bgr

    cv_scale = min(1.0, SOM_CV_MAX_DIM / float(max(vw, vh)))
    sw = max(32, int(round(vw * cv_scale)))
    sh = max(32, int(round(vh * cv_scale)))
    small_bgr = cv2.resize(vis_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)
    small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)
    small_chroma = small_bgr.max(axis=2) - small_bgr.min(axis=2)
    small_hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
    small_sat = small_hsv[:, :, 1]
    del small_hsv

    # Zero-thickening dark-outline preservation via C box-area downscale
    vis_gray = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2GRAY)
    vis_chroma = vis_bgr.max(axis=2) - vis_bgr.min(axis=2)
    vis_dark = np.where(vis_gray < 185, np.uint8(255), np.uint8(0))
    small_dark_box = cv2.resize(vis_dark, (sw, sh), interpolation=cv2.INTER_AREA)
    del vis_dark
    page_is_color = (float(np.count_nonzero(small_chroma >= 16)) / float(max(1, small_chroma.size))) >= 0.03

    min_w_px = max(11, int(sw * 0.042))
    min_h_px = max(11, int(sh * 0.028))
    max_w_px = int(sw * 0.70)
    max_h_px = int(sh * 0.62)
    max_area_px = int(sw * sh * 0.24)

    already_covered = np.zeros((sh, sw), dtype=np.uint8)

    # Pass A1 (v30): Dark-outline-preserved white bubble pass FIRST (`small_dark_box < 24`)!
    # Preserves thin 1px black borders on high-res pages (e.g. Page 7 `#2` `制服…` next to white-wall `ドタ` SFX)
    # so speech ovals NEVER leak into adjacent white panel backgrounds!
    white_bin_base = np.where(small_gray >= 232, np.uint8(255), np.uint8(0))
    white_bin_outline = np.where(
        (white_bin_base > 0) & (small_dark_box < 24), np.uint8(255), np.uint8(0)
    )
    detected = _extract_and_filter_white_components_cv2(
        white_bin_outline,
        small_bgr,
        small_gray,
        small_chroma,
        small_sat,
        sw,
        sh,
        already_covered,
        min_w_px,
        min_h_px,
        max_w_px,
        max_h_px,
        max_area_px,
        is_secondary_pass=False,
        is_pastel_pass=False,
        vis_gray=vis_gray,
        vis_chroma=vis_chroma,
    )

    # Pass A2 (v30): Secondary base-white pass (`p >= 232`) strictly on uncovered regions
    # (recovers any dense-furigana bubbles over-blocked by `small_dark_box`, never overwriting Pass A1!)
    detected.extend(
        _extract_and_filter_white_components_cv2(
            white_bin_base,
            small_bgr,
            small_gray,
            small_chroma,
            small_sat,
            sw,
            sh,
            already_covered,
            min_w_px,
            min_h_px,
            max_w_px,
            max_h_px,
            max_area_px,
            is_secondary_pass=True,
            is_pastel_pass=False,
            vis_gray=vis_gray,
            vis_chroma=vis_chroma,
        )
    )

    # Pass A1b (v25): Recover tiny enclosed 1-2 char exclamation ovals (`ん？`, `くっ`, `あっ`)
    detected.extend(
        _recover_tiny_exclamation_ovals_cv2(
            white_bin_base,
            small_chroma,
            vis_gray,
            vis_chroma,
            sw,
            sh,
            already_covered,
        )
    )

    # Pass A3: Pastel / colored light speech bubbles & borderless pastel pills — ONLY on actual color pages!
    if page_is_color:
        pastel_bin = np.where(
            (small_gray >= 175)
            & ((small_sat >= 16) | (small_chroma >= 14))
            & (small_sat < 95)
            & (small_dark_box < 24),
            np.uint8(255),
            np.uint8(0),
        )
        pastel_bin[:2, :] = 0
        pastel_bin[-2:, :] = 0
        pastel_bin[:, :2] = 0
        pastel_bin[:, -2:] = 0
        detected.extend(
            _extract_and_filter_white_components_cv2(
                pastel_bin,
                small_bgr,
                small_gray,
                small_chroma,
                small_sat,
                sw,
                sh,
                already_covered,
                min_w_px,
                min_h_px,
                max_w_px,
                max_h_px,
                max_area_px,
                is_secondary_pass=True,
                is_pastel_pass=True,
                vis_gray=vis_gray,
                vis_chroma=vis_chroma,
            )
        )
    else:
        # Pass A3-BW: Soft-shaded / gradient-rim vertical B&W flashback & monologue ovals
        detected.extend(
            _extract_bw_soft_shaded_bubbles_cv2(
                small_gray,
                vis_gray,
                sw,
                sh,
                already_covered,
                min_w_px,
                min_h_px,
                max_area_px,
            )
        )
    del small_bgr

    # Pass A4: Recover gutter-merged white speech ovals sitting inside dark panels
    detected.extend(
        _recover_gutter_merged_white_bubbles_cv2(
            white_bin_base,
            small_gray,
            small_chroma,
            vis_gray,
            vis_chroma,
            sw,
            sh,
            already_covered,
            max_area_px,
        )
    )

    # Pass A4b (v23): Recover border-gapped rectangular narration boxes (e.g. `太った。` overhanging panel borders)
    detected.extend(
        _recover_border_gapped_narration_boxes_cv2(
            small_gray,
            small_chroma,
            vis_gray,
            vis_chroma,
            sw,
            sh,
            already_covered,
            min_w_px,
            min_h_px,
            max_area_px,
        )
    )

    # Remove tiny Pass A1 white text-glow halos nested inside larger Pass A3 pastel bubbles!
    detected = _prune_nested_child_bubbles(detected, close_pil=False)

    # Pass B: Enclosed dark speech bubbles / dark caption boxes
    dark_bin = np.where(small_gray <= 95, np.uint8(255), np.uint8(0))
    num_d, d_labels, d_stats, _ = cv2.connectedComponentsWithStats(dark_bin, connectivity=4)
    if num_d > 1:
        d_margin = _collect_margin_labels_cv2(d_labels, d_stats, sw, sh, max_area_px, edge_pad=1)
        max_dw, max_dh = int(sw * 0.55), int(sh * 0.55)
        vh_d, vw_d = vis_gray.shape[:2]

        def _validate_dark_bubble_crop(
            f_crop: "np.ndarray",
            c_crop: "np.ndarray",
            bx1: int,
            by1: int,
            bw_d: int,
            bh_d: int,
        ) -> dict | None:
            bx2, by2 = bx1 + bw_d, by1 + bh_d
            if bw_d < min_w_px or bh_d < min_h_px or bw_d > max_dw or bh_d > max_dh:
                return None
            tl_d, tt_d, tr_d, tb_d = bx1 <= 1, by1 <= 1, bx2 >= sw - 1, by2 >= sh - 1
            if (int(tl_d) + int(tt_d) + int(tr_d) + int(tb_d)) >= 3 or (tl_d and tr_d) or (tt_d and tb_d):
                return None

            fa_d = max(1, int(np.count_nonzero(f_crop)))
            ha_d = int(np.count_nonzero((f_crop > 0) & (c_crop == 0)))
            rf_d = fa_d / float(max(1, bw_d * bh_d))
            if fa_d < 200 or fa_d > max_area_px or ha_d < 5 or rf_d < 0.54:
                return None

            cnts_d, _ = cv2.findContours(f_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts_d:
                return None
            mc_d = max(cnts_d, key=cv2.contourArea)
            sol_d = cv2.contourArea(mc_d) / max(1.0, cv2.contourArea(cv2.convexHull(mc_d)))
            if sol_d < 0.78:
                return None

            # Guard 1: Reject dark panels that enclose/overlap already-detected light/pastel speech bubbles!
            ov_d = int(np.count_nonzero(f_crop & already_covered[by1:by2, bx1:bx2]))
            if ov_d > 20 or ov_d > fa_d * 0.04:
                return None

            m_bool = f_crop > 0
            s_sub = small_sat[by1:by2, bx1:bx2]
            g_sub = small_gray[by1:by2, bx1:bx2]
            s_vals = s_sub[m_bool]
            mean_s = float(s_vals.mean()) if s_vals.size else 255.0
            sat_ratio = float(np.count_nonzero(s_vals >= 28)) / float(max(1, s_vals.size))

            # Guard 2: True HSV Saturation rejects dark colored artwork (navy clothes, dark brown walls, shadows)
            if mean_s >= 22.0 or sat_ratio >= 0.16:
                return None

            inner_core = cv2.erode(f_crop, _CV2_K5, iterations=1)
            if not np.any(inner_core):
                inner_core = cv2.erode(f_crop, _CV2_K3, iterations=1)

            # Guard 3: Measure dark interior uniformity EXCLUDING white text + 1px AA fringe
            br_mask = np.where((g_sub >= 150) & m_bool, np.uint8(255), np.uint8(0))
            br_fringe = cv2.dilate(br_mask, _CV2_K3, iterations=1) > 0
            pure_bg = (inner_core > 0) & (~br_fringe) & (g_sub <= 135)
            if int(np.count_nonzero(pure_bg)) < 12:
                pure_bg = m_bool & (~br_fringe) & (g_sub <= 135)
            if int(np.count_nonzero(pure_bg)) < max(12, int(fa_d * 0.15)):
                return None
            bg_med_d = float(np.median(g_sub[pure_bg]))
            bg_std_d = float(np.std(g_sub[pure_bg]))
            if bg_med_d > 55.0 or bg_std_d > 24.0:
                return None

            # Guard 4: Bright achromatic text must sit strictly inside the eroded interior
            inner_bright_px = int(np.count_nonzero((inner_core > 0) & (g_sub >= 195) & (s_sub < 28)))
            bright_px = int(np.count_nonzero(m_bool & (g_sub >= 195) & (s_sub < 28)))
            if inner_bright_px < 4 or not (0.018 <= (bright_px / float(fa_d)) <= 0.38):
                return None

            # Guard 5: Full-res (~1024px) compact white-text glyph verification
            vy1_d = max(0, int(round((by1 / float(sh)) * vh_d)))
            vx1_d = max(0, int(round((bx1 / float(sw)) * vw_d)))
            vy2_d = min(vh_d, int(round((by2 / float(sh)) * vh_d)))
            vx2_d = min(vw_d, int(round((bx2 / float(sw)) * vw_d)))
            if (vx2_d - vx1_d) < 12 or (vy2_d - vy1_d) < 12:
                return None
            vm_d = cv2.resize(f_crop, (vx2_d - vx1_d, vy2_d - vy1_d), interpolation=cv2.INTER_NEAREST)
            vin_d = cv2.erode(vm_d, _CV2_K7, iterations=1)
            if not np.any(vin_d):
                vin_d = cv2.erode(vm_d, _CV2_K5, iterations=1)
            vg_d = vis_gray[vy1_d:vy2_d, vx1_d:vx2_d]
            vc_d = vis_chroma[vy1_d:vy2_d, vx1_d:vx2_d]
            v_br_d = np.where((vin_d > 0) & (vg_d >= 185) & (vc_d < 35), np.uint8(255), np.uint8(0))
            vn_cc_d, _, vst_d, _ = cv2.connectedComponentsWithStats(v_br_d, connectivity=8)
            w_gly = 0
            w_dot = 0
            w_big = 0
            w_streak = 0
            w_gly_area = 0
            w_big_area = 0
            for k_d in range(1, vn_cc_d):
                gw_d = int(vst_d[k_d, cv2.CC_STAT_WIDTH])
                gh_d = int(vst_d[k_d, cv2.CC_STAT_HEIGHT])
                ga_d = int(vst_d[k_d, cv2.CC_STAT_AREA])
                asp_d = max(gw_d, gh_d) / float(max(1, min(gw_d, gh_d)))
                fill_d = ga_d / float(max(1, gw_d * gh_d))
                is_hair_streak = ((min(gw_d, gh_d) <= 6 and asp_d > 2.8 and (fill_d < 0.55 or max(gw_d, gh_d) > 26)) or (max(gw_d, gh_d) >= 18 and asp_d >= 2.5 and fill_d <= 0.42))
                if is_hair_streak:
                    w_streak += 1
                elif 3 <= gw_d <= 36 and 3 <= gh_d <= 38 and ga_d >= 8:
                    w_gly += 1
                    w_gly_area += ga_d
                elif 2 <= gw_d <= 5 and 2 <= gh_d <= 5 and 4 <= ga_d <= 16:
                    w_dot += 1
                elif max(gw_d, gh_d) > 48 and ga_d > 220:
                    w_big += 1
                    w_big_area += ga_d
            if w_gly < 3 or w_streak >= max(4, w_gly):
                return None
            if w_big >= 2 and (w_gly + w_dot) < w_big * 3:
                return None
            v_br_rat = float(np.count_nonzero(v_br_d)) / float(max(1, int(np.count_nonzero(vin_d))))
            if sol_d < 0.84 and ((w_big >= 2 and w_big_area > w_gly_area * 3) or v_br_rat > 0.34):
                return None

            already_covered[by1:by2, bx1:bx2] |= f_crop
            bbox_norm_d = [
                int(round((by1 / float(sh)) * 1000.0)),
                int(round((bx1 / float(sw)) * 1000.0)),
                int(round((by2 / float(sh)) * 1000.0)),
                int(round((bx2 / float(sw)) * 1000.0)),
            ]
            return {
                "bbox_norm": bbox_norm_d,
                "mask_np": f_crop,
                "rect_fill": rf_d,
                "solidity": sol_d,
                "glyph_count": w_gly,
                "is_dark": True,
                "is_pastel": False,
            }

        for lbl in range(1, num_d):
            if lbl in d_margin:
                continue
            cx1 = int(d_stats[lbl, cv2.CC_STAT_LEFT])
            cy1 = int(d_stats[lbl, cv2.CC_STAT_TOP])
            cw = int(d_stats[lbl, cv2.CC_STAT_WIDTH])
            ch = int(d_stats[lbl, cv2.CC_STAT_HEIGHT])
            comp_area = int(d_stats[lbl, cv2.CC_STAT_AREA])
            cx2, cy2 = cx1 + cw, cy1 + ch
            if comp_area > max_area_px or cw < min_w_px or ch < min_h_px:
                continue

            comp_crop = np.where(d_labels[cy1:cy2, cx1:cx2] == lbl, np.uint8(255), np.uint8(0))
            filled_crop = _fill_mask_holes_cv2(comp_crop)
            direct_ok = _validate_dark_bubble_crop(filled_crop, comp_crop, cx1, cy1, cw, ch)
            if direct_ok is not None:
                detected.append(direct_ok)
                continue

            # SFX / Panel-Edge Detachment & Staircase-Valley Splitter Fallback
            if int(np.count_nonzero(filled_crop)) >= 600 and cw <= int(sw * 0.72) and ch <= int(sh * 0.72):
                recovered_any = False
                opened_d = cv2.morphologyEx(filled_crop, cv2.MORPH_OPEN, _CV2_ELLIPSE_7)
                onl, olbls, ost, _ = cv2.connectedComponentsWithStats(opened_d, connectivity=4)
                for ol in range(1, onl):
                    ox1 = int(ost[ol, cv2.CC_STAT_LEFT])
                    oy1 = int(ost[ol, cv2.CC_STAT_TOP])
                    ow_d = int(ost[ol, cv2.CC_STAT_WIDTH])
                    oh_d = int(ost[ol, cv2.CC_STAT_HEIGHT])
                    oa_d = int(ost[ol, cv2.CC_STAT_AREA])
                    if oa_d < 220:
                        continue
                    sub_f = np.where(olbls[oy1 : oy1 + oh_d, ox1 : ox1 + ow_d] == ol, np.uint8(255), np.uint8(0))
                    sub_c = comp_crop[oy1 : oy1 + oh_d, ox1 : ox1 + ow_d] & sub_f
                    sub_ok = _validate_dark_bubble_crop(sub_f, sub_c, cx1 + ox1, cy1 + oy1, ow_d, oh_d)
                    if sub_ok is not None:
                        detected.append(sub_ok)
                        recovered_any = True

                rf_raw_d = float(np.count_nonzero(filled_crop)) / float(max(1, cw * ch))
                if not recovered_any and cw >= 28 and ch >= 28 and cw <= max_dw and ch <= max_dh and rf_raw_d < 0.58:
                    best_v = None
                    col_cnt = np.count_nonzero(filled_crop, axis=0)
                    s_lo, s_hi = max(6, int(cw * 0.22)), min(cw - 6, int(cw * 0.78))
                    if s_hi > s_lo:
                        mx = s_lo + int(np.argmin(col_cnt[s_lo:s_hi]))
                        pmin = min(int(col_cnt[:mx].max()), int(col_cnt[mx + 1 :].max()))
                        if pmin >= 20 and int(col_cnt[mx]) <= pmin * 0.48:
                            best_v = ("v", mx, int(col_cnt[mx]) / float(pmin))

                    row_cnt = np.count_nonzero(filled_crop, axis=1)
                    r_lo, r_hi = max(6, int(ch * 0.22)), min(ch - 6, int(ch * 0.78))
                    if r_hi > r_lo:
                        my = r_lo + int(np.argmin(row_cnt[r_lo:r_hi]))
                        pmin_r = min(int(row_cnt[:my].max()), int(row_cnt[my + 1 :].max()))
                        if pmin_r >= 20 and int(row_cnt[my]) <= pmin_r * 0.48:
                            rr = int(row_cnt[my]) / float(pmin_r)
                            if best_v is None or rr < best_v[2]:
                                best_v = ("h", my, rr)

                    if best_v is not None:
                        v_axis, v_cut, _ = best_v
                        halves = (
                            [(filled_crop[:, :v_cut], comp_crop[:, :v_cut], 0, 0), (filled_crop[:, v_cut:], comp_crop[:, v_cut:], v_cut, 0)]
                            if v_axis == "v"
                            else [(filled_crop[:v_cut, :], comp_crop[:v_cut, :], 0, 0), (filled_crop[v_cut:, :], comp_crop[v_cut:, :], 0, v_cut)]
                        )
                        for hf, hc, dx_h, dy_h in halves:
                            ys_h, xs_h = np.nonzero(hf)
                            if ys_h.size < 200:
                                continue
                            hx0, hx1 = int(xs_h.min()), int(xs_h.max()) + 1
                            hy0, hy1 = int(ys_h.min()), int(ys_h.max()) + 1
                            sub_ok = _validate_dark_bubble_crop(
                                hf[hy0:hy1, hx0:hx1],
                                hc[hy0:hy1, hx0:hx1],
                                cx1 + dx_h + hx0,
                                cy1 + dy_h + hy0,
                                hx1 - hx0,
                                hy1 - hy0,
                            )
                            if sub_ok is not None:
                                detected.append(sub_ok)

        # Pass B2 (v42): Detach compact pitch-black speech ovals fused to thin panel borders
        inv_d = cv2.bitwise_not(dark_bin)
        ni_d, il_d, ist_d, _ = cv2.connectedComponentsWithStats(inv_d, connectivity=4)
        db_hf = dark_bin.copy()
        for ik_d in range(1, ni_d):
            ia_d = int(ist_d[ik_d, cv2.CC_STAT_AREA])
            ix_d, iy_d = int(ist_d[ik_d, cv2.CC_STAT_LEFT]), int(ist_d[ik_d, cv2.CC_STAT_TOP])
            iw_d, ih_d = int(ist_d[ik_d, cv2.CC_STAT_WIDTH]), int(ist_d[ik_d, cv2.CC_STAT_HEIGHT])
            if ia_d <= 140 and ix_d > 0 and iy_d > 0 and (ix_d + iw_d) < sw and (iy_d + ih_d) < sh:
                db_hf[iy_d : iy_d + ih_d, ix_d : ix_d + iw_d][il_d[iy_d : iy_d + ih_d, ix_d : ix_d + iw_d] == ik_d] = 255
        nd_h, dl_h, dst_h, _ = cv2.connectedComponentsWithStats(db_hf, connectivity=4)
        dm_h = _collect_margin_labels_cv2(dl_h, dst_h, sw, sh, max_area_px, edge_pad=1)
        m_ids_h = [m for m in dm_h if m > 0]
        if m_ids_h:
            mm_h = np.isin(dl_h, m_ids_h).astype(np.uint8) * 255
            mm_op = cv2.morphologyEx(mm_h, cv2.MORPH_OPEN, _CV2_ELLIPSE_7)
            on_h, ol_h, ost_h, _ = cv2.connectedComponentsWithStats(mm_op, connectivity=4)
            for j_h in range(1, on_h):
                ox_h = int(ost_h[j_h, cv2.CC_STAT_LEFT])
                oy_h = int(ost_h[j_h, cv2.CC_STAT_TOP])
                ow_h = int(ost_h[j_h, cv2.CC_STAT_WIDTH])
                oh_h = int(ost_h[j_h, cv2.CC_STAT_HEIGHT])
                oa_h = int(ost_h[j_h, cv2.CC_STAT_AREA])
                if not (10 <= ow_h <= int(sw * 0.22) and 12 <= oh_h <= int(sh * 0.22) and 110 <= oa_h <= 1400):
                    continue
                if ox_h <= 2 or oy_h <= 2 or (ox_h + ow_h) >= (sw - 2) or (oy_h + oh_h) >= (sh - 2):
                    continue
                sf_h = np.where(ol_h[oy_h : oy_h + oh_h, ox_h : ox_h + ow_h] == j_h, np.uint8(255), np.uint8(0))
                if int(np.count_nonzero(sf_h & already_covered[oy_h : oy_h + oh_h, ox_h : ox_h + ow_h])) > oa_h * 0.15:
                    continue
                rf_h = oa_h / float(max(1, ow_h * oh_h))
                cnts_h, _ = cv2.findContours(sf_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts_h:
                    continue
                mc_h = max(cnts_h, key=cv2.contourArea)
                sol_h = cv2.contourArea(mc_h) / max(1.0, cv2.contourArea(cv2.convexHull(mc_h)))
                if rf_h < 0.68 or sol_h < 0.85:
                    continue
                s_vals_h = small_sat[oy_h : oy_h + oh_h, ox_h : ox_h + ow_h][sf_h > 0]
                if s_vals_h.size == 0 or float(s_vals_h.mean()) >= 22.0:
                    continue
                bg_p25_h = float(np.percentile(small_gray[oy_h : oy_h + oh_h, ox_h : ox_h + ow_h][sf_h > 0], 25))
                if bg_p25_h > 25.0:
                    continue
                vy1_h = max(0, int(round((oy_h / float(sh)) * vh_d)))
                vx1_h = max(0, int(round((ox_h / float(sw)) * vw_d)))
                vy2_h = min(vh_d, int(round(((oy_h + oh_h) / float(sh)) * vh_d)))
                vx2_h = min(vw_d, int(round(((ox_h + ow_h) / float(sw)) * vw_d)))
                if (vx2_h - vx1_h) < 12 or (vy2_h - vy1_h) < 12:
                    continue
                vm_h = cv2.resize(sf_h, (vx2_h - vx1_h, vy2_h - vy1_h), interpolation=cv2.INTER_NEAREST)
                vin_h = cv2.erode(vm_h, _CV2_K5, iterations=1)
                if not np.any(vin_h):
                    continue
                v_br_h = np.where((vin_h > 0) & (vis_gray[vy1_h:vy2_h, vx1_h:vx2_h] >= 185) & (vis_chroma[vy1_h:vy2_h, vx1_h:vx2_h] < 35), np.uint8(255), np.uint8(0))
                ncc_h, _, vst_h, _ = cv2.connectedComponentsWithStats(v_br_h, connectivity=8)
                wg_h = 0
                wb_h = 0
                ws_h = 0
                for kh_i in range(1, ncc_h):
                    gwh, ghh, gah = int(vst_h[kh_i, cv2.CC_STAT_WIDTH]), int(vst_h[kh_i, cv2.CC_STAT_HEIGHT]), int(vst_h[kh_i, cv2.CC_STAT_AREA])
                    asph = max(gwh, ghh) / float(max(1, min(gwh, ghh)))
                    fillh = gah / float(max(1, gwh * ghh))
                    if (min(gwh, ghh) <= 5 and asph > 2.8 and (fillh < 0.55 or max(gwh, ghh) > 26)):
                        ws_h += 1
                    elif 4 <= gwh <= 32 and 4 <= ghh <= 34 and gah >= 12:
                        wg_h += 1
                    elif max(gwh, ghh) > 42 and gah > 180:
                        wb_h += 1
                br_rat_h = float(np.count_nonzero(v_br_h)) / float(max(1, int(np.count_nonzero(vin_h))))
                if wg_h >= 3 and wb_h == 0 and ws_h == 0 and 0.08 <= br_rat_h <= 0.48:
                    already_covered[oy_h : oy_h + oh_h, ox_h : ox_h + ow_h] |= sf_h
                    detected.append({
                        "bbox_norm": [
                            int(round((oy_h / float(sh)) * 1000.0)),
                            int(round((ox_h / float(sw)) * 1000.0)),
                            int(round(((oy_h + oh_h) / float(sh)) * 1000.0)),
                            int(round(((ox_h + ow_h) / float(sw)) * 1000.0)),
                        ],
                        "mask_np": sf_h,
                        "rect_fill": rf_h,
                        "solidity": sol_h,
                        "glyph_count": wg_h,
                        "is_dark": True,
                        "is_pastel": False,
                    })

    # Pass A5 (v23) vs Pass C:
    # - When classic white/dark bubbles exist (standard manga pages), run Pass A5 strictly on
    #   uncovered areas to catch radial-line flash bubbles & open white-center dialogue.
    # - When 0 classic bubbles exist (character sheets / infographics / CG), run Pass C-Banner,
    #   Pass C-PastelLabel & Pass C unchanged.
    has_classic_bubble = any((not d.get("is_pastel")) for d in detected)
    has_sheet_ui = False
    if has_classic_bubble:
        detected.extend(
            _detect_uncovered_flash_and_open_text_cv2(
                vis_gray,
                vis_chroma,
                already_covered,
            )
        )
        detected.extend(
            _detect_uncovered_white_halo_whispers_cv2(
                vis_gray,
                vis_chroma,
                already_covered,
                detected,
                is_color=page_is_color,
            )
        )
        detected = _prune_nested_child_bubbles(detected, close_pil=False)
    elif not page_is_color:
        # B&W pages with 0 classic enclosed bubbles (e.g. radial-line flash bubbles or
        # figure-8 fused edge bubbles) run Pass A5 first (filters thin radial spokes &
        # verifies solid printed ink) before falling back to Pass C.
        detected.extend(
            _detect_uncovered_flash_and_open_text_cv2(
                vis_gray,
                vis_chroma,
                already_covered,
            )
        )
        if detected:
            detected.extend(
                _detect_uncovered_white_halo_whispers_cv2(
                    vis_gray,
                    vis_chroma,
                    already_covered,
                    detected,
                    is_color=page_is_color,
                )
            )
        else:
            detected.extend(
                _detect_white_outlined_text_clusters_cv2(
                    vis_gray,
                    vis_chroma,
                    is_color=False,
                    covered_vis_mask=None,
                    has_sheet_ui=False,
                )
            )
    else:
        cov_vis = (
            cv2.dilate(
                cv2.resize(already_covered, (vw, vh), interpolation=cv2.INTER_NEAREST),
                _CV2_K7,
                iterations=1,
            )
            if np.any(already_covered)
            else np.zeros((vh, vw), dtype=np.uint8)
        )

        if page_is_color:
            vis_sat = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
            ui_banners = _detect_colored_ui_banners_cv2(vis_bgr, vis_gray, vis_chroma, vis_sat, cov_vis)
            pastel_labels = _detect_pastel_table_labels_cv2(vis_bgr, vis_gray, vis_chroma, vis_sat, cov_vis)
            del vis_sat
            detected.extend(ui_banners)
            detected.extend(pastel_labels)
            has_sheet_ui = (len(ui_banners) + len(pastel_labels)) >= 3
            if ui_banners or pastel_labels:
                cov_vis = cv2.dilate(cov_vis, _CV2_K5, iterations=1)

        detected.extend(
            _detect_white_outlined_text_clusters_cv2(
                vis_gray,
                vis_chroma,
                is_color=page_is_color,
                covered_vis_mask=(cov_vis if np.any(cov_vis) else None),
                has_sheet_ui=has_sheet_ui,
            )
        )
    del vis_gray, vis_chroma

    # Cap dense pages (allow up to 36 badges on structured character profile sheets; keep 24 on normal manga)
    max_badges = 36 if has_sheet_ui else 24
    if len(detected) > max_badges:
        detected.sort(
            key=lambda d: (
                (d["bbox_norm"][2] - d["bbox_norm"][0])
                * (d["bbox_norm"][3] - d["bbox_norm"][1])
                * d.get("rect_fill", 0.7)
            ),
            reverse=True,
        )
        api_log(f"MangaCV: badge cap {max_badges} dropped {len(detected) - max_badges} smallest detection(s)")
        detected = detected[:max_badges]

    detected = _sort_bubbles_manga_reading_order(detected)
    for idx, b_obj in enumerate(detected, 1):
        b_obj["bubble_id"] = idx

    # Draw crisp RED contours + high-contrast RED/WHITE/BLACK numbered badges
    font_scale = max(0.50, vw / 1450.0)
    thickness = 2
    drawn_bubble_boxes_v: list[tuple[int, int, int, int]] = []
    for b_obj in detected:
        bid = b_obj["bubble_id"]
        ymin, xmin, ymax, xmax = b_obj["bbox_norm"]
        vx1 = max(0, int((xmin / 1000.0) * vw))
        vy1 = max(0, int((ymin / 1000.0) * vh))
        vx2 = min(vw - 1, int((xmax / 1000.0) * vw))
        vy2 = min(vh - 1, int((ymax / 1000.0) * vh))

        m_w = max(2, vx2 - vx1)
        m_h = max(2, vy2 - vy1)
        m_up = cv2.resize(b_obj["mask_np"], (m_w, m_h), interpolation=cv2.INTER_NEAREST)
        contour = cv2.subtract(
            m_up,
            cv2.erode(m_up, _CV2_K3, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0),
        )
        vis_bgr[vy1 : vy1 + m_h, vx1 : vx1 + m_w][contour > 0] = (20, 20, 235)

        label = str(bid)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        pw = tw + 10
        ph = th + 8
        bx2 = min(vw - 3, vx2 + 2)
        bx1 = max(2, bx2 - pw)
        is_compact_whisper = bool(b_obj.get("is_halo_whisper")) or m_h < 68
        if is_compact_whisper and vy1 >= (ph + 4):
            # Keep badge strictly above compact whispers so top glyphs (e.g. `ま` in `まずっ`) are 100% unobstructed!
            by2 = vy1 - 2
            by1 = by2 - ph
        elif vy1 < ph:
            by1 = min(vh - ph - 2, max(2, vy1 + 2))
            by2 = by1 + ph
        else:
            by2 = min(vh - 2, max(ph + 2, vy1 + 6))
            by1 = max(2, by2 - ph)

        # If top-right badge lands inside an overlapping upper neighbor bubble (e.g. Page 7 `#3` under `#2`),
        # move the badge cleanly to bottom-right so Gemini never merges the two bubbles!
        b_area_v = max(1, (bx2 - bx1) * (by2 - by1))
        hits_prev = any(
            (max(0, min(bx2, px2) - max(bx1, px1)) * max(0, min(by2, py2) - max(by1, py1))) >= int(b_area_v * 0.35)
            for px1, py1, px2, py2 in drawn_bubble_boxes_v
        )
        if hits_prev and (vy2 + ph + 3) < vh:
            by1 = min(vh - ph - 2, vy2 - 4)
            by2 = by1 + ph
        drawn_bubble_boxes_v.append((vx1, vy1, vx2, vy2))
        cv2.rectangle(vis_bgr, (max(0, bx1 - 2), max(0, by1 - 2)), (min(vw - 1, bx2 + 2), min(vh - 1, by2 + 2)), (15, 15, 15), -1)
        cv2.rectangle(vis_bgr, (bx1 - 1, by1 - 1), (bx2 + 1, by2 + 1), (255, 255, 255), -1)
        cv2.rectangle(vis_bgr, (bx1, by1), (bx2, by2), (18, 18, 225), -1)
        cv2.putText(
            vis_bgr,
            label,
            (bx1 + 5, by1 + ph - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    ok, enc = cv2.imencode(".jpg", vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(vision_quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed for SoM JPEG")
    b64_som = base64.b64encode(enc.tobytes()).decode("utf-8")
    return b64_som, detected


def _detect_page_bubbles_and_build_som_b64_sync(
    raw_bytes_or_path: bytes | str | os.PathLike,
    vision_max_dim: int = 1024,
    vision_quality: int = 84,
) -> tuple[str, list[dict]]:
    raw_bytes = _coerce_image_bytes_sync(raw_bytes_or_path)
    if not raw_bytes:
        return "", []
    if HAS_CV2:
        return _detect_page_bubbles_and_build_som_b64_cv2_sync(raw_bytes, vision_max_dim, vision_quality)
    from manga_pil_fallback import _detect_page_bubbles_and_build_som_b64_pil_sync
    return _detect_page_bubbles_and_build_som_b64_pil_sync(raw_bytes, vision_max_dim, vision_quality)