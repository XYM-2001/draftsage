"""OS-level screen OCR scanner for ARAM: Mayhem in-game augment cards.

Riot Games Compliance Notice:
- Uses ONLY OS-native screen capture and OS-native OCR APIs:
  - Windows: .NET Screen capture + WinRT ``Windows.Media.Ocr.OcrEngine`` via a
    persistent PowerShell worker subprocess.
  - macOS: ``screencapture`` + Apple ``Vision`` (``VNRecognizeTextRequest``).
- ZERO process inspection, ZERO memory reads, ZERO hooking, ZERO input injection.
- Runs purely locally on-demand or in a throttled passive loop (~1.5s interval)
  when an active ARAM: Mayhem match is in an augment selection window.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from draftsage.services.opgg_mcp import AramAugmentInfo

# Header / footer phrases printed on the League client's in-game augment modal
_UI_HEADER_MARKERS: tuple[str, ...] = (
    "select an augment",
    "choose an augment",
    "pick an augment",
    "augment selection",
    "select augment",
    "choose augment",
)
_UI_BUTTON_MARKERS: tuple[str, ...] = (
    "reroll",
    "refresh",
)

# Normalized column boundaries [left, center, right] across the 3 augment cards
_COLUMN_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.02, 0.375),
    (0.365, 0.635),
    (0.625, 0.98),
)


@dataclass(slots=True)
class OcrLine:
    """Single OCR-detected text line in normalized [0..1] screen coordinates."""

    text: str
    cx: float
    cy: float
    w: float = 0.0
    h: float = 0.0


@dataclass(slots=True)
class ScreenScanResult:
    """Result of one passive OS screen OCR pass."""

    ok: bool = True
    backend: str = "unavailable"
    screen_detected: bool = False
    slots: list[str] = field(default_factory=lambda: ["", "", ""])
    detected_rarity: str = "auto"
    confidence: float = 0.0
    matched_count: int = 0
    ui_marker_detected: bool = False
    latency_ms: int = 0
    error: str = ""


_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")
_OCR_TRANS = str.maketrans({"0": "o", "1": "i", "5": "s", "8": "b"})

CatalogIndexEntry = tuple[AramAugmentInfo, str, str, str, frozenset[str]]
_CATALOG_INDEX_CACHE: dict[tuple[int, str, str, str], list[CatalogIndexEntry]] = {}
_CATALOG_INDEX_CACHE_MAX = 8


def _norm_text(text: str) -> str:
    """Lowercase alphanumeric-and-space normalization for OCR tolerance."""
    s = (text or "").lower()
    s = _NON_ALNUM_SPACE_RE.sub(" ", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def _norm_ocr_fuzzy(text: str) -> str:
    """Aggressive OCR-confusion normalization (1/l/i, 0/o, 5/s, @/a)."""
    s = (text or "").lower()
    s = s.replace("@", "a").replace("!", "i").replace("|", "l")
    s = _NON_ALNUM_SPACE_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s.translate(_OCR_TRANS)


def _compact_key(text: str) -> str:
    return _NON_ALNUM_RE.sub("", _norm_ocr_fuzzy(text))


_CATALOG_EXACT_CACHE: dict[
    tuple[int, str, str, str],
    tuple[dict[str, CatalogIndexEntry], dict[str, CatalogIndexEntry]],
] = {}


def _get_catalog_lookup(
    catalog: list[AramAugmentInfo],
) -> tuple[
    list[CatalogIndexEntry],
    dict[str, CatalogIndexEntry],
    dict[str, CatalogIndexEntry],
]:
    cache_key = (
        len(catalog),
        catalog[0].name,
        catalog[-1].name,
        catalog[len(catalog) // 2].name,
    )
    cached_entries = _CATALOG_INDEX_CACHE.get(cache_key)
    cached_exact = _CATALOG_EXACT_CACHE.get(cache_key)
    if cached_entries is not None and cached_exact is not None:
        return cached_entries, cached_exact[0], cached_exact[1]

    entries: list[CatalogIndexEntry] = []
    exact_by_norm: dict[str, CatalogIndexEntry] = {}
    exact_by_compact: dict[str, CatalogIndexEntry] = {}
    seen_catalog_keys: set[str] = set()
    for aug in catalog:
        norm = _norm_text(aug.name)
        fuzzy = _norm_ocr_fuzzy(aug.name)
        comp = _NON_ALNUM_RE.sub("", fuzzy)
        if not comp or comp in seen_catalog_keys:
            continue
        seen_catalog_keys.add(comp)
        entry: CatalogIndexEntry = (aug, norm, fuzzy, comp, frozenset(fuzzy.split()))
        entries.append(entry)
        if norm and norm not in exact_by_norm:
            exact_by_norm[norm] = entry
        if comp not in exact_by_compact:
            exact_by_compact[comp] = entry

    if len(_CATALOG_INDEX_CACHE) >= _CATALOG_INDEX_CACHE_MAX:
        oldest = next(iter(_CATALOG_INDEX_CACHE))
        _CATALOG_INDEX_CACHE.pop(oldest, None)
        _CATALOG_EXACT_CACHE.pop(oldest, None)
    _CATALOG_INDEX_CACHE[cache_key] = entries
    _CATALOG_EXACT_CACHE[cache_key] = (exact_by_norm, exact_by_compact)
    return entries, exact_by_norm, exact_by_compact


def _get_catalog_index(catalog: list[AramAugmentInfo]) -> list[CatalogIndexEntry]:
    return _get_catalog_lookup(catalog)[0]


def _best_catalog_match(
    candidate_text: str,
    catalog_entries: list[CatalogIndexEntry],
    *,
    cy: float,
    exact_by_norm: dict[str, CatalogIndexEntry] | None = None,
    exact_by_compact: dict[str, CatalogIndexEntry] | None = None,
) -> tuple[AramAugmentInfo | None, float]:
    """Match one OCR line (or 2-line title join) against the augment catalog."""
    raw_norm = _norm_text(candidate_text)
    if len(raw_norm) < 3 or len(raw_norm) > 64:
        return None, 0.0
    fuzzy_norm = _norm_ocr_fuzzy(candidate_text)
    compact = _NON_ALNUM_RE.sub("", fuzzy_norm)
    compact_len = len(compact)
    if compact_len < 3:
        return None, 0.0

    # Mild positional bonus when line sits in the card title/header vertical band
    pos_bonus = 0.03 if 0.14 <= cy <= 0.56 else 0.0

    # O(1) exact-match fast-path skips SequenceMatcher scans over the whole catalog
    if exact_by_norm is not None:
        exact_hit = exact_by_norm.get(raw_norm)
        if exact_hit is not None:
            return exact_hit[0], round(min(1.0, 1.0 + pos_bonus), 4)
    if exact_by_compact is not None:
        comp_hit = exact_by_compact.get(compact)
        if comp_hit is not None:
            return comp_hit[0], round(min(1.0, 1.0 + pos_bonus), 4)

    cand_tokens = set(fuzzy_norm.split())

    best_item: AramAugmentInfo | None = None
    best_score = 0.0

    for item, item_norm, item_fuzzy, item_compact, item_tokens in catalog_entries:
        score = 0.0
        item_comp_len = len(item_compact)
        if raw_norm == item_norm or compact == item_compact:
            score = 1.0
        elif fuzzy_norm == item_fuzzy:
            score = 0.98
        elif len(item_norm) >= 6 and len(raw_norm) <= len(item_norm) + 12:
            # Guard against long body sentences accidentally matching a short title
            if item_fuzzy in fuzzy_norm:
                ratio_len = item_comp_len / max(1, compact_len)
                score = 0.90 + 0.06 * min(1.0, ratio_len)
            elif fuzzy_norm in item_fuzzy and compact_len >= max(6, int(item_comp_len * 0.72)):
                score = 0.87

        if score < 0.86:
            min_len = compact_len if compact_len < item_comp_len else item_comp_len
            len_upper_bound = (2.0 * min_len) / max(1, compact_len + item_comp_len)
            tok_overlap = (
                len(cand_tokens & item_tokens) / len(item_tokens)
                if item_tokens
                else 0.0
            )
            if len_upper_bound < 0.72 and tok_overlap == 0.0:
                continue
            seq = SequenceMatcher(None, compact, item_compact).ratio()
            # Token Jaccard helps multi-word titles when a trailing icon char gets noisy
            blended = max(seq, seq * 0.72 + tok_overlap * 0.28)
            # Short 1-word names need tighter string similarity to avoid false hits
            if min_len <= 5 and blended < 0.89:
                continue
            if blended >= 0.79:
                score = max(score, blended * 0.95)

        if score > 0.0:
            total = min(1.0, score + pos_bonus)
            if total > best_score:
                best_score = total
                best_item = item

    if best_item is None or best_score < 0.78:
        return None, 0.0
    return best_item, round(best_score, 4)


def extract_offered_augments_from_ocr_lines(
    lines: list[OcrLine],
    catalog: list[AramAugmentInfo],
    column_rarities: list[str] | None = None,
) -> tuple[bool, list[str], str, float, int, bool]:
    """Identify the 3 offered augment cards from normalized OCR text lines.

    Returns:
        (screen_detected, slots, detected_rarity, confidence, matched_count, ui_marker_detected)
    """
    if not lines or not catalog:
        return False, ["", "", ""], "auto", 0.0, 0, False

    # Normalize pixel coordinates automatically if a caller passes raw pixels (> 1.5)
    norm_lines: list[OcrLine] = lines
    if any(line.cx > 1.5 or line.cy > 1.5 for line in lines):
        max_x = max((line.cx + line.w * 0.5 for line in lines), default=1920.0)
        max_y = max((line.cy + line.h * 0.5 for line in lines), default=1080.0)
        scale_x = max(1.0, max_x)
        scale_y = max(1.0, max_y)
        norm_lines = [
            OcrLine(
                text=line.text,
                cx=max(0.0, min(1.0, line.cx / scale_x)),
                cy=max(0.0, min(1.0, line.cy / scale_y)),
                w=line.w / scale_x,
                h=line.h / scale_y,
            )
            for line in lines
        ]

    # 1. Detect unmistakable modal header / refresh button cues
    ui_header_detected = False
    ui_refresh_hits = 0
    for line in norm_lines:
        txt = _norm_text(line.text)
        if not txt:
            continue
        if line.cy <= 0.45 and any(marker in txt for marker in _UI_HEADER_MARKERS):
            ui_header_detected = True
        elif line.cy >= 0.52 and len(txt) <= 22:
            if any(
                txt == marker
                or txt.startswith(f"{marker} ")
                or f" {marker}" in txt
                for marker in _UI_BUTTON_MARKERS
            ):
                ui_refresh_hits += 1

    ui_marker_detected = bool(ui_header_detected or ui_refresh_hits >= 1)

    # 2. Reuse cached normalized catalog index & O(1) exact-match maps
    catalog_entries, exact_by_norm, exact_by_compact = _get_catalog_lookup(catalog)

    # 3. Bucket card-region lines into the 3 columns [left, middle, right]
    column_lines: list[list[OcrLine]] = [[], [], []]
    for line in norm_lines:
        if not (0.10 <= line.cy <= 0.85):
            continue
        text_clean = (line.text or "").strip()
        if not text_clean:
            continue
        for col_idx, (lo_x, hi_x) in enumerate(_COLUMN_BOUNDS):
            if lo_x <= line.cx <= hi_x:
                column_lines[col_idx].append(line)
                break

    # 4. Score single lines AND vertically adjacent pairs (wrapped titles) per column
    column_candidates: list[list[tuple[AramAugmentInfo, float]]] = [[], [], []]
    for col_idx in range(3):
        col_sorted = sorted(column_lines[col_idx], key=lambda item: (item.cy, item.cx))
        candidate_strings: list[tuple[str, float]] = [
            (line.text, line.cy) for line in col_sorted
        ]
        for idx in range(len(col_sorted) - 1):
            a = col_sorted[idx]
            b = col_sorted[idx + 1]
            # Join adjacent lines only when close vertically & short title length
            if 0.0 <= (b.cy - a.cy) <= 0.07 and len(a.text) <= 28 and len(b.text) <= 28:
                candidate_strings.append((f"{a.text} {b.text}", (a.cy + b.cy) * 0.5))

        best_per_aug: dict[str, tuple[AramAugmentInfo, float]] = {}
        for text_cand, cand_cy in candidate_strings:
            aug, score = _best_catalog_match(
                text_cand,
                catalog_entries,
                cy=cand_cy,
                exact_by_norm=exact_by_norm,
                exact_by_compact=exact_by_compact,
            )
            if aug is None:
                continue
            prev = best_per_aug.get(aug.name)
            if prev is None or score > prev[1]:
                best_per_aug[aug.name] = (aug, score)

        column_candidates[col_idx] = sorted(
            best_per_aug.values(),
            key=lambda pair: pair[1],
            reverse=True,
        )

    # 5. Assign distinct best match per column (global greedy by confidence)
    slots = ["", "", ""]
    slot_items: list[AramAugmentInfo | None] = [None, None, None]
    slot_scores: list[float] = [0.0, 0.0, 0.0]

    flat_candidates: list[tuple[float, int, AramAugmentInfo]] = []
    for col_idx in range(3):
        for aug, score in column_candidates[col_idx][:4]:
            flat_candidates.append((score, col_idx, aug))
    flat_candidates.sort(key=lambda row: row[0], reverse=True)

    used_names: set[str] = set()
    for score, col_idx, aug in flat_candidates:
        if slots[col_idx]:
            continue
        if aug.name in used_names:
            continue
        slots[col_idx] = aug.name
        slot_items[col_idx] = aug
        slot_scores[col_idx] = score
        used_names.add(aug.name)

    matched_indices = [idx for idx in range(3) if slots[idx]]
    matched_count = len(matched_indices)
    if matched_count < 2:
        # Strict false-positive suppression: never pop the overlay on 0 or 1 match
        return False, ["", "", ""], "auto", 0.0, 0, ui_marker_detected

    matched_scores = [slot_scores[idx] for idx in matched_indices]
    avg_score = sum(matched_scores) / len(matched_scores)
    min_score = min(matched_scores)

    # Require either 3 solid card matches, or 2+ cards backed by a modal marker
    # or exceptionally clean exact-like 2-card recognition.
    if matched_count == 3:
        screen_detected = avg_score >= 0.80
    elif ui_marker_detected:
        screen_detected = avg_score >= 0.78
    else:
        screen_detected = (
            min_score >= 0.88
            and avg_score >= 0.91
            and all(len(_compact_key(slots[idx])) >= 6 for idx in matched_indices)
        )

    if not screen_detected:
        return False, ["", "", ""], "auto", 0.0, 0, ui_marker_detected

    # 6. Infer rarity: prioritize catalog consensus on matched cards, else border tint
    detected_rarity = "auto"
    catalog_rarities = [
        item.rarity
        for item in slot_items
        if item is not None and item.rarity in {"silver", "gold", "prismatic"}
    ]
    if catalog_rarities:
        top_r, top_n = Counter(catalog_rarities).most_common(1)[0]
        if top_n >= 2 or len(catalog_rarities) == 1:
            detected_rarity = top_r
    if detected_rarity == "auto" and column_rarities:
        valid_col_r = [r for r in column_rarities if r in {"silver", "gold", "prismatic"}]
        if valid_col_r:
            top_r, top_n = Counter(valid_col_r).most_common(1)[0]
            if top_n >= 2:
                detected_rarity = top_r

    raw_confidence = avg_score * (0.72 + 0.28 * (matched_count / 3.0))
    if ui_marker_detected:
        raw_confidence = min(0.99, raw_confidence + 0.07)
    confidence = round(max(0.0, min(0.99, raw_confidence)), 3)

    return True, slots, detected_rarity, confidence, matched_count, ui_marker_detected


# Persistent PowerShell + .NET Screen Capture + Windows.Media.Ocr worker script.
# Purely OS-level screen pixels + WinRT OCR (zero process/memory access).
_WINDOWS_OCR_PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
try {
    [System.Diagnostics.Process]::GetCurrentProcess().PriorityClass = 'BelowNormal'
} catch {}

Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Runtime.WindowsRuntime

$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Foundation, ContentType=WindowsRuntime]

$asTaskMethod = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and
    $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($WinRtTask, $ResultType) {
    $netTask = $asTaskMethod.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}

$ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $ocrEngine) {
    $lang = [Windows.Globalization.Language]::new('en-US')
    $ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
}

function Sample-FrameHashAndRarities($bmp) {
    $hash = [int64]17
    $rarities = @('auto', 'auto', 'auto')
    try {
        $colRatios = @(0.22, 0.50, 0.78)
        for ($colIdx = 0; $colIdx -lt 3; $colIdx++) {
            $cxRatio = $colRatios[$colIdx]
            $silverVotes = 0
            $goldVotes = 0
            $prismVotes = 0
            foreach ($dy in @(0.16, 0.24, 0.34, 0.48)) {
                foreach ($dx in @(-0.07, 0.0, 0.07)) {
                    $px = [Math]::Max(0, [Math]::Min($bmp.Width - 1, [int](($cxRatio + $dx) * $bmp.Width)))
                    $py = [Math]::Max(0, [Math]::Min($bmp.Height - 1, [int]($dy * $bmp.Height)))
                    $c = $bmp.GetPixel($px, $py)
                    $hash = (($hash * 31) + ([int64]($c.R -shr 2) -shl 12) + ([int64]($c.G -shr 2) -shl 6) + [int64]($c.B -shr 2)) -band 0x7FFFFFFFFFFFF
                    $maxC = [Math]::Max($c.R, [Math]::Max($c.G, $c.B))
                    $minC = [Math]::Min($c.R, [Math]::Min($c.G, $c.B))
                    if ($maxC -lt 65) { continue }
                    if (($c.R -gt ($c.B + 42)) -and ($c.G -gt ($c.B + 22)) -and ($c.R -ge $c.G)) {
                        $goldVotes++
                    } elseif ((($c.R -gt 135) -and ($c.B -gt 145) -and ($c.G -lt ($c.R - 18))) -or (($c.B -gt 170) -and ($c.R -lt 110) -and ($c.G -gt 140))) {
                        $prismVotes++
                    } elseif (($c.B -ge $c.R) -and (($maxC - $minC) -lt 58) -and ($maxC -ge 120)) {
                        $silverVotes++
                    }
                }
            }
            $top = [Math]::Max($silverVotes, [Math]::Max($goldVotes, $prismVotes))
            if ($top -ge 2) {
                if ($prismVotes -eq $top) { $rarities[$colIdx] = 'prismatic' }
                elseif ($goldVotes -eq $top) { $rarities[$colIdx] = 'gold' }
                else { $rarities[$colIdx] = 'silver' }
            }
        }
    } catch {}
    return @{ hash = $hash; rarities = $rarities }
}

$bmp = $null
$gfx = $null
$scaledBmp = $null
$scaledGfx = $null
$ms = New-Object System.IO.MemoryStream
$lastRoiW = 0
$lastRoiH = 0
$lastHash = [int64]-1
$scanCount = 0

[Console]::Out.WriteLine('{"ready":true}')
[Console]::Out.Flush()

try {
    while ($null -ne ($cmd = [Console]::In.ReadLine())) {
        $trim = $cmd.Trim()
        if ($trim -eq 'QUIT') { break }
        if ($trim -ne 'SCAN' -and $trim -ne 'SCAN_FORCE') { continue }
        $forceScan = ($trim -eq 'SCAN_FORCE')
        $raStream = $null
        $outStream = $null
        $decoder = $null
        $softBmp = $null
        try {
            if ($null -eq $ocrEngine) {
                [Console]::Out.WriteLine('{"ok":false,"error":"ocr_engine_unavailable"}')
                [Console]::Out.Flush()
                continue
            }
            $bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
            $roiX = $bounds.X + [int]($bounds.Width * 0.08)
            $roiY = $bounds.Y + [int]($bounds.Height * 0.10)
            $roiW = [Math]::Max(320, [int]($bounds.Width * 0.84))
            $roiH = [Math]::Max(240, [int]($bounds.Height * 0.78))

            if ($null -eq $bmp -or $roiW -ne $lastRoiW -or $roiH -ne $lastRoiH) {
                if ($null -ne $scaledGfx) { $scaledGfx.Dispose(); $scaledGfx = $null }
                if ($null -ne $scaledBmp) { $scaledBmp.Dispose(); $scaledBmp = $null }
                if ($null -ne $gfx) { $gfx.Dispose(); $gfx = $null }
                if ($null -ne $bmp) { $bmp.Dispose(); $bmp = $null }
                $bmp = New-Object System.Drawing.Bitmap($roiW, $roiH, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
                $gfx = [System.Drawing.Graphics]::FromImage($bmp)
                if ($roiW -gt 1280) {
                    $ocrW = 1280
                    $ocrH = [Math]::Max(200, [int]($roiH * (1280.0 / $roiW)))
                    $scaledBmp = New-Object System.Drawing.Bitmap($ocrW, $ocrH, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
                    $scaledGfx = [System.Drawing.Graphics]::FromImage($scaledBmp)
                    $scaledGfx.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::Bilinear
                }
                $lastRoiW = $roiW
                $lastRoiH = $roiH
                $lastHash = [int64]-1
            }

            $gfx.CopyFromScreen($roiX, $roiY, 0, 0, (New-Object System.Drawing.Size($roiW, $roiH)))

            $sample = Sample-FrameHashAndRarities $bmp
            $curHash = [int64]$sample.hash
            $colRarities = $sample.rarities
            if (-not $forceScan -and $curHash -eq $lastHash) {
                [Console]::Out.WriteLine('{"ok":true,"unchanged":true}')
                [Console]::Out.Flush()
                continue
            }
            $lastHash = $curHash

            $ocrBmp = $bmp
            $ocrW = $roiW
            $ocrH = $roiH
            if ($null -ne $scaledBmp -and $null -ne $scaledGfx) {
                $scaledGfx.DrawImage($bmp, 0, 0, $scaledBmp.Width, $scaledBmp.Height)
                $ocrBmp = $scaledBmp
                $ocrW = $scaledBmp.Width
                $ocrH = $scaledBmp.Height
            }

            $ms.SetLength(0)
            $ms.Position = 0
            $ocrBmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Bmp)
            $bytes = $ms.GetBuffer()
            $len = [int]$ms.Length

            $raStream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
            $outStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForWrite($raStream)
            $outStream.Write($bytes, 0, $len)
            $outStream.Flush()
            $raStream.Seek(0)

            $decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($raStream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $softBmp = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $ocrResult = Await-WinRT ($ocrEngine.RecognizeAsync($softBmp)) ([Windows.Media.Ocr.OcrResult])

            $lineList = New-Object System.Collections.ArrayList
            foreach ($line in $ocrResult.Lines) {
                $words = $line.Words
                if ($null -eq $words -or $words.Count -eq 0) { continue }
                $minX = [double]::MaxValue
                $minY = [double]::MaxValue
                $maxX = [double]::MinValue
                $maxY = [double]::MinValue
                foreach ($w in $words) {
                    $r = $w.BoundingRect
                    if ($r.X -lt $minX) { $minX = $r.X }
                    if ($r.Y -lt $minY) { $minY = $r.Y }
                    if (($r.X + $r.Width) -gt $maxX) { $maxX = $r.X + $r.Width }
                    if (($r.Y + $r.Height) -gt $maxY) { $maxY = $r.Y + $r.Height }
                }
                $cx = (0.08 + ((($minX + $maxX) * 0.5) / $ocrW) * 0.84)
                $cy = (0.10 + ((($minY + $maxY) * 0.5) / $ocrH) * 0.78)
                $nw = (($maxX - $minX) / $ocrW) * 0.84
                $nh = (($maxY - $minY) / $ocrH) * 0.78
                $null = $lineList.Add(@{
                    text = [string]$line.Text
                    cx = [Math]::Round($cx, 4)
                    cy = [Math]::Round($cy, 4)
                    w = [Math]::Round($nw, 4)
                    h = [Math]::Round($nh, 4)
                })
            }
            $payload = @{
                ok = $true
                lines = @($lineList)
                col_rarities = $colRarities
            } | ConvertTo-Json -Compress -Depth 4
            [Console]::Out.WriteLine($payload)
            [Console]::Out.Flush()
        } catch {
            $errObj = @{ ok = $false; error = $_.Exception.Message } | ConvertTo-Json -Compress
            [Console]::Out.WriteLine($errObj)
            [Console]::Out.Flush()
        } finally {
            if ($null -ne $softBmp) { $softBmp.Dispose() }
            if ($null -ne $decoder -and ($decoder -is [System.IDisposable])) { $decoder.Dispose() }
            if ($null -ne $outStream) { $outStream.Dispose() }
            if ($null -ne $raStream) { $raStream.Dispose() }
            $scanCount++
            if (($scanCount % 25) -eq 0) {
                [GC]::Collect(0, [System.GCCollectionMode]::Optimized)
            }
        }
    }
} finally {
    if ($null -ne $scaledGfx) { $scaledGfx.Dispose() }
    if ($null -ne $scaledBmp) { $scaledBmp.Dispose() }
    if ($null -ne $gfx) { $gfx.Dispose() }
    if ($null -ne $bmp) { $bmp.Dispose() }
    if ($null -ne $ms) { $ms.Dispose() }
}
"""

_MACOS_VISION_SWIFT_SCRIPT = r"""
import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count > 1 else {
    print("{\"ok\":false,\"error\":\"missing_image_path\"}")
    exit(1)
}
let path = CommandLine.arguments[1]
guard let img = NSImage(contentsOfFile: path),
      let cgImg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    print("{\"ok\":false,\"error\":\"image_load_failed\"}")
    exit(1)
}

var linesOut: [[String: Any]] = []
let request = VNRecognizeTextRequest { req, _ in
    guard let obs = req.results as? [VNRecognizedTextObservation] else { return }
    for o in obs {
        guard let cand = o.topCandidates(1).first else { continue }
        let box = o.boundingBox
        let cx = box.origin.x + box.size.width * 0.5
        let cy = 1.0 - (box.origin.y + box.size.height * 0.5)
        linesOut.append([
            "text": cand.string,
            "cx": round(cx * 10000.0) / 10000.0,
            "cy": round(cy * 10000.0) / 10000.0,
            "w": round(box.size.width * 10000.0) / 10000.0,
            "h": round(box.size.height * 10000.0) / 10000.0,
        ])
    }
}
request.recognitionLevel = .fast
let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
try? handler.perform([request])

let obj: [String: Any] = ["ok": true, "lines": linesOut, "col_rarities": []]
if let data = try? JSONSerialization.data(withJSONObject: obj),
   let str = String(data: data, encoding: .utf8) {
    print(str)
}
"""


class _WindowsWinRTOcrWorker:
    """Persistent PowerShell WinRT OCR child process with frame-hash skipping and idle reaping."""

    _IDLE_TTL = 90.0

    def __init__(self, shell_exe: str) -> None:
        self._shell_exe = shell_exe
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._last_result: tuple[list[OcrLine], list[str] | None] | None = None
        self._last_used: float = 0.0
        self._force_next: bool = False
        self._idle_reap_task: asyncio.Task[None] | None = None

    def reset_frame_cache(self) -> None:
        """Force the next capture to execute full OCR instead of returning cached unchanged frame."""
        self._last_result = None
        self._force_next = True

    def _cancel_idle_reaper(self) -> None:
        task = self._idle_reap_task
        self._idle_reap_task = None
        if task is not None and not task.done():
            task.cancel()

    def _schedule_idle_reaper(self) -> None:
        self._cancel_idle_reaper()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _reap() -> None:
            try:
                while self._proc is not None and self._proc.returncode is None:
                    elapsed = time.monotonic() - self._last_used
                    wait_for = self._IDLE_TTL - elapsed
                    if wait_for > 0:
                        await asyncio.sleep(wait_for)
                        continue
                    if self._lock.locked():
                        await asyncio.sleep(5.0)
                        continue
                    self._idle_reap_task = None
                    await self.aclose()
                    return
            except asyncio.CancelledError:
                return

        self._idle_reap_task = loop.create_task(_reap(), name="draftsage-ocr-idle-reaper")

    async def _ensure_started(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc

        import subprocess

        encoded = base64.b64encode(_WINDOWS_OCR_PS_SCRIPT.encode("utf-16-le")).decode("ascii")
        extra_kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            extra_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = await asyncio.create_subprocess_exec(
            self._shell_exe,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
            encoded,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **extra_kwargs,
        )
        assert proc.stdout is not None
        try:
            ready_raw = await asyncio.wait_for(proc.stdout.readline(), timeout=5.0)
        except Exception:
            proc.kill()
            await proc.wait()
            raise
        if not ready_raw:
            err_msg = ""
            if proc.stderr is not None:
                err_msg = (await proc.stderr.read()).decode("utf-8", errors="replace").strip()
            proc.kill()
            await proc.wait()
            raise RuntimeError(err_msg or "Windows OCR worker failed to initialize")

        self._proc = proc
        self._last_used = time.monotonic()
        self._schedule_idle_reaper()
        return proc

    async def capture_and_ocr(self) -> tuple[list[OcrLine], list[str] | None]:
        async with self._lock:
            proc = await self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            use_force = self._force_next or self._last_result is None
            cmd_bytes = b"SCAN_FORCE\n" if use_force else b"SCAN\n"
            self._force_next = False
            try:
                proc.stdin.write(cmd_bytes)
                await proc.stdin.drain()
                raw_line = await asyncio.wait_for(proc.stdout.readline(), timeout=1.6)
            except Exception:
                await self.aclose()
                raise

            if not raw_line:
                await self.aclose()
                raise RuntimeError("Windows OCR worker exited unexpectedly")

            self._last_used = time.monotonic()
            self._schedule_idle_reaper()

            payload = json.loads(raw_line.decode("utf-8", errors="replace"))
            if not payload.get("ok"):
                raise RuntimeError(str(payload.get("error") or "WinRT OCR scan failed"))

            if payload.get("unchanged"):
                if self._last_result is not None:
                    return self._last_result
                return [], None

            raw_lines = payload.get("lines") or []
            lines = [
                OcrLine(
                    text=str(entry.get("text") or ""),
                    cx=float(entry.get("cx") or 0.0),
                    cy=float(entry.get("cy") or 0.0),
                    w=float(entry.get("w") or 0.0),
                    h=float(entry.get("h") or 0.0),
                )
                for entry in raw_lines
                if isinstance(entry, dict) and entry.get("text")
            ]
            col_rarities = [
                str(r) for r in (payload.get("col_rarities") or [])
            ] or None
            result = (lines, col_rarities)
            self._last_result = result
            return result

    async def aclose(self) -> None:
        self._cancel_idle_reaper()
        self._last_result = None
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.returncode is None and proc.stdin is not None:
                proc.stdin.write(b"QUIT\n")
                await proc.stdin.drain()
                await asyncio.wait_for(proc.wait(), timeout=1.0)
        except Exception:
            if proc.returncode is None:
                proc.kill()
                try:
                    await proc.wait()
                except Exception:
                    pass


class _MacOsVisionOcrWorker:
    """macOS screencapture + compiled Apple Vision OCR worker (with swift fallback)."""

    def __init__(self, screencapture_bin: str, swift_bin: str) -> None:
        self._screencapture_bin = screencapture_bin
        self._swift_bin = swift_bin
        self._swiftc_bin = shutil.which("swiftc")
        self._compiled_bin: Path | None = None
        self._compile_attempted = False
        self._lock = asyncio.Lock()
        self._tmp_dir: Path | None = None
        self._swift_script: Path | None = None
        self._ensure_workspace()

    def _ensure_workspace(self) -> tuple[Path, Path]:
        """Ensure temp directory and vision_ocr.swift exist (recreating after aclose/cleanup)."""
        if self._tmp_dir is None or not self._tmp_dir.exists():
            self._tmp_dir = Path(tempfile.mkdtemp(prefix="draftsage_ocr_"))
            self._swift_script = self._tmp_dir / "vision_ocr.swift"
            self._compiled_bin = None
            self._compile_attempted = False
        if self._swift_script is None:
            self._swift_script = self._tmp_dir / "vision_ocr.swift"
        if not self._swift_script.is_file():
            self._swift_script.write_text(_MACOS_VISION_SWIFT_SCRIPT, encoding="utf-8")
        return self._tmp_dir, self._swift_script

    def reset_frame_cache(self) -> None:
        pass

    async def _ensure_binary(self) -> Path | None:
        tmp_dir, swift_script = self._ensure_workspace()
        if self._compile_attempted:
            return self._compiled_bin if (self._compiled_bin and self._compiled_bin.is_file()) else None
        self._compile_attempted = True
        if not self._swiftc_bin:
            return None
        out_bin = tmp_dir / "vision_ocr"
        try:
            proc = await asyncio.create_subprocess_exec(
                self._swiftc_bin,
                "-O",
                str(swift_script),
                "-o",
                str(out_bin),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(proc.wait(), timeout=15.0)
            if proc.returncode == 0 and out_bin.is_file():
                self._compiled_bin = out_bin
                return out_bin
        except Exception:
            pass
        return None

    async def capture_and_ocr(self) -> tuple[list[OcrLine], list[str] | None]:
        async with self._lock:
            tmp_dir, swift_script = self._ensure_workspace()
            img_path = tmp_dir / "frame.png"
            try:
                cap = await asyncio.create_subprocess_exec(
                    self._screencapture_bin,
                    "-x",
                    str(img_path),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(cap.wait(), timeout=1.2)
                if not img_path.exists():
                    raise RuntimeError("screencapture produced no output")

                compiled = await self._ensure_binary()
                if compiled is not None:
                    cmd = [str(compiled), str(img_path)]
                else:
                    cmd = [self._swift_bin, str(swift_script), str(img_path)]

                ocr_proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out, _ = await asyncio.wait_for(ocr_proc.communicate(), timeout=2.5)
                payload = json.loads(out.decode("utf-8", errors="replace") or "{}")
                if not payload.get("ok"):
                    raise RuntimeError(str(payload.get("error") or "Vision OCR failed"))
                lines = [
                    OcrLine(
                        text=str(entry.get("text") or ""),
                        cx=float(entry.get("cx") or 0.0),
                        cy=float(entry.get("cy") or 0.0),
                        w=float(entry.get("w") or 0.0),
                        h=float(entry.get("h") or 0.0),
                    )
                    for entry in (payload.get("lines") or [])
                    if isinstance(entry, dict) and entry.get("text")
                ]
                return lines, None
            finally:
                try:
                    img_path.unlink(missing_ok=True)
                except OSError:
                    pass

    async def aclose(self) -> None:
        async with self._lock:
            tmp_dir = self._tmp_dir
            self._tmp_dir = None
            self._swift_script = None
            self._compiled_bin = None
            self._compile_attempted = False
            if tmp_dir is not None:
                try:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                except Exception:
                    pass


class AugmentScreenScanner:
    """Platform-aware passive OCR scanner for ARAM: Mayhem augment cards."""

    def __init__(self) -> None:
        self.backend_name = "unavailable"
        self._worker: Any = None

        if sys.platform == "win32":
            ps_bin = shutil.which("powershell.exe") or shutil.which("powershell") or shutil.which("pwsh")
            if ps_bin:
                self.backend_name = "windows_winrt_ocr"
                self._worker = _WindowsWinRTOcrWorker(ps_bin)
        elif sys.platform == "darwin":
            cap_bin = shutil.which("screencapture")
            swift_bin = shutil.which("swift")
            if cap_bin and swift_bin:
                self.backend_name = "macos_vision_ocr"
                self._worker = _MacOsVisionOcrWorker(cap_bin, swift_bin)

    @property
    def is_available(self) -> bool:
        return self._worker is not None

    def reset_frame_cache(self) -> None:
        """Invalidate any cached OCR frame hash so the next scan executes a full OCR pass."""
        if self._worker is not None and hasattr(self._worker, "reset_frame_cache"):
            self._worker.reset_frame_cache()

    async def scan_once(self, catalog: list[AramAugmentInfo]) -> ScreenScanResult:
        """Capture one frame and extract offered augment card titles."""
        t0 = time.perf_counter()
        if self._worker is None:
            return ScreenScanResult(
                ok=True,
                backend="unavailable",
                screen_detected=False,
                slots=["", "", ""],
                detected_rarity="auto",
                confidence=0.0,
                matched_count=0,
                ui_marker_detected=False,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                error="",
            )

        if not catalog:
            return ScreenScanResult(
                ok=False,
                backend=self.backend_name,
                error="Augment catalog not loaded yet.",
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        try:
            lines, col_rarities = await self._worker.capture_and_ocr()
        except Exception as exc:
            return ScreenScanResult(
                ok=False,
                backend=self.backend_name,
                error=str(exc),
                latency_ms=int((time.perf_counter() - t0) * 1000),
            )

        screen_detected, slots, rarity, confidence, matched_count, ui_marker = (
            extract_offered_augments_from_ocr_lines(
                lines,
                catalog,
                column_rarities=col_rarities,
            )
        )
        return ScreenScanResult(
            ok=True,
            backend=self.backend_name,
            screen_detected=screen_detected,
            slots=slots,
            detected_rarity=rarity,
            confidence=confidence,
            matched_count=matched_count,
            ui_marker_detected=ui_marker,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            error="",
        )

    async def aclose(self) -> None:
        if self._worker is not None:
            await self._worker.aclose()
