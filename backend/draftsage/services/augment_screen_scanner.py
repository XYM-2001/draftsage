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


def _norm_text(text: str) -> str:
    """Lowercase alphanumeric-and-space normalization for OCR tolerance."""
    s = (text or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _norm_ocr_fuzzy(text: str) -> str:
    """Aggressive OCR-confusion normalization (1/l/i, 0/o, 5/s, @/a)."""
    s = (text or "").lower()
    s = s.replace("@", "a").replace("!", "i").replace("|", "l")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.translate(str.maketrans({"0": "o", "1": "i", "5": "s", "8": "b"}))


def _compact_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _norm_ocr_fuzzy(text))


def _best_catalog_match(
    candidate_text: str,
    catalog_entries: list[tuple[AramAugmentInfo, str, str, str, list[str]]],
    *,
    cy: float,
) -> tuple[AramAugmentInfo | None, float]:
    """Match one OCR line (or 2-line title join) against the augment catalog."""
    raw_norm = _norm_text(candidate_text)
    if len(raw_norm) < 3 or len(raw_norm) > 64:
        return None, 0.0
    fuzzy_norm = _norm_ocr_fuzzy(candidate_text)
    compact = _compact_key(candidate_text)
    if len(compact) < 3:
        return None, 0.0

    # Mild positional bonus when line sits in the card title/header vertical band
    pos_bonus = 0.03 if 0.14 <= cy <= 0.56 else 0.0
    cand_tokens = set(fuzzy_norm.split())

    best_item: AramAugmentInfo | None = None
    best_score = 0.0

    for item, item_norm, item_fuzzy, item_compact, item_tokens in catalog_entries:
        score = 0.0
        if raw_norm == item_norm or compact == item_compact:
            score = 1.0
        elif fuzzy_norm == item_fuzzy:
            score = 0.98
        elif len(item_norm) >= 6 and len(raw_norm) <= len(item_norm) + 12:
            # Guard against long body sentences accidentally matching a short title
            if item_fuzzy in fuzzy_norm:
                ratio_len = len(item_compact) / max(1, len(compact))
                score = 0.90 + 0.06 * min(1.0, ratio_len)
            elif fuzzy_norm in item_fuzzy and len(compact) >= max(6, int(len(item_compact) * 0.72)):
                score = 0.87

        if score < 0.86:
            seq = SequenceMatcher(None, compact, item_compact).ratio()
            # Token Jaccard helps multi-word titles when a trailing icon char gets noisy
            tok_overlap = (
                len(cand_tokens & set(item_tokens)) / max(1, len(set(item_tokens)))
                if item_tokens
                else 0.0
            )
            blended = max(seq, seq * 0.72 + tok_overlap * 0.28)
            # Short 1-word names need tighter string similarity to avoid false hits
            min_len = min(len(compact), len(item_compact))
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

    # 2. Pre-index catalog entries once
    catalog_entries: list[tuple[AramAugmentInfo, str, str, str, list[str]]] = []
    seen_catalog_keys: set[str] = set()
    for aug in catalog:
        norm = _norm_text(aug.name)
        fuzzy = _norm_ocr_fuzzy(aug.name)
        comp = _compact_key(aug.name)
        if not comp or comp in seen_catalog_keys:
            continue
        seen_catalog_keys.add(comp)
        catalog_entries.append((aug, norm, fuzzy, comp, fuzzy.split()))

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
            aug, score = _best_catalog_match(text_cand, catalog_entries, cy=cand_cy)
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

function Classify-ColRarity($bmp, $colIdx) {
    try {
        $cxRatio = @(0.22, 0.50, 0.78)[$colIdx]
        $silverVotes = 0
        $goldVotes = 0
        $prismVotes = 0
        foreach ($dy in @(0.16, 0.24, 0.34, 0.48)) {
            foreach ($dx in @(-0.07, 0.0, 0.07)) {
                $px = [Math]::Max(0, [Math]::Min($bmp.Width - 1, [int](($cxRatio + $dx) * $bmp.Width)))
                $py = [Math]::Max(0, [Math]::Min($bmp.Height - 1, [int]($dy * $bmp.Height)))
                $c = $bmp.GetPixel($px, $py)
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
        if ($top -lt 2) { return 'auto' }
        if ($prismVotes -eq $top) { return 'prismatic' }
        if ($goldVotes -eq $top) { return 'gold' }
        return 'silver'
    } catch {
        return 'auto'
    }
}

[Console]::Out.WriteLine('{"ready":true}')
[Console]::Out.Flush()

while ($null -ne ($cmd = [Console]::In.ReadLine())) {
    $trim = $cmd.Trim()
    if ($trim -eq 'QUIT') { break }
    if ($trim -ne 'SCAN') { continue }
    $bmp = $null
    $gfx = $null
    $ms = $null
    $raStream = $null
    $outStream = $null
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

        $bmp = New-Object System.Drawing.Bitmap($roiW, $roiH, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
        $gfx = [System.Drawing.Graphics]::FromImage($bmp)
        $gfx.CopyFromScreen($roiX, $roiY, 0, 0, (New-Object System.Drawing.Size($roiW, $roiH)))

        $colRarities = @(
            (Classify-ColRarity $bmp 0),
            (Classify-ColRarity $bmp 1),
            (Classify-ColRarity $bmp 2)
        )

        $ms = New-Object System.IO.MemoryStream
        $bmp.Save($ms, [System.Drawing.Imaging.ImageFormat]::Png)
        $bytes = $ms.ToArray()

        $raStream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
        $outStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForWrite($raStream)
        $outStream.Write($bytes, 0, $bytes.Length)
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
            $cx = (0.08 + ((($minX + $maxX) * 0.5) / $roiW) * 0.84)
            $cy = (0.10 + ((($minY + $maxY) * 0.5) / $roiH) * 0.78)
            $nw = (($maxX - $minX) / $roiW) * 0.84
            $nh = (($maxY - $minY) / $roiH) * 0.78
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
        if ($null -ne $outStream) { $outStream.Dispose() }
        if ($null -ne $raStream) { $raStream.Dispose() }
        if ($null -ne $ms) { $ms.Dispose() }
        if ($null -ne $gfx) { $gfx.Dispose() }
        if ($null -ne $bmp) { $bmp.Dispose() }
    }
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
    """Persistent PowerShell WinRT OCR child process for low-latency scans."""

    def __init__(self, shell_exe: str) -> None:
        self._shell_exe = shell_exe
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    async def _ensure_started(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc

        encoded = base64.b64encode(_WINDOWS_OCR_PS_SCRIPT.encode("utf-16-le")).decode("ascii")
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
        return proc

    async def capture_and_ocr(self) -> tuple[list[OcrLine], list[str] | None]:
        async with self._lock:
            proc = await self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(b"SCAN\n")
                await proc.stdin.drain()
                raw_line = await asyncio.wait_for(proc.stdout.readline(), timeout=1.6)
            except Exception:
                await self.aclose()
                raise

            if not raw_line:
                await self.aclose()
                raise RuntimeError("Windows OCR worker exited unexpectedly")

            payload = json.loads(raw_line.decode("utf-8", errors="replace"))
            if not payload.get("ok"):
                raise RuntimeError(str(payload.get("error") or "WinRT OCR scan failed"))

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
            return lines, col_rarities

    async def aclose(self) -> None:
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
    """macOS screencapture + Apple Vision OCR fallback worker."""

    def __init__(self, screencapture_bin: str, swift_bin: str) -> None:
        self._screencapture_bin = screencapture_bin
        self._swift_bin = swift_bin
        self._lock = asyncio.Lock()
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="draftsage_ocr_"))
        self._swift_script = self._tmp_dir / "vision_ocr.swift"
        self._swift_script.write_text(_MACOS_VISION_SWIFT_SCRIPT, encoding="utf-8")

    async def capture_and_ocr(self) -> tuple[list[OcrLine], list[str] | None]:
        async with self._lock:
            img_path = self._tmp_dir / "frame.png"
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

            ocr_proc = await asyncio.create_subprocess_exec(
                self._swift_bin,
                str(self._swift_script),
                str(img_path),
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

    async def aclose(self) -> None:
        try:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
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
