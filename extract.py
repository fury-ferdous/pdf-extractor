"""
Open-source PDF -> structured quotation extractor. No AI/LLM, no API keys.

  text-layer PDF -> pdfplumber (words + ruled tables)
  scanned PDF    -> RapidOCR (PaddleOCR models on ONNX) for words with positions
Both feed one layout-aware table parser that maps columns by header synonyms.

Output matches what src/Validate.js expects, so the same validation / REVIEW
logic applies regardless of how the data was read. Anything the parser is not
sure about goes into `warnings` and the document lands in Needs Review.
"""
import io
import os
import re
from datetime import date

import pdfplumber

MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}
CURRENCIES = {"BDT": "BDT", "TK": "BDT", "USD": "USD", "EUR": "EUR", "GBP": "GBP", "INR": "INR", "AED": "AED"}

# (field, predicate on normalised header text); first match wins, order matters.
COLUMN_RULES = [
    ("sl", lambda h: h in ("sl", "sl no", "sl.", "sr", "sr no", "no", "s/n", "#", "serial")),
    ("line_total", lambda h: ("total" in h or "amount" in h) and "unit" not in h),
    ("unit_price", lambda h: "u/p" in h or "unit price" in h or "unit rate" in h or h.startswith("rate") or h.startswith("price")),
    ("qty", lambda h: h.startswith("qty") or h.startswith("quantity") or h == "qnty"),
    ("delivery", lambda h: "delivery" in h or "lead time" in h or "availability" in h),
    ("brand", lambda h: "brand" in h or "make" in h or "manufacturer" in h),
    ("designation", lambda h: "designation" in h or "part no" in h or "part number" in h or "article" in h or h == "code" or "model" in h),
    ("description", lambda h: "description" in h or "requirement" in h or h in ("item", "items", "particulars", "product")),
]


def norm_header(s):
    return re.sub(r"\s+", " ", (s or "").replace("\n", " ")).strip().lower()


def map_columns(headers):
    """headers: list of header strings -> {col_index: field}. None if not a table header."""
    mapping = {}
    for i, h in enumerate(headers):
        h = norm_header(h)
        for field, pred in COLUMN_RULES:
            if pred(h) and field not in mapping.values():
                mapping[i] = field
                break
    fields = set(mapping.values())
    if "qty" in fields and "unit_price" in fields and ("description" in fields or "designation" in fields):
        return mapping
    return None


THOUSANDS_COMMA = re.compile(r"^\d{1,3}(,\d{3})+$|^\d{1,3}(,\d{2})+,\d{3}$")  # 12,500 | 1,234,567 | 1,25,000 (lakh)
DECIMAL_COMMA = re.compile(r"^\d+,\d{1,2}$")  # 12,50


def to_number(s, ocr=False, notes=None):
    """Parse a printed amount. Commas are thousands separators (also Indian/Bangladeshi 1,25,000);
    a dot is the decimal point. Ambiguous input returns None so the row gets flagged, never guessed."""
    if s is None:
        return None
    s = re.sub(r"[^\d.,\-]", "", str(s))
    neg = s.startswith("-")
    s = s.lstrip("-").strip(".,")
    if not s or "-" in s:
        return None
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):          # 1.234,50 (EU)
            s = s.replace(".", "").replace(",", ".")
        else:                                     # 1,234.50
            s = s.replace(",", "")
    elif "," in s:
        if THOUSANDS_COMMA.match(s):
            s = s.replace(",", "")
        elif DECIMAL_COMMA.match(s):
            s = s.replace(",", ".")
        else:
            return None
    elif s.count(".") > 1:                        # 1.234.567
        if re.match(r"^\d{1,3}(\.\d{3})+$", s):
            s = s.replace(".", "")
        else:
            return None
    elif ocr and re.match(r"^\d{1,3}\.\d{3}$", s):
        # OCR often reads a thousands comma as a point; a 3-decimal price is almost never real.
        if notes is not None:
            notes.append(s)
        s = s.replace(".", "")
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def parse_date(s):
    if not s:
        return None
    m = re.search(r"([A-Za-z]{3,9})\.?\s+(\d{1,2})\s*,?\s*(\d{4})", s)
    if m and m.group(1)[:3].lower() in MONTHS:
        try:
            return date(int(m.group(3)), MONTHS[m.group(1)[:3].lower()], int(m.group(2))).isoformat()
        except ValueError:
            return None
    m = re.search(r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})", s)  # dd/mm/yyyy (Bangladesh/EU order)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(2)), int(m.group(1))).isoformat()
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------- reading

_OCR = None


def _ocr_engine():
    """One OCR engine per process: loading the models on every request wastes time and memory."""
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR()
    return _OCR


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def read_pages(pdf_bytes):
    """-> (pages, notes, unread). pages: list of dicts {words, tables, ocr}; words: x0,x1,top,bottom,text in PDF points.

    The free Render instance has 512 MB of RAM and the caller gives up after about a minute, so work is bounded:
    OCR reads at most OCR_MAX_PAGES scanned pages (the first ones) and the whole read stops after EXTRACT_BUDGET_S
    seconds. Anything left unread is reported in `notes` so the document is flagged instead of silently truncated.
    """
    import gc
    import time
    t0 = time.time()
    max_ocr = _env_int("OCR_MAX_PAGES", 3)
    budget = _env_int("EXTRACT_BUDGET_S", 40)
    res = _env_int("OCR_DPI", 150)  # dpi; 120 lost small table text in tests
    pages, notes = [], []
    ocr_on = os.environ.get("OCR_ENABLED") == "1"   # off by default: OCR needs 1-2 GB, the free instance has 512 MB
    ocr_done = ocr_skipped = unread = 0
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        total = len(pdf.pages)
        for n, page in enumerate(pdf.pages):
            if time.time() - t0 > budget:
                notes.append("Stopped after %d of %d pages (time limit); the rest was not read." % (n, total))
                break
            words = page.extract_words(x_tolerance=2, y_tolerance=2)
            if len("".join(w["text"] for w in words)) >= 20:
                try:
                    tables = page.extract_tables()
                except Exception:
                    tables = []
                pages.append({"words": words, "tables": tables, "ocr": False})
                page.flush_cache()
                continue
            # scanned page
            if not ocr_on:
                unread += 1
                continue
            if ocr_done >= max_ocr:
                ocr_skipped += 1
                unread += 1
                continue
            import numpy as np
            img = page.to_image(resolution=res).original.convert("RGB")
            # Peak memory is driven by the image size: at 150 dpi an A4 page needs ~750 MB, over the 512 MB limit of the
            # free instance. Capping the longest side at ~1100 px brings it to ~350 MB with the same text recovered.
            side = _env_int("OCR_MAX_SIDE", 0)   # 0 = no downscaling; capping at ~1100 px halves memory but lost table rows in tests
            if side and max(img.size) > side:
                scale = side / float(max(img.size))
                img = img.resize((max(1, int(img.size[0] * scale)), max(1, int(img.size[1] * scale))))
            k = float(page.width) / img.size[0]  # PDF points per pixel of the image actually sent to OCR
            arr = np.array(img)
            del img
            result, _ = _ocr_engine()(arr)
            del arr
            ow = []
            for box, text, _conf in result or []:
                xs = [p[0] for p in box]; ys = [p[1] for p in box]
                # split each OCR line into words, spreading them across the box width
                parts = text.split()
                if not parts:
                    continue
                x0, x1 = min(xs) * k, max(xs) * k
                total_len = sum(len(p) for p in parts) or 1
                cur = x0
                for p in parts:
                    w = (x1 - x0) * len(p) / total_len
                    ow.append({"text": p, "x0": cur, "x1": cur + w, "top": min(ys) * k, "bottom": max(ys) * k})
                    cur += w
            pages.append({"words": ow, "tables": [], "ocr": True})
            ocr_done += 1
            page.flush_cache()
            gc.collect()
    if ocr_skipped:
        notes.append("Scanned document: OCR read the first %d page(s); %d more scanned page(s) were not read." % (ocr_done, ocr_skipped))
    if unread and not ocr_on:
        notes.append("Scanned page(s) not read: OCR is switched off on this server (it needs more memory than the free plan has).")
    return pages, notes, unread


def group_lines(words, tol=4):
    lines = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        for ln in lines:
            if abs(ln["top"] - w["top"]) <= tol:
                ln["words"].append(w)
                break
        else:
            lines.append({"top": w["top"], "words": [w]})
    for ln in lines:
        ln["words"].sort(key=lambda w: w["x0"])
        ln["text"] = " ".join(w["text"] for w in ln["words"])
    return sorted(lines, key=lambda l: l["top"])


# ---------------------------------------------------------------- tables

def rows_from_ruled_tables(tables):
    for t in tables:
        for hi, row in enumerate(t):
            mapping = map_columns([c or "" for c in row])
            if mapping:
                out = []
                for r in t[hi + 1:]:
                    cells = {f: (r[i] or "").replace("\n", " ").strip() for i, f in mapping.items() if i < len(r)}
                    if any(cells.values()):
                        out.append(cells)
                return out, " ".join(c or "" for c in row)
    return None, None


def rows_from_words(lines):
    """Layout fallback (OCR, or text PDFs without ruling lines)."""
    for li, ln in enumerate(lines):
        # merge neighbouring header words into header cells
        cells, cur = [], None
        for w in ln["words"]:
            if cur and w["x0"] - cur["x1"] < 7:
                cur["text"] += " " + w["text"]; cur["x1"] = w["x1"]
            else:
                cur = dict(text=w["text"], x0=w["x0"], x1=w["x1"]); cells.append(cur)
        mapping = map_columns([c["text"] for c in cells])
        if not mapping:
            continue
        cols = [(cells[i]["x0"], cells[i]["x1"], f) for i, f in mapping.items()]
        rows = []
        for ln2 in lines[li + 1:]:
            if re.match(r"(?i)^(terms|total|grand|note|vat|payment|validity)\b", ln2["text"]):
                break
            row = {}
            for w in ln2["words"]:
                best, best_ov = None, 0
                for x0, x1, f in cols:
                    ov = min(w["x1"], x1 + 4) - max(w["x0"], x0 - 4)
                    if ov > best_ov:
                        best, best_ov = f, ov
                if best is None:  # left of every header span: nearest start to the left
                    left = [(x0, f) for x0, x1, f in cols if x0 <= w["x0"] + 3]
                    best = max(left)[1] if left else cols[0][2]
                row[best] = (row.get(best, "") + " " + w["text"]).strip()
            if row:
                rows.append(row)
        return rows, " ".join(c["text"] for c in cells)
    return None, None


def build_items(raw_rows, warnings, ocr=False):
    items = []
    fixed = []
    num = lambda v: to_number(v, ocr=ocr, notes=fixed)
    for r in raw_rows:
        sl = num(r.get("sl"))
        has_core = num(r.get("qty")) is not None or num(r.get("unit_price")) is not None
        if sl is None and not has_core and items:
            # wrapped text of the previous row
            for f in ("description", "designation", "delivery"):
                if r.get(f):
                    items[-1][f] = (items[-1].get(f) or "") + " " + r[f]
                    break
            continue
        if sl is None and not has_core:
            continue
        items.append({
            "sl": sl,
            "description": r.get("description") or None,
            "designation": r.get("designation") or None,
            "brand": r.get("brand") or None,
            "qty": num(r.get("qty")),
            "unit_price": num(r.get("unit_price")),
            "line_total": num(r.get("line_total")),
            "delivery": r.get("delivery") or None,
        })
    if fixed:
        warnings.append(f"OCR: {len(fixed)} amount(s) like {fixed[0]} read as thousands (comma misread as point); verify.")
    return items


# ---------------------------------------------------------------- header

# A document is typed by its TITLE line (a short line that is essentially just the title), not by words
# that merely appear somewhere in the text: a payment-terms letter may mention "invoice" but is not one.
TITLE_RULES = [
    ("invoice", re.compile(r"^\W*(tax\s+|commercial\s+|proforma\s+|sales\s+)?invoice\W*$", re.I)),
    ("purchase_order", re.compile(r"^\W*(purchase\s+order|work\s+order|p\.?o\.?)\W*$", re.I)),
    ("delivery_note", re.compile(r"^\W*(delivery\s+(note|challan)|packing\s+list|challan)\W*$", re.I)),
    ("quotation", re.compile(r"^\W*(price\s+)?(quotation|quote|offer|offer\s+letter)\W*$", re.I)),
]


def detect_doc_type(texts, has_items):
    """Title line wins; otherwise a document with a priced item table is treated as a quotation; else 'other'."""
    for t in texts[:15]:
        t = t.strip()
        if 2 < len(t) <= 40:
            for kind, rx in TITLE_RULES:
                if rx.match(t):
                    return kind
    return "quotation" if has_items else "other"


def guess_title(texts):
    """First meaningful line, used to describe documents that are not item-based (letters, forms, policies)."""
    for t in texts[:12]:
        t = t.strip()
        if len(re.findall(r"[A-Za-z]", t)) >= 6 and not re.match(r"(?i)^(date|ref|to|from|page)\b", t):
            return t[:120]
    return None


def parse_header(lines, header_text):
    texts = [l["text"] for l in lines]
    full = "\n".join(texts)
    out = {}

    m = re.search(r"(?im)^\s*date\s*:\s*(.+)$", full)
    out["date"] = parse_date(m.group(1)) if m else None

    ref = re.search(r"(?im)^[ \t]*(?:your[ \t]+)?ref(?:erence)?\.?[ \t]*(?:no\.?)?[ \t]*:[ \t]*(\S.*)$", full)
    out["reference"] = ref.group(1).strip() if ref else None

    out["customer"] = None
    for i, t in enumerate(texts):
        if re.match(r"(?i)^\s*(your\s+)?ref", t) and i + 1 < len(texts):
            out["customer"] = texts[i + 1].strip()
            break
    if not out["customer"]:  # no "Ref" line: first line after the date
        for i, t in enumerate(texts):
            if re.match(r"(?i)^\s*date\s*:", t) and i + 1 < len(texts):
                out["customer"] = texts[i + 1].strip()
                break

    sub = re.search(r"(?im)^\s*(?:subject)?\s*:\s*(.+)$", full)
    out["subject"] = re.sub(r"(?i)^subject\s*:\s*", "", sub.group(1)).strip() if sub else None

    sup = re.search(r"(?im)on\s+behalf\s+of\s+(.+)$", full)
    out["supplier"] = sup.group(1).strip() if sup else None
    contact = None
    for i, t in enumerate(texts):
        if re.search(r"(?i)on\s+behalf\s+of", t) and i > 0:
            contact = texts[i - 1].strip()
    out["contact"] = contact

    v = re.search(r"(?im)^\s*validity\s*:\s*(.+)$", full)
    out["validity_text"] = v.group(1).strip() if v else None
    d = re.search(r"(\d+)\s*days", v.group(1), re.I) if v else None
    out["validity_days"] = float(d.group(1)) if d else None
    p = re.search(r"(?im)^\s*payment\s*:\s*(.+)$", full)
    out["payment_terms"] = p.group(1).strip() if p else None

    vat = re.search(r"(?im)^\s*(?:vat|tax)[^:\n]*:\s*(.+)$", full)
    vt = (vat.group(1).lower() if vat else "")
    out["vat_status"] = "included" if "includ" in vt else "excluded" if "exclud" in vt else "unspecified"

    cur = re.search(r"\b(BDT|TK|USD|EUR|GBP|INR|AED)\b", (header_text or "").upper())
    out["currency"] = CURRENCIES[cur.group(1)] if cur else None

    tot = re.search(r"(?im)^\s*(?:grand\s+)?total(?:\s+amount)?\s*[:\-]?\s*(?:BDT|TK|USD)?\s*([\d,]+(?:\.\d+)?)\s*$", full)
    out["stated_total"] = to_number(tot.group(1)) if tot else None
    return out


# ---------------------------------------------------------------- public

def extract(pdf_bytes):
    pages, notes, unread = read_pages(pdf_bytes)
    warnings, items, header_text, used_ocr, layout = list(notes), [], "", False, False
    all_lines = []
    for pg in pages:
        lines = group_lines(pg["words"])
        all_lines += lines
        used_ocr = used_ocr or pg["ocr"]
        rows, htxt = rows_from_ruled_tables(pg["tables"])
        if rows is None:
            rows, htxt = rows_from_words(lines)
            layout = layout or rows is not None
        if rows is not None:
            header_text = header_text or htxt
            items += build_items(rows, warnings, pg["ocr"])
    if not items:
        warnings.append("NOITEMS")
    if used_ocr:
        warnings.append("Scanned page read with OCR; verify numbers against the PDF.")
    elif layout:
        warnings.append("Item table had no ruled lines; columns inferred from layout.")
    if len(pages) > 1:
        warnings.append(f"{len(pages)} pages read; check the item list is complete.")

    result = parse_header(all_lines, header_text)
    result["items"] = items
    texts = [l["text"] for l in all_lines]
    result["doc_type"] = detect_doc_type(texts, bool(items))
    result["unread"] = bool(unread)   # scanned pages that were not read: the caller must flag the document
    result["title"] = guess_title(texts)
    if result["doc_type"] == "other":
        warnings = [w for w in warnings if w != "NOITEMS"]
    warnings = ["Could not find an item table (no header with qty + price columns)." if w == "NOITEMS" else w for w in warnings]
    result["warnings"] = " ".join(warnings) or None
    result["notes"] = None
    # OCR / inferred layout are weaker evidence than a ruled text-layer table.
    result["confidence"] = "high" if items and not used_ocr and not layout else "medium" if items else ("low" if unread else "medium" if result["doc_type"] == "other" else "low")
    return result
