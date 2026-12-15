import ast
import re
from pathlib import Path

# ===========================================================================
# 1. verify_tle_history.py: Attach archived rec_tier to every verified row
#    (wraps verify_all without touching existing window/IEM verification code)
# ===========================================================================
vp = Path("verify_tle_history.py")
vt = vp.read_text(encoding="utf-8-sig").replace("\ufeff", "")

tier_wrapper = r'''
def _attach_rec_tiers(summary):
    if not isinstance(summary, dict) or not isinstance(summary.get("results"), list):
        return summary
    bdir = _IemPath(__file__).resolve().parent / "benchmark_results"
    hpath = bdir / "tle_recommender_history.jsonl"
    opath = bdir / "tle_verification_summary.json"
    if not hpath.exists():
        return summary

    by_full = {}
    by_base_pt = {}
    by_base_win = {}
    for ln in hpath.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            rec = _iem_json.loads(ln)
        except Exception:
            continue
        bh = rec.get("base_hour_utc") or ""
        wins = rec.get("windows") or {}
        items = wins.items() if isinstance(wins, dict) else [(w.get("window_id", ""), w) for w in wins if isinstance(w, dict)]
        for wid, win in items:
            if not isinstance(win, dict):
                continue
            for c in (win.get("candidates") or []):
                tier = c.get("rec_tier") or c.get("tier") or ""
                ctr = c.get("centroid") or []
                if not tier or len(ctr) < 2:
                    continue
                lat_r, lon_r = round(float(ctr[0]), 2), round(float(ctr[1]), 2)
                by_full[(bh, wid, lat_r, lon_r)] = tier
                by_base_pt[(bh, lat_r, lon_r)] = tier
                by_base_win.setdefault((bh, wid), []).append((float(ctr[0]), float(ctr[1]), tier))

    attached = 0
    for r in summary["results"]:
        if not r.get("rec_tier"):
            bh = r.get("base_hour_utc") or ""
            wid = r.get("window_id") or ""
            ctr = r.get("centroid") or []
            tier = ""
            if len(ctr) >= 2:
                lat_f, lon_f = float(ctr[0]), float(ctr[1])
                lat_r, lon_r = round(lat_f, 2), round(lon_f, 2)
                tier = by_full.get((bh, wid, lat_r, lon_r)) or by_base_pt.get((bh, lat_r, lon_r)) or ""
                if not tier:
                    best = None
                    for clat, clon, ctier in by_base_win.get((bh, wid), []):
                        d = abs(clat - lat_f) + abs(clon - lon_f)
                        if d <= 0.10 and (best is None or d < best[0]):
                            best = (d, ctier)
                    if best is not None:
                        tier = best[1]
            r["rec_tier"] = tier
        if r.get("rec_tier"):
            attached += 1

    try:
        opath.write_text(_iem_json.dumps(summary, indent=2), encoding="utf-8")
    except Exception:
        pass
    print(f"  [Tier Tag] Attached recommended tier to {attached}/{len(summary['results'])} verified candidates.")
    return summary


_ORIG_VERIFY_ALL = verify_all


def verify_all(*args, **kwargs):
    res = _ORIG_VERIFY_ALL(*args, **kwargs)
    return _attach_rec_tiers(res)
'''

if "def _attach_rec_tiers(" not in vt:
    vtree = ast.parse(vt)
    main_if = next(
        (
            n for n in vtree.body
            if isinstance(n, ast.If)
            and isinstance(n.test, ast.Compare)
            and isinstance(n.test.left, ast.Name)
            and n.test.left.id == "__name__"
        ),
        None,
    )
    if main_if is not None:
        vlines = vt.splitlines(keepends=True)
        vlines.insert(main_if.lineno - 1, tier_wrapper + "\n\n")
        vt = "".join(vlines)
    else:
        vt = vt.rstrip() + "\n\n" + tier_wrapper + "\n"

ast.parse(vt, filename="verify_tle_history.py")
vp.write_text(vt, encoding="utf-8")
print("[OK] verify_tle_history.py patched to attach rec_tier retroactively.")

# ===========================================================================
# 2. metwatch_web.py: Add compact Tier column to Scorecard table only
# ===========================================================================
mp = Path("metwatch_web.py")
mt = mp.read_text(encoding="utf-8-sig").replace("\ufeff", "")

if "function _fmtVerifTier(" not in mt:
    anchor = "async function refreshTleVerification("
    idx0 = mt.find(anchor)
    assert idx0 != -1, "refreshTleVerification() not found in metwatch_web.py"

    # Locate exact end of refreshTleVerification() by brace depth
    brace_start = mt.find("{", idx0)
    depth = 0
    idx1 = -1
    for i in range(brace_start, len(mt)):
        ch = mt[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                idx1 = i + 1
                break
    assert idx1 != -1, "Could not locate end of refreshTleVerification()"

    fn_src = mt[idx0:idx1]

    m_var = re.search(r"\.map\(\s*\(?([A-Za-z_$][\w$]*)\)?\s*=>", fn_src)
    if not m_var:
        m_var = re.search(r"for\s*\(\s*(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s+of", fn_src)
    assert m_var is not None, "Could not identify verification row loop variable"
    row_var = m_var.group(1)

    m_td = re.search(r"(<tr\b[^>]*>\s*<td\b[^>]*>.*?</td>)", fn_src, flags=re.DOTALL)
    assert m_td is not None, "Could not locate Scorecard table row <tr><td>...</td>"
    fn_src = fn_src[: m_td.end()] + f"<td>${{_fmtVerifTier({row_var})}}</td>" + fn_src[m_td.end():]

    m_thead = re.search(r"(<thead\b[^>]*>.*?<th\b[^>]*>.*?</th>)", fn_src, flags=re.DOTALL)
    if m_thead:
        fn_src = fn_src[: m_thead.end()] + "<th>Tier</th>" + fn_src[m_thead.end():]

    helper_js = (
        "function _fmtVerifTier(r) {\n"
        '  const raw = String((r && (r.rec_tier || r.tier)) || "").toUpperCase();\n'
        '  if (raw.includes("RECOMMENDED")) return `<span style="color:#ffb74d;font-weight:700;white-space:nowrap;" title="MPD RECOMMENDED">MPD REC</span>`;\n'
        '  if (raw.includes("LIKELY")) return `<span style="color:#fde047;font-weight:700;white-space:nowrap;" title="LIKELY NEED">LIKELY</span>`;\n'
        '  if (raw.includes("WATCH") || raw.includes("MONITOR")) return `<span style="color:#7dd3fc;font-weight:600;white-space:nowrap;" title="WATCH / MONITOR">WATCH</span>`;\n'
        '  return `<span style="color:#8fa8bc;">--</span>`;\n'
        "}\n\n"
    )
    mt = mt[:idx0] + helper_js + fn_src + mt[idx1:]

ast.parse(mt, filename="metwatch_web.py")
mp.write_text(mt, encoding="utf-8")
print("[OK] metwatch_web.py patched (Scorecard Tier column added; Green=HIT / Red=MISS preserved).")
