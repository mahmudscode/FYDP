"""Reads the rendered PDF and writes data/pages.json: the printed page number of every heading, figure and table (roman numerals for the front matter, arabic from chapter 1)."""
import json, re, subprocess, sys
pdf = sys.argv[1]; out = sys.argv[2]
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
pages = [subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", pdf, "-"], capture_output=True, text=True).stdout for i in range(1, n + 1)]
S = json.load(open("data/structure.json"))
def roman(k):
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]; s = ""
    for v, r in vals:
        while k >= v: s += r; k -= v
    return s
def find(rx, start=0):
    for i in range(start, n):
        if re.search(rx, pages[i], re.M): return i
    return None
ch1 = find(r"^\s*Chapter 1\s*$")
lab = lambda p: str(p - ch1 + 1) if p >= ch1 else roman(p)        # cover = page 0 of the front matter; approval page is i
res = {}
pos = ch1
for lvl, num, title in S["headings"]:
    tt = re.escape(title[:22]).replace(r"\ ", r"\s+")
    rx = rf"^\s*Chapter {num}\s*$" if lvl == 0 else (rf"^\s*{tt}" if lvl == 3 else rf"^\s*{re.escape(num)}\s*{tt}")
    p = find(rx, pos)
    if p is None: print("NOT FOUND", num, title); continue
    res[f"h:{num}"] = lab(p); pos = p
    if lvl == 0 and num == "6": pos6 = p
res["h:References"] = lab(find(r"^\s*References\s*$", pos6) or pos6)
for label, _ in S["figs"]:
    p = find(rf"^\s*{re.escape(label)}:", ch1); res[f"f:{label}"] = lab(p) if p is not None else "?"
for label, _ in S["tabs"]:
    p = find(rf"^\s*{re.escape(label)}:", ch1); res[f"t:{label}"] = lab(p) if p is not None else "?"
lof = find(r"^\s*List of Figures\s*$", 3); lot = find(r"^\s*List of Tables\s*$", 3)
res["front:List of Figures"] = roman(lof) if lof is not None else "vii"; res["front:List of Tables"] = roman(lot) if lot is not None else "viii"
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
print("pages:", n, "| chapter 1 on physical page", ch1 + 1, "| last chapter page label", res["h:6"], "| missing:", [k for k, v in res.items() if v == "?"])
