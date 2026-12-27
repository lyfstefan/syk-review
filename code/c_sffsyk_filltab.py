"""Copy the LaTeX table rows printed by c_sffsyk_analysis.py (log file) into sections/c_sffsyk.tex.
usage: python c_sffsyk_filltab.py c_sffsyk_analysis.log"""
import sys, re

log = open(sys.argv[1]).read().splitlines()
rows = {}
key = None
for line in log:
    if line.startswith("TABLE "):
        key = int(line.split()[1]); rows[key] = []
    elif key is not None and line.rstrip().endswith("\\\\"):
        rows[key].append(line.rstrip())
fn = "../sections/c_sffsyk.tex"
s = open(fn).read()
for k, lab in ((1, "tab:c_sffsyk_beta0"), (2, "tab:c_sffsyk_beta5"), (3, "tab:c_sffsyk_thouless")):
    if k not in rows or lab not in s:
        continue
    j = s.index("\\label{" + lab + "}")
    a = s.rindex("\\midrule\n", 0, j) + len("\\midrule\n")
    b = s.index("\\bottomrule", a)
    body = "\n".join(r.replace("_k4", "${}^{k=4}$").replace("$nan$", "--") for r in rows[k]) + "\n"
    s = s[:a] + body + s[b:]
open(fn, "w").write(s)
print({k: len(v) for k, v in rows.items()})
