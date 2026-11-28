import re, sys
txt = open(sys.argv[1]).read()
parts = re.split(r"(// -----// IR Dump Before [^\n]*)", txt)
pat = re.compile(r"\btile\.[a-z_]+\b(?!\.)")
seen = 0
for i in range(1, len(parts), 2):
    h, body = parts[i], parts[i + 1]
    if "builtin.module" not in h:
        continue
    ops = sorted(set(m for m in re.findall(r"\btile\.(alloc|copy|store_tensor|to_tensor|subview|get_memdesc|set_flag|wait_flag|pipe_barrier)\b", body)))
    ttg = len(re.findall(r"ttg\.local_alloc", body))
    name = re.search(r"Before (\S+)", h).group(1)
    if seen < 6:
        print(f"{name:32s} tile ops={ops or '-'} ttg.local_alloc={ttg}")
        seen += 1
