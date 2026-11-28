"""Print the order of LDS ops / barriers / waitcnts in a kernel's amdgcn (compressed)."""
import re, sys
for path in sys.argv[1:]:
    t = open(path).read()
    seq = []
    for l in t.splitlines():
        m = re.match(r"\s+(ds_\w+|s_barrier|s_waitcnt\s+\S+|global_load\w*|buffer_load\w*|global_store\w*|buffer_store\w*|global_atomic\w*|s_cbranch\w*)", l)
        if m:
            op = m.group(1).split()[0] if not m.group(1).startswith("s_waitcnt") else "wait(" + m.group(1).split(None, 1)[1].split(",")[0] + ")"
            op = re.sub(r"_(b32|b64|b96|b128|u32|rtn_u32|2addr_b32|u16.*|d16.*)$", "", op)
            if seq and seq[-1][0] == op:
                seq[-1][1] += 1
            else:
                seq.append([op, 1])
    print("==", path.split("/")[-1])
    print(" ".join(f"{o}x{n}" if n > 1 else o for o, n in seq))
