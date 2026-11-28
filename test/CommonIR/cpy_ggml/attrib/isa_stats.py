"""Instruction mix of one kernel from a disassembly (llvm-objdump -d) or a Triton .amdgcn file.
usage: isa_stats.py <file> <symbol-substring>   (symbol may be mangled)"""
import re, sys, collections
txt = open(sys.argv[1]).read().split("\n")
sym = sys.argv[2]
body, on = [], False
for l in txt:
    m = re.match(r"^([0-9a-f]+ )?<?([A-Za-z_$][\w$.]*)>?:\s*$", l.strip()) or re.match(r"^([0-9a-f]+) <(.+)>:$", l.strip())
    if m:
        name = m.group(2)
        if on and name != sym and not name.startswith(".L"):
            break
        if sym in name and not name.startswith(".L"):
            on = True
        continue
    if on:
        body.append(l)
ins = []
for l in body:
    s = l.strip()
    if not s or s.startswith((";", ".", "//")):
        continue
    s = re.sub(r"^[0-9a-f]+:\s+(([0-9a-f]{8}|[0-9a-f]{2})\s+)+", "", s)  # strip objdump address/encoding
    s = s.split("//")[0].strip()
    op = s.split()[0] if s else ""
    if re.match(r"^[a-z_][a-z0-9_]*$", op):
        ins.append(op)
c = collections.Counter(ins)
def grp(pfx):
    return sum(v for k, v in c.items() if k.startswith(pfx))
print(f"total {len(ins)} | global/buffer loads {grp('global_load') + grp('buffer_load')}: " +
      ", ".join(f"{k}={v}" for k, v in sorted(c.items()) if k.startswith(('global_load', 'buffer_load'))))
print("  dot:", {k: v for k, v in c.items() if 'dot' in k}, "| ds:", grp('ds_'), "| s_waitcnt:", grp('s_waitcnt'),
      "| v_fma/mac:", grp('v_fma') + grp('v_fmac') + grp('v_pk_fma'), "| v_cvt:", grp('v_cvt'),
      "| shifts/bfe/and:", grp('v_lshr') + grp('v_lshl') + grp('v_bfe') + grp('v_and') + grp('v_perm'),
      "| cndmask:", grp('v_cndmask'), "| s_*:", grp('s_'), "| v_*:", grp('v_'), "| dpp/permlane:",
      sum(v for k, v in c.items() if 'permlane' in k or 'dpp' in k), "| branches:", grp('s_cbranch'))
