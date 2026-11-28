import sys, torch, attn_common as A, impls_attn as I
names = sys.argv[1].split(",")
for dt in (torch.bfloat16, torch.float16):
  for G, Hkv in ((4, 8), (8, 4)):
    for B, ctx, vary in ((1, 1, 0), (1, 17, 0), (3, 257, 1), (1, 1000, 0), (2, 4096, 1), (4, 16384, 1), (16, 4096, 0)):
        c = A.make_case(B, ctx, Hq=Hkv * G, Hkv=Hkv, dtype=dt, vary=bool(vary))
        r = A.reference(c)
        for nm in names:
            if nm == "torch_sdpa" and vary: continue
            o = torch.full_like(c.q, float("nan"))
            I.IMPLS[nm](c, o); I.IMPLS[nm](c, o)
            ok, err = A.check(o, r, dt)
            print(f"{str(dt)[6:]:8s} G{G} B{B} ctx{ctx} vary{vary} {nm:12s} ok={ok} err={err:.2e}", flush=True)
