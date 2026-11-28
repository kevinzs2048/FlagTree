"""Register the tile.* attention variants next to the existing impls."""
import impls_attn as I
import cpy_attn_tile as T
I.IMPLS["cpy_tile1"] = lambda c, o: T.paged_decode_tile(c, o, NS=1)
I.IMPLS["cpy_tile2"] = lambda c, o: T.paged_decode_tile(c, o, NS=2)
I.IMPLS["cpy_tile3"] = lambda c, o: T.paged_decode_tile(c, o, NS=3)
