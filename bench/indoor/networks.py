"""Frozen settings shared between optional inference and offline collection."""

ANY = {
    "ath": "pinhole",
    "ch": "pinhole",
    "droid": "pinhole",
    "euroc": "radial:2",
    "tum": "radial:2",
    "mono": "kb:4",
    "vi": "kb:4",
    "later": "kb:4",
    "even": "kb:4",
}
GEO = {
    k: {"pinhole": "pinhole", "radial:2": "radial", "kb:4": "simple_divisional"}[v]
    for k, v in ANY.items()
}
MODEL = {
    "neural": "anycalib_gen",
    "ucm-gen": "anycalib_gen",
    "ucm-dist": "anycalib_dist",
    "pinhole": "anycalib_pinhole",
}
SHA256 = {
    "anycalib_gen": "65d375de971456d0bcc2c8dcdeb711e4f2ac892366b8ae7dd4351868a9d4d940",
    "anycalib_dist": "89090e4b43e78b3ba16fefdb305f500047b870fb93da4d498ffa935ee27e8ee5",
    "anycalib_pinhole": "e73b174563bcb90dc9a0e348ee64fbb898901d2a1786623e62fc0e3b176a1a38",
}


def validate(record, group, variant):
    if variant == "shared":
        family = GEO[group]
        weights = "pinhole" if family == "pinhole" else "distorted"
        if record["family"] != family or record["weights"] != weights:
            raise ValueError("Unexpected GeoCalib configuration")
        n = {"pinhole": 4, "radial": 6, "simple_divisional": 5}[family]
        if record["params"] is not None and len(record["params"]) != n:
            raise ValueError("Unexpected GeoCalib intrinsics")
    else:
        family = "ucm" if variant.startswith("ucm") else ANY[group]
        if record["family"] != family or record["model"] != MODEL[variant]:
            raise ValueError("Unexpected AnyCalib configuration")
        n = {"pinhole": 4, "radial:2": 6, "kb:4": 8, "ucm": 5}[family]
        if len(record["frames"]) != 32 or any(
            x is not None and len(x) != n for x in record["frames"]
        ):
            raise ValueError("Unexpected AnyCalib intrinsics")
    return record
