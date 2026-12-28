"""Read one DEFLATE member by HTTP range from an ETH Research Collection ZIP."""

from __future__ import annotations

import http.client
import time
import urllib.request
import zlib


def download_member(source, target):
    """Write an ASL-format sequence ZIP to a fresh temporary file."""
    first = source["start"]
    last = first + source["compressed_size"] - 1
    stop = source["outer_length"]
    if not 0 <= first <= last < stop:
        raise ValueError("Invalid archive range")
    decoder = zlib.decompressobj(-zlib.MAX_WBITS)
    crc = 0
    position = first
    retries = 0
    with target.open("xb") as out:
        while position <= last:
            request = urllib.request.Request(
                source["url"],
                headers={"Range": f"bytes={position}-{last}", "Accept-Encoding": "identity"},
            )
            try:
                response = urllib.request.urlopen(request, timeout=90)
            except OSError:
                if retries >= 4:
                    raise
                retries += 1
                time.sleep(2**retries)
                continue
            with response:
                expected = f"bytes {position}-{last}/{stop}"
                if response.status != 206 or response.getheader("Content-Range") != expected:
                    raise ValueError("Archive changed or server does not support byte ranges")
                while position <= last:
                    try:
                        block = response.read(min(512 * 1024, last - position + 1))
                    except (OSError, http.client.IncompleteRead):
                        break
                    if not block:
                        break
                    decoded = decoder.decompress(block, 4 * 1024 * 1024)
                    if decoder.unconsumed_tail or out.tell() + len(decoded) > source["size"]:
                        raise ValueError("Unexpected member expansion")
                    out.write(decoded)
                    crc = zlib.crc32(decoded, crc)
                    position += len(block)
            if position <= last:
                if retries >= 4:
                    raise OSError("Incomplete transfer")
                retries += 1
                time.sleep(2**retries)
        if not decoder.eof or decoder.unused_data or out.tell() != source["size"]:
            raise ValueError("Truncated or malformed ZIP member")
    if f"{crc:08x}" != source["crc32"]:
        raise ValueError("ZIP member CRC mismatch")
