"""
Decoder for ECM ("Error Code Modeler", Neill Corlett) CD images: .bin.ecm -> .bin

ECM strips sync, headers, EDC and ECC from each CD sector; they're rebuilt here.
Format and reconstruction follow Neill Corlett's ecm/unecm (and alucryd's ecm-tools).
EDC/ECC are computed with numpy across thousands of sectors at once, so a whole PS1
disc decodes in seconds instead of minutes. The checksum stored at the end of the file
is verified, so a successful decode is byte-exact with the original image.
"""
import mmap
import os

import numpy as np

MAGIC = b"ECM\x00"
SYNC = np.array([0x00] + [0xFF] * 10 + [0x00], dtype=np.uint8)

# ---------------------------------------------------------------- lookup tables
ECC_F = np.zeros(256, np.uint8)
ECC_B = np.zeros(256, np.uint8)
EDC_LUT = np.zeros(256, np.uint32)
for _i in range(256):
    _j = ((_i << 1) ^ (0x11D if _i & 0x80 else 0)) & 0xFF
    ECC_F[_i] = _j
    ECC_B[_i ^ _j] = _i
    _e = _i
    for _ in range(8):
        _e = (_e >> 1) ^ (0xD8018001 if _e & 1 else 0)
    EDC_LUT[_i] = _e


def _pq_index(major_count, minor_count, major_mult, minor_inc):
    size = major_count * minor_count
    idx = np.empty((major_count, minor_count), np.intp)
    for major in range(major_count):
        index = (major >> 1) * major_mult + (major & 1)
        for minor in range(minor_count):
            idx[major, minor] = index
            index += minor_inc
            if index >= size:
                index -= size
    return idx


P_IDX = _pq_index(86, 24, 2, 86)    # over a 2064-byte block (4 address bytes + data)
Q_IDX = _pq_index(52, 43, 86, 88)   # over a 2236-byte block (includes P parity)


def edc_rows(a):
    """EDC (CD CRC) of every row of a 2-D uint8 array."""
    crc = np.zeros(a.shape[0], np.uint32)
    for col in range(a.shape[1]):
        crc = (crc >> 8) ^ EDC_LUT[(crc ^ a[:, col]) & 0xFF]
    return crc


def _ecc_pq(block, idx):
    """block: (n, size) uint8 -> (n, 2*major_count) parity bytes."""
    g = block[:, idx]                       # (n, major, minor)
    a = np.zeros(g.shape[:2], np.uint8)
    b = np.zeros(g.shape[:2], np.uint8)
    for m in range(g.shape[2]):
        t = g[:, :, m]
        a = ECC_F[a ^ t]
        b ^= t
    a = ECC_B[ECC_F[a] ^ b]
    return np.concatenate([a, a ^ b], axis=1)


def _write_ecc(sec, address):
    """sec: (n, 2352) sectors; address: (n, 4) bytes used as the block's first 4 bytes."""
    n = sec.shape[0]
    blk = np.empty((n, 4 + 0x8B8), np.uint8)
    blk[:, :4] = address
    blk[:, 4:4 + 0x80C] = sec[:, 0x10:0x81C]
    sec[:, 0x81C:0x8C8] = _ecc_pq(blk[:, :2064], P_IDX)
    blk[:, 4 + 0x80C:] = sec[:, 0x81C:0x8C8]
    sec[:, 0x8C8:0x930] = _ecc_pq(blk[:, :2236], Q_IDX)


def _put32(sec, off, vals):
    sec[:, off:off + 4] = vals.astype("<u4").view(np.uint8).reshape(-1, 4)


def reconstruct(kind, payload):
    """Rebuild sectors of ECM type 1/2/3 from their stored payloads.
    Returns (n, 2352) for type 1, (n, 2336) for types 2 and 3 (as ECM writes them)."""
    n = payload.shape[0]
    sec = np.zeros((n, 2352), np.uint8)
    sec[:, :12] = SYNC
    if kind == 1:
        sec[:, 0x0C:0x0F] = payload[:, :3]
        sec[:, 0x0F] = 1
        sec[:, 0x10:0x810] = payload[:, 3:]
        _put32(sec, 0x810, edc_rows(sec[:, :0x810]))
        _write_ecc(sec, sec[:, 0x0C:0x10])
        return sec
    sec[:, 0x0F] = 2
    if kind == 2:
        sec[:, 0x14:0x818] = payload
        sec[:, 0x10:0x14] = sec[:, 0x14:0x18]
        _put32(sec, 0x818, edc_rows(sec[:, 0x10:0x818]))
        _write_ecc(sec, np.zeros((n, 4), np.uint8))
    else:
        sec[:, 0x14:0x92C] = payload
        sec[:, 0x10:0x14] = sec[:, 0x14:0x18]
        _put32(sec, 0x92C, edc_rows(sec[:, 0x10:0x92C]))
    return sec[:, 0x10:]


PAYLOAD = {1: 0x803, 2: 0x804, 3: 0x918}
OUTSIZE = {1: 2352, 2: 2336, 3: 2336}


# ---------------------------------------------------------------- whole-stream EDC

def _shift_tables(nbytes):
    """Byte tables for the linear map 'feed nbytes zero bytes into the EDC register'."""
    basis = []
    for bit in range(32):
        c = 1 << bit
        for _ in range(nbytes):
            c = (c >> 8) ^ int(EDC_LUT[c & 0xFF])
        basis.append(c)
    tabs = []
    for j in range(4):
        t = np.zeros(256, np.uint64)
        for b in range(256):
            v = 0
            for k in range(8):
                if b >> k & 1:
                    v ^= basis[8 * j + k]
            t[b] = v
        tabs.append([int(x) for x in t])
    return tabs


def edc_stream(buf, row=4096, block_rows=16384):
    """EDC of a whole (large) byte buffer: rows are hashed in parallel, then chained."""
    arr = np.frombuffer(buf, np.uint8)
    head = len(arr) % row
    crc = 0
    for x in arr[:head]:
        crc = (crc >> 8) ^ int(EDC_LUT[(crc ^ int(x)) & 0xFF])
    t0, t1, t2, t3 = _shift_tables(row)
    body = arr[head:].reshape(-1, row)
    for start in range(0, body.shape[0], block_rows):
        for rc in edc_rows(body[start:start + block_rows]).tolist():
            crc = (t0[crc & 255] ^ t1[(crc >> 8) & 255] ^ t2[(crc >> 16) & 255] ^ t3[crc >> 24]) ^ rc
    return crc


# ---------------------------------------------------------------- decoder

class ECMError(Exception):
    pass


def is_ecm(path):
    with open(path, "rb") as f:
        return f.read(4) == MAGIC


def _parse(buf):
    """Return the list of records (type, count, input offset, output offset), end offsets."""
    pos, out = 4, 0
    recs = []
    size = len(buf)
    while True:
        if pos >= size:
            raise ECMError("truncated ECM file")
        c = buf[pos]
        pos += 1
        kind = c & 3
        num = (c >> 2) & 0x1F
        bits = 5
        while c & 0x80:
            if pos >= size:
                raise ECMError("truncated ECM file")
            c = buf[pos]
            pos += 1
            if bits > 31 or (c & 0x7F) >= (0x80000000 >> (bits - 1)):
                raise ECMError("corrupt ECM file (invalid count)")
            num |= (c & 0x7F) << bits
            bits += 7
        if num == 0xFFFFFFFF:
            break
        num += 1
        recs.append((kind, num, pos, out))
        if kind == 0:
            pos += num
            out += num
        else:
            pos += num * PAYLOAD[kind]
            out += num * OUTSIZE[kind]
        if pos > size:
            raise ECMError("truncated ECM file")
    if pos + 4 > size:
        raise ECMError("truncated ECM file (missing checksum)")
    return recs, pos, out


def decode(src, dest, verify=True, batch=8192, progress=None):
    """Decode src (.ecm) to dest (.bin). Raises ECMError on corrupt input or checksum mismatch."""
    with open(src, "rb") as f:
        inbuf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    inarr = None
    try:
        if inbuf[:4] != MAGIC:
            raise ECMError(f"{src}: not an ECM file")
        recs, end, total = _parse(inbuf)
        stored = int.from_bytes(inbuf[end:end + 4], "little")
        inarr = np.frombuffer(inbuf, np.uint8)
        with open(dest, "wb") as f:
            f.truncate(total)
        with open(dest, "r+b") as f:
            outbuf = mmap.mmap(f.fileno(), total) if total else None
            outarr = np.frombuffer(outbuf, np.uint8) if total else None
            # literal byte runs
            for kind, num, ip, op in recs:
                if kind == 0:
                    outarr[op:op + num] = inarr[ip:ip + num]
            # sectors: gather every sector of a type across all records, rebuild in batches
            done = 0
            nsec = sum(num for kind, num, _i, _o in recs if kind)
            for kind in (1, 2, 3):
                sel = [(num, ip, op) for k, num, ip, op in recs if k == kind]
                if not sel:
                    continue
                counts = np.array([s[0] for s in sel], np.int64)
                first = np.repeat(np.cumsum(counts) - counts, counts)
                local = np.arange(counts.sum(), dtype=np.int64) - first
                in_off = np.repeat([s[1] for s in sel], counts) + local * PAYLOAD[kind]
                out_off = np.repeat([s[2] for s in sel], counts) + local * OUTSIZE[kind]
                pr = np.arange(PAYLOAD[kind])
                orng = np.arange(OUTSIZE[kind])
                for s in range(0, len(in_off), batch):
                    io, oo = in_off[s:s + batch], out_off[s:s + batch]
                    sectors = reconstruct(kind, inarr[io[:, None] + pr])
                    outarr[oo[:, None] + orng] = sectors
                    done += len(io)
                    if progress:
                        progress(done, nsec)
            if outbuf is not None:
                del outarr
                outbuf.flush()
                if verify:
                    actual = edc_stream(outbuf)
                    if actual != stored:
                        outbuf.close()
                        raise ECMError(f"{src}: checksum mismatch after decoding "
                                       f"(got {actual:08X}, file says {stored:08X}) - corrupt ECM?")
                outbuf.close()
        return dest
    finally:
        del inarr
        inbuf.close()
