"""BIFF8 .xls(OLE2 ) CSV. , . 
 : python -I xls_to_csv.py < .xls> < .csv>
 (NUMBER, RK, MULRK) (LABELSST); ."""
import csv
import struct
import sys
from collections import Counter


def read_workbook_stream(path):
    with open(path, "rb") as fh:
        buf = fh.read()
    if buf[:8] != bytes.fromhex("D0CF11E0A1B11AE1"):
        raise SystemExit(" OLE2 ")
    sec_shift, mini_shift = struct.unpack_from("<HH", buf, 30)
    ss = 1 << sec_shift
    n_fat, dir_start = struct.unpack_from("<II", buf, 44)
    mini_cutoff, = struct.unpack_from("<I", buf, 56)
    difat_start, n_difat = struct.unpack_from("<II", buf, 68)
    difat = [x for x in struct.unpack_from("<109I", buf, 76) if x < 0xFFFFFFFC]
    nxt = difat_start
    for _ in range(n_difat):                      # DIFAT
        off = 512 + nxt * ss
        ent = struct.unpack_from("<%dI" % (ss // 4), buf, off)
        difat += [x for x in ent[:-1] if x < 0xFFFFFFFC]
        nxt = ent[-1]
    difat = difat[:n_fat]
    fat = []
    for s in difat:
        fat += struct.unpack_from("<%dI" % (ss // 4), buf, 512 + s * ss)

    def chain(start, size=None):
        out = bytearray(); s = start; seen = 0
        while s < 0xFFFFFFFC:
            out += buf[512 + s * ss: 512 + (s + 1) * ss]
            s = fat[s]; seen += 1
            if seen > len(fat):
                raise SystemExit(" ")
        return bytes(out if size is None else out[:size])

    d = chain(dir_start)
    for i in range(0, len(d), 128):
        e = d[i:i + 128]
        nlen, = struct.unpack_from("<H", e, 64)
        if nlen < 2:
            continue
        name = e[:nlen - 2].decode("utf-16-le", "replace")
        start, size = struct.unpack_from("<II", e, 116)
        if name in ("Workbook", "Book"):
            if size < mini_cutoff:
                raise SystemExit(" , ")
            return chain(start, size)
    raise SystemExit(" Workbook ")


def records(wb):
    pos = 0
    while pos + 4 <= len(wb):
        rid, ln = struct.unpack_from("<HH", wb, pos)
        yield rid, wb[pos + 4: pos + 4 + ln]
        pos += 4 + ln


def parse_sst(chunks):
    """chunks: SST CONTINUE . , ."""
    data = chunks[0]
    total, uniq = struct.unpack_from("<II", data, 0)
    ci, p = 0, 8
    out = []

    def need(n):
        nonlocal ci, p, data
        if p + n > len(data):
            if p != len(data):
                raise SystemExit("SST , ")
            ci += 1; data = chunks[ci]; p = 0

    for _ in range(uniq):
        need(3)
        cch, flags = struct.unpack_from("<HB", data, p); p += 3
        runs = ext = 0
        if flags & 0x08:
            need(2); runs, = struct.unpack_from("<H", data, p); p += 2
        if flags & 0x04:
            need(4); ext, = struct.unpack_from("<I", data, p); p += 4
        wide = flags & 0x01
        chars = []
        left = cch
        while left > 0:
            if p >= len(data):
                ci += 1; data = chunks[ci]; wide = data[0] & 0x01; p = 1
            width = 2 if wide else 1
            take = min(left, (len(data) - p) // width)
            raw = data[p: p + take * width]; p += take * width
            chars.append(raw.decode("utf-16-le" if wide else "latin-1"))
            left -= take
        skip = runs * 4 + ext
        while skip > 0:
            if p >= len(data):
                ci += 1; data = chunks[ci]; p = 0
            t = min(skip, len(data) - p); p += t; skip -= t
        out.append("".join(chars))
    return out


def rk_value(rk):
    if rk & 2:
        v = rk >> 2
        if v & (1 << 29):
            v -= 1 << 30
        v = float(v)
    else:
        v, = struct.unpack("<d", struct.pack("<II", 0, rk & 0xFFFFFFFC))
    return v / 100.0 if rk & 1 else v


def main(src, dst):
    wb = read_workbook_stream(src)
    recs = list(records(wb))
    sst = []
    for i, (rid, data) in enumerate(recs):
        if rid == 0x00FC:
            chunks = [data]
            j = i + 1
            while j < len(recs) and recs[j][0] == 0x003C:
                chunks.append(recs[j][1]); j += 1
            sst = parse_sst(chunks)
            break
    cells = {}
    other = Counter()
    bof = 0
    in_sheet = False
    for rid, data in recs:
        if rid == 0x0809:
            bof += 1
            in_sheet = (bof == 2)            # BOF ,
            continue
        if rid == 0x000A:
            if in_sheet:
                break
            continue
        if not in_sheet:
            continue
        if rid == 0x0203:
            r, c, _ = struct.unpack_from("<HHH", data, 0)
            cells[(r, c)] = struct.unpack_from("<d", data, 6)[0]
        elif rid == 0x027E:
            r, c, _, rk = struct.unpack_from("<HHHI", data, 0)
            cells[(r, c)] = rk_value(rk)
        elif rid == 0x00BD:
            r, c0 = struct.unpack_from("<HH", data, 0)
            n = (len(data) - 6) // 6
            for k in range(n):
                _, rk = struct.unpack_from("<HI", data, 4 + 6 * k)
                cells[(r, c0 + k)] = rk_value(rk)
        elif rid == 0x00FD:
            r, c, _, idx = struct.unpack_from("<HHHI", data, 0)
            cells[(r, c)] = sst[idx]
        elif rid in (0x0204, 0x0006, 0x0205, 0x00D6, 0x0207):
            other[hex(rid)] += 1               # LABEL, FORMULA, BOOLERR, RSTRING, STRING:
    nrow = max(r for r, _ in cells) + 1
    ncol = max(c for _, c in cells) + 1
    missing = 0
    with open(dst, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        for r in range(nrow):
            row = []
            for c in range(ncol):
                v = cells.get((r, c))
                if v is None:
                    missing += 1; row.append("")
                elif isinstance(v, float):
                    row.append(str(int(v)) if v == int(v) else repr(v))
                else:
                    row.append(v)
            w.writerow(row)
    print(f" {nrow} {ncol} {len(cells)} {missing} {len(sst)} {dict(other)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
