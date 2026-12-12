"""
XFF containers ("xff\\0" / "xff2"): the relocatable-object wrapper every SotC data file (.nmo, .nto,
.skb, .anb...) and code module comes in. See sotc-decomp's docs/xff2.md and dormin's xff.ml.

Only what is needed to reach the data: the section table and the entry offset. Pointers inside a data
section are stored unrelocated, i.e. as offsets from the start of that section.
"""
import struct


class XffError(ValueError):
    pass


class Section:
    __slots__ = ("index", "name", "size", "offset")

    def __init__(self, index, name, size, offset):
        self.index, self.name, self.size, self.offset = index, name, size, offset

    def __repr__(self):
        return f"Section({self.index}, {self.name!r}, size={self.size:#x}, offset={self.offset:#x})"


class Xff:
    def __init__(self, data):
        if len(data) < 0x70 or data[:4] not in (b"xff\0", b"xff2"):
            raise XffError("not an XFF file")
        self.data = data
        w = struct.unpack_from("<28I", data, 0)
        self.size = w[5]
        self.entry = w[19]
        nsec = w[16]
        sec_table, secname_offs, secstr = w[23], w[26], w[27]
        if nsec > 256 or sec_table + 32 * nsec > len(data):
            raise XffError("bad XFF section table")
        self.sections = []
        for i in range(nsec):
            s = struct.unpack_from("<8I", data, sec_table + 32 * i)
            name = ""
            if secname_offs and secname_offs + 4 * nsec <= len(data):
                no = struct.unpack_from("<I", data, secname_offs + 4 * i)[0]
                p = secstr + no
                if 0 < p < len(data):
                    end = data.find(b"\0", p)
                    name = data[p:end if end >= 0 else p].decode("ascii", "replace")
            self.sections.append(Section(i, name, s[2], s[7]))
        # symbols: (name offset, value, size, info/other/shndx)
        self.symbols = []
        nsym, symtab, symstr = w[9], w[21], w[22]
        if nsym < 100000 and symtab and symtab + 16 * nsym <= len(data):
            for i in range(nsym):
                no, value, size, info = struct.unpack_from("<IIIH", data, symtab + 16 * i)[:4]
                shndx = struct.unpack_from("<H", data, symtab + 16 * i + 14)[0]
                p = symstr + no
                end = data.find(b"\0", p) if 0 <= p < len(data) else -1
                name = data[p:end].decode("ascii", "replace") if end >= 0 else ""
                self.symbols.append((name, value, size, shndx))

    def data_section(self):
        """The section holding the resource (the last one with stored contents)."""
        best = None
        for s in self.sections:
            if s.offset and s.size and s.offset + s.size <= len(self.data):
                best = s
        if best is None:
            raise XffError("XFF has no data section")
        return best

    def section_bytes(self, section=None):
        s = section or self.data_section()
        return self.data[s.offset:s.offset + s.size], s.offset

    def payload(self):
        """(section bytes, entry offset in them): where the resource header (NMO\\0, NTO2...) is."""
        sec, _ = self.section_bytes()
        return sec, self.entry


def magic_at_entry(data):
    try:
        x = Xff(data)
        sec, entry = x.payload()
        return sec[entry:entry + 4]
    except (XffError, struct.error):
        return b""
