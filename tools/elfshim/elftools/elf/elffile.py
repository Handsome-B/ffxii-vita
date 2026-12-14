"""Minimal ELF32 LE reader (only what ps2rc/image.py + translate.elf_overlays use): a local shim, no pyelftools."""
import struct

PT = {1: "PT_LOAD"}
SHT = {1: "SHT_PROGBITS", 9: "SHT_REL", 2: "SHT_SYMTAB", 8: "SHT_NOBITS"}


class _Seg(dict):
    def __init__(self, f, h):
        super().__init__(h)
        self._f = f

    def data(self):
        self._f.seek(self["p_offset"])
        return self._f.read(self["p_filesz"])


class _Sec(dict):
    def __init__(self, f, h, name):
        super().__init__(h)
        self._f, self.name = f, name

    def data(self):
        if self["sh_type"] == "SHT_NOBITS":
            return b""
        self._f.seek(self["sh_offset"])
        return self._f.read(self["sh_size"])


class ELFFile:
    def __init__(self, f):
        self._f = f
        f.seek(0)
        e = f.read(52)
        assert e[:4] == b"\x7fELF"
        self.elfclass = 32 if e[4] == 1 else 64
        self.little_endian = e[5] == 1
        (_t, mach, _v, entry, phoff, shoff, _fl, _eh, phes, phn, shes, shn, shstr) = struct.unpack_from("<HHIIIIIHHHHHH", e, 16)
        self.header = {"e_machine": "EM_MIPS" if mach == 8 else mach, "e_entry": entry}
        self._ph = []
        for i in range(phn):
            f.seek(phoff + i * phes)
            t, off, va, pa, fs, ms, fl, al = struct.unpack("<8I", f.read(32))
            self._ph.append(_Seg(f, {"p_type": PT.get(t, t), "p_offset": off, "p_vaddr": va, "p_filesz": fs,
                                     "p_memsz": ms, "p_flags": fl}))
        raw = []
        for i in range(shn):
            f.seek(shoff + i * shes)
            raw.append(struct.unpack("<10I", f.read(40)))
        names = b""
        if shn and shstr < shn:
            f.seek(raw[shstr][4]); names = f.read(raw[shstr][5])
        self._sh = []
        for (nm, t, fl, addr, off, size, link, info, al, es) in raw:
            n = names[nm:names.index(b"\0", nm)].decode("latin1") if names else ""
            self._sh.append(_Sec(f, {"sh_type": SHT.get(t, t), "sh_addr": addr, "sh_offset": off, "sh_size": size}, n))

    def iter_segments(self):
        return iter(self._ph)

    def iter_sections(self):
        return iter([s for s in self._sh if s["sh_type"] != "SHT_REL"])   # (relocations not needed: stripped())

    def get_section_by_name(self, name):
        if name == ".symtab":
            return None
        for s in self._sh:
            if s.name == name:
                return s
        return None
