"""UE4 package (.uasset / .uexp / .ubulk) reader.

Written against Life is Strange Remastered cooked content: legacy file
version -7, unversioned header (FileVersionUE4 == 0) but *tagged* property
serialization, 104-byte export entries (UE 4.14 - 4.27 layout).
"""
import os

from .archive import Reader, ParseError

PACKAGE_TAG = 0x9E2A83C1
PACKAGE_TAG_SWAPPED = 0xC1832A9E


class ObjectImport:
    __slots__ = ("class_package", "class_name", "outer", "name")

    def __init__(self, cp, cn, outer, name):
        self.class_package, self.class_name, self.outer, self.name = cp, cn, outer, name


class ObjectExport:
    __slots__ = ("class_index", "super_index", "template_index", "outer", "name", "flags",
                 "serial_size", "serial_offset", "forced", "not_client", "not_server",
                 "package_guid", "package_flags", "not_always_loaded", "is_asset",
                 "first_dep", "deps", "index")


class Package:
    def __init__(self, path, data=None, uexp=None, ubulk=None):
        self.path = path
        if data is None:
            with open(path, "rb") as f:
                data = f.read()
            base = os.path.splitext(path)[0]
            if uexp is None and os.path.exists(base + ".uexp"):
                with open(base + ".uexp", "rb") as f:
                    uexp = f.read()
            if ubulk is None and os.path.exists(base + ".ubulk"):
                with open(base + ".ubulk", "rb") as f:
                    ubulk = f.read()
        self.uptnl = None
        if path and os.path.exists(os.path.splitext(path)[0] + ".uptnl"):
            with open(os.path.splitext(path)[0] + ".uptnl", "rb") as f:
                self.uptnl = f.read()
        self.header = data
        self.uexp = uexp
        self.ubulk = ubulk
        self._read_summary()
        self._read_tables()

    # -----------------------------------------------------------------
    def _read_summary(self):
        r = Reader(self.header)
        tag = r.u32()
        if tag == PACKAGE_TAG_SWAPPED:
            raise ParseError("big-endian packages are not supported")
        if tag != PACKAGE_TAG:
            raise ParseError("not an Unreal package (bad magic %08X)" % tag)
        self.legacy_version = r.i32()
        if self.legacy_version < -7 or self.legacy_version > -4:
            raise ParseError("unsupported legacy file version %d" % self.legacy_version)
        if self.legacy_version != -4:
            r.i32()  # legacy UE3 version
        self.file_version_ue4 = r.i32()
        self.file_version_licensee = r.i32()
        self.custom_versions = []
        n = r.i32()
        for _ in range(n):
            self.custom_versions.append((r.guid(), r.i32()))
        self.total_header_size = r.i32()
        self.folder_name = r.fstring()
        self.package_flags = r.u32()
        self.name_count = r.i32()
        self.name_offset = r.i32()
        if not (self.package_flags & 0x80000000):
            # Editor package: localization id present on 4.23+.  Try to detect it.
            save = r.pos
            try:
                s = r.fstring()
                if len(s) not in (0, 32):
                    r.pos = save
                else:
                    self.localization_id = s
            except ParseError:
                r.pos = save
        self.gatherable_count = r.i32()
        self.gatherable_offset = r.i32()
        self.export_count = r.i32()
        self.export_offset = r.i32()
        self.import_count = r.i32()
        self.import_offset = r.i32()
        self.depends_offset = r.i32()
        self.soft_ref_count = r.i32()
        self.soft_ref_offset = r.i32()
        self.searchable_names_offset = r.i32()
        self.thumbnail_offset = r.i32()
        self.guid = r.guid()
        gens = r.i32()
        self.generations = [(r.i32(), r.i32()) for _ in range(gens)]
        self.saved_by = (r.u16(), r.u16(), r.u16(), r.u32(), r.fstring())
        self.compatible_with = (r.u16(), r.u16(), r.u16(), r.u32(), r.fstring())
        self.compression_flags = r.u32()
        nchunks = r.i32()
        if nchunks:
            raise ParseError("package-level compression is not supported")
        self.package_source = r.u32()
        r.array(r.fstring)  # additional packages to cook
        self.asset_registry_offset = r.i32()
        self.bulk_data_start = r.i64()
        self.world_tile_offset = r.i32()
        self.chunk_ids = r.array(r.i32)
        self.preload_count = r.i32()
        self.preload_offset = r.i32()

    def _read_tables(self):
        r = Reader(self.header, self.name_offset)
        names = []
        for _ in range(self.name_count):
            names.append(r.fstring())
            r.u32()  # two uint16 hashes
        self.names = names

        r = Reader(self.header, self.import_offset, names, self)
        self.imports = []
        for _ in range(self.import_count):
            cp = r.fname()
            cn = r.fname()
            outer = r.i32()
            name = r.fname()
            self.imports.append(ObjectImport(cp, cn, outer, name))

        r = Reader(self.header, self.export_offset, names, self)
        self.exports = []
        for i in range(self.export_count):
            e = ObjectExport()
            e.index = i
            e.class_index = r.i32()
            e.super_index = r.i32()
            e.template_index = r.i32()
            e.outer = r.i32()
            e.name = r.fname()
            e.flags = r.u32()
            e.serial_size = r.i64()
            e.serial_offset = r.i64()
            e.forced = r.bool32()
            e.not_client = r.bool32()
            e.not_server = r.bool32()
            e.package_guid = r.guid()
            e.package_flags = r.u32()
            e.not_always_loaded = r.bool32()
            e.is_asset = r.bool32()
            e.first_dep = r.i32()
            e.deps = (r.i32(), r.i32(), r.i32(), r.i32())
            self.exports.append(e)

        self.package_name = self._guess_package_name()

    def _guess_package_name(self):
        for n in self.names:
            if n.startswith("/Game/") or n.startswith("/Engine/"):
                base = n.rsplit("/", 1)[-1]
                if any(e.name == base for e in self.exports):
                    return n
        stem = os.path.splitext(os.path.basename(self.path))[0]
        return "/Game/" + stem

    # -----------------------------------------------------------------
    def resolve(self, idx, full=True):
        """FPackageIndex -> 'Class'Path.Name'-style string."""
        if idx == 0:
            return None
        parts = []
        cur = idx
        guard = 0
        cls = None
        while cur != 0 and guard < 64:
            guard += 1
            if cur < 0:
                imp = self.imports[-cur - 1] if -cur - 1 < len(self.imports) else None
                if imp is None:
                    return "<bad import %d>" % cur
                if cls is None:
                    cls = imp.class_name
                parts.append(imp.name)
                cur = imp.outer
            else:
                exp = self.exports[cur - 1] if cur - 1 < len(self.exports) else None
                if exp is None:
                    return "<bad export %d>" % cur
                if cls is None:
                    cls = self.class_name(exp)
                parts.append(exp.name)
                cur = exp.outer
                if cur == 0:
                    parts.append(self.package_name)
        parts.reverse()
        if len(parts) == 1:
            path = parts[0]
        else:
            path = parts[0] + "." + ":".join(parts[1:])
        if not full:
            return path
        return "%s'%s'" % (cls, path)

    def class_name(self, exp):
        if exp.class_index < 0:
            return self.imports[-exp.class_index - 1].name
        if exp.class_index > 0:
            return self.exports[exp.class_index - 1].name
        return "Class"

    def export_data(self, exp):
        off = exp.serial_offset
        if off + exp.serial_size <= len(self.header) and off >= self.total_header_size:
            return self.header, off
        if self.uexp is not None:
            rel = off - self.total_header_size
            if 0 <= rel and rel + exp.serial_size <= len(self.uexp):
                return self.uexp, rel
        raise ParseError("export data for %s not found (missing .uexp?)" % exp.name)

    def export_reader(self, exp):
        data, off = self.export_data(exp)
        end = off + exp.serial_size
        r = Reader(memoryview(data)[:end], off, self.names, self)
        return r, end

    def bulk_bytes(self, offset, size, flags):
        """Return bytes of a bulk data payload or None if not reachable."""
        # Inline in the export stream / end of package
        if flags & 0x0100 or flags & 0x0800:  # separate file (.ubulk) / optional (.uptnl)
            if self.ubulk is not None and offset + size <= len(self.ubulk):
                return self.ubulk[offset:offset + size]
            return None
        base = self.bulk_data_start if self.bulk_data_start > 0 else 0
        for data, adj in ((self.header, 0), (self.uexp, self.total_header_size)):
            if data is None:
                continue
            for cand in (offset - adj, base + offset - adj):
                if 0 <= cand and cand + size <= len(data):
                    return data[cand:cand + size]
        return None
