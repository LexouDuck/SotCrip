"""
The console output of every *rip script: one row per model written, with the name it was
written under, the game's internal name for it, and its numbers, under a header:

  model                                        internal name             polys  tex bones anims texanims
  characters/Solid Snake/sne_nude              s01a/4d5f.kmd              1204    5    21    37        0

Warnings are printed as they come and collected; write_warnings() puts them in
<out>/warnings.txt, and done() ends with the totals. With --list, listed() prints a row for
each model that would be written instead.
"""
import os
import time
import traceback

ROW = "  {name:<44} {internal:<24} {polys:>6} {tex:>4} {bones:>5} {anims:>5} {tex_anims:>8}"


class Log:
    """out: where lines go (default: print them)."""

    def __init__(self, quiet=False, verbose=False, out=None):
        self.quiet, self.verbose = quiet, verbose
        self.out = out or (lambda line: print(line, flush=True))
        self.warnings = []
        self.models = 0
        self.failed = 0
        self.t0 = time.time()
        self._header = False

    def info(self, *msg):
        if not self.quiet:
            self.out(" ".join(str(m) for m in msg))

    def debug(self, *msg):
        """Only with -v / --verbose."""
        if self.verbose:
            self.out(" ".join(str(m) for m in msg))

    def warn(self, msg):
        self.warnings.append(msg)
        if not self.quiet:
            self.out("  warning: " + msg)

    def fail(self, name, err):
        """A model that could not be written: counted, and kept with the warnings (with -v, its
        traceback is printed too)."""
        self.failed += 1
        msg = f"{name}: FAILED ({type(err).__name__}: {err})" if isinstance(err, BaseException) else f"{name}: FAILED ({err})"
        self.warnings.append(msg)
        self.out("  " + msg)
        if self.verbose and isinstance(err, BaseException):
            self.out("".join(traceback.format_exception(type(err), err, err.__traceback__)).rstrip())

    def header(self):
        if not self._header and not self.quiet:
            self.out(ROW.format(name="model", internal="internal name", polys="polys", tex="tex", bones="bones",
                                anims="anims", tex_anims="texanims"))
        self._header = True

    def model(self, name, internal, stats, note=""):
        """One row for a model written; stats: a riplib Model (its stats()) or a dict with
        polygons, textures, bones, animations, tex_anims."""
        if hasattr(stats, "stats"):
            stats = stats.stats()
        self.models += 1
        if self.quiet:
            return
        self.header()
        row = ROW.format(name=name, internal=internal or "-", polys=stats.get("polygons", 0),
                         tex=stats.get("textures", 0), bones=stats.get("bones", 0),
                         anims=stats.get("animations", 0), tex_anims=stats.get("tex_anims", 0))
        self.out(row + (f"  {note}" if note else ""))

    def listed(self, name, internal, note=""):
        """One row of --list: a model that would be written."""
        self.models += 1
        if not self._header:
            self.out(f"  {'model':<44} internal name")
            self._header = True
        self.out((f"  {name:<44} {internal or '-':<24}" + (f"  {note}" if note else "")).rstrip())

    def listed_done(self, what="models"):
        self.out(f"{self.models} {what} (--list: nothing written)")

    def write_warnings(self, folder):
        path = os.path.join(folder, "warnings.txt")
        if self.warnings:
            os.makedirs(folder, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(self.warnings) + "\n")
        elif os.path.exists(path):
            os.remove(path)

    def done(self, out, what="models"):
        """Write warnings.txt and print the totals."""
        self.write_warnings(out)
        extra = []
        if self.failed:
            extra.append(f"{self.failed} failed")
        if len(self.warnings) > self.failed:
            extra.append(f"{len(self.warnings) - self.failed} warnings")
        if extra:
            extra[-1] += ", see warnings.txt"
        self.out(f"{self.models} {what} written to {out} in {time.time() - self.t0:.1f}s"
                 + (f" ({', '.join(extra)})" if extra else ""))
