"""Paged reading of memory results that are bigger than a reader can take at once (2026-12-22).

Every memory stays whole in the store and is shown whole. What a reader can take in one reading is limited by
its own window (an engine's context, a harness's limit on a tool result), and twice a result outgrew it: Echo's two
recalls of 257K and 279K characters jammed her 131K-token window (2026-12-15), and Claude's memory block in Claude
Code, at a median of 172K characters, was cut to a 2K preview by a 100K-character limit (found 2026-12-22).

So a reader states its window, and a result that does not fit comes in parts, like a book read a page at a time:
part 1 at once, each later part when the reader asks for it. When part 1 reaches the reader by another way than the
later parts (Claude's block rides on the prompt, up to 100K, while each later part is a tool result, up to 50K), the
reader states the first part's size as well, and a result that fits that first reading comes whole. Nothing is shortened: the parts, joined, are the
result character for character. Parts break between memories where they can, then at a line break; a memory bigger
than a part runs on into the next one, and each part says so. A result that fits is returned exactly as given.

The whole result is held in this process's memory, never written to the store, so nothing is left behind to clear.
Each reader's newest results are kept (KEEP_PER_READER); a part asked of an older one, or of one made before this
process started, says it is no longer held, and the same search can be run again.
"""
import secrets
import threading
from collections import OrderedDict

KEEP_PER_READER = 100          # paged results held per reader, newest first out last
MIN_WINDOW = 2000              # a window has to hold the part notes and still leave room to read


def _n(x: int) -> str:
    return f"{x:,}"


class MemoryPager:
    def __init__(self, keep_per_reader: int = KEEP_PER_READER):
        self.keep = int(keep_per_reader)
        self._tag = secrets.token_hex(2)          # tells this process's ids from an earlier process's
        self._count = 0
        self._readers = {}                        # reader -> {"max_chars", "first", "how", "noun"}
        self._held = {}                           # reader -> OrderedDict(id -> record)
        self._where = {}                          # id -> reader
        self._lock = threading.Lock()

    # ── what a reader can take ─────────────────────────────────────────────

    def set_window(self, reader: str, max_chars: int, how: str = None, noun: tuple = None,
                   first: int = None) -> None:
        """A reader states the most characters one reading of a result may hold.
        how: how the reader asks for a part, as it would say it; {id} and {n} are filled in
             (default: 'part {n} of {id}').
        noun: what one item of a result is called, singular and plural (default: ('memory', 'memories')).
        first: the most the first reading may hold, when part 1 reaches the reader by another way than the parts
               after it (default: max_chars). A result that fits it comes whole."""
        max_chars = int(max_chars)
        first = int(first) if first else None
        for w in (max_chars, first):
            if w is not None and w < MIN_WINDOW:
                raise ValueError(f"a window of {w} characters is too small to read in parts "
                                 f"(at least {MIN_WINDOW})")
        with self._lock:
            self._readers[reader] = {"max_chars": max_chars, "first": first, "how": how or "part {n} of {id}",
                                     "noun": tuple(noun) if noun else ("memory", "memories")}

    def window(self, reader: str):
        r = self._readers.get(reader)
        return r["max_chars"] if r else None

    # ── paging ─────────────────────────────────────────────────────────────

    def page(self, items, reader: str = "default", max_chars: int = None, kind: str = "Result",
             sep: str = "\n", first_chars: int = None) -> dict:
        """items: the result as a list of strings (one per memory, joined with sep) or one string.
        -> {"text": what to show now, "id": None or the result's id, "part": 1, "parts": n, "chars": total}.
        max_chars / first_chars, when given, stand in for the reader's window and first reading for this result.
        With no window for the reader and none given, or when the result fits the first reading, text is the
        result as given."""
        items = [items] if isinstance(items, str) else [str(x) for x in items]
        whole = sep.join(items)
        cfg = dict(self._readers.get(reader) or {"how": "part {n} of {id}", "noun": ("memory", "memories")})
        limit = int(max_chars) if max_chars else cfg.get("max_chars")
        first = int(first_chars) if first_chars else (None if max_chars else cfg.get("first"))
        limit = limit or first
        first = first or limit
        if not limit or len(whole) <= first:
            return {"text": whole, "id": None, "part": 1, "parts": 1, "chars": len(whole)}
        for w in (limit, first):
            if w < MIN_WINDOW:
                raise ValueError(f"a window of {w} characters is too small to read in parts (at least {MIN_WINDOW})")
        with self._lock:
            self._count += 1
            rid = f"{self._tag}-{self._count}"
        starts, pos = [], 0
        for it in items:
            starts.append(pos)
            pos += len(it) + len(sep)
        rec = {"id": rid, "reader": reader, "kind": kind, "whole": whole, "items": len(items),
               "starts": starts, "lens": [len(it) for it in items], "limit": limit, "first": first,
               "how": cfg["how"], "noun": cfg["noun"]}
        overhead = 700
        while True:
            rec["bounds"] = self._bounds(rec, limit - overhead, first - overhead)
            over = max(len(self._render(rec, i)) - (first if i == 1 else limit)
                       for i in range(1, len(rec["bounds"]) + 1))
            if over <= 0:
                break
            overhead += over + 50
        with self._lock:
            held = self._held.setdefault(reader, OrderedDict())
            held[rid] = rec
            self._where[rid] = reader
            while len(held) > self.keep:
                old, _ = held.popitem(last=False)
                self._where[old] = None           # remembered as dropped, so the answer can say so
        return {"text": self._render(rec, 1), "id": rid, "part": 1, "parts": len(rec["bounds"]),
                "chars": len(whole)}

    def part(self, rid: str, n: int) -> str:
        """Part n (from 1) of a paged result, with its notes."""
        rid = str(rid).strip()
        with self._lock:
            reader = self._where.get(rid)
            rec = (self._held.get(reader) or {}).get(rid) if reader else None
        if rec is None:
            if rid in self._where:
                return (f"[{rid} is no longer held: this process keeps the newest {self.keep} paged results of each "
                        f"reader. The same search can be run again.]")
            if rid.split("-")[0] != self._tag:
                return (f"[{rid} is not held by this process; it may have been made before a restart. "
                        f"The same search can be run again.]")
            return f"[There is no paged result {rid}.]"
        count = len(rec["bounds"])
        try:
            n = int(n)
        except (TypeError, ValueError):
            return f"[Part numbers of {rid} run from 1 to {count}.]"
        if not 1 <= n <= count:
            return f"[{rid} has parts 1 to {count}; there is no part {n}.]"
        return self._render(rec, n)

    # ── where the parts break ──────────────────────────────────────────────

    @staticmethod
    def _bounds(rec, budget: int, first_budget: int = None) -> list:
        """[(a, b), ...]: consecutive slices of the whole covering it exactly, the first at most first_budget long
        (default: budget) and each after it at most budget."""
        whole, starts, lens = rec["whole"], rec["starts"], rec["lens"]
        n, out, pos = len(whole), [], 0
        later = max(1, budget)
        first_b = max(1, first_budget) if first_budget else later
        while pos < n:
            cur = first_b if pos == 0 else later
            lim = pos + cur
            if lim >= n:
                out.append((pos, n))
                break
            # the last memory that starts inside this part, after its first character
            j = None
            for i in range(len(starts) - 1, -1, -1):
                if pos < starts[i] <= lim:
                    j = i
                    break
            cut = None
            if j is not None:
                if starts[j] - pos >= cur // 2 or lens[j] <= later:
                    cut = starts[j]                  # the next memory starts the next part
                else:
                    lo = max(starts[j], pos + cur // 2)      # a memory bigger than a part: fill this one
                    nl = whole.rfind("\n", lo, lim)
                    cut = nl + 1 if nl >= lo else lim
            else:
                nl = whole.rfind("\n", pos + cur // 2, lim)
                cut = nl + 1 if nl >= 0 else lim
            if 0 < cut < n and whole[cut - 1] == "\r" and whole[cut] == "\n" and cut - 1 > pos:
                cut -= 1                              # never part a CR LF pair
            out.append((pos, cut))
            pos = cut
        return out

    # ── the notes around each part ─────────────────────────────────────────

    def _contents(self, rec, k: int) -> str:
        a, b = rec["bounds"][k - 1]
        one, many = rec["noun"]
        whole_in, first_piece, last_piece, middle = [], None, None, None
        for i, (s, ln) in enumerate(zip(rec["starts"], rec["lens"])):
            e = s + ln
            if ln == 0:                               # an empty memory sits where it starts
                if a <= s < b:
                    whole_in.append(i + 1)
                continue
            if e <= a or s >= b:
                continue
            if s >= a and e <= b:
                whole_in.append(i + 1)
            elif s < a and e > b:
                middle = i + 1
            elif s < a:
                last_piece = i + 1                    # began in an earlier part, ends here
            else:
                first_piece = i + 1                   # begins here, runs on
        part_of = lambda pos: next(p for p, (x, y) in enumerate(rec["bounds"], 1) if x <= pos < y or pos == y == len(rec["whole"]))
        bits = []
        if middle is not None:
            s = rec["starts"][middle - 1]
            e = s + rec["lens"][middle - 1]
            bits.append(f"a middle piece of {one} {middle} (it began in part {part_of(s)} and runs on into part "
                        f"{part_of(max(e - 1, s))})")
        if last_piece is not None:
            s = rec["starts"][last_piece - 1]
            bits.append(f"the end of {one} {last_piece} (it began in part {part_of(s)})")
        if whole_in:
            if len(whole_in) == 1:
                bits.append(f"{one} {whole_in[0]} whole")
            else:
                bits.append(f"{many} {whole_in[0]}–{whole_in[-1]} whole")
        if first_piece is not None:
            e = rec["starts"][first_piece - 1] + rec["lens"][first_piece - 1]
            bits.append(f"the start of {one} {first_piece}, which runs on into part {part_of(max(e - 1, b))}")
        if not bits:
            return ""
        joined = bits[0] if len(bits) == 1 else ", ".join(bits[:-1]) + " and " + bits[-1]
        return f"It holds {joined}. The whole result has {rec['items']} {many if rec['items'] != 1 else one}."

    def _render(self, rec, k: int) -> str:
        a, b = rec["bounds"][k - 1]
        count, rid, total = len(rec["bounds"]), rec["id"], len(rec["whole"])
        first, limit = rec.get("first") or rec["limit"], rec["limit"]
        room = (f"more than the {_n(limit)} one reading holds" if first == limit else
                f"more than one reading holds ({_n(first)} for the first part, {_n(limit)} for each part after it)")
        head = (f"[{rec['kind']} {rid}: {_n(total)} characters, {room}, "
                f"so it comes in {count} parts. This is part {k} of {count}, characters {_n(a + 1)} to {_n(b)}. "
                f"{self._contents(rec, k)}]")
        if k < count:
            tail = (f"[End of part {k} of {count} of {rid}. Part {k + 1}: "
                    + rec["how"].format(id=rid, n=k + 1) + ".]")
        else:
            tail = f"[End of {rid}: part {count} of {count}, the last.]"
        return f"{head}\n{rec['whole'][a:b]}\n{tail}"
