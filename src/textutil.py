"""Small helpers shared by the scripts: address normalisation and quote stripping."""
import hashlib
import re
from email.utils import getaddresses

_ADDR_STRIP = "'\"<>()[] \t\r\n,;"


def normalise_address(addr: str | None) -> str | None:
    """Lower-case, strip quotes and stray dots. Returns None if not an address."""
    if not addr:
        return None
    a = addr.strip().strip(_ADDR_STRIP).lower()
    a = re.sub(r"^\.+", "", a)          # Enron artefact: '.john.doe@enron.com'
    a = re.sub(r"\.{2,}", ".", a)        # 'john..doe@enron.com'
    a = a.replace("'", "")
    if "@" not in a or a.startswith("@") or a.endswith("@"):
        return None
    return a


def parse_address_list(*headers: str | None) -> list[str]:
    """Parse one or more address headers into a de-duplicated, ordered list."""
    joined = [re.sub(r"\s+", " ", h) for h in headers if h]
    out, seen = [], set()
    for _name, addr in getaddresses(joined):
        n = normalise_address(addr)
        if n and n not in seen:
            seen.add(n)
            out.append(n)
    return out


# Lines that start quoted or forwarded material. Everything from the first match is dropped.
_QUOTE_START = re.compile(
    r"""^\s*(
        -{2,}\s*original\s+message\s*-{2,}        # -----Original Message-----
      | -{2,}\s*forwarded\s+by                     # ----- Forwarded by
      | -{5,}\s*forwarded                          # ---------------------- Forwarded
      | from:\s.+                                  # Outlook header block
      | .{1,80}\s+on\s+\d{1,2}/\d{1,2}/\d{2,4}\s+\d{1,2}:\d{2}.*   # 'X on 05/14/2001 10:00 AM'
      | _{10,}                                     # signature/separator rule used before quotes
    )\s*$""",
    re.IGNORECASE | re.VERBOSE,
)


def new_text_only(body: str) -> str:
    """Return the text the sender wrote, without quoted replies or forwards."""
    lines = body.splitlines()
    kept = []
    for i, line in enumerate(lines):
        if i > 0 and _QUOTE_START.match(line):
            break
        if line.lstrip().startswith(">"):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


_SUBJ_PREFIX = re.compile(r"^\s*((re|fw|fwd)\s*:\s*)+", re.IGNORECASE)


def normalise_subject(s: str | None) -> str:
    s = s or ""
    s = _SUBJ_PREFIX.sub("", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def text_hash(s: str | None) -> str:
    s = re.sub(r"\s+", " ", (s or "")).strip().lower()
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()
