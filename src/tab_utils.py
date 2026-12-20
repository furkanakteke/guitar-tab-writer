import re


STRING_ORDER = ["e", "B", "G", "D", "A", "E"]


def parse_tab_grid(tab_text: str):
    """
    ASCII gitar tab metnini 6 telli bloklara ayırır.
    Dönüş: list[dict[str, str]] -> [{"e": "...", "B": "...", ...}, ...]
    """
    if not tab_text:
        return []

    blocks = []
    current = {}

    for raw_line in tab_text.splitlines():
        line = raw_line.strip()
        m = re.match(r"^([eEBGDA])\|(.+?)\|?$", line)
        if not m:
            continue

        string_name, content = m.group(1), m.group(2)
        if string_name in current:
            if all(k in current for k in STRING_ORDER):
                blocks.append(current)
            current = {}

        current[string_name] = content

    if current and all(k in current for k in STRING_ORDER):
        blocks.append(current)

    return blocks
