# Vendored from YeeNyunn/nara-mini-v1 frontend/english.py (Apache 2.0,
# see LICENSE.nara-mini + NOTICE in this folder). Local change: when the
# optional misaki/espeak English G2P is not installed (the phone), Latin
# runs are dropped instead of raising — Burmese speech must never depend
# on the English stack.
import re
_LATIN = re.compile('[A-Za-z]')
_LATIN_RUN = re.compile("[A-Za-z][A-Za-z'\\-. ]*[A-Za-z]|[A-Za-z]")
_g2p = None

def _en_g2p():
    global _g2p
    if _g2p is None:
        from misaki import espeak
        _g2p = espeak.EspeakG2P(language='en-us')
    return _g2p

def to_tokens(text: str) -> str:
    if not _LATIN.search(text):
        return text
    try:
        g2p = _en_g2p()
    except Exception:
        # No English G2P on this device: drop Latin runs, keep the
        # Burmese around them speakable.
        return re.sub('  +', ' ', _LATIN_RUN.sub(' ', text)).strip()
    out, last = ([], 0)
    for m in _LATIN_RUN.finditer(text):
        out.append(text[last:m.start()])
        ps, _ = g2p(m.group(0))
        ps = ps.replace('̩', '')
        out.append(ps.strip())
        last = m.end()
    out.append(text[last:])
    return re.sub('  +', ' ', ''.join(out)).strip()
