"""Burmese TTS text frontend, vendored from YeeNyunn/nara-mini-v1.

Release 36. The upstream ``frontend/`` package (g2p_my, char_map,
my_numbers, nara_names, nara_frontend, english + the two .tsv tables)
is Apache License 2.0 — see ``LICENSE.nara-mini`` and ``NOTICE`` in
this folder (Nara Mini v1 by YeeNyunn / Nara contributors, adapted
from Kokoro by hexgrad). Only ``english.py`` carries a local change
(drop Latin runs when the optional misaki/espeak G2P is absent);
every other file is byte-identical to upstream apart from CRLF->LF
line-ending normalisation. Model weights are NOT vendored: the
181 MB ONNX voice lives on the device, outside git (core/voice_tts.py
resolves where).
"""
