"""huitu の関数ごとの道具。分野ごとのモジュールが KINDS を持つ。"""

from huitu_mcp.kinds import advanced, characterization, computational, electrochem, general

ALL_KINDS = [
    *characterization.KINDS,
    *electrochem.KINDS,
    *computational.KINDS,
    *general.KINDS,
    *advanced.KINDS,
]
