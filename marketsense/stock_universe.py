"""Reviewed provider instruments outside MarketSense's regular stock universe."""

# Legacy stock-master records verified in the XD universe audit. Keep their
# identities and stored records intact, and exclude them from operational use.
EXCLUDED_OPERATIONAL_SYMBOLS = frozenset({
    "COLGXD", "FCCLXD", "FHAMXD", "GADTXD", "INDUXD", "INILXD",
    "ISLXD", "JVDCXD", "LCIXD", "LUCKXD", "PSXXD", "SAZEWXD",
})
