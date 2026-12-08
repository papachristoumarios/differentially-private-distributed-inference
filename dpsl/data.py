"""Third-party input data that is downloaded rather than redistributed.

The Samstein et al. (2019) cohort is Supplementary Table 3 of a Nature Genetics article, so the
repository does not ship it. ``fetch_samstein2019`` downloads the publisher's file on first use,
checks that it is byte-identical to the file the paper's figures were produced from, and caches it
under ``datasets/``.
"""

import hashlib
import os
import urllib.request

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SAMSTEIN2019_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-018-0312-8/"
    "MediaObjects/41588_2018_312_MOESM3_ESM.xlsx"
)
SAMSTEIN2019_SHA256 = "6cb74bd38d81f1ec11e900b2dbfd33c8de4eee6281adcee281501178765e4eda"
SAMSTEIN2019_PATH = os.path.join(_REPO, "datasets", "41588_2018_312_MOESM3_ESM.xlsx")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_samstein2019(path=SAMSTEIN2019_PATH, url=SAMSTEIN2019_URL):
    """Return the local path of Supplementary Table 3 of Samstein et al., Nat. Genet. 51 (2019).

    Downloads it from the publisher if it is not already in ``datasets/`` and verifies its SHA-256
    checksum, so the analysis always runs on exactly the file used for the paper. If the download
    fails (no network, moved URL), save the file from the article's Supplementary Information page
    (https://doi.org/10.1038/s41588-018-0312-8) to ``path`` by hand.
    """
    if not os.path.exists(path):
        print(f"downloading Samstein et al. (2019) Supplementary Table 3 to {path}")
        req = urllib.request.Request(url, headers={"User-Agent": "dp-distributed-inference"})
        tmp = path + ".part"
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        os.replace(tmp, path)
    digest = _sha256(path)
    if digest != SAMSTEIN2019_SHA256:
        raise RuntimeError(
            f"{path} has SHA-256 {digest}, expected {SAMSTEIN2019_SHA256}; "
            "delete it and rerun, or fetch the file by hand (see the docstring)."
        )
    return path
