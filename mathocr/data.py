"""Source loaders. Each yields dicts {id, source, split, image (PIL), latex}.

Sources (licenses in docs/datasets.md):
- mathwriting: Google MathWriting, human-written inks rendered to images
  (HF mirror deepcopy/MathWriting-human; upstream CC BY-NC-SA 4.0)
- crohme2019 / crohme2023: CROHME 2023 package on Zenodo (CC BY-NC-SA 3.0);
  scanned or rendered handwriting, label = InkML ``truth`` annotation
- im2latex: IM2LATEX-100K printed formulas (yuntian-deng/im2latex-100k, CC0)

Only the image and the LaTeX label are kept. CROHME InkML files also carry
writer metadata (age, gender, handedness); it is never read into a record.
"""
import io
import os
import pickle
import random
import re
import urllib.request
import zipfile

from PIL import Image, ImageFilter, ImageOps

CROHME_URL = "https://zenodo.org/records/8428035/files/CROHME23.zip?download=1"
ROOT = "TC11_CROHME23"

# (img dir, inkml dir) per split; CROHME2013_train holds the 2023 train forms
CROHME_SPLITS = {
    "crohme2019": {
        "train": [("IMG/train/CROHME2019", "INKML/train/CROHME2019"),
                  ("IMG/train/CROHME2013_train", "INKML/train/CROHME2023_train")],
        "val": [("IMG/val/CROHME2016_test", "INKML/val/CROHME2016_test"),
                ("IMG/val/CROHME2023_val", "INKML/val/CROHME2023_val")],
        "test": [("IMG/test/CROHME2019_test", "INKML/test/CROHME2019_test")],
    },
    "crohme2023": {
        "test": [("IMG/test/CROHME2023_test", "INKML/test/CROHME2023_test")],
    },
}

HF_SOURCES = {
    "mathwriting": ("deepcopy/MathWriting-human", "latex",
                    {"train": "train", "val": "val", "test": "test"}),
    "im2latex": ("yuntian-deng/im2latex-100k", "formula",
                 {"train": "train", "val": "val", "test": "test"}),
}
SOURCES = ["mathwriting", "crohme2019", "crohme2023", "im2latex"]


def _hf(source, split, limit, seed):
    from datasets import load_dataset

    repo, key, names = HF_SOURCES[source]
    if split not in names:
        return
    if limit:
        ds = load_dataset(repo, split=names[split], streaming=True)
        ds = ds.shuffle(seed=seed, buffer_size=2000).take(limit)
    else:
        ds = load_dataset(repo, split=names[split])
    for i, r in enumerate(ds):
        rid = r.get("sample_id") or os.path.splitext(r.get("filename") or "")[0] or str(i)
        yield {"id": f"{source}-{split}-{rid}", "source": source, "split": split,
               "image": r["image"], "latex": r[key]}


_TRUTH = re.compile(r'<annotation type="truth"[^>]*>(.*?)</annotation>', re.S)


def inkml_truth(text):
    m = _TRUTH.search(text)
    if not m:
        return None
    import html
    return html.unescape(m.group(1)).strip()


def clean_handwriting(img, thicken=3, pad=16):
    """CROHME images are thin 1-px strokes on a large white canvas: thicken the
    strokes, crop to the ink, pad. Without this a 1024-px canvas shrunk to the
    model's input size loses most of the ink."""
    g = ImageOps.grayscale(img)
    if thicken > 1:
        g = g.filter(ImageFilter.MinFilter(thicken))
    # bbox on a denoised, thresholded mask, so scanner speckle does not stop the crop
    mask = g.filter(ImageFilter.MedianFilter(5)).point(lambda p: 255 if p < 128 else 0)
    bbox = mask.getbbox()
    if bbox:
        g = g.crop(bbox)
    g = ImageOps.expand(g, border=pad, fill=255)
    return g.convert("RGB")


class _Crohme:
    """Reads members from a local CROHME23.zip, or from Zenodo by HTTP range
    requests when no local copy exists (samples only)."""

    def __init__(self, local_zip=None, cache_dir="data/cache"):
        from .remotezip import HttpRangeFile, read_member

        self._read_member = read_member
        if local_zip and os.path.exists(local_zip):
            self.raw = open(local_zip, "rb")
            infos = zipfile.ZipFile(self.raw).infolist()
        else:
            self.raw = HttpRangeFile(CROHME_URL, block=1 << 16)
            os.makedirs(cache_dir, exist_ok=True)
            cache = os.path.join(cache_dir, "crohme23_infolist.pkl")
            if os.path.exists(cache):
                infos = pickle.load(open(cache, "rb"))
            else:  # one slow pass over the central directory (~80 s)
                infos = zipfile.ZipFile(HttpRangeFile(CROHME_URL)).infolist()
                pickle.dump(infos, open(cache, "wb"))
        self.infos = {i.filename: i for i in infos}

    def read(self, name):
        return self._read_member(self.raw, self.infos[name])

    def pairs(self, img_dir, ink_dir):
        pre = f"{ROOT}/{img_dir}/"
        for name in sorted(self.infos):
            if name.startswith(pre) and name.lower().endswith(".png"):
                stem = os.path.splitext(name[len(pre):])[0]
                ink = f"{ROOT}/{ink_dir}/{stem}.inkml"
                if ink in self.infos:
                    yield stem, name, ink


_crohme_cache = {}


def _crohme(source, split, limit, seed, local_zip):
    if split not in CROHME_SPLITS[source]:
        return
    key = local_zip or "remote"
    if key not in _crohme_cache:
        _crohme_cache[key] = _Crohme(local_zip)
    z = _crohme_cache[key]
    pairs = [p for d in CROHME_SPLITS[source][split] for p in z.pairs(*d)]
    if limit:
        pairs = random.Random(seed).sample(pairs, min(limit, len(pairs)))
    for stem, img_name, ink_name in pairs:
        latex = inkml_truth(z.read(ink_name).decode("utf-8", "replace"))
        if not latex:
            continue
        img = clean_handwriting(Image.open(io.BytesIO(z.read(img_name))))
        yield {"id": f"{source}-{split}-{stem}", "source": source, "split": split,
               "image": img, "latex": latex}


def iter_source(source, split, limit=None, seed=0, crohme_zip=None):
    if source in HF_SOURCES:
        yield from _hf(source, split, limit, seed)
    elif source in CROHME_SPLITS:
        yield from _crohme(source, split, limit, seed, crohme_zip)
    else:
        raise KeyError(source)


def download_crohme(dest):
    """Full 1.8 GB archive; meant for the Colab runtime, not a local machine."""
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        urllib.request.urlretrieve(CROHME_URL, dest + ".part")
        os.replace(dest + ".part", dest)
    return dest
