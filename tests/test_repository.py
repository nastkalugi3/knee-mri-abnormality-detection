"""Nothing that belongs to the competition or to other participants may get into the repository."""

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / name for name in subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, check=True,
                                                capture_output=True, text=True).stdout.splitlines()]
UID = re.compile(r"\b\d+(?:\.\d+){7,}\b")
DICOM_STANDARD = "1.2.840.10008."  # identifiers of the standard itself: storage classes and transfer syntaxes


def test_no_images_weights_caches_or_keys():
    forbidden = {".dcm", ".npy", ".npz", ".pt", ".pth", ".ckpt", ".safetensors", ".parquet", ".bin", ".zip"}
    assert not [f for f in FILES if f.suffix in forbidden or f.name in {"kaggle.json", ".env"}]


@pytest.mark.parametrize("path", [f for f in FILES if f.suffix in {".py", ".md", ".csv", ".json", ".ipynb", ".txt"}],
                         ids=lambda f: str(f.relative_to(ROOT)))
def test_no_study_identifiers(path):
    found = [uid for uid in UID.findall(path.read_text()) if not uid.startswith(DICOM_STANDARD)]
    assert not found
    if path.suffix == ".csv":
        assert "InstanceUID" not in path.read_text().splitlines()[0]


@pytest.mark.parametrize("path", [f for f in FILES if f.suffix == ".ipynb"], ids=lambda f: f.name)
def test_notebooks_have_no_stored_outputs_and_no_embedded_files(path):
    cells = json.loads(path.read_text())["cells"]
    assert all(not c.get("outputs") for c in cells)
    assert not any("%%writefile" in "".join(c["source"]) for c in cells)


def test_links_between_documents_lead_to_existing_files_and_sections():
    def anchors(document):
        titles = re.findall(r"^#+ (.+)$", document.read_text(), flags=re.M)
        return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}

    broken = []
    for path in (f for f in FILES if f.suffix == ".md"):
        for target in re.findall(r"\]\((?!https?:)([^)\s]+)\)", path.read_text()):
            name, _, anchor = target.partition("#")
            linked = path.parent / name if name else path
            if not linked.exists() or (anchor and anchor not in anchors(linked)):
                broken.append(f"{path.name}: {target}")
    assert not broken
