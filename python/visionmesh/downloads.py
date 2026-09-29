"""Downloads from project-owned public URLs. No external dataset is redistributed."""
import hashlib
from pathlib import Path
import shutil
import urllib.request
import zipfile
from .io import WriteJson


def Download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and destination.stat().st_size:
        print(f"Using existing {destination}", flush=True)
        return destination
    temporary = destination.with_suffix(destination.suffix+".part")
    last_error = None
    for attempt in range(1, 4):
        try:
            print(f"Downloading {url} ({attempt}/3)", flush=True)
            request = urllib.request.Request(url, headers={"User-Agent": "VisionMesh/1.0 dataset-downloader"})
            with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if not temporary.stat().st_size:
                raise ValueError("Empty download")
            temporary.replace(destination)
            return destination
        except (OSError, ValueError) as error:
            last_error = error
            temporary.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {url}: {last_error}. See docs/DATASETS.md for manual downloads.")


def Middlebury(output, scene="Motorcycle", ground_truth=True):
    scenes = {"Adirondack", "ArtL", "Jadeplant", "Motorcycle", "MotorcycleE", "Piano", "PianoL", "Pipes", "Playroom", "Playtable", "PlaytableP", "Recycle", "Shelves", "Teddy", "Vintage"}
    if scene not in scenes:
        raise ValueError(f"Unknown benchmark training scene: {scene}")
    output = Path(output)
    target = output/scene
    target.mkdir(parents=True, exist_ok=True)
    base = "https://vision.middlebury.edu/stereo/submit3/zip/"
    archives = [("MiddEval3-data-Q.zip", {"im0.png", "im1.png", "calib.txt"})]
    if ground_truth:
        archives.append(("MiddEval3-GT0-Q.zip", {"disp0GT.pfm", "mask0nocc.png"}))
    sources = []
    for name, allowed in archives:
        archive = Download(base+name, output/"downloads"/name)
        with zipfile.ZipFile(archive) as data:
            for member in data.infolist():
                parts = Path(member.filename).parts
                # Select only the requested training scene, never extract paths.
                if len(parts) >= 3 and parts[-3] == "trainingQ" and parts[-2] == scene and parts[-1] in allowed:
                    if member.file_size > 150_000_000:
                        raise ValueError("Unexpectedly large dataset member")
                    with data.open(member) as source, (target/parts[-1]).open("wb") as destination:
                        shutil.copyfileobj(source, destination)
        sources.append({"url": base+name, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()})
    required = ["im0.png", "im1.png", "calib.txt"] + (["disp0GT.pfm"] if ground_truth else [])
    for name in required:
        if not (target/name).is_file():
            raise RuntimeError(f"Archive did not contain trainingQ/{scene}/{name}; see manual layout in docs/DATASETS.md")
    WriteJson(target/"sources.json", {"dataset": "Middlebury Stereo Evaluation v3, quarter resolution", "sources": sources})
    return target


def CalibrationImages(output):
    output = Path(output)
    base = "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/"
    # left10.jpg is not in the official calibration sample sequence.
    for number in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]:
        name = f"left{number:02}.jpg"
        Download(base+name, output/name)
    return output
