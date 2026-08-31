
from dataclasses import dataclass
from scipy.io import loadmat
from pathlib import Path
import numpy as np
from PIL import Image


@dataclass
class SceneData:
    """Inputs required to run the reconstruction pipeline."""

    imTemplate: np.ndarray
    imLeft: np.ndarray
    imRight: np.ndarray
    cameraLeft: np.ndarray
    cameraRight: np.ndarray
    leftStereoPoints: np.ndarray
    rightStereoPoints: np.ndarray
    templateTemplatePoints: np.ndarray
    rightTemplatePoints: np.ndarray
    k: float = 225.0 / 585.0
    cor_term: float = 1.0
    mesh_size: int = 20


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent

def _load_mat_field(path: Path, field: str) -> np.ndarray:
    data = loadmat(path)
    if field not in data:
        raise KeyError(f"Field '{field}' not found in {path}")
    return data[field]


def _load_real_scene() -> SceneData:
    root = _repo_root()
    example = root / "example"
    required = [
        example / "pattern3.ppm",
        example / "left_smooth01.jpg",
        example / "right_smooth01.jpg",
        example / "cameraLeft.mat",
        example / "cameraRight.mat",
        example / "smoothStereo.mat",
        example / "smoothTemplate.mat",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing example files: "
            + ", ".join(missing)
            + ". Run with --synthetic or download the full dataset."
        )

    stereo = loadmat(example / "smoothStereo.mat")
    template = loadmat(example / "smoothTemplate.mat")

    return SceneData(
        imTemplate=np.array(Image.open(example / "pattern3.ppm")), # template image
        imLeft=np.array(Image.open(example / "left_smooth01.jpg")), 
        imRight=np.array(Image.open(example / "right_smooth01.jpg")),
        cameraLeft=_load_mat_field(example / "cameraLeft.mat", "cam"),
        cameraRight=_load_mat_field(example / "cameraRight.mat", "cam"),
        leftStereoPoints=stereo["input_points"],
        rightStereoPoints=stereo["base_points"],
        templateTemplatePoints=template["input_points"], # template points in template image
        rightTemplatePoints=template["base_points"], # maping of template points to right image
    )
