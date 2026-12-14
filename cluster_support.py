"""Find the original C3 clustering, lesion, and clinical model modules."""

from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def add_code_path(role, filenames, explicit=None):
    names = {
        "c3": ("core", "analysis", "c3", "C3_7582_analysis"),
        "subtyping": ("subtyping", "C3_7582_FDNT_subtyping"),
        "lesion": ("lesion", "C3_7582_Lesion_Group_Comparison_v2"),
    }[role]
    if explicit is not None:
        candidates = [Path(explicit).expanduser().resolve()]
    else:
        candidates = [HERE, HERE / "legacy"]
        candidates += [HERE / "legacy" / name for name in names]
        candidates += [parent / name for parent in (HERE, HERE.parent, HERE.parent.parent) for name in names]
        if role == "c3":
            candidates.append(HERE.parent.parent)
    for directory in candidates:
        if all((directory / filename).is_file() for filename in filenames):
            sys.path.insert(0, str(directory))
            return directory
    raise FileNotFoundError(f"Required {role} modules are missing: {', '.join(filenames)}. "
                            f"Searched: {', '.join(map(str, candidates))}.")
