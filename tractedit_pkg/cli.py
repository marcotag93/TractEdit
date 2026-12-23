# -*- coding: utf-8 -*-

"""Command-line argument definitions for TractEdit."""

import argparse


NIFTI_SUFFIXES = (".nii", ".nii.gz")


def gui_document_paths(
    document: str | None, anatomical: str | None
) -> tuple[str | None, str | None]:
    """Separate a positional GUI document from the anatomical image path."""
    if document and document.lower().endswith(NIFTI_SUFFIXES):
        if anatomical:
            raise ValueError("Specify one image via the document path or --anat.")
        return None, document
    return document, anatomical


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the parser shared by GUI and headless entry points."""
    parser = argparse.ArgumentParser(
        description="TractEdit - GUI",
        epilog="Documentation & CLI reference: https://tractedit.org/reference/",
    )
    parser.add_argument(
        "bundle",
        nargs="?",
        help="Path to a bundle (.trk, .tck, .trx, .vtk, .vtp) "
        "or GUI document (.nii, .nii.gz, .obj, .tractedit-session)",
    )
    parser.add_argument("--anat", help="Path to the anatomical image (T1w)")
    parser.add_argument(
        "--load-roi",
        action="append",
        dest="roi_paths",
        help="Path to ROI image(s). Can be used multiple times.",
    )
    parser.add_argument(
        "--roi",
        nargs=3,
        type=float,
        action="append",
        metavar=("X", "Y", "Z"),
        help=(
            "Create a sphere ROI at these coordinates (X Y Z). "
            "Can be used multiple times."
        ),
    )
    parser.add_argument(
        "--radius",
        type=float,
        action="append",
        help="Radius of the sphere ROI (default: 5mm). Can be used multiple times.",
    )
    exports = parser.add_mutually_exclusive_group()
    exports.add_argument(
        "--convert-to",
        dest="convert_to",
        metavar="OUTPUT",
        help=(
            "Headless conversion: convert bundle to OUTPUT file format without GUI. "
            "Supported formats: .trk, .tck, .trx, .vtk, .vtp"
        ),
    )
    exports.add_argument(
        "--density-map",
        dest="density_map",
        metavar="OUTPUT",
        help=(
            "Headless export: compute and save density map as NIfTI (.nii.gz) "
            "without GUI. Use --anat to align to anatomical image grid."
        ),
    )
    exports.add_argument("--stats-json", metavar="OUTPUT", help="Write bundle length statistics (mm).")
    exports.add_argument("--centroid", metavar="OUTPUT", help="Save the aligned bundle centroid.")
    exports.add_argument("--medoid", metavar="OUTPUT", help="Save the original MDF medoid streamline.")
    exports.add_argument("--connectivity-out", metavar="JSON", help="Write endpoint connectivity counts.")
    exports.add_argument("--verify-session", metavar="SESSION", help="Verify a session and its source hashes.")
    parser.add_argument("--atlas", help="Label NIfTI for --connectivity-out.")
    parser.add_argument("--include-roi", action="append", default=[], help="Require intersection with each ROI.")
    parser.add_argument("--exclude-roi", action="append", default=[], help="Discard lines intersecting any ROI.")
    parser.add_argument("--min-length", type=float, metavar="MM", help="Minimum physical length (inclusive).")
    return parser
