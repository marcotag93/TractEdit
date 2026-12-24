<p align="center">
  <img src="tractedit_pkg/assets/logo.png" alt="TractEdit Logo" width="150"/>
</p>

<h1 align="center">🧠 TractEdit</h1>

<p align="center">
  <b>A Python-based Open-Source Interactive Tool for Virtual Dissection and Manual Refinement of Diffusion MRI Tractography</b>
</p>

<p align="center">
  <code>.trk</code> • <code>.tck</code> • <code>.trx</code> • <code>.vtk</code> • <code>.vtp</code>
</p>

<p align="center">
  <b><a href="https://tractedit.org">Website</a></b> •
  <a href="https://tractedit.org/guides/first/">Guides</a> •
  <a href="https://tractedit.org/reference/">CLI &amp; Reference</a> •
  <a href="https://tractedit.org/install/">Download</a> •
  <a href="https://doi.org/10.1088/1741-2552/ae9346">Paper</a>
</p>

<p align="center">
  <a href="https://doi.org/10.1088/1741-2552/ae9346"><img src="https://img.shields.io/badge/Paper_DOI-10.1088%2F1741--2552%2Fae9346-B31B1B" alt="Journal of Neural Engineering paper DOI"></a>
  <a href="https://doi.org/10.5281/zenodo.18118153"><img src="https://img.shields.io/badge/Zenodo_DOI-10.5281%2Fzenodo.18118153-1682D4" alt="Zenodo software archive DOI"></a>
  <a href="https://github.com/marcotag93/TractEdit/releases/latest"><img src="https://img.shields.io/github/v/release/marcotag93/TractEdit" alt="Latest release"></a>
  <a href="https://github.com/marcotag93/TractEdit/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"/></a>
  <img src="https://img.shields.io/badge/python-3.11-green.svg" alt="Python"/>
  <a href="https://github.com/marcotag93/TractEdit/releases/latest"><img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey" alt="Platform — download the latest release"/></a>
</p>

> [!IMPORTANT]
> **Research Use Only.** TractEdit is a research tool for the visualization, virtual dissection, and quality control of diffusion MRI tractography. It is **not a medical device**, has not been clinically validated, and holds no regulatory clearance (FDA / CE). It must not be used for diagnosis, treatment planning, or neurosurgical guidance.









https://github.com/user-attachments/assets/cf77a6f4-d339-4c47-a96e-603c715661a1









<sub>The surface mesh and the TRX file shown with it in this video were obtained from the <a href="https://zenodo.org/records/20681790">Track4Edu repository on Zenodo</a> and used solely for this video demonstration. We thank the Track4Edu authors for making these data available.</sub>

---

## 👤 Author

**Marco Tagliaferri, PhD**
🏛️ [Center for Mind/Brain Sciences (CIMeC)](https://www.cimec.unitn.it/), University of Trento, Italy

[![Email](https://img.shields.io/badge/Email-marco.tagliaferri%40unitn.it-D14836?style=flat&logo=gmail&logoColor=white)](mailto:marco.tagliaferri@unitn.it)
[![Email](https://img.shields.io/badge/Email-marco.tagliaferri93%40gmail.com-D14836?style=flat&logo=gmail&logoColor=white)](mailto:marco.tagliaferri93@gmail.com)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--1800--3977-A6CE39?style=flat&logo=orcid&logoColor=white)](https://orcid.org/0000-0002-1800-3977)
[![GitHub](https://img.shields.io/badge/GitHub-marcotag93-181717?style=flat&logo=github)](https://github.com/marcotag93)

If you use TractEdit in your research, please cite:

> Tagliaferri, M., & Cattaneo, L. (2026). TractEdit: An Open-Source Interactive Tool for Virtual Dissection and Manual Refinement of Diffusion MRI Tractography. *Journal of Neural Engineering*, 23(4), 046046. https://doi.org/10.1088/1741-2552/ae9346

**BibTeX:**

```bibtex
@article{Tagliaferri_2026,
  author = {Tagliaferri, Marco and Cattaneo, Luigi},
  title = {{TractEdit}: an open-source interactive tool for virtual dissection and manual refinement of diffusion {MRI} tractography},
  journal = {Journal of Neural Engineering},
  publisher = {IOP Publishing},
  year = {2026},
  month = {aug},
  volume = {23},
  number = {4},
  pages = {046046},
  issn = {1741-2552},
  doi = {10.1088/1741-2552/ae9346},
  url = {https://doi.org/10.1088/1741-2552/ae9346}
}
```

> On [tractedit.org/about](https://tractedit.org/about/#citation), you can save the paper directly with the **Zotero Connector** browser extension or use the ready-to-import **Zotero / RIS** citation file.

---

## 📋 Table of Contents

- [Key Features](#-key-features)
- [Getting Started](#getting-started)
- [Keyboard Shortcuts](#keyboard-shortcuts)
- [Sample Workflow](#sample-workflow)
- [Surface Meshes](#surface-meshes)
- [Polylines](#polylines)
- [Surface Polygons](#surface-polygons)
- [Save and Restore Sessions](#save-and-restore-sessions)
- [Command Line](#command-line)
- [Contributing and Support](#contributing-and-support)
- [License](#license)

## ✨ Key Features

TractEdit lets you inspect, dissect and refine existing diffusion MRI tractograms in an interactive desktop workspace.

### 📂 File I/O

- **Tractograms:** Load, replace and save bundles in `.trk`, `.tck`, `.trx`, `.vtk` and `.vtp` formats
- **Images & ROIs:** Load and save NIfTI volumes (`.nii`, `.nii.gz`)
- **Sessions:** Save the editing workspace to `.tractedit-session` and reopen it later

### 🖥️ Visualization

- **Multi-view:** Use **View → Viewport Layout** for the standard layout, a 2 × 2 grid, 3D alone or a single slice. **View → 3D Camera** offers six anatomical viewpoints and perspective or orthographic projection.
- **Anatomical display:** **View → Anatomical Display** controls scalar window/level (Auto, Min/Max or FA 0–1), nearest or linear interpolation, individual 3D slice planes and 2D crosshairs.
- **Display:** Lines or tubes, orientation colours, scalar maps or greyscale
- **Images:** Affine-aware oblique display, 4D volume selection and RGB display

### ✏️ ROI & Editing Tools

- **Drawing:** Pencil, Eraser, Sphere and Rectangle modes
- **Selection:** Sphere-based streamline selection and deletion with adjustable radius
- **Filtering:** Include/Exclude logic for loaded or drawn regions of interest (ROIs)
- **Streamline length:** Expand **Streamline length** under the bundle in the Data Panel. Adjust the minimum and maximum sliders or enter exact values in millimetres and click **Apply**. Both limits are inclusive and use the full path along each streamline. **Clear** removes the length criterion. **File → Save As…** saves the streamlines passing all active filters and manual edits, including those omitted from rendering by **Skip %**.
- **Undo/Redo:** Streamline deletions, ROI edits, polyline and surface polygon edits

### 🧠 Advanced Analysis

- FreeSurfer parcellation filters and connectivity matrices
- Streamline orientation colours follow the local tangent in scanner RAS (red left–right, green anterior–posterior, blue inferior–superior). Under **View → Streamline Geometry**, **Thickness** adjusts line width or tube radius and **Slice slab** clips the 3D bundle around the selected anatomical slice, with half-width in millimetres.
- **View → Streamline Color → Sample NIfTI scalar map** samples a registered 3D map at every original streamline vertex. Select the resulting per-vertex array in the Data Panel to inspect values, calculate statistics or colour the bundle. Points outside the map receive NaN. Sessions retain sampled values, and metadata-capable tractogram formats can export them. TCK stores geometry only.
- **View → Streamline Color** defaults to **Color by Orientation**, which uses the direction between the endpoints for the whole streamline. Choose **Color by Local Orientation** to colour each vertex by the local tangent.
- Orientation distribution function (ODF) visualization from spherical harmonics
- Track Density Imaging (TDI), centroid and medoid calculation

### 🧩 Surfaces & Annotations

- PLY, VTP and OBJ meshes with independent display controls and OBJ textures
- Draw 3D polylines on surfaces or import ordered traces from CSV or VTP
- Draw, export and import closed surface polygons (`*_polygon.vtp` / `*_patch.vtp`, `*_polygon.obj` / `*_patch.obj`)
- Experimental endpoint proximity and surface-intersection mapping

### 📤 Export & Sharing

- Edited bundles, screenshots and offline HTML views
- Scientific surface-mapping data and figures

*💡 Tip: For large tractograms, use **Skip** to reduce rendering density. ROI filtering still uses the full dataset. Large anatomical images may use a reduced-resolution preview; scientific density outputs retain the reference grid.*

---

## Getting Started

Versioned documentation, interactive 3D sample previews and step-by-step video
clips are hosted at **[tractedit.org](https://tractedit.org)**:

| Documentation | What it covers |
| --- | --- |
| [First dissection](https://tractedit.org/guides/first/) | End-to-end reproducible walkthrough on the sample arcuate fasciculus |
| [Virtual dissection guides](https://tractedit.org/guides/sphere/) | Sphere selection, ROI drawing/editing, FreeSurfer parcellations and length filters |
| [Surfaces, ODFs & sessions](https://tractedit.org/guides/surfaces/) | FreeSurfer/GIFTI meshes, surface mapping, 2D/3D ODFs, TRX arrays and portable sessions |
| [Coordinate spaces & contracts](https://tractedit.org/guides/coordinates/) | Scanner RAS millimetres, 3D DDA ROI traversal and orientation colour conventions |
| [Reference](https://tractedit.org/reference/) | Complete CLI flags, JSON output schemas, file format limits and keyboard shortcuts |

### Pre-built Executables

Get the desktop app for your system. No Python installation is needed. You can also browse all packages and release notes on the [Releases page](https://github.com/marcotag93/TractEdit/releases).

<table>
  <thead>
    <tr>
      <th width="340" align="center">Download (<code>v3.8.0</code>)</th>
      <th width="540" align="left">Package and launch</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td width="340" align="center"><a href="https://github.com/marcotag93/TractEdit/releases/download/v3.8.0/TractEdit-3.8.0-windows-x64-setup.exe"><img src=".github/assets/download-windows-installer.svg" width="310" height="34" alt="Download for Windows: Installer (x64)"/></a></td>
      <td width="540"><strong>Recommended.</strong> Run the per-user installer (no administrator rights required).</td>
    </tr>
    <tr>
      <td width="340" align="center"><a href="https://github.com/marcotag93/TractEdit/releases/download/v3.8.0/TractEdit-3.8.0-windows-x64-portable.zip"><img src=".github/assets/download-windows-portable.svg" width="310" height="34" alt="Download for Windows: Portable ZIP (x64)"/></a></td>
      <td width="540">Portable archive: extract the ZIP and run <code>TractEdit.exe</code>.</td>
    </tr>
    <tr>
      <td width="340" align="center"><a href="https://github.com/marcotag93/TractEdit/releases/download/v3.8.0/TractEdit-3.8.0-macos-arm64.dmg"><img src=".github/assets/download-macos-dmg.svg" width="310" height="34" alt="Download for macOS: DMG (Apple Silicon)"/></a></td>
      <td width="540">Open the <code>.dmg</code> and copy <code>TractEdit.app</code> to <strong>Applications</strong>, or install via <a href="https://github.com/marcotag93/homebrew-tap">Homebrew</a>: <code>brew install --cask marcotag93/tap/tractedit</code>.</td>
    </tr>
    <tr>
      <td width="340" align="center"><a href="https://github.com/marcotag93/TractEdit/releases/download/v3.8.0/TractEdit-3.8.0-x86_64.AppImage"><img src=".github/assets/download-linux-appimage.svg" width="310" height="34" alt="Download for Linux: AppImage (x86_64)"/></a></td>
      <td width="540">Run <code>chmod +x &lt;filename&gt;.AppImage</code>, then launch it.</td>
    </tr>
    <tr>
      <td width="340" align="center"><a href="https://github.com/marcotag93/TractEdit/releases/download/v3.8.0/TractEdit_3.8.0_amd64.deb"><img src=".github/assets/download-linux-deb.svg" width="310" height="34" alt="Download for Linux: DEB (amd64)"/></a></td>
      <td width="540">Install with <code>sudo dpkg -i ./TractEdit_3.8.0_amd64.deb</code>.</td>
    </tr>
  </tbody>
</table>

**Windows first launch (optional).** Because TractEdit is an open-source
package without an Authenticode code-signing certificate, Windows Defender
SmartScreen may show a one-time warning when launching the downloaded installer
(`More info → Run anyway`). Microsoft Defender may also delay the first launch
while scanning bundled libraries. To exclude the TractEdit folder from scans,
copy and paste the following command into **PowerShell as administrator**. If
you installed TractEdit in a different folder or are using the portable ZIP
version, replace the path inside the command with your TractEdit folder:

```powershell
Add-MpPreference -ExclusionPath "$env:LOCALAPPDATA\Programs\TractEdit"
```

The exclusion persists across restarts and reduces antivirus protection for
the folder and its subfolders.

#### Open files from your file manager

Supported files (`.trk`, `.trx`, `.tck`, `.vtk`, `.vtp`, `.nii`, `.nii.gz`,
`.obj` and `.tractedit-session`) can be opened directly from your file manager
via **Open with → TractEdit**, or by double-clicking after setting TractEdit as
the default app. Each file opens in a new window; for `.obj` meshes, choose RAS
or LPS when prompted.

Update checks run automatically by default without downloading packages or restarting in the background. Use **Help** to check manually, disable automatic checks (your preference is saved), or install a newer stable release: Windows Inno Setup, Linux `.AppImage`, Linux `.deb` and macOS Apple Silicon `.app` installations support opt-in SHA-256-verified in-app download and restart (portable ZIP, source installs, read-only mounts and releases without checksums fall back to the GitHub Releases page). On macOS, because the bundle is not notarized with an Apple Developer ID, Gatekeeper may ask you to confirm opening the updated version on first launch.

<details>
<summary><b>Install from source (Python 3.11 only)</b></summary>

Use Python 3.11 and a compatible C compiler (**MSVC / Visual Studio Build Tools** on Windows, `build-essential` / `gcc` on Linux, or **Xcode Command Line Tools** on macOS). Installation builds the numerical extension automatically and installs the dependencies listed in [pyproject.toml](pyproject.toml). For redistributable builds targeting generic CPUs, set `TRACTEDIT_AOT_TARGET_CPU=generic` before installing.

```bash
git clone https://github.com/marcotag93/TractEdit.git
cd TractEdit
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell, then run:

```bash
python -m pip install .
tractedit
```

Or install directly from the tagged release into an activated Python 3.11 virtual environment without keeping a local clone (this omits `sample_data/`):

```bash
python -m pip install "git+https://github.com/marcotag93/TractEdit.git@v3.8.0"
```

If Qt reports a platform error on Linux/Wayland, try `QT_QPA_PLATFORM=xcb tractedit`.

</details>

---

## Keyboard Shortcuts

| Key / Combo                 | Action                                                               |
| --------------------------- | -------------------------------------------------------------------- |
| **s**                 | Add streamlines at cursor to selection (selection grows only)        |
| **Shift+s**           | Remove streamlines at cursor from selection (selection shrinks only) |
| **i**                 | Invert selection                                                     |
| **d**                 | Delete selected streamlines                                          |
| **c**                 | Clear current selection                                              |
| **+ / =**             | Increase selection sphere radius                                     |
| **-**                 | Decrease selection sphere radius                                     |
| **↑ / ↓**           | Axial Slice navigation (Z-axis)                                      |
| **← / →**           | Sagittal Slice navigation (X-axis)                                   |
| **Shift+Scroll**      | Slice navigation on the 2D panel under cursor                        |
| **Shift+left drag in 2D** | Adjust scalar window width horizontally and level vertically. |
| **Ctrl+left click in 3D** | Move all three slices to the picked point in scanner RAS. |
| **1**                 | Toggle Pencil drawing mode                                           |
| **2**                 | Toggle Eraser drawing mode                                           |
| **3**                 | Toggle Sphere ROI drawing mode                                       |
| **4**                 | Toggle Rectangle ROI drawing mode                                    |
| **Ctrl+↑ / Ctrl+↓** | Coronal Slice navigation (Y-axis)                                    |
| **Ctrl+Click / Ctrl+Drag** | Move sphere/rectangle ROI (when in mode)                        |
| **Ctrl+Shift+Click** (⌘+Shift+Click on macOS) | In the Data Panel, add the range from the current row to the clicked row. Two leaves select sibling data. When a parent is involved, the range includes descendants in tree order. |
| **Ctrl+Scroll**       | Resize sphere ROI (when in sphere mode)                              |
| **Ctrl+s**            | Save As                                                              |
| **Ctrl+z**            | Undo last streamline, ROI, polyline or surface polygon operation     |
| **Ctrl+y / Ctrl+Shift+z** | Redo last undone streamline, ROI, polyline or surface polygon operation |
| **Ctrl+p**            | Save a screenshot                                                    |
| **Esc**               | Leave the active ROI tool, cancel a polyline or polygon draft, or hide the selection sphere    |
| **Ctrl+q**            | Quit application                                                     |

---

## Sample Workflow

### Step 1: Load Your Data

```text
File → Load Tractogram... → Load .trk, .tck, .trx, .vtk, or .vtp
File → Load Image...      → Add anatomical image (NIfTI)
```

Example inputs are available in [sample_data/](sample_data/). Replacing a tractogram keeps loaded images, meshes, annotations, ROIs, parcellation and ODF data, while clearing fibre selections and filters.

For **4D images**, right-click the image in the Data Panel and choose **Select volume...**. Three-component images also offer **Display as RGB**. Changing the displayed volume preserves views and ROI edits; ROI masks remain 3D.

For **TRX files**, expand **Data arrays** or **Groups** under the tractogram to inspect embedded values or colour streamlines by component.

<details>
<summary><b>TRX arrays and groups</b></summary>

Right-click the TRX tractogram or **Groups** and choose **Create Group from Selection...** to name the selected visible streamlines, including members omitted by Skip. Click a group to view its members under the active visibility filters. Click the tractogram or **Clear** beside the visible/total count to remove the group filter. Use Ctrl or Shift to select multiple groups. **Select Group Members** and **Filter by Group** use the union of the selected groups.

Right-click selected groups and choose **Delete Group...** or **Delete Groups...** to remove their membership and group metadata. Their streamlines remain in the tractogram. Sessions retain created and deleted groups and the active filter. Saving a TRX subset remaps the remaining groups to the exported streamline IDs.

Expand **Information**, **Data arrays** or **Groups** under the tractogram for per-vertex (DPV), per-streamline (DPS) and per-group (DPG) data. Double-click an array or choose **Inspect values...** for a read-only table with scope selection and on-demand statistics, or select a component to colour streamlines. Streamline and vertex indices are 0-based; components are numbered from 1. Visible scopes include streamlines omitted by Skip. Array names are preserved without inferring anatomical meaning. See the [TRX specification](https://tee-ar-ex.github.io/trx-spec/).

</details>

### Step 2: Navigate

- **2D Slices:** Use arrow keys or Shift+scroll over a panel
- **3D View:** Rotate, zoom and pan with the mouse

### Step 3: Edit (Choose Your Approach)

<table>
<tr>
<td width="25%" align="center">

**🎯 Manual Selection**

`+`/`-` adjust radius <br>
`S` to add streamlines <br>
`Shift+S` to remove streamlines <br>
`I` to invert selection <br>
`D` to delete

</td>
<td width="25%" align="center">

**📂 Load ROIs**

File → Load ROI...  
Right-click for  
Include/Exclude  

</td>
<td width="25%" align="center">

**✏️ Draw ROIs**

File → New ROI  
`1` Pencil · `2` Eraser  
`3` Sphere · `4` Rectangle  
Ctrl+drag to move  
Include/Exclude  

</td>
<td width="25%" align="center">

**🧠 Parcellation**

File → Load Parcellation...  
Right-click regions  
Include/Exclude  

</td>
</tr>
</table>

*💡 Tip: Use `Ctrl+Z` / `Ctrl+Y` to undo or redo streamline deletions, ROI edits, polyline and surface polygon edits.*

### Step 4: Finalize & Export

In the Data Panel, select two or more ROIs and right-click **Include any selected ROI (OR group)**. A streamline must meet at least one inclusion in each group and every independent inclusion. **Intersection criterion** applies to each selected ROI. Choose **Either end** or **Both ends** to test the first and last streamline points against that ROI.

**Edit → Commit Filters** records the streamlines currently filtered out as a single undoable deletion. The filters stay active. **File → Save Selected Only** exports the visible selection with its supported metadata, independently of display stride.

To export the segment between two ROI boundaries, select exactly two ROIs and choose **Crop between ROIs as geometry-only TCK**. Crop considers visible streamlines in either direction and interpolates boundary crossings along the original segments. Each ROI must have one continuous visit and the visits must be separated. Repeated visits, misses and overlapping visits are skipped.

| Action | Menu |
| --- | --- |
| Save the edited bundle | File → Save As... |
| Resume work later | File → Save Session |
| Calculate centroid or medoid | File → Calculate Centroid / Calculate Medoid |
| Compute connectivity matrix | File → Compute Connectivity Matrix... |
| Save a density map | File → Save Density Map... |
| Export an offline view | File → Export to HTML... |
| Save a screenshot | Ctrl+P |

Experimental HTML export saves streamlines, slices and ROIs to a simplified offline view for sharing (excluding meshes, annotations, mapping results, parcellations and ODFs).

---

## Surface Meshes

Use **File → Load Mesh...** for `.ply`, `.vtp`, `.obj`, FreeSurfer `.pial` / `.white` or GIFTI `.surf.gii` files, even without a tractogram or anatomy. Each file becomes one layer under **Meshes**. Select it to control the surface, texture, wireframe, vertices and advanced overlays in the properties panel. Expand the layer to browse child meshes, polylines and surface polygons. Right-click for colour, fit and removal options.

Drag the horizontal divider above the mesh properties to resize the data tree and properties areas.

Data file pickers share the last directory you selected, including after a restart. Ctrl-click (Command-click on macOS) to select multiple meshes, ROIs or polyline files in their respective pickers. Meshes load one at a time under the parent selected when you opened the picker. Cancelling a mesh import stops the remaining files and keeps the meshes already loaded.

**Coordinates must already match the subject's physical space in millimetres.** Choose RAS or LPS when importing; OBJ requires an explicit choice. FreeSurfer surfaces use the embedded volume axes and centre RAS. Self-contained GIFTI surfaces use the point-set transform. Confirm that the resulting coordinates match the tractogram. Right-click a surface to display an embedded vertex array or a matching `.curv`, `.sulc`, `.thickness`, `.annot` or `.label.gii` overlay. Use the same hemisphere and vertex ordering as the mesh. Sessions preserve the overlay with its mesh.

Load a custom atlas lookup table from the File import menu. CSV and TSV accept `id` or `index`, `name` or `label`, and optional `r,g,b` columns. FreeSurfer text tables are also supported. **Analysis → Explore connectivity** offers counts, sums of per-streamline weights (including SIFT2), and means of per-streamline point-scalar averages (including sampled FA or MD). A 2–4 mm radial search assigns unlabelled endpoints to the nearest positive voxel centre in physical space. Enable the white-matter option for FreeSurfer IDs 2 and 41. Click an occupied matrix cell to isolate the corresponding visible fibres in either direction. Undo restores the previous visibility.

<details>
<summary><b>Organize meshes and display textures</b></summary>

Select a mesh before loading another to add a child, or select **Meshes** to add a root. Drag layers to reorganize them. Drop a child mesh in the far-left margin of the **Meshes** tree or choose **Move to top level** to make it a root again. This changes organization only. Each mesh retains independent visibility and settings: hiding a parent does not hide its children, while removing a branch removes its descendants and associated annotations.

Enable **Appearance → Surface → Texture** for OBJ meshes. Missing references use compatible, unambiguous same-name assets beside the mesh. **File → Load/Replace Texture...** and the **Texture** context menu apply a chosen PNG/JPEG immediately, with material selection when needed. **Reload Texture...** rereads all associated images; use it when several images have changed on disk. Both commands accept valid MTL updates to colours and UV parameters while retaining existing image associations. An unavailable associated image or invalid material aborts the update and preserves the previous texture.

</details>

<details>
<summary><b>Experimental tractography mapping</b></summary>

With a tractogram loaded, select a mesh and expand **Tractography mapping** in its properties:

- **Endpoint proximity:** find the nearest surface triangle within a chosen distance of each streamline endpoint.
- **Surface intersections:** identify crossings, touches and ambiguous or coplanar contacts along streamline segments.

Choose visible or selected-visible streamlines, then **Compute/Recompute mapping**. Analysis uses the full requested scope regardless of render skip. Review **Diagnostics (QC)** and unassigned or ambiguous endpoints: geometric proximity does not establish an anatomical termination.

Right-click the mapping branch to export complete scientific data (**VTP + CSV + JSON**) or a figure (**PNG + JSON**). Figures reflect display sampling; scientific exports retain complete results. Changed inputs require recomputation. Sessions retain mapping settings and scope, but results must be recomputed after reopening.

</details>

---

## Polylines

Right-click a visible mesh in the 3D view or the Data Panel and choose **Draw Polyline...**. Left-click to place points. Right-click, **Enter** or **Space** saves the trace and exits. During drawing, **Undo** and **Redo** step through picked points. **Backspace** removes the last point and **Esc** discards the draft. Use **Alt+left drag** to rotate while drawing. Segments are straight connections between picked points.

Use **File → Import Polyline...** (or drag and drop CSV/VTP files) to import traces: when one mesh is selected or only one mesh is loaded, traces are added under that mesh's **Polylines** group; with multiple loaded meshes and no mesh selected, TractEdit prompts for the target mesh (or top-level **Polylines** when none is chosen or no mesh is loaded). **Load Mesh...** opens a `.vtp` as a single mesh layer; **Import Polyline...** imports each VTP line cell as an editable trace in connectivity order. Choose **From file** to read its SPACE declaration or specify RAS/LPS in millimetres. Select one trace, multiple traces, or a **Polylines** group to adjust line width, point size, point visibility and colour. Right-click a trace to rename, change colour, export or remove it.

Creation, import, rename and removal support **Undo** and **Redo** during the editing session. A multi-line import is one undo step. Saved sessions retain polyline geometry, names and presentation. Polyline undo history lasts until the session is closed.

<details>
<summary><b>Import details and export formats</b></summary>

Each CSV contains one ordered trace: `x,y,z`, optionally preceded by an `index` column. Choose the delimiter, layout and RAS/LPS millimetres in the import dialog. Coordinates must already be aligned; association with a mesh does not project them onto its surface.

Enable **Initial point count** only when the file starts with a point count. For tables with trailing attributes, enable **Ignore columns after XYZ**; those attributes are discarded. Vertex order is preserved without sorting or resampling.

Newly drawn traces and imported traces without a stored colour receive an available colour from the scene; imported colours take precedence. In a mixed CSV/VTP selection, the coordinate choice and layout apply to the CSV files and each VTP uses its own SPACE declaration. Import a VTP separately to specify its space, or select only VTP files to apply one coordinate choice to them all. All traces from one selection are added together after validation.

Export supports `.csv`, `.vtp`, `.vtk`, `.obj`, `.ply`, `.trk` and `.trx`. Choose **CSV XYZ** for coordinates only or **CSV TractEdit** to retain name, colour and display settings. TRK/TRX exports contain geometry only, stored as float32 coordinates. OBJ line colours and PLY edges depend on viewer support.

</details>

---

## Surface Polygons

Right-click a visible triangular OBJ, PLY or VTP mesh in the 3D view or the Data Panel and choose **Draw Surface Polygon...**.
Click along the boundary and use **Alt+drag** to rotate. Each segment follows
mesh edges. Use **Backspace** or **Ctrl+Z** to step back (and **Ctrl+Y** to redo), then **Enter** to close the
boundary. Click a triangle on the side to keep, inspect the coloured area and
press **Enter** again to save. **Esc** discards the draft.

The saved polygon appears under the mesh's **Surface polygons** group. Right-click it to rename, change colour, export or remove it. Choose **Export
Surface Polygon...** to save the closed boundary and original triangles as VTP (`*_polygon.vtp` / `*_patch.vtp`, preserving `original_face_id` and per-corner UVs) or Wavefront OBJ (`*_polygon.obj` / `*_patch.obj`). Use **File → Import Surface Polygon...** or **Import Surface Polygon...** on the source mesh to
import a paired VTP or OBJ boundary and patch (selecting either both files or one file when its sibling is in the same folder).

---

## Save and Restore Sessions

Each mesh can retain its own tractography mapping. Right-click a mapping to select or keep its associated streamlines or show an endpoint contribution or density heatmap. A surface polygon on the same mesh can restrict the selection to its triangles. The territory actions use assigned endpoints and confirmed crossings from the enabled methods. Right-click a mesh to show its contours on anatomical slices.

Use **File → Save Session** and **Open Session...** to save and restore edits, ROIs, selections, filters, undo/redo history, views, image volume/RGB mode, TRX component colouring, mesh presentation, polylines and surface polygons in a `.tractedit-session` file. Each save creates a new timestamped archive.

**Keep source files unchanged.** Sessions reference the original tractogram, anatomy, parcellation, ODF, meshes and configured texture assets, including hidden ones. You can move a `.tractedit-session` file on its own while the source files remain in place, or package the session file together with its source files in one folder (flat or with subfolders, including across operating systems) to share and open them elsewhere. TractEdit silently checks the original absolute paths first and automatically falls back to matching filenames in the session folder. If any files are still missing or changed, TractEdit loads every verified source it can (preferring copies in the session folder) and shows a single error listing the missing files. Polyline and surface polygon data are embedded, so original CSV, VTP and OBJ annotation files are not required.

Finish or cancel active polyline or surface polygon drawing before saving or opening a session. Sessions using 3.6.0 features (such as meshes, polylines, surface polygons or TRX component colouring) cannot be opened in older TractEdit versions.

---

## Command Line

Launch the GUI with files or run batch exports and session verification without opening a window (using `tractedit` from a source or `.deb` installation, or the packaged executable/AppImage):

```bash
tractedit bundle.trk --anat T1w.nii.gz
tractedit bundle.trk --anat T1w.nii.gz --load-roi roi.nii.gz
tractedit bundle.trk --anat T1w.nii.gz --roi 10 20 30 --radius 5
tractedit session.tractedit-session
tractedit input.trk --convert-to output.trx --anat T1w.nii.gz
tractedit input.trk --density-map output.nii.gz --anat T1w.nii.gz
tractedit input.trk --include-roi waypoint.nii.gz --exclude-roi ventricle.nii.gz --min-length 20 --stats-json bundle.json
tractedit input.trk --centroid centroid.trk
tractedit input.trk --medoid medoid.trk
tractedit input.trk --atlas parcellation.nii.gz --connectivity-out connections.json
tractedit --verify-session session.tractedit-session
tractedit --help
```

Each headless invocation writes one output. Repeat `--include-roi` to require every waypoint and `--exclude-roi` to reject any intersected exclusion. Masks use positive scaled voxels. The minimum length in mm is inclusive. These filters apply to conversion, TDI and analysis exports. Statistics report input and retained counts and the minimum, mean and maximum retained lengths. The connectivity JSON gives the ordered atlas label IDs and symmetric endpoint counts, counting self-connections once. Session verification checks the archive and SHA-256 of every source and exits with a nonzero status on failure.

In the ODF file picker, select the filter matching the coefficient convention. MRtrix3/Tournier07 is the default. Descoteaux07 uses the signed-order DIPY convention (`legacy=False`). The session stores this choice.

Right-click the loaded ODF file in the Data Panel or open **View**. **Show ODF on 2D Slices** places shaded glyphs on the anatomical slices. Each glyph shows positive SH amplitudes over the full sphere, sampled at the nearest ODF voxel and normalized to its own peak. Red indicates left–right, green anterior–posterior and blue inferior–superior. The overlay starts off and updates after slice navigation settles. **Show 3D ODF Tunnel** requires a loaded bundle and displays glyphs along its streamlines.

Use **2D ODF Grid Density** in either menu to change the spacing. **Adapt to Zoom** is selected by default and refines the visible region after zooming or panning. Select **Standard**, **High** or **Very High** for a fixed grid across the whole slice, with up to 33, 49 or 65 positions per axis, respectively. All modes limit spacing to the smallest ODF voxel dimension or coarser. The choice applies to all three slice views and lasts until the window closes.

The positional path also accepts `.nii`/`.nii.gz` images and `.obj` meshes. The sphere example uses RAS coordinates and a radius in millimetres.

---

## Contributing and Support

Report bugs or request features through [GitHub Issues](https://github.com/marcotag93/TractEdit/issues). For bugs, include the application version, operating system and steps to reproduce.

<details>
<summary><b>Development setup and checks</b></summary>

From the repository directory, using Python 3.11 and Poetry:

```bash
poetry install --with build,dev,test
poetry run tractedit
poetry run pytest tests/ -v
```

Installation compiles the numerical extension automatically. After changing an AOT kernel in `tractedit_pkg/_numba_aot/kernels/`, rebuild it with:

```bash
poetry run python tractedit_pkg/_numba_aot/build_aot.py
```

[GitHub Actions](.github/workflows/build-releases.yml) defines packaging, scientific and GUI smoke checks for the Windows installer, Windows portable ZIP, macOS DMG, DEB and AppImage, with additional AppImage compatibility checks on Ubuntu 22.04/24.04.

</details>

---

## License

[![MIT License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.
