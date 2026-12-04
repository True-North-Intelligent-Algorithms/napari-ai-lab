# Updating

## Update from the napari GUI

- **Plugins → Install/Uninstall Plugins**. napari-ai-lab should show as needing an update.
- If it does not, or the napari hub has not caught up yet:
  - In the text box at the bottom, type `napari-ai-lab==<version>`, such as `napari-ai-lab==0.1.0a22`.
  - Set the install type to **PyPI**.
  - Press **Install**.
- The napari hub reads new releases from PyPI on its own schedule; a release can take hours to show there. Installing by version does not wait for it.
- scikit-ops comes along: each napari-ai-lab release sets the minimum scikit-ops it needs (0.1.0a22 needs scikit-ops 0.1.0.dev10).
- Check: the installed versions show in the plugin manager's installed list.
