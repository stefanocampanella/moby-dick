# About notebooks

The notebooks document the meshes, the data and the choices behind the models, with the code that supports them.

They are Python files in [jupytext](https://jupytext.readthedocs.io)'s percent format: cells start with `# %%`, text is
in comments. No outputs are stored; the text gives the conclusions and the main numbers. To open one as a notebook, with
the environment of the project and its `notebooks` dependency group (`pip install --group notebooks`):

- in JupyterLab, right click on the file, "Open With", "Notebook";
- as a script, `python notebooks/NAME.py`;
- as an executed notebook, `jupytext --to ipynb --execute notebooks/NAME.py` (do not commit the `.ipynb`).

They need no internet connection: the data, made with the commands of moby-dick, are read from the data directory
(`MOBYDICK_DATA_DIR`, by default `data` in the repository).

`check_mesh`, `mesh_comparison`, `multiscale_meshgraph` and `spilhaus` predate the present layout of the package: they
import modules that have moved, and are to be updated (TODO.md).
