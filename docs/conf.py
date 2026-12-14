"""Sphinx configuration for the vulcan-retrieval site.

The pages are the Markdown files in this folder; the tutorials are MyST Markdown notebooks that run at build time.
Build from the repository root:

    sphinx-build -W --keep-going -b html docs docs/_build/html
"""

from pathlib import Path

from retrieval_framework import __version__  # imports no jax

project = "vulcan-retrieval"
author = "Isaac Malsky"
copyright = "Isaac Malsky"
release = __version__
version = __version__

extensions = ["myst_nb"]
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence"]
myst_heading_anchors = 3
# The technical reference pages (method, architecture, API, settings) are read on GitHub; the site shows
# method_summary.md, which links to method.md.
exclude_patterns = ["_build", "method.md", "architecture.md", "api.md", "settings.md", "_fragments"]
templates_path = ["_templates"]

# A tutorial runs once per change of its source; the cache sits beside the build. A cell that raises fails the build.
# myst-nb reads a relative cache path from the working folder, so the path is anchored to this file.
nb_execution_mode = "cache"
nb_execution_cache_path = str(Path(__file__).parent / "_build" / ".jupyter_cache")
nb_execution_raise_on_error = True
nb_execution_timeout = 1800  # s per cell: a cold chemistry solve with its first compile on a laptop CPU
nb_merge_streams = True
nb_output_stderr = "remove"  # library warnings and log lines, which carry the build machine's paths

html_theme = "pydata_sphinx_theme"
html_title = "vulcan-retrieval"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_context = {"default_mode": "light"}  # the figures are drawn for a light page
html_sidebars = {"**": ["sidebar-nav-global"]}  # every page in the left sidebar
html_theme_options = {
    "github_url": "https://github.com/imalsky/vulcan-retrieval",
    "navigation_with_keys": False,
    "navbar_center": [],
    "secondary_sidebar_items": [],
}
