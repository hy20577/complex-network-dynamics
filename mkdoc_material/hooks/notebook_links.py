"""Make the links written inside the tutorial notebooks work on the site.

In a notebook, another tutorial is linked by its file name
(`02_network_types.ipynb`) and an API page by `../api/datasets.md`, which is
what works in Jupyter. mkdocs does not rewrite links inside notebooks, and
each tutorial is served from its own folder (`tutorials/01_.../`), so on the
site those links would be broken. This hook points them to the built pages.
"""
import re

GITHUB_TUTORIALS = "https://github.com/hy20577/complex-network-dynamics/blob/main/mkdoc_material/docs/tutorials"


def on_page_content(html, page, config, files):
    if not page.file.src_path.endswith(".ipynb"):
        return html
    def tutorial_link(m):
        name, anchor = m.group(1), m.group(2) or ""
        f = files.get_file_from_path(f"tutorials/{name}.ipynb")
        if f is None or f.inclusion.is_excluded():  # Guide not on the site yet: link to the notebook on GitHub
            return f'href="{GITHUB_TUTORIALS}/{name}.ipynb{anchor}"'
        return f'href="../{name}/{anchor}"'

    html = re.sub(r'href="(\d\d_\w+)\.ipynb(#[^"]*)?"', tutorial_link, html)
    html = re.sub(r'href="\.\./(api/\w+|publications|index)\.md(#[^"]*)?"',
                  lambda m: f'href="../../{m.group(1)}/{m.group(2) or ""}"', html)
    return html
