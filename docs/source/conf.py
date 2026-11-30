# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information
import os
import sys

sys.path.insert(0, os.path.abspath("../../morest_src"))
sys.path.insert(0, os.path.abspath("../../"))



project = 'MorEST'
copyright = '2026, jialin sun, ming shen, xingyan fang'
author = 'Jialin Sun, Ming Shen, Xingyan Fang'
release = '0.1.0'

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
            'nbsphinx',
            'sphinx.ext.autodoc',
            'sphinx.ext.viewcode',      # 添加 [source] 链接
            'sphinx.ext.napoleon',      # 支持 Google/NumPy 风格 docstring
            # 'sphinx.ext.autosummary',   # 自动生成摘要
    ]

autodoc_mock_imports = [
    'anndata',
    'assocplots',
    'csbdeep',
    'cv2',
    'einops',
    'matplotlib',
    'numpy',
    'pandas',
    'PIL',
    'psutil',
    'qpsolvers',
    'ray',
    'scanpy',
    'scipy',
    'seaborn',
    'skimage',
    'sklearn',
    'squidpy',
    'stardist',
    'torch',
    'torchvision',
    'umap',
    'yaml',
]

templates_path = ['_templates']
exclude_patterns = []



# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
html_css_files = ['contributors.css']
html_show_sphinx = False

# sphinx_rtd_theme 主题选项
html_theme_options = {
    'navigation_depth': 4,          # 导航深度
    'collapse_navigation': False,   # 禁止折叠导航，始终展开子模块
    'sticky_navigation': True,      # 固定导航栏
    'includehidden': True,          # 包含隐藏的 toctree
    'titles_only': False,           # 显示完整标题
}

# 使用全局目录树而不是本地目录树
html_sidebars = {
    '**': ['globaltoc.html', 'searchbox.html'],
}


nbsphinx_execute = "never"
nbsphinx_allow_errors = True
