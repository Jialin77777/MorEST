.. MorEST documentation master file, created by
   sphinx-quickstart on Wed Jan 21 09:19:43 2026.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.
.. include:: contributors.rst

MorEST
====================================
We present MorEST, a morphology-enhanced computational framework designed for whole-slide reconstruction of cell-resolved spatial transcriptomes from low-resolution spatial transcriptomics data. MorEST integrates spot-level expression profiles, H\&E histology images, and single-cell reference data to infer cell identities and cell-level gene-expression in both measured and unmeasured regions, thereby generating continuous cell-resolved atlases.


.. toctree::
   :maxdepth: 2
   :hidden:
   :caption: Basic

   install
   tutorials

.. toctree::
   :maxdepth: 4
   :hidden:
   :caption: API

   Nuclei_Segmentation
   Image_Feature_Extractor
   Deconvolution
   Interpolation
   Downstream

.. toctree::
   :maxdepth: 1
   :hidden:
   :caption: About

   about
