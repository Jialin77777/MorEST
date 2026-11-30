Installation Guide
=====================

Installation
---------------------
To install MorEST, we recommend creating a separate conda environment. This helps manage
dependencies and avoid conflicts with other packages.

.. code-block:: bash

    git clone https://github.com/Jialin77777/MorEST.git

    conda create -n morest_env python=3.10
    conda activate morest_env
    
    cd MorEST

    pip install .

Dependencies
---------------------

MorEST requires `PyTorch <https://pytorch.org/>`_, please choose the correct version to install based on CUDA's version.

For example, if you are using CUDA 12.6, you can install the following command:

.. code-block:: bash

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

Verification
---------------------

To test the installation, try importing MorEST in Python:

.. code-block:: python

    import morest
