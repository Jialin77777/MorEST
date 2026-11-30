from .Cell_Type_Identification_new import SpatialScopeCTI_new
from .Cell_Type_Identification import SpatialScopeCTI
import logging
import os
import psutil
import ray

def run_spatial_scope_new(ST_Data, SC_Data, is_show=True, output_dir=None,  cell_class_column='cell_type', 
                      InitProp=None, nu=10, n_neighbo=100, hs_ST=False, UMI_min_sigma=300):
    
    """
    What this function does:
        Run the SpatialScope Cell Type Identification (CTI) pipeline:
        1) Create output folders (a subfolder is named by `nu` and `n_neighbo`);
        2) Initialize a Ray runtime for parallel/distributed execution
           (silent initialization when `is_show=False`);
        3) Build a `SpatialScopeCTI_new` instance and call `CellTypeIdentification(...)`;
        4) Return the CTI result (`CTI.sp_adata_be`), i.e., a spatial AnnData with cell-type annotations.

    Args:
        ST_Data:
            Spatial transcriptomics (ST) data that already contains clustering results from image features.
        SC_Data:
            External single-cell reference (scRNA-seq) data with cell-type labels.
        is_show: bool, default True
            Whether to display logs/progress:
            - True: normal Ray initialization with more verbose output;
            - False: silent Ray initialization (`logging_level=logging.ERROR`) to reduce console logs.
        output_dir: str or None
            Root directory for outputs. The function will create:
                output_dir / f"nu{nu}_n_neighbo{n_neighbo}"
            Note: in the current implementation, `output_dir=None` will be used in path operations
            and may raise errors. Prefer passing a valid directory path.
        cell_class_column: str, default 'cell_type'
            The column name in `SC_Data` that stores cell-type labels (e.g., "cell_type").
            `SpatialScopeCTI_new` uses this column for reference-based mapping/deconvolution.
        InitProp: optional
            Optional initial cell-type proportions / prior information (if supported by SpatialScope).
            Typical use: provide per-spot initial proportions or a global prior to stabilize/accelerate optimization.
        nu: int or float, default 10
            A key CTI hyperparameter (exact meaning depends on your implementation/paper setting).
            If `nu` is an integer-like float (e.g., 10.0), it will be cast to `int` to avoid
            downstream type-sensitivity issues.
        n_neighbo: int, default 100
            Neighborhood size / number of neighbors (often used for graph construction or spatial smoothing).
        hs_ST: bool, default False
            Whether to enable an ST-specific option related to smoothing/resolution (implementation-dependent).
            Passed directly to `CellTypeIdentification`.
        UMI_min_sigma: int/float, default 300
            A hyperparameter related to UMI thresholding / noise smoothing (implementation-dependent).
            Passed directly to `CellTypeIdentification`.

    Returns:
        sp_adata_be:
            `CTI.sp_adata_be`.
            A spatial AnnData-like object with **cell-type annotations** produced by the CTI module.
    """  
    
    
    
    output_name_new = f"nu{nu}_n_neighbo{n_neighbo}"
    if not os.path.exists(output_dir) and is_show:
        os.mkdir(output_dir)
    if not os.path.exists(os.path.join(output_dir, output_name_new)) and is_show:
        os.mkdir(os.path.join(output_dir, output_name_new))

    if (nu - int(nu)) == 0:
        nu = int(nu)
    
    num_cpus = psutil.cpu_count(logical=False) 
    os.environ["PYTHONPATH"] = os.getcwd()+ ":" + os.environ.get("PYTHONPATH", "")
    ray.shutdown()
    # ray.init(num_cpus=num_cpus-2,_temp_dir='/tmp/ray')
    if is_show:
        ray.init(num_cpus=num_cpus-2, _temp_dir='/tmp/ray')
    else:
        # 静默初始化Ray
        ray.init(num_cpus=num_cpus-2, _temp_dir='/tmp/ray', logging_level=logging.ERROR)
    CTI = SpatialScopeCTI_new(output_name_new, is_show, output_dir, ST_Data, SC_Data, cell_class_column=cell_class_column, InitProp=InitProp)
    CTI.CellTypeIdentification(nu=nu, n_neighbo=n_neighbo, hs_ST=hs_ST, UMI_min_sigma=UMI_min_sigma)
    print("CTI_new is completed")
    return CTI.sp_adata_be

def run_spatial_scope(ST_Data, SC_Data, is_show=True, output_dir=None,  cell_class_column='cell_type', 
                      InitProp=None, nu=10, n_neighbo=10, hs_ST=False, UMI_min_sigma=300):
    output_name = f"Spatialscope_{n_neighbo}_{nu}"
    if not os.path.exists(output_dir) and is_show:
        os.mkdir(output_dir)
    if not os.path.exists(os.path.join(output_dir, output_name)) and is_show:
        os.mkdir(os.path.join(output_dir, output_name))

    if (nu - int(nu)) == 0:
        nu = int(nu)

    num_cpus = psutil.cpu_count(logical=False) 
    os.environ["PYTHONPATH"] = os.getcwd()+ ":" + os.environ.get("PYTHONPATH", "")
    ray.shutdown()
    if is_show:
        ray.init(num_cpus=num_cpus-2, _temp_dir='/tmp/ray')
    else:
        # 静默初始化Ray
        ray.init(num_cpus=num_cpus-2, _temp_dir='/tmp/ray', logging_level=logging.ERROR)

    CTI = SpatialScopeCTI(output_name, is_show, output_dir, ST_Data, SC_Data, cell_class_column=cell_class_column, InitProp=InitProp)
    CTI.CellTypeIdentification(nu=nu, n_neighbo=n_neighbo, hs_ST=hs_ST, UMI_min_sigma=UMI_min_sigma)
    print("CTI_old is completed")
    return CTI.sp_adata_be