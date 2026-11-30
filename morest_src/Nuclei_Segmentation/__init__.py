from .Nuclei_Segmentation import SpatialScopeNS


def nuclei_segmentation(h5ad_fp,image_fp, he_name,output_dir,
                        prob_thresh=0.5,max_cell_number=20,min_counts=500,max_counts=50000):
    
    """
    What this function does:
        Call SpatialScope's Nuclei Segmentation (NS) module to detect/segment nuclei on the H&E image.
        The segmentation results are further constrained/filtered using the spatial transcriptomics data
        (e.g., maximum number of cells per spot, valid counts/UMI range), and the function returns the
        segmentation outputs (the exact return structure depends on the SpatialScopeNS implementation).

    Args:
        h5ad_fp: str or AnnData
            Spatial transcriptomics input (either an h5ad path or an AnnData object, depending on SpatialScopeNS).
        image_fp: str
            Path to the H&E image file.
        he_name: str
            Tissue/image name used for labeling the tissue and naming outputs.
        output_dir: str or None
            Output directory for saving intermediate results/visualizations (implementation-dependent).
        prob_thresh: float, default 0.5
            Probability threshold used by the segmentation model to filter nucleus candidates.
        max_cell_number: int, default 20
            Maximum number of cells allowed per spot (used as a constraint/filter).
        min_counts: int, default 500
            Lower bound of counts/UMI for filtering low-quality spots/candidates (implementation-dependent).
        max_counts: int, default 50000
            Upper bound of counts/UMI for filtering outliers (implementation-dependent).

    Returns:
        segmentation_result:
            The output of `NS.NucleiSegmentation()` (typically includes nuclei segmentation and cell locations;
            the exact structure depends on the implementation).
    """   
    
    NS = SpatialScopeNS(tissue=he_name, out_dir=output_dir, ST_Data=h5ad_fp, 
                        Img_Data=image_fp,
                        prob_thresh=prob_thresh,max_cell_number=max_cell_number,min_counts=min_counts,max_counts=max_counts)
    
    return NS.NucleiSegmentation()