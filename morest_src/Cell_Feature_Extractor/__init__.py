import os
from .extract_features import extract_features
from .preprocess import process
from .rescale import scale_image_and_locations
from .utils import convert_df

def extract_cell_features(image_fp, h5ad, is_show=True, he_name:str=None, output_dir:str=None, 
                           pixel_size_raw=None, 
                           cell_id_column='cell_index',
                           no_shift:bool=False, 
                           random_weights:bool=False, 
                           device:str='cuda', 
                           smoothen_method:str='cv', 
                           reduction_method=None, 
                           n_components=None):
    """
    What this function does:
        Extract three levels of image features for each cell (cls / sub / rgb embeddings).
    Args:
        image_fp: str, the path to the image file
        h5ad: AnnData, the h5ad file of the spatial transcriptome data
        is_show: bool, whether to show the progress
        he_name: str, the name of the image file
        output_dir: str, the path to the output directory
        pixel_size_raw: float, the pixel size of the raw image
        cell_id_column: str, the column name of the cell id
    
    Returns:
        cls_df: DataFrame, the cell features of the class embeddings
        sub_df: DataFrame, the cell features of the sub embeddings
        rgb_df: DataFrame, the cell features of the rgb embeddings
    """
    
    print('Extracting cell features...')
    if output_dir is not None:
        if he_name is None:
            raise ValueError("he_name must be provided if output_dir is provided")
    
    if he_name is not None:
        if output_dir is None:
            raise ValueError("output_dir must be provided if he_name is provided")
    
    
    scaled_img, scaled_locs = scale_image_and_locations(
        image_fp=image_fp, h5ad=h5ad, 
        scale_image=True, scale_locations=True, 
        pixel_size_raw=pixel_size_raw, pixel_size=0.5
            )
    
    processed_image = process(scaled_image=scaled_img)

    embeddings, reduce_embeddings = extract_features(wsi=processed_image, 
                                                    no_shift=no_shift, 
                                                    random_weights=random_weights, 
                                                    device=device, 
                                                    smoothen_method=smoothen_method, 
                                                    reduction_method=reduction_method, 
                                                    n_components=n_components
                                                    )
    
    if reduction_method is None:
        cls_df, sub_df, rgb_df = convert_df(locations=scaled_locs, 
                                            embeddings=embeddings, 
                                            cell_id_column=cell_id_column)
    else:
        cls_df, sub_df, rgb_df = convert_df(locations=scaled_locs, 
                                            embeddings=reduce_embeddings, 
                                            cell_id_column=cell_id_column)
    
    if output_dir is not None and is_show:
        os.makedirs(output_dir, exist_ok=True)
        if he_name is not None:
            cls_fp = os.path.join(output_dir, f'{he_name}_cls_embeddings.csv')
            sub_fp = os.path.join(output_dir, f'{he_name}_sub_embeddings.csv')
            rgb_fp = os.path.join(output_dir, f'{he_name}_rgb_embeddings.csv')
            
            cls_df.to_csv(cls_fp, index=False)
            sub_df.to_csv(sub_fp, index=False)
            rgb_df.to_csv(rgb_fp, index=False)

            print(f'CLS features saved to {cls_fp}')
            print(f'SUB features saved to {sub_fp}')
            print(f'RGB features saved to {rgb_fp}')

    print('Cell features extracted successfully')
    return cls_df, sub_df, rgb_df
