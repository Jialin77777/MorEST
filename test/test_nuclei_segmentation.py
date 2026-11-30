from morest.Nuclei_Segmentation import nuclei_segmentation
from morest.utils import save_params
import os

data_name = 'Breast_S1_R1_100pctUMI'
output_name = 'test1'

prob_thresh = 0.6
max_cell_number = 20
min_counts = 0
max_counts = 500000


##############################################
## 下边不用改
total_path = '/home/guest/sunjl/MSDI/Simulation/data'

if __name__ == "__main__":
    data_dir = os.path.join(total_path, data_name)
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
    sp_data_path = os.path.join(data_dir,'sp_adata.h5ad')
    image_fp = os.path.join(data_dir,'pic.tif')

    params_segment = {
    "prob_thresh": prob_thresh,
    "max_cell_number": max_cell_number,
    "min_counts": min_counts,
    "max_counts": max_counts,
    "output_dir": data_dir,
    "he_name": output_name,
    }

    nuclei_segmentation(sp_data_path, image_fp, **params_segment)
    save_params(os.path.join(data_dir,output_name), params_segment)

