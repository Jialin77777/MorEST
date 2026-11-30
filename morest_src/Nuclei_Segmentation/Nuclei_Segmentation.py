import os
import scanpy as sc
import squidpy as sq
from stardist.models import StarDist2D
from csbdeep.utils import normalize
import matplotlib.pyplot as plt
import argparse
import anndata
import pandas as pd
from PIL import Image 
Image.MAX_IMAGE_PIXELS = 1000000000 
import sys
import os
import skimage
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
from .utils import *


sq.im._feature_mixin.FeatureMixin.features_segmentation = features_segmentation


class SpatialScopeNS:
    def __init__(self,tissue,out_dir,ST_Data,Img_Data,prob_thresh,max_cell_number,min_counts,max_counts):
        self.tissue = tissue
        self.out_dir = out_dir 
        self.ST_Data = ST_Data
        self.Img_Data = Img_Data
        self.prob_thresh = prob_thresh
        self.max_cell_number = max_cell_number
        self.min_counts = min_counts
        self.max_counts = max_counts
        if not os.path.exists(out_dir):
            os.mkdir(out_dir)
        if not os.path.exists(os.path.join(out_dir,tissue)):
            os.mkdir(os.path.join(out_dir,tissue))
        
        self.out_dir = os.path.join(out_dir,tissue)
        loggings = configure_logging(os.path.join(self.out_dir,'logs'))
        self.loggings = loggings 
        self.LoadData(self.ST_Data, self.Img_Data, self.min_counts, self.max_counts)


    def LoadData(self, ST_Data, Img_Data, min_counts, max_counts):
        self.loggings.info(f'Reading spatial data: {ST_Data}')
        sp_adata = anndata.read_h5ad(ST_Data)
        sp_adata.obs_names_make_unique()
        sp_adata.var_names_make_unique()
        self.loggings.info(f'Spatial data shape: {sp_adata.shape}')
        sc.pp.filter_cells(sp_adata, min_counts=min_counts)
        sc.pp.filter_cells(sp_adata, max_counts=max_counts)
        self.loggings.info(f'Spatial data shape after QC: {sp_adata.shape}')
        self.sp_adata = sp_adata
        
        self.loggings.info(f'Reading image data: {ST_Data}')
        image = plt.imread(Img_Data)
        img = sq.im.ImageContainer(image)
        crop = img.crop_corner(0, 0)
        self.loggings.info(f'Image shape: {crop.shape}')
        
        self.image = crop
        
        
    @staticmethod
    def stardist_2D_versatile_he(img, nms_thresh=None, prob_thresh=None):
        #axis_norm = (0,1)   # normalize channels independently
        axis_norm = (0,1,2) # normalize channels jointly
        # Make sure to normalize the input image beforehand or supply a normalizer to the prediction function.
        # this is the default normalizer noted in StarDist examples.
        img = normalize(img, 1, 99.8, axis=axis_norm)
        model = StarDist2D.from_pretrained('2D_versatile_he')
        labels, _ = model.predict_instances(img, nms_thresh=nms_thresh, prob_thresh=prob_thresh)
        print('------finish predict_instances------')
        # global Labels
        # Labels = labels
        # Details = _
        return labels

    
    @staticmethod
    def DissectSegRes(df):
        tmps = []
        for row in df.iterrows():
            # if row[1]['segmentation_label'] == 0:
            if len(row[1]['segmentation_label']) == 0:
                continue
            for idx,i in enumerate(row[1]['segmentation_centroid']):
                tmps.append(list(i)+[row[0],row[0]+'_{}'.format(idx), len(row[1]['segmentation_label'])] + [row[1]['segmentation_label'][idx]])
        return pd.DataFrame(tmps,columns=['x','y','spot_index','cell_index','cell_nums', 'segmentation_label'])  

        
        
    def NucleiSegmentation(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ''
        StarDist2D.from_pretrained('2D_versatile_he')
        sq.im.segment(
            img=self.image,
            layer="image",
            channel=None,
            method=self.stardist_2D_versatile_he,
            layer_added='segmented_stardist_default',
            prob_thresh=self.prob_thresh)
        self.loggings.info(f"Number of segments: {len(np.unique(self.image['segmented_stardist_default']))-1}")
        
        # define image layer to use for segmentation
        features_kwargs = {
            "segmentation": {
                "label_layer": "segmented_stardist_default",
                "props": ["label", "centroid"],
                "channels": [1, 2],
            }
        }
        
        # calculate segmentation features
        sq.im.calculate_image_features(
            self.sp_adata,
            self.image,
            layer="image",
            key_added="image_features",
            features_kwargs=features_kwargs,
            features="segmentation",
            mask_circle=True,
        )
        
        df_cells = self.sp_adata.obsm['image_features'].copy().astype(object)
        
        for row in df_cells.iterrows():
            if len(row[1]['segmentation_label'])>self.max_cell_number:
                # df_cells.loc[row[0],'segmentation_label'] = self.max_cell_number
                df_cells.loc[row[0],'segmentation_centroid'] = row[1]['segmentation_centroid'][:self.max_cell_number]
                df_cells.loc[row[0],'segmentation_label'] = row[1]['segmentation_label'][:self.max_cell_number]
        
        self.sp_adata.obsm['image_features'] = df_cells
        
        # self.sp_adata.obs["cell_count"] = self.sp_adata.obsm["image_features"]["segmentation_label"].astype(int)
        
        self.sp_adata.obs["cell_count"] = self.sp_adata.obsm["image_features"]["segmentation_label"].apply(len)
        
        
        self.sp_adata.uns['cell_locations'] = self.DissectSegRes(self.sp_adata.obsm['image_features'])

        all_cell_df = self.get_total_cell_centroids()
        
        self.sp_adata.uns['cell_locations']['cell_pos_flag'] = 'in_spot'
        
        in_spot_seg_labels = self.sp_adata.uns['cell_locations']['segmentation_label'].to_list()
        
        all_cell_df['cell_pos_flag'] = all_cell_df.apply(lambda x: 'in_spot' if x['segmentation_label'] in in_spot_seg_labels else 'out_spot', axis=1) 
    
        # total_cell_in_spot_labels = all_cell_df.merge(self.sp_adata.uns['cell_locations'], on=['segmentation_label', 'x', 'y', 'cell_pos_flag'])['segmentation_label'].to_list()
        # all_cell_df = all_cell_df[~all_cell_df['segmentation_label'].isin(total_cell_in_spot_labels)].reset_index(drop=True)

        self.sp_adata.uns['cell_locations'] = pd.concat([self.sp_adata.uns['cell_locations'], all_cell_df], ignore_index=True)
        
        # self.sp_adata.obsm['image_features']['segmentation_label'] = self.sp_adata.obsm['image_features']['segmentation_label'].astype(int)
        self.sp_adata.obsm['image_features']['segmentation_label'] = self.sp_adata.obsm['image_features']['segmentation_label'].apply(len)
        self.sp_adata.obsm['image_features']['segmentation_centroid'] = self.sp_adata.obsm['image_features']['segmentation_centroid'].astype(str)
        
        adata_path = os.path.join(self.out_dir, 'sp_adata_ns.h5ad')
        self.sp_adata.write_h5ad(adata_path)
        
        fig_path = self.plot_figure()
        
        return self.sp_adata, adata_path, fig_path

    def get_total_cell_centroids(self):
        label_data = self.image['segmented_stardist_default'].data[..., 0,0]
        
        tmp_features = skimage.measure.regionprops_table(label_data,properties=['label', 'centroid'])
        
        features_list = [{'x': np.c_[k, j][0][0], 'y': np.c_[k, j][0][1], 'segmentation_label': i, 'cell_nums': 1, 
                          'spot_index': 'real_cell_' + str(i), 'cell_index': 'real_cell_' + str(i), 'cell_pos_flag':  'out_spot'} 
                         for i,j,k in zip(tmp_features['label'], tmp_features['centroid-0'], tmp_features['centroid-1'])]
        
        return pd.DataFrame(features_list)

    def plot_figure(self):
        fig, axes = plt.subplots(2, 3,figsize=(15,9),dpi=250)
        self.image.show("image", ax=axes[0,0])
        _ = axes[0,0].set_title("H&E")
        self.image.show("segmented_stardist_default", cmap="jet", interpolation="none", ax=axes[1,0])
        _ = axes[1,0].set_title("Nuclei Segmentation")

        name = list(self.sp_adata.uns['spatial'].keys())[0]
        img = self.sp_adata.uns['spatial'][name]['images']['hires']
        
        plot_visium_cell_count(sp_adata=self.sp_adata,
                                image=img,
                                ax=axes[0,1])
        
        
        _ = axes[0,1].set_title("Cell Count")
        
        plot_visium_gene_expression(sp_adata=self.sp_adata,
                                image=img,
                                ax=axes[1,1])

        _ = axes[1, 1].set_title("Gene Expression")
        
        df = self.sp_adata.uns['cell_locations']
        pseudo_cell_df = df[df['cell_pos_flag'] == 'in_spot'].reset_index(drop=True)
        real_cell_df = df[df['spot_index'].str.contains('real')].reset_index(drop=True)
        
        plot_visium_cell_type(
            sp_adata=self.sp_adata,
            data=pseudo_cell_df,
            image=img,
            ax=axes[0,2]
        )
        _ = axes[0,2].set_title("Pseudo Cell")
        
        plot_visium_cell_type(
            sp_adata=self.sp_adata,
            data=real_cell_df,
            image=img, 
            ax=axes[1,2]
        )
        _ = axes[1,2].set_title("Real Cell")
        
        fig_path = os.path.join(self.out_dir, 'nuclei_segmentation.png')
        plt.savefig(fig_path)
        plt.close()
        
        return fig_path

if __name__ == "__main__":
    HEADER = """
    <><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><>
    <> 
    <> Nuclei_Segmentation: SpatialScope Nuclei Segmentation
    <> Version: %s
    <> MIT License
    <>
    <><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><>
    <> Software-related correspondence: %s or %s
    <><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><>
    <> example:
        python <install path>/src/NucleiSegmentation.py \\
            --tissue heart \\
            --out_dir ./output \\
            --ST_Data ./test_data/V1_Human_Heart_spatial.h5ad \\
            --Image_DataDir ./test_data/V1_Human_Heart_image.tif 

    <><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><><>  
    """ 
    
    parser = argparse.ArgumentParser(description='simulation sour_sep')
    parser.add_argument('--tissue', type=str, help='tissue name', default=None)
    parser.add_argument('--out_dir', type=str, help='output path', default=None)
    parser.add_argument('--ST_Data', type=str, help='ST data path', default=None)
    parser.add_argument('--Img_Data', type=str, help='H&E stained image data path', default=None)
    parser.add_argument('--prob_thresh', type=float, help='object probability threshol, decrease this parameter if too many nucleus are missing', default=0.5)
    parser.add_argument('--max_cell_number', type=int, help='maximum cell number per spot', default=20)
    parser.add_argument('--min_counts', type=int, help='minimum UMI count per spot', default=500)
    parser.add_argument('--max_counts', type=int, help='maximum UMI count per spot', default=50000)
    args = parser.parse_args()
    
    NS = SpatialScopeNS(args.tissue, args.out_dir, args.ST_Data, args.Img_Data, args.prob_thresh, args.max_cell_number, args.min_counts, args.max_counts)
    NS.NucleiSegmentation()
    




